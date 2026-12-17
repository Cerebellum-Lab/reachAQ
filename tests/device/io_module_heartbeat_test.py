"""The IO module's heartbeat lease: the kernel sends the HEARTBEATs, and stops unless renewed.

The lease is one python-can cyclic task per module, with a finite duration. The tests here
use a fake bus and fake task and check what is asked of them. That the kernel then behaves as
the lease needs (keeps sending when renewed, stops by itself when abandoned, stops when the
process dies) is checked on the real bus by ``tests/io_module_bcm_canbus_test.py``.
"""

import errno
import logging
import sys
import types

import pytest

from reachaq.device import CanTransportConfiguration
from reachaq.device.io_module_heartbeat import HeartbeatLease
from reachaq.device.io_module_protocol import HEARTBEAT_LEASE_S, HEARTBEAT_PERIOD_S
from reachaq.device.socketcan_jerrycan import SocketCanJerryCAN

HEARTBEAT_TYPE = 0x3F


class FakeSocket:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeTask:
    """The parts of python-can's ``CyclicSendTask`` that the lease uses."""

    def __init__(self, messages, period, duration, store_task):
        self.messages = [messages]
        self.period = period
        self.duration = duration
        self.store_task = store_task
        self.bcm_socket = FakeSocket()
        self.starts = 0
        self.stops = 0
        self.stop_error = None

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1
        if self.stop_error is not None:
            raise self.stop_error


class FakeBus:
    def __init__(self):
        self.sent = []
        self.tasks = []

    def send(self, message):
        self.sent.append(message)

    def send_periodic(self, msgs, period, duration=None, store_task=True):
        task = FakeTask(msgs, period, duration, store_task)
        self.tasks.append(task)
        return task


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "can", types.SimpleNamespace(
        Message=lambda **kwargs: types.SimpleNamespace(**kwargs),
    ))
    backend = SocketCanJerryCAN(CanTransportConfiguration(kind="socketcan", fd=True))
    backend._bus = FakeBus()
    return backend


def _unicast_id(node):
    return (HEARTBEAT_TYPE << 5) | node


def test_lease_uses_a_finite_duration(backend):
    HeartbeatLease(backend, 8).start()

    (task,) = backend._bus.tasks
    assert task.period == HEARTBEAT_PERIOD_S == 0.5
    assert task.duration == HEARTBEAT_LEASE_S == 3.0
    assert task.messages[0].arbitration_id == _unicast_id(8)


def test_lease_period_and_duration_can_be_given(backend):
    HeartbeatLease(backend, 9, period_s=0.25, lease_s=1.5).start()

    (task,) = backend._bus.tasks
    assert (task.period, task.duration) == (0.25, 1.5)


def test_renew_restarts_the_kernels_countdown_on_the_same_task(backend):
    lease = HeartbeatLease(backend, 8)
    lease.start()
    (task,) = backend._bus.tasks
    message = task.messages[0]

    lease.renew()
    lease.renew()

    assert backend._bus.tasks == [task]
    assert task.starts == 2
    assert task.messages == [message]
    assert task.stops == 0


def test_starting_an_active_lease_renews_it_instead_of_adding_a_second_task(backend):
    lease = HeartbeatLease(backend, 8)
    lease.start()
    lease.start()

    (task,) = backend._bus.tasks
    assert task.starts == 1


def test_stop_is_idempotent_and_survives_oserror(backend, caplog):
    lease = HeartbeatLease(backend, 8)
    lease.start()
    (task,) = backend._bus.tasks
    task.stop_error = OSError(errno.ENETDOWN, "Network is down")

    with caplog.at_level(logging.WARNING):
        lease.stop()
    lease.stop()

    assert not lease.active
    assert task.stops == 1
    assert task.bcm_socket.closed
    assert "heartbeat" in caplog.text.lower()


def test_stop_survives_the_error_python_can_raises(backend):
    # python-can wraps a failed BCM send in CanOperationError, which is not an OSError.
    lease = HeartbeatLease(backend, 8)
    lease.start()
    (task,) = backend._bus.tasks
    task.stop_error = RuntimeError("Couldn't send CAN BCM frame")

    lease.stop()

    assert not lease.active
    assert task.bcm_socket.closed


def test_a_clean_stop_leaves_the_socket_alone(backend):
    lease = HeartbeatLease(backend, 8)
    lease.start()
    (task,) = backend._bus.tasks

    lease.stop()

    assert task.stops == 1
    assert not task.bcm_socket.closed


def test_stop_without_start_does_nothing(backend):
    lease = HeartbeatLease(backend, 8)

    lease.stop()

    assert not lease.active


def test_active_follows_start_and_stop(backend):
    lease = HeartbeatLease(backend, 8)
    assert not lease.active

    lease.start()
    assert lease.active

    lease.stop()
    assert not lease.active


def test_renew_does_not_bring_a_stopped_lease_back(backend):
    lease = HeartbeatLease(backend, 8)
    lease.start()
    (task,) = backend._bus.tasks
    lease.stop()

    lease.renew()

    assert task.starts == 0
    assert not lease.active
    assert len(backend._bus.tasks) == 1


def test_a_lease_that_cannot_start_is_not_active(backend):
    backend._bus = None
    lease = HeartbeatLease(backend, 8)

    with pytest.raises(OSError) as refused:
        lease.start()

    assert refused.value.errno == errno.ENOTCONN
    assert not lease.active


@pytest.mark.parametrize("node", [8, 9, 10, 11])
def test_heartbeat_lease_is_unicast_not_broadcast(backend, node):
    HeartbeatLease(backend, node).start()

    (task,) = backend._bus.tasks
    assert task.messages[0].arbitration_id & 0x1F == node
    assert task.messages[0].arbitration_id & 0x1F != 0x1F
    assert task.messages[0].arbitration_id >> 5 == HEARTBEAT_TYPE


def test_a_broadcast_lease_is_refused(backend):
    # Every module would take it, so one module's lease would keep another's outputs alive.
    with pytest.raises(ValueError, match="unicast"):
        HeartbeatLease(backend, 0x1F)


BAD_TIMINGS = [
    (0.5, 0),  # python-can takes a falsy duration as "for ever"
    (0.5, 0.0),
    (0.5, None),
    (0, 3.0),
    (None, 3.0),
    (-0.5, 3.0),
    (0.5, -3.0),
    (4.0, 3.0),  # no frame before the lease is over
    (float("nan"), 3.0),
    (0.5, float("nan")),
]


@pytest.mark.parametrize("period_s,lease_s", BAD_TIMINGS)
def test_a_lease_that_would_not_run_out_is_refused(backend, period_s, lease_s):
    with pytest.raises(ValueError, match="period"):
        HeartbeatLease(backend, 8, period_s=period_s, lease_s=lease_s)

    assert backend._bus.tasks == []


@pytest.mark.parametrize("period_s,lease_s", BAD_TIMINGS)
def test_the_transport_refuses_a_task_that_would_not_run_out(backend, period_s, lease_s):
    with pytest.raises(ValueError, match="period"):
        backend.start_heartbeat_task(8, period_s, lease_s)

    assert backend._bus.tasks == []


def test_the_lease_owns_its_task_and_the_bus_does_not_keep_it(backend):
    HeartbeatLease(backend, 8).start()

    (task,) = backend._bus.tasks
    assert task.store_task is False


@pytest.mark.parametrize("stopped_first", [False, True], ids=("lease_still_active", "lease_stop_failed"))
def test_a_task_the_adapter_cannot_delete_does_not_hold_up_the_close(stopped_first):
    # python-can's own bus: a task it keeps it stops again in shutdown, whose error would leave the raw socket open.
    can = pytest.importorskip("can")

    class UnpluggedTask:
        bcm_socket = FakeSocket()

        def stop(self):
            raise can.CanOperationError("Failed to send the bcm message")

    class Bus(can.BusABC):
        def __init__(self):
            super().__init__(channel="can0")
            self.raw_socket_closed = False

        def send(self, msg, timeout=None):
            pass

        def _send_periodic_internal(self, msgs, period, duration=None, autostart=True, modifier_callback=None):
            return UnpluggedTask()

        def shutdown(self):
            super().shutdown()  # what SocketcanBus does, before it closes its sockets
            self.raw_socket_closed = True

    backend = SocketCanJerryCAN(CanTransportConfiguration(kind="socketcan", fd=True))
    bus = backend._bus = Bus()
    lease = HeartbeatLease(backend, 8)
    lease.start()
    if stopped_first:
        lease.stop()

    assert backend.Close() == 0

    assert bus.raw_socket_closed


def test_a_period_as_long_as_the_lease_is_allowed(backend):
    HeartbeatLease(backend, 8, period_s=1.0, lease_s=1.0).start()

    (task,) = backend._bus.tasks
    assert (task.period, task.duration) == (1.0, 1.0)


def test_the_task_sends_the_message_a_single_heartbeat_sends(backend):
    assert backend.Heartbeat(11) == 0
    HeartbeatLease(backend, 11).start()

    (single,) = backend._bus.sent
    (task,) = backend._bus.tasks
    periodic = task.messages[0]
    assert periodic.arbitration_id == single.arbitration_id == _unicast_id(11)
    assert periodic.data == single.data == b"\xff\x00"  # rsvd 0xFF, then the uuid byte
    assert periodic.is_fd is single.is_fd is True
    assert periodic.bitrate_switch is single.bitrate_switch is True
    assert periodic.is_extended_id is single.is_extended_id is False
