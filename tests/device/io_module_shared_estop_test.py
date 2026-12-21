"""Stops on the bus the IO modules share with the pellet.

Every pellet stop also stops the IO modules (Ben, 2026-12-09): STEPPER_STOP on pellet 2.4.0,
which an IO module ignores, and ESTOP on older firmware, which it obeys. The host then sends each
module its own ESTOP, after the pellet's frame and without waiting for it. The pellet's release,
ESTOP(0), is a broadcast, and only a release that was written takes the modules' stop off. An IO
module's own ESTOP and release are addressed to it and never reach the pellet. After any of
these, no output comes back on without a new command.
"""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest
from io_module_fakes import ack_frame, io_frame

from reachaq.device import CanDevice, CanTransportConfiguration, DeviceApi, Target
from reachaq.device.device_interface import CAPABILITY_STEPPER_MOTION_SAFETY, IoModuleState
from reachaq.device.io_module_protocol import BROADCAST_ADDRESS
from reachaq.device.io_module_supervisor import IoModuleSupervisor
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind

IO_ADDRESSES = (8, 9, 10, 11)
PELLET = 0


class _Lease:
    def __init__(self):
        self.active = False

    def start(self):
        self.active = True

    def renew(self):
        pass

    def stop(self):
        self.active = False


def _rig(firmware="2.4.0"):
    """A real SocketCAN CanDevice with IO modules, whose frames are recorded and not sent.

    "2.4.0" is a pellet with capability bit 9, stopped with STEPPER_STOP; "2.3.1" is stopped with ESTOP."""
    device = CanDevice(
        api=DeviceApi(message_callback=lambda *_args: None), required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration(kind="socketcan", fd=True), io_module_enabled=True,
        hold_until_release=True,
    )
    interface = device.device_interface
    interface.pellet_address = PELLET
    if firmware == "2.4.0":
        interface._board_capabilities = CAPABILITY_STEPPER_MOTION_SAFETY
    sent = []
    events = []

    def send(message, dst_id):
        sent.append((message.type, dst_id, message))
        events.append(("frame", message.type, dst_id))
        return 0

    interface._jc.SendMessage = send
    return SimpleNamespace(device=device, interface=interface, bank=device.io_modules, sent=sent, events=events)


def _module(rig, address=8):
    """A qualified module on the bus, its lease running and answered."""
    board = rig.bank.board(address)
    board.control.lease = _Lease()
    board.control.set_commands_allowed(True, "test")
    board.control.lease.active = True
    board.echo_seen.set()
    return board.control


def _frames_done():
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2.0)


def _estops(rig):
    """(address, asserted) of each ESTOP frame sent."""
    _frames_done()
    return [(dst_id, message.estop.rsvd) for kind, dst_id, message in rig.sent if kind == JerryCANCmdType.ESTOP]


def _pellet_stops(rig):
    return [(kind, dst_id) for kind, dst_id, _ in rig.sent
            if (kind, dst_id) in ((JerryCANCmdType.STEPPER_STOP, PELLET), (JerryCANCmdType.ESTOP, BROADCAST_ADDRESS))]


def _non_zero(rig):
    return [message.pwm_set.channel for kind, _, message in rig.sent
            if kind == JerryCANCmdType.PWM_SET and message.pwm_set.duty_permyriad]


def _turned_on(rig, control):
    control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.bank.translate(ack_frame(rig.sent[-1][2].uuid, 0))
    assert control.duties == (2500, 0, 0, 0)
    rig.sent.clear()


def _released(rig):
    """The home's release, as the command loop writes it once it has ended what the stop stopped."""
    generation = rig.device.stop_generation
    rig.device._finish_stop(generation)
    rig.device._release_stop(generation)


def _echo():
    return io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", kind=JerryCANTimestampKind.TX_QUEUE, board_us=1000)


@pytest.mark.parametrize("firmware", ["2.4.0", "2.3.1"])
def test_every_pellet_stop_stops_the_io_modules_after_the_pellets_frame(firmware):
    rig = _rig(firmware)
    control = _module(rig)
    _turned_on(rig, control)
    woken = []
    control.wake_supervisor = lambda: woken.append(True)

    rig.events.clear()

    rig.device.estop("operator STOP")

    assert _pellet_stops(rig) == [((JerryCANCmdType.STEPPER_STOP, PELLET) if firmware == "2.4.0"
                                  else (JerryCANCmdType.ESTOP, BROADCAST_ADDRESS))]
    assert control.estop_latched and not control.estop_ordered and woken
    assert control.duties == (0, 0, 0, 0)
    assert not control.lease.active
    assert control.set_power("PWR1", 2500, max_on_s=1.0).result(timeout=0).refusal == "estop_latched"
    # The pellet's frame first, then the module's own ESTOP, three times on a thread of its own.
    assert _estops(rig)[-3:] == [(8, 1)] * 3
    first_io = next(i for i, event in enumerate(rig.events) if event == ("frame", JerryCANCmdType.ESTOP, 8))
    assert rig.events[:first_io] == [("frame", _pellet_stops(rig)[0][0], _pellet_stops(rig)[0][1])]


def test_the_app_s_own_stops_and_the_stop_of_a_disconnect_stop_them_too():
    rig = _rig()
    control = _module(rig)

    rig.device._estop_in_loop("STEPPER_MOVE_X was not acknowledged", [])

    assert control.estop_latched


TTL_INDEXES = tuple(range(14, 22))  # TTL1-TTL8


def _ttl_writes(rig, address=8):
    """(gpio index, level) of each GPIO_WRITE sent to ``address``, in order."""
    _frames_done()
    return [(message.gpio_write.gpio_idx, bool(message.gpio_write.state)) for kind, dst_id, message in rig.sent
            if kind == JerryCANCmdType.GPIO_WRITE and dst_id == address]


@pytest.mark.parametrize("path", ["pellet STOP", "io estop", "all power off", "disconnect"])
def test_every_stop_path_drives_the_ttl_outputs_low(path):
    # B13-02: the firmware leaves TTL lines alone on ESTOP and on a lost heartbeat, so the host writes them.
    rig = _rig()
    control = _module(rig)
    control.set_ttl("TTL1", True)
    assert _ttl_writes(rig) == [(14, True)]
    rig.sent.clear()
    # What CanDevice._connect makes, not started: disconnect stops it.
    rig.device._io_supervisor = IoModuleSupervisor(
        rig.bank, reader_stamp=None, writer_stamp=lambda: 0.0, post=lambda _source: None,
        request_capabilities=lambda _address: True, request_clock_sync=lambda _address: True,
    )

    {"pellet STOP": lambda: rig.device.estop("operator STOP"),
     "io estop": lambda: rig.bank.estop_all("operator"),
     "all power off": lambda: rig.bank.stop_all("session ended"),
     "disconnect": rig.device.disconnect}[path]()

    assert _ttl_writes(rig) == [(index, False) for index in TTL_INDEXES]
    if path in ("pellet STOP", "io estop"):  # the power outputs' ESTOP goes first
        kinds = [kind for kind, dst_id, _ in rig.sent if dst_id == 8]
        assert kinds.index(JerryCANCmdType.ESTOP) < kinds.index(JerryCANCmdType.GPIO_WRITE)


def test_a_pellet_stop_does_not_wait_for_the_io_modules_frames():
    rig = _rig()
    _module(rig)
    entered, unblock = threading.Event(), threading.Event()
    send = rig.interface._jc.SendMessage

    def blocking(message, dst_id):
        if dst_id in IO_ADDRESSES:
            entered.set()
            unblock.wait(5.0)
        return send(message, dst_id)

    rig.interface._jc.SendMessage = blocking
    try:
        assert rig.device.estop("operator STOP") is True
        assert entered.wait(2.0)  # the module's frame is held up on its own thread
    finally:
        unblock.set()
        _frames_done()


def test_a_module_that_fails_does_not_cost_the_pellet_its_stop():
    rig = _rig()
    control, other = _module(rig, 8), _module(rig, 9)
    control.note_pellet_stop = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    assert rig.device.estop("operator STOP") is True

    assert _pellet_stops(rig) == [(JerryCANCmdType.STEPPER_STOP, PELLET)]
    assert other.estop_latched
    _frames_done()


def test_a_pellet_stop_that_could_not_be_written_still_stops_the_modules():
    rig = _rig("2.3.1")
    control = _module(rig)
    rig.interface._jc.SendMessage = lambda message, dst_id: -105

    assert rig.device.estop("operator STOP") is False

    assert control.estop_latched and not control.lease.active
    _frames_done()


@pytest.mark.parametrize("firmware", ["2.4.0", "2.3.1"])
def test_the_pellets_release_turns_nothing_on_and_the_next_command_does(firmware):
    rig = _rig(firmware)
    control = _module(rig)
    _turned_on(rig, control)
    rig.device.estop("operator STOP")
    _frames_done()

    _released(rig)
    control.service()

    assert _estops(rig)[-1] == (BROADCAST_ADDRESS, 0)
    assert not control.estop_latched
    assert control.duties == (0, 0, 0, 0)
    assert not control.lease.active
    assert _non_zero(rig) == []

    control.set_power("PWR2", 1000, max_on_s=1.0)  # a new command starts a lease, and waits for its echo
    assert control.lease.active
    rig.bank.translate(_echo())
    control.service()
    assert _non_zero(rig) == [1]


def test_a_pellet_release_that_is_dropped_does_not_release_the_module():
    # CanDevice drops the release of a stop when a newer one was made. The module follows the frame
    # that was written, not the request for one.
    rig = _rig()
    control = _module(rig)
    rig.device.estop("first")
    first = rig.device.stop_generation
    rig.device.estop("second")
    second = rig.device.stop_generation
    rig.device._finish_stop(second)  # the command loop has ended what both stopped

    rig.device._release_stop(first)

    assert (BROADCAST_ADDRESS, 0) not in _estops(rig)
    assert control.estop_latched and rig.bank.broadcast_estop.is_set()

    rig.device._release_stop(second)

    assert _estops(rig)[-1] == (BROADCAST_ADDRESS, 0)
    assert not control.estop_latched and not control.lease.active
    assert _non_zero(rig) == []


def test_a_request_from_before_a_pellet_stop_is_never_sent_after_its_release():
    rig = _rig()
    control = _module(rig)
    control.lease.active = False
    rig.bank.board(8).echo_seen.clear()
    before = control.set_power("PWR1", 2500, max_on_s=5.0)
    assert not before.done()

    rig.device.estop("operator STOP")
    _frames_done()
    _released(rig)
    rig.bank.board(8).echo_seen.set()
    control.service()

    assert before.result(timeout=0).refusal == "estop_latched"
    assert _non_zero(rig) == []


def test_a_command_in_flight_across_a_pellet_stop_and_release_is_due_off():
    # It can have been stuck behind a blocked socket, and reach the board after the release.
    rig = _rig()
    control = _module(rig)
    control.set_power("PWR1", 2500, max_on_s=5.0)
    due_at = control.pending_deadlines[0]

    rig.device.estop("operator STOP")
    _frames_done()
    _released(rig)

    assert control.pending_deadlines[0] <= control._now() < due_at


def test_a_module_the_host_stopped_stays_stopped_through_a_pellet_release():
    rig = _rig()
    control = _module(rig)
    control.estop("operator")
    rig.device.estop("operator STOP")
    _frames_done()
    rig.sent.clear()

    _released(rig)

    assert control.estop_latched and control.estop_ordered
    # The broadcast released the board, so it is told again.
    assert _estops(rig) == [(BROADCAST_ADDRESS, 0)] + [(8, 1)] * 3
    assert control.set_power("PWR1", 2500, max_on_s=1.0).result(timeout=0).refusal == "estop_latched"

    assert rig.bank.release_estop_all() is True
    assert not control.estop_latched


def test_the_hosts_release_does_not_lift_a_pellet_stop_still_in_force():
    # B13-01: the module's latch is the pellet's, so only the pellet's release takes it off.
    rig = _rig()
    control = _module(rig)
    _turned_on(rig, control)
    rig.device.estop("operator STOP")
    _frames_done()
    rig.sent.clear()

    assert rig.bank.release_estop_all() is True  # nothing of the host's own is left to release

    assert control.estop_latched
    assert rig.bank.broadcast_estop.is_set()
    assert _estops(rig) == []  # no ESTOP(0): the board stays in ESTOP with the pellet
    assert control.set_power("PWR1", 5000, max_on_s=5.0).result(timeout=0).refusal == "estop_latched"
    assert rig.bank.board(9).control.estop_latched  # first seen now, still under the pellet's stop
    assert _non_zero(rig) == []

    _released(rig)
    _frames_done()
    assert not control.estop_latched and not rig.bank.board(9).control.estop_latched


def test_the_hosts_release_during_a_pellet_stop_leaves_the_pellets_release_to_end_it():
    rig = _rig()
    control = _module(rig)
    control.estop("operator")
    rig.device.estop("operator STOP")
    _frames_done()
    rig.sent.clear()

    rig.bank.release_estop_all()

    assert control.estop_latched and not control.estop_ordered
    assert _estops(rig) == []
    _released(rig)
    _frames_done()
    assert not control.estop_latched
    assert _estops(rig) == [(BROADCAST_ADDRESS, 0)]  # the pellet's own, and no host ESTOP sent again


def test_the_hosts_release_with_no_module_seen_sends_nothing_while_the_pellet_is_stopped():
    rig = _rig()
    rig.device.estop("operator STOP")
    _frames_done()
    rig.sent.clear()

    assert rig.bank.release_estop_all() is True

    assert _estops(rig) == []
    assert rig.bank.broadcast_estop.is_set()


def test_a_board_that_says_it_is_in_estop_is_released_by_the_pellets_release():
    # No estop was ordered here, so the board can only have it from a stop the host did not follow.
    rig = _rig()
    control = _module(rig)
    control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.bank.translate(ack_frame(rig.sent[-1][2].uuid, -1))
    assert control.estop_latched

    _released(rig)

    assert not control.estop_latched


def test_a_module_first_heard_from_after_a_pellet_stop_is_stopped():
    rig = _rig()
    rig.device.estop("operator STOP")

    # With none heard from, every address a module can have is sent its ESTOP.
    assert sorted(_estops(rig)) == [(address, 1) for address in IO_ADDRESSES]
    assert rig.bank.board(9).control.estop_latched

    _released(rig)
    _frames_done()
    assert not rig.bank.board(9).control.estop_latched
    assert not rig.bank.board(10).control.estop_latched


def test_a_connection_made_while_the_pellet_is_stopped_has_its_modules_stopped_and_off():
    # A CAN recovery: a new device, and no release until the operator's Home.
    old, new = _rig(), _rig()
    in_force = old.bank.broadcast_estop = new.bank.broadcast_estop = threading.Event()
    _turned_on(old, _module(old))
    old.device.estop("operator STOP")

    control = new.bank.board(8).control

    assert in_force.is_set() and control.estop_latched
    assert control.duties == (0, 0, 0, 0) and not control.lease.active
    _released(new)
    control.service()
    assert not control.estop_latched and not in_force.is_set()
    assert _non_zero(new) == []
    _frames_done()


@pytest.mark.parametrize("modules", [(), (8,), (8, 9)], ids=["none seen", "one", "two"])
def test_no_io_module_estop_or_release_is_ever_a_broadcast(modules):
    rig = _rig()
    for address in modules:
        _module(rig, address)

    rig.bank.estop_all("test")
    _frames_done()
    for address in modules:
        rig.bank.board(address).control.on_board_reset(2)  # a board that resets is told again
    _frames_done()
    rig.bank.release_estop_all()
    rig.bank.follow_pellet_stop("pellet")

    frames = _estops(rig)
    assert {asserted for _, asserted in frames} == {0, 1}
    assert {address for address, _ in frames} == set(modules or IO_ADDRESSES)
    assert BROADCAST_ADDRESS not in {dst_id for _, dst_id, _ in rig.sent}


def test_the_pellets_own_estop_and_release_stay_broadcasts():
    rig = _rig("2.3.1")

    assert rig.interface.estop(True) and rig.interface.estop(False)

    assert _estops(rig) == [(BROADCAST_ADDRESS, 1), (BROADCAST_ADDRESS, 0)]


def test_io_reports_do_not_stamp_the_readers_proof_of_life():
    # A move's ack deadline waits for a read begun after it. A supervisor tick that runs first after a
    # stall must not stand in for it.
    rig = _rig()
    delivered = []
    rig.device._api = mock.Mock(send_message=lambda kind, message: delivered.append(message))
    stamp = rig.device._last_rx_perf
    state = IoModuleState(board_address=8)

    rig.device._post_io_source(state)

    assert delivered == [state]
    assert rig.device._last_rx_perf == stamp
