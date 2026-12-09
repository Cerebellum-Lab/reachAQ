"""ESTOP on the bus the IO modules share with the pellet.

Every board obeys a broadcast ESTOP and its release. The pellet's are broadcasts, so the host
follows what they do to the IO modules. An IO module's are addressed to it, so they never reach
the pellet. After either, no output comes back on without a new command.
"""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest
from io_module_fakes import ack_frame, io_frame

from reachaq.device import CanDevice, CanTransportConfiguration, DeviceApi, Target
from reachaq.device.can_interface import CanInterface
from reachaq.device.io_module_protocol import BROADCAST_ADDRESS
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind

IO_ADDRESSES = (8, 9, 10, 11)


class _Lease:
    def __init__(self):
        self.active = False

    def start(self):
        self.active = True

    def renew(self):
        pass

    def stop(self):
        self.active = False


def _interface():
    """A real SocketCAN interface with IO modules, whose frames are recorded and not sent."""
    interface = CanInterface(
        required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration(kind="socketcan", fd=True),
    )
    bank = interface.enable_io_modules()
    sent = []

    def send(message, dst_id):
        sent.append((message.type, dst_id, message))
        return 0

    interface._jc.SendMessage = send
    return SimpleNamespace(interface=interface, bank=bank, sent=sent)


def _module(rig, address=8):
    """A qualified module on the bus, its lease running and answered."""
    board = rig.bank.board(address)
    board.control.lease = _Lease()
    board.control.set_commands_allowed(True, "test")
    board.control.lease.active = True
    board.echo_seen.set()
    return board.control


def _estops(rig):
    """(address, asserted) of each ESTOP frame sent."""
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2.0)
    return [(dst_id, message.estop.rsvd) for kind, dst_id, message in rig.sent if kind == JerryCANCmdType.ESTOP]


def _non_zero(rig):
    return [message.pwm_set.channel for kind, _, message in rig.sent
            if kind == JerryCANCmdType.PWM_SET and message.pwm_set.duty_permyriad]


def _turned_on(rig, control):
    control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.bank.translate(ack_frame(rig.sent[-1][2].uuid, 0))
    assert control.duties == (2500, 0, 0, 0)
    rig.sent.clear()


@pytest.mark.parametrize("modules", [(), (8,), (8, 9)], ids=["none seen", "one", "two"])
def test_no_io_module_estop_or_release_is_ever_a_broadcast(modules):
    rig = _interface()
    for address in modules:
        _module(rig, address)

    rig.bank.estop_all("test")
    _estops(rig)
    for address in modules:
        rig.bank.board(address).control.on_board_reset(2)  # a board that resets is told again
    _estops(rig)
    rig.bank.release_estop_all()

    frames = _estops(rig)
    assert {asserted for _, asserted in frames} == {0, 1}
    assert {address for address, _ in frames} == set(modules or IO_ADDRESSES)
    assert BROADCAST_ADDRESS not in {dst_id for _, dst_id, _ in rig.sent}


def test_the_pellets_estop_and_release_stay_broadcasts():
    rig = _interface()

    assert rig.interface.estop(True) and rig.interface.estop(False)

    assert _estops(rig) == [(BROADCAST_ADDRESS, 1), (BROADCAST_ADDRESS, 0)]


def test_a_pellet_estop_shows_the_module_stopped_and_its_outputs_off():
    rig = _interface()
    control = _module(rig)
    _turned_on(rig, control)
    woken = []
    control.wake_supervisor = lambda: woken.append(True)

    rig.interface.estop(True)

    assert control.estop_latched and woken
    assert control.duties == (0, 0, 0, 0)
    assert not control.lease.active
    assert control.set_power("PWR1", 2500, max_on_s=1.0).result(timeout=0).refusal == "estop_latched"
    assert _estops(rig) == [(BROADCAST_ADDRESS, 1)]


def test_a_pellet_release_turns_nothing_on_and_the_next_command_does():
    rig = _interface()
    control = _module(rig)
    _turned_on(rig, control)
    rig.interface.estop(True)

    rig.interface.estop(False)
    control.service()

    assert not control.estop_latched
    assert control.duties == (0, 0, 0, 0)
    assert not control.lease.active
    assert _non_zero(rig) == []

    control.set_power("PWR2", 1000, max_on_s=1.0)  # a new command starts a lease, and waits for its echo
    assert control.lease.active
    rig.bank.translate(io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", kind=JerryCANTimestampKind.TX_QUEUE, board_us=1000))
    control.service()
    assert _non_zero(rig) == [1]


def test_a_request_from_before_a_pellet_estop_is_never_sent_after_its_release():
    rig = _interface()
    control = _module(rig)
    control.lease.active = False
    rig.bank.board(8).echo_seen.clear()
    before = control.set_power("PWR1", 2500, max_on_s=5.0)
    assert not before.done()

    rig.interface.estop(True)
    rig.interface.estop(False)
    rig.bank.board(8).echo_seen.set()
    control.service()

    assert before.result(timeout=0).refusal == "estop_latched"
    assert _non_zero(rig) == []


def test_a_command_in_flight_across_a_pellet_estop_and_release_is_due_off():
    # It can have been stuck behind a blocked socket, and reach the board after the release.
    rig = _interface()
    control = _module(rig)
    control.set_power("PWR1", 2500, max_on_s=5.0)
    due_at = control.pending_deadlines[0]

    rig.interface.estop(True)
    rig.interface.estop(False)

    assert control.pending_deadlines[0] <= control._now() < due_at


def test_a_module_the_host_stopped_stays_stopped_through_a_pellet_release():
    rig = _interface()
    control = _module(rig)
    control.estop("operator")
    _estops(rig)
    rig.interface.estop(True)
    rig.sent.clear()

    rig.interface.estop(False)

    assert control.estop_latched
    # The broadcast released the board, so it is told again.
    assert _estops(rig) == [(BROADCAST_ADDRESS, 0)] + [(8, 1)] * 3
    assert control.set_power("PWR1", 2500, max_on_s=1.0).result(timeout=0).refusal == "estop_latched"

    assert rig.bank.release_estop_all() is True
    assert not control.estop_latched


def test_a_board_that_says_it_is_in_estop_is_released_by_the_pellets_release():
    # No estop was ordered here, so the board can only have it from a broadcast this host did not follow.
    rig = _interface()
    control = _module(rig)
    control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.bank.translate(ack_frame(rig.sent[-1][2].uuid, -1))
    assert control.estop_latched

    rig.interface.estop(False)

    assert not control.estop_latched


def test_a_module_first_heard_from_after_a_pellet_estop_is_stopped():
    rig = _interface()
    rig.interface.estop(True)

    assert rig.bank.board(9).control.estop_latched

    rig.interface.estop(False)
    assert not rig.bank.board(9).control.estop_latched
    assert not rig.bank.board(10).control.estop_latched


def test_a_connection_made_while_the_pellet_is_stopped_has_its_modules_stopped_and_off():
    # A CAN recovery: a new device, and no release until the operator's Home.
    old, new = _interface(), _interface()
    in_force = old.bank.broadcast_estop = new.bank.broadcast_estop = threading.Event()
    _turned_on(old, _module(old))
    old.interface.estop(True)

    control = new.bank.board(8).control

    assert in_force.is_set() and control.estop_latched
    assert control.duties == (0, 0, 0, 0) and not control.lease.active
    new.interface.estop(False)
    control.service()
    assert not control.estop_latched and not in_force.is_set()
    assert _non_zero(new) == []


def test_a_pellet_release_that_is_dropped_does_not_release_the_module():
    # CanDevice drops the release of a stop when a newer one was made. The module follows the frame
    # that was written, not the request for one.
    device = CanDevice(
        api=DeviceApi(message_callback=lambda *_args: None), required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration(kind="socketcan", fd=True), io_module_enabled=True,
        hold_until_release=True,
    )
    rig = SimpleNamespace(interface=device.device_interface, bank=device.io_modules, sent=[])
    rig.interface._jc.SendMessage = lambda message, dst_id: rig.sent.append((message.type, dst_id, message)) or 0
    control = _module(rig)
    device.estop("first")
    first = device.stop_generation
    device.estop("second")
    second = device.stop_generation
    device._finish_stop(second)  # the command loop has ended what both stopped

    device._release_stop(first)

    assert _estops(rig) == [(BROADCAST_ADDRESS, 1)] * 2
    assert control.estop_latched and rig.bank.broadcast_estop.is_set()

    device._release_stop(second)

    assert _estops(rig)[-1] == (BROADCAST_ADDRESS, 0)
    assert not control.estop_latched and not control.lease.active
    assert _non_zero(rig) == []


def test_a_pellet_estop_that_did_not_go_latches_nothing():
    rig = _interface()
    control = _module(rig)
    rig.interface._jc.SendMessage = lambda message, dst_id: -105

    assert rig.interface.estop(True) is False

    assert not control.estop_latched and control.lease.active


def test_an_io_module_that_fails_does_not_cost_the_pellet_its_stop():
    rig = _interface()
    control, other = _module(rig, 8), _module(rig, 9)
    control.note_broadcast_estop = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    assert rig.interface.estop(True) is True

    assert other.estop_latched
