"""No motion accepted before a stop is written after it (audit B1-02).

Pellet 2.4.0 is stopped with STEPPER_STOP, which does not latch: a homed, idle axis runs the
next move frame it gets, so the host itself must send none. Pellet 2.3.1 is stopped with
ESTOP, which latches: it refuses motion, but a stale release would unlatch it.

Every race is forced with a hook or an event, and the order of the frames is checked, on an
emulated 2.4.0 board and on a 2.3.1 board whose ESTOP latches.
"""

import threading
import time

import pytest

from reachaq.core import Motor, Offset3DTuple
from reachaq.core.message import SystemCommandKind, SystemStatusMessageKind
from reachaq.device import MotorSteps, StepperConfig
import reachaq.device.can_device as can_device_module
from reachaq.device.device_interface import Acknowledge

from can_device_estop_test import _EstopBoard, _SafetyBoard

_XYZ = (Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR)
_MOTION = ("move_motor_x", "move_motor_y", "move_motor_z", "fixed_position", "stepper_home",
           "move_servo_motor", "release_pellet", "cover_pellet", "retrieve_pellet", "scoop_pellet",
           "servo_attach")
_OTHER = ("delay", "emit_tone", "pulse_digital_output")
_WAIT = 5.0


class _LatchingBoard(_EstopBoard):
    """Pellet 2.3.1: ESTOP(1) latches, every move is then answered -EPERM until ESTOP(0)."""

    def __init__(self):
        super().__init__()
        self.latched = False
        logged = self.interface.estop

        def estop(asserted=True):
            self.latched = bool(asserted)
            return logged(asserted)

        self.interface.estop = estop


def _make(cls):
    """A started board that logs every motion, delay, tone and pulse frame in order with its stops."""
    board = cls()
    board.start()
    device, interface = board.device, board.interface
    for motor in _XYZ:
        config = StepperConfig()
        config.maximum_velocity, config.maximum_acceleration, config.homing_velocity = 120.0, 600.0, 30.0
        device._motor_configs[motor] = config
        device._commanded_pos[motor] = 0.0
    device._last_send_pos = Offset3DTuple(1.0, 1.0, 1.0)
    for name in _MOTION + _OTHER:
        real = getattr(interface, name)

        def call(*args, _real=real, _name=name, **kwargs):
            board.frames.append((_name, args))
            if _name == "delay":  # the emulator's sleeps in the command loop
                interface._messages.append(Acknowledge(uuid=interface.next_uuid()))
                return True
            if getattr(board, "latched", False) and _name in _MOTION and _name != "servo_attach":
                interface._messages.append(Acknowledge(uuid=interface.next_uuid(), error=-1))
                return True
            return _real(*args, **kwargs)

        setattr(interface, name, call)
    device._init_handlers()
    return board


@pytest.fixture(params=[_SafetyBoard, _LatchingBoard], ids=["2.4.0", "2.3.1"])
def board(request):
    b = _make(request.param)
    try:
        yield b
    finally:
        b.close()


@pytest.fixture
def board_240():
    b = _make(_SafetyBoard)
    try:
        yield b
    finally:
        b.close()


def _until(condition, timeout=_WAIT):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.001)


def _names(board):
    """The frames in order; a stop of either kind is "STOP", an ESTOP(0) is "release"."""
    names = []
    for name, value in list(board.frames):
        if name == "stop" or (name == "estop" and value):
            names.append("STOP")
        elif name == "estop":
            names.append("release")
        else:
            names.append(name)
    return names


def _settle(board):
    """Wait until the command loop has handled everything queued so far."""
    token = board.send(SystemCommandKind.SET_DIGITAL_OUTPUT, (3, False), token=f"settle-{time.monotonic()}")
    assert board.wait_for(SystemStatusMessageKind.ACKNOWLEDGE, token) is not None


def _pause_before(device, name):
    """Hold the command loop just before device.<name> runs, once: (reached, go_on) events."""
    real = getattr(device, name)
    reached, go_on = threading.Event(), threading.Event()

    def call(*args, **kwargs):
        if not reached.is_set() and threading.current_thread() is device._commands_handler_thread:
            reached.set()
            assert go_on.wait(_WAIT)
        return real(*args, **kwargs)

    setattr(device, name, call)
    return reached, go_on


# -- no motion after the stop ----------------------------------------------------------

@pytest.mark.parametrize("next_step", [
    {"z": 20.0}, {"home": Motor.PELLET_Z_MOTOR}, {"predefined": "send"}, {"predefined": "release"},
    {"predefined": "home"}, {"load_arm": 30.0}, {"z_rel": 1.0}, {"send_z_rel": 0.0},
    {"delay": 0.01}, {"tone": "5000,0.1"}, {"stim3": 1000},
], ids=lambda step: "-".join(map(str, step)))
def test_a_stop_between_an_ack_and_the_next_step_sends_no_step(board, next_step):
    # The loop has read the delay's ack and is about to send the next step.
    device = board.device
    device.notify_message(SystemCommandKind.SET_LOAD_PELLET_PROCEDURE,
                          MotorSteps("load", [{"delay": 0.01}, dict(next_step), {"z": 0.0}]))
    reached, go_on = _pause_before(device, "_perform_compound_until_sent")

    token = board.send(SystemCommandKind.LOAD_PELLET)
    assert reached.wait(_WAIT)
    device.estop("operator stop")
    go_on.set()

    assert board.refusal_of(token).estop_reason == "operator stop"
    _settle(board)
    assert _names(board) == ["delay", "STOP"]
    assert not device.motion_possibly_in_flight


@pytest.mark.parametrize("kind, data", [
    (SystemCommandKind.MOVE_Z, 20.0), (SystemCommandKind.SEND_FIXED_XYZ, None),
    (SystemCommandKind.SEND_HOME, None), (SystemCommandKind.MOVE_LOAD_SERVO, 30.0),
], ids=["move-z", "fixed-xyz", "home", "servo"])
def test_a_stop_before_the_first_frame_sends_none(board, kind, data):
    reached, go_on = _pause_before(board.device, "_execute_if_active")

    token = board.send(kind, data)
    assert reached.wait(_WAIT)
    board.device.estop("operator stop")
    go_on.set()

    assert board.refusal_of(token).estop_reason == "operator stop"
    _settle(board)
    assert _names(board) == ["STOP"]


def test_a_stop_before_the_retry_of_a_lost_servo_ack_sends_no_retry(board):
    device = board.device
    device.default_command_ack_timeout_duration = 0.1
    real = board.interface.release_pellet
    lost = []

    def release():
        if lost:
            return real()
        lost.append(True)
        board.frames.append(("release_pellet", ()))
        board.interface.next_uuid()
        return True

    board._replace("release_pellet", release)
    token = board.send(SystemCommandKind.RELEASE_PELLET)
    _until(lambda: lost)
    reached, go_on = _pause_before(device, "_perform_compound_until_sent")
    assert reached.wait(_WAIT), "the lost ack was not retried"
    device.estop("operator stop")
    go_on.set()

    assert board.refusal_of(token).estop_reason == "operator stop"
    _settle(board)
    assert [n for n in _names(board) if n != "servo_attach"] == ["release_pellet", "STOP"]


def test_a_frame_being_written_goes_out_before_the_stop_and_is_stopped_by_it(board, monkeypatch):
    # The stop arrives inside the write: it lets that frame finish, then one STOP follows it.
    monkeypatch.setattr(can_device_module, "_STOP_WRITE_WAIT_S", _WAIT)  # a slow test machine
    device = board.device
    generation = device._stop_generation
    writing = threading.Event()

    def move(*args, **kwargs):
        writing.set()
        _until(lambda: device._stop_generation != generation)  # the stop has begun
        board.frames.append(("move_motor_z", args))
        board.interface.next_uuid()  # not acknowledged: still moving
        return True

    board._replace("move_motor_z", move)
    token = board.send(SystemCommandKind.MOVE_Z, 20.0)
    assert writing.wait(_WAIT)
    device.estop("operator stop")

    assert board.refusal_of(token).estop_reason == "operator stop"
    _settle(board)
    assert _names(board) == ["move_motor_z", "STOP"]


# -- a blocked write --------------------------------------------------------------------

def _blocked_move(board, *, acked=True):
    real = board.interface.move_motor_z
    writing, unblock = threading.Event(), threading.Event()

    def move(*args, **kwargs):
        writing.set()
        assert unblock.wait(_WAIT)
        if acked:
            return real(*args, **kwargs)
        board.frames.append(("move_motor_z", args))  # still moving
        board.interface.next_uuid()
        return True

    board._replace("move_motor_z", move)
    return writing, unblock


def test_a_stop_does_not_wait_for_a_blocked_write_and_a_second_stop_follows_it(board):
    writing, unblock = _blocked_move(board)
    token = board.send(SystemCommandKind.MOVE_Z, 20.0)
    assert writing.wait(_WAIT)

    board.device.estop("operator stop")  # returns while the write is still blocked

    assert _names(board) == ["STOP"]
    unblock.set()
    assert board.refusal_of(token).estop_reason == "operator stop"
    _settle(board)
    assert _names(board) == ["STOP", "move_motor_z", "STOP"], "the late frame is stopped in turn"


def test_a_late_move_whose_second_stop_cannot_be_written_keeps_its_deadline(board_240):
    board = board_240
    writing, unblock = _blocked_move(board, acked=False)
    token = board.send(SystemCommandKind.MOVE_Z, 20.0)
    assert writing.wait(_WAIT)
    board.device.estop("operator stop")
    interface = board.interface
    real_stop, real_estop = interface.stepper_stop, interface.estop
    interface.stepper_stop = interface.estop = lambda *args: False  # the bus takes no stop now

    unblock.set()
    assert board.refusal_of(token).estop_reason == "operator stop"
    assert board.device.stepper_frame_in_flight, "the late move is forgotten with nothing stopping it"
    interface.stepper_stop, interface.estop = real_stop, real_estop

    _until(lambda: _names(board).count("STOP") == 2)  # at the move's own deadline
    assert _names(board) == ["STOP", "move_motor_z", "STOP"]
    _until(lambda: not board.device.stepper_frame_in_flight)


# -- the release ------------------------------------------------------------------------

def test_a_release_and_home_queued_before_a_stop_do_not_run_after_it(board):
    # Home pressed, then STOP before the loop got to the home.
    device = board.device
    device.estop("first stop")
    _settle(board)
    reached, go_on = _pause_before(device, "_execute_if_active")
    board.send(SystemCommandKind.SET_DIGITAL_OUTPUT, (3, False), token="holds the loop")
    assert reached.wait(_WAIT)
    device.release_estop()
    token = board.send(SystemCommandKind.SEND_HOME)

    device.estop("second stop")
    go_on.set()

    assert board.refusal_of(token).estop_reason == "second stop"
    _settle(board)
    assert _names(board) == ["STOP", "STOP"], "neither the stale release nor its home"


def test_a_home_queued_after_the_release_runs(board):
    board.device.estop("operator stop")
    board.device.release_estop()
    token = board.send(SystemCommandKind.SEND_HOME)

    assert board.wait_for(SystemStatusMessageKind.ACKNOWLEDGE, token) is not None
    assert _names(board) == ["STOP", "release", "stepper_home", "stepper_home", "stepper_home"]


def test_a_release_of_an_earlier_stop_does_not_release_a_later_one(board):
    device = board.device
    device.hold_until_release = True
    device.estop("first stop")
    seen = device.stop_generation
    device.estop("second stop")

    device.release_estop(seen)
    token = board.send(SystemCommandKind.SEND_HOME)

    assert board.refusal_of(token).estop_reason == "second stop"
    assert _names(board) == ["STOP", "STOP"]


def test_a_held_device_refuses_motion_after_a_stop_until_the_release(board):
    device = board.device
    device.hold_until_release = True
    device.estop("operator stop")
    _settle(board)

    refused = board.send(SystemCommandKind.MOVE_Z, 5.0, token="before")
    assert board.refusal_of(refused).estop_reason == "operator stop"
    device.release_estop()
    homed = board.send(SystemCommandKind.SEND_HOME, token="after")

    assert board.wait_for(SystemStatusMessageKind.ACKNOWLEDGE, homed) is not None
    assert _names(board) == ["STOP", "release", "stepper_home", "stepper_home", "stepper_home"]


def test_a_tool_that_does_not_hold_can_still_home_a_2_4_0_board_after_a_stop(board_240):
    # can_console and the pellet delivery tool send no release; STEPPER_STOP needs none.
    board_240.device.estop("operator stop")
    _settle(board_240)

    token = board_240.send(SystemCommandKind.SEND_HOME)

    assert board_240.wait_for(SystemStatusMessageKind.ACKNOWLEDGE, token) is not None
