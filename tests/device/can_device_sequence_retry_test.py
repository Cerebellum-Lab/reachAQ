"""A sequence keeps its order when an ack is lost, waits for its own delays, and survives a
failed write (audit B1-04 to B1-07).

The order of the frames is checked, not their number: a retry that goes out last, behind the
steps that should follow it, sends as many frames as a correct one.
"""

import math
import threading
import time

import pytest

from reachaq.core import Motor
from reachaq.core.message import SystemCommandKind, SystemStatusMessageKind
from reachaq.device import MotorSteps, Target
from reachaq.device.device_interface import Acknowledge

from can_device_estop_test import _SafetyBoard
from can_device_stop_order_test import _LatchingBoard, _make, _names

_ACKED = SystemStatusMessageKind.ACKNOWLEDGE


@pytest.fixture(params=[_SafetyBoard, _LatchingBoard], ids=["2.4.0", "2.3.1"])
def board(request):
    b = _make(request.param)
    b.device.default_command_ack_timeout_duration = 0.15
    try:
        yield b
    finally:
        b.close()


def _alive(board):
    return board.device._commands_handler_thread.is_alive()


def _lose_ack(board, name, nth):
    """The board runs the nth call of `name`, and its ack is lost."""
    real = getattr(board.interface, name)
    calls = []

    def call(*args, **kwargs):
        calls.append(args)
        if len(calls) != nth:
            return real(*args, **kwargs)
        board.frames.append((name, args))
        board.interface.next_uuid()
        return True

    board._replace(name, call)


def _run(board, kind, data=None, token="sequence"):
    board.frames.clear()
    board.send(kind, data, token=token)
    assert board.wait_for(_ACKED, token, timeout=8.0) is not None
    return list(board.frames)


# -- B1-04: the order after a lost ack ------------------------------------------------------

@pytest.mark.parametrize("kind, data, name, nth", [
    (SystemCommandKind.LOAD_PELLET, None, "retrieve_pellet", 1),
    (SystemCommandKind.LOAD_PELLET, None, "scoop_pellet", 1),
    (SystemCommandKind.LOAD_PELLET, None, "delay", 1),
    (SystemCommandKind.LOAD_PELLET, None, "delay", 3),
    (SystemCommandKind.SEND_PELLET, {"pre_reveal_stimulus": (200, 1000, 3)}, "delay", 1),
    (SystemCommandKind.SEND_PELLET, {"pre_reveal_stimulus": (200, 1000, 3)}, "release_pellet", 1),
    (SystemCommandKind.RELEASE_PELLET, None, "release_pellet", 1),
])
@pytest.mark.parametrize("detach", [False, True], ids=["attached", "detach"])
def test_a_step_whose_ack_is_lost_is_sent_again_before_the_steps_after_it(board, kind, data, name, nth, detach):
    for servo in (Motor.PELLET_LOAD_SERVO, Motor.PELLET_COVER_SERVO):
        board.device._motor_configs[servo].detach = detach
    complete = _run(board, kind, data, token="nothing lost")
    lost = [i for i, frame in enumerate(complete) if frame[0] == name][nth - 1]
    _lose_ack(board, name, nth)

    frames = _run(board, kind, data)

    assert frames == complete[:lost + 1] + complete[lost:]


@pytest.mark.parametrize("kind, data", [
    (SystemCommandKind.SEND_PELLET, {"embedded_tone": (5000, 100)}),
    (SystemCommandKind.PLAY_TONE, (5000, 100)),
], ids=["in a sequence", "on its own"])
def test_a_tone_whose_ack_is_lost_is_not_played_again(board, kind, data):
    # The animal must not hear it twice. The loss is recorded, as a STIM pulse's is.
    complete = _run(board, kind, data, token="nothing lost")
    _lose_ack(board, "emit_tone", 1)
    stages = []
    board.device.latency_observer = lambda stage, fields: stages.append((stage, dict(fields)))

    frames = _run(board, kind, data)

    assert frames == complete, "the tone was repeated, or a later step was lost or reordered"
    lost = [fields for stage, fields in stages if stage == "ack_lost"]
    assert [(f["token"], f["kind"]) for f in lost] == [("sequence", "PLAY_TONE")]
    assert lost[0]["waited"] == pytest.approx(0.1 + 0.15, abs=0.15)
    assert _alive(board)


def test_the_step_after_a_tone_with_a_lost_ack_is_still_sent_again(board):
    # Not repeating belongs to the tone alone: a delay is still sent again, and in its place.
    board.device.notify_message(SystemCommandKind.SET_LOAD_PELLET_PROCEDURE, MotorSteps(
        "load", [{"tone": "5000,0.1"}, {"delay": 0.1}, {"z": 5.0}]))
    _lose_ack(board, "emit_tone", 1)
    _lose_ack(board, "delay", 1)

    frames = _run(board, SystemCommandKind.LOAD_PELLET)

    assert [frame[0] for frame in frames] == ["emit_tone", "delay", "delay", "move_motor_z"]


@pytest.mark.parametrize("steps", [
    [{"z": 5.0}, {"tone": "5000,0.1"}], [{"tone": "5000,0.1"}, {"z": 5.0}],
], ids=["tone last", "tone first"])
def test_a_lost_tone_ack_does_not_change_when_its_command_counts_as_done(board, steps):
    # A command with a tone is timed by its other steps' acks, whether the tone's came or not.
    board.device.notify_message(SystemCommandKind.SET_LOAD_PELLET_PROCEDURE, MotorSteps("load", steps))
    _lose_ack(board, "emit_tone", 1)

    def z_acked_at_123(*_args, **_kwargs):
        ack = Acknowledge(uuid=board.interface.next_uuid())
        ack.index = 123_000_000_000  # its perf_c, in ns
        board.interface._messages.append(ack)
        return True

    board._replace("move_motor_z", z_acked_at_123)
    done = []
    acknowledge = board.device._acknowledge_command
    board.device._acknowledge_command = lambda ctx, *, perf_c: (
        done.append(perf_c), acknowledge(ctx, perf_c=perf_c))[1]

    _run(board, SystemCommandKind.LOAD_PELLET)

    assert done[-1:] == [123.0]


def test_nothing_follows_a_step_that_is_never_acknowledged(board):
    failures = []
    board.device._failure_callback = failures.append
    board.answer("retrieve_pellet", None, None, None, None)
    board.log_frames("retrieve_pellet")

    board.send(SystemCommandKind.LOAD_PELLET)
    deadline = time.monotonic() + 5
    while not failures and time.monotonic() < deadline:
        time.sleep(0.01)

    assert [f.kind.value for f in failures] == ["acknowledgement_timeout"]
    sequence = [n for n in _names(board) if n != "STOP"]
    assert sequence == ["move_motor_x"] + ["retrieve_pellet"] * 3
    assert not board.acked("refusal-test")


# -- B1-05: a delay or tone is acknowledged when it ends --------------------------------------

def _board_takes_its_time(board, name, seconds_of):
    """As the firmware: the ack of a DELAY or TONE comes when it ends."""
    acked = []

    def call(*args):
        board.frames.append((name, args))
        uuid = board.interface.next_uuid()

        def ack():
            acked.append(len(board.frames))  # how many frames had gone out by then
            board.interface._messages.append(Acknowledge(uuid=uuid, error=0))

        threading.Timer(seconds_of(*args), ack).start()
        return True

    board._replace(name, call)
    return acked


@pytest.mark.parametrize("kind, data, name", [
    (SystemCommandKind.SEND_PELLET, {"pre_reveal_stimulus": (500, 1000, 3)}, "delay"),
    (SystemCommandKind.SEND_PELLET, {"embedded_tone": (5000, 500)}, "emit_tone"),
    (SystemCommandKind.DELAY, 0.5, "delay"),
    (SystemCommandKind.PLAY_TONE, (5000, 500), "emit_tone"),
], ids=["pre-reveal", "embedded-tone", "delay", "tone"])
def test_a_delay_or_tone_longer_than_the_ack_timeout_is_waited_for(board, kind, data, name):
    seconds = (lambda d: d) if name == "delay" else (lambda _hz, ms: ms / 1000.0)
    acked = _board_takes_its_time(board, name, seconds)

    frames = _run(board, kind, data)

    names = [frame[0] for frame in frames]
    assert names.count(name) == 1, "sent again while it was still running"
    assert acked == [names.index(name) + 1], "a step after it went out before it ended"
    assert _alive(board)


def test_the_longest_pre_reveal_is_given_its_own_time(board):
    board.answer("delay", None)

    board.send(SystemCommandKind.SEND_PELLET, {"pre_reveal_stimulus": (60_000, 1000, 3)})
    ctx = board.device._boards_pending_ctx[Target.PELLET_DEVICE]
    deadline = time.monotonic() + 3
    while not (ctx.prev_command and "delay" in str(ctx.prev_command[1])) and time.monotonic() < deadline:
        time.sleep(0.005)

    assert ctx.ack_timeout_used == pytest.approx(60.0 + 0.15)


def test_a_configured_sequence_with_a_long_delay_runs_in_order(board):
    board.device.notify_message(SystemCommandKind.SET_LOAD_PELLET_PROCEDURE,
                                MotorSteps("load", [{"z": 5.0}, {"delay": 0.5}, {"z": 0.0}]))
    _board_takes_its_time(board, "delay", lambda d: d)

    assert [frame[0] for frame in _run(board, SystemCommandKind.LOAD_PELLET)] == [
        "move_motor_z", "delay", "move_motor_z"]


# -- B1-06: a failed write of the first frame ---------------------------------------------------

@pytest.mark.parametrize("kind, name", [
    (SystemCommandKind.SEND_HOME, "stepper_home"),
    (SystemCommandKind.SEND_PELLET, "fixed_position"),
    (SystemCommandKind.LOAD_PELLET, "move_motor_x"),
    (SystemCommandKind.RELEASE_PELLET, "release_pellet"),
])
def test_one_failed_write_of_a_sequences_first_frame_is_tried_again(board, kind, name):
    complete = _run(board, kind, token="nothing failed")
    real, calls = getattr(board.interface, name), []

    def fails_once(*args, **kwargs):
        calls.append(args)
        return False if len(calls) == 1 else real(*args, **kwargs)

    board._replace(name, fails_once)

    assert _run(board, kind) == complete
    assert _alive(board)


# -- B1-07: where a refused move leaves the axis ------------------------------------------------

@pytest.mark.parametrize("kind, data, name, axes", [
    (SystemCommandKind.MOVE_Z, 30.0, "move_motor_z", "Z"),
    (SystemCommandKind.SEND_FIXED_XYZ, None, "fixed_position", "XYZ"),
    (SystemCommandKind.LOAD_PELLET, None, "move_motor_x", "X"),
])
def test_after_a_refused_move_the_next_one_is_given_the_full_travel(board, kind, data, name, axes):
    device = board.device
    board.answer(name, -34)  # ERANGE: refused, nothing moved, no stop

    board.refusal_of(board.send(kind, data))

    for axis, motor in zip("XYZ", (Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR)):
        assert math.isnan(device._commanded_pos[motor]) == (axis in axes)
    motor = {"X": Motor.PELLET_X_MOTOR, "Z": Motor.PELLET_Z_MOTOR, "XYZ": Motor.PELLET_Z_MOTOR}[axes]
    deadline, _end = device._move_deadline(motor, 30.0)
    assert deadline > device._profile(motor, 30.0)
    assert "STOP" not in _names(board)


def test_a_refused_set_does_not_forget_where_the_axis_is(board):
    board.answer("set_motor_x", -34)

    board.refusal_of(board.send(SystemCommandKind.SET_X, 30.0))

    assert board.device._commanded_pos[Motor.PELLET_X_MOTOR] == 0.0
