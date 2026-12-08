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
    (SystemCommandKind.SEND_PELLET, {"embedded_tone": (5000, 100)}, "emit_tone", 1),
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
