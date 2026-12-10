"""validate_can_hardware: a home with no answer fails, and what interrupts a move stops the stage."""

import signal
import sys
import time

import pytest

from reachaq.device.device_interface import Acknowledge, StepperConfig, Version
import reachaq.hardware.validate_can_hardware as validator

_HOME_UUID = 7


class _Board:
    """Stands in for CanInterface and the pellet board behind it."""

    pellet_address = 1

    def __init__(self, *, on_read=lambda: (), stop_sent=True, stop_acked=True,
                 estop_sent=True, safety=True):
        self.calls = []
        self.on_read = on_read
        self.stop_sent, self.stop_acked, self.estop_sent = stop_sent, stop_acked, estop_sent
        self.has_stepper_motion_safety = safety
        self._pending = []

    def open(self):
        return True

    def are_addresses_valid(self):
        return True

    def get_motor_configuration(self, motor):
        config = StepperConfig()
        config.homing_velocity = 10_000.0       # a deadline of about 0.4 s
        return config

    def uuid(self):
        return _HOME_UUID

    def stepper_home(self, motor):
        self.calls.append("home")
        return True

    def set_motor_x(self, position, *, relative=False):
        self.calls.append("set-x")
        return True

    def move_load_servo(self, position):
        self.calls.append("servo")
        return True

    def request_version(self):
        self.calls.append("version")
        return True

    def stepper_stop(self, motor_mask=0):
        self.calls.append("STOP")
        if isinstance(self.stop_sent, BaseException):
            raise self.stop_sent
        if self.stop_sent and self.stop_acked:
            self._pending.append(Acknowledge(uuid=0, error=0))
        return self.stop_sent

    def estop(self, asserted=True):
        self.calls.append(f"ESTOP({int(asserted)})")
        return self.estop_sent

    def read(self, max_count, *, collect_ms=0):
        if "STOP" in self.calls or "ESTOP(1)" in self.calls:
            out, self._pending = self._pending, []
            return out
        return list(self.on_read())

    def close(self):
        self.calls.append("close")


def _run(monkeypatch, board, *flags):
    monkeypatch.setattr(validator, "CanInterface", lambda **kwargs: board)
    monkeypatch.setattr(validator, "STOP_CONFIRM_SECONDS", 0.05, raising=False)
    monkeypatch.setattr(sys, "argv", ["validate_can_hardware.py", "--channel", "test-bus",
                                      "--listen-seconds", "0.05", *flags])
    return validator.main()


_HOME = ("--action", "home", "--motor", "z", "--allow-motion")


def _interrupt():
    raise KeyboardInterrupt


# a home and its answer

def test_a_home_with_no_answer_fails_and_stops_the_stage_before_the_bus_closes(monkeypatch):
    board = _Board()
    with pytest.raises(RuntimeError, match="did not answer the home"):
        _run(monkeypatch, board, *_HOME)
    assert board.calls == ["home", "STOP", "close"]


def test_another_commands_acknowledgement_does_not_answer_the_home(monkeypatch):
    board = _Board(on_read=lambda: [Acknowledge(uuid=_HOME_UUID + 1, error=0)])
    with pytest.raises(RuntimeError, match="did not answer the home"):
        _run(monkeypatch, board, *_HOME)


def test_an_answered_home_passes_and_nothing_is_stopped(monkeypatch):
    board = _Board(on_read=lambda: [Acknowledge(uuid=_HOME_UUID, error=0)])
    assert _run(monkeypatch, board, *_HOME) == 0
    assert board.calls == ["home", "close"]


def test_a_refused_home_fails_and_nothing_is_stopped(monkeypatch, capsys):
    """The board has already ended it."""
    board = _Board(on_read=lambda: [Acknowledge(uuid=_HOME_UUID, error=-16)])
    assert _run(monkeypatch, board, *_HOME) == 1
    assert board.calls == ["home", "close"]
    assert "EBUSY" in capsys.readouterr().err


def test_a_home_slower_than_the_listen_window_is_waited_for(monkeypatch):
    """--listen-seconds is 0.05 s here, and the home's own deadline about 0.4 s."""
    started = time.perf_counter()

    def late():
        return [Acknowledge(uuid=_HOME_UUID, error=0)] if time.perf_counter() - started > 0.2 else []

    assert _run(monkeypatch, _Board(on_read=late), *_HOME) == 0


# stopping

def test_an_interrupt_stops_the_stage_before_the_bus_closes(monkeypatch):
    board = _Board(on_read=_interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, board, *_HOME)
    assert board.calls == ["home", "STOP", "close"]


def test_a_read_error_during_motion_stops_the_stage(monkeypatch):
    def fail():
        raise OSError("the bus went away")

    board = _Board(on_read=fail)
    with pytest.raises(OSError):
        _run(monkeypatch, board, *_HOME)
    assert board.calls == ["home", "STOP", "close"]


def test_a_board_without_stepper_stop_gets_an_estop_and_the_operator_is_told_to_clear_it(
        monkeypatch, capsys):
    board = _Board(on_read=_interrupt, safety=False)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, board, *_HOME)
    assert board.calls == ["home", "ESTOP(1)", "close"]
    err = capsys.readouterr().err
    assert "latched" in err and "Hardware Control" in err and "Refresh Hardware" in err


@pytest.mark.parametrize("stop", [dict(stop_sent=False), dict(stop_acked=False),
                                  dict(stop_sent=OSError("down"))],
                         ids=["not-written", "not-confirmed", "raises"])
def test_a_stop_that_is_not_confirmed_is_followed_by_an_estop(monkeypatch, capsys, stop):
    board = _Board(on_read=_interrupt, **stop)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, board, *_HOME)
    assert board.calls[0] == "home" and board.calls[-2:] == ["ESTOP(1)", "close"]
    assert "STOP" in board.calls
    assert "latched" in capsys.readouterr().err


def test_a_stop_that_could_not_be_sent_says_to_cut_the_power(monkeypatch, capsys):
    board = _Board(on_read=_interrupt, safety=False, estop_sent=False)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, board, *_HOME)
    assert "cut the stage's power" in capsys.readouterr().err


def test_a_second_interrupt_during_the_stop_does_not_cut_it_short(monkeypatch):
    board = _Board(on_read=_interrupt, safety=False)
    estop = board.estop

    def interrupted(asserted=True):
        signal.raise_signal(signal.SIGINT)
        return estop(asserted)

    board.estop = interrupted
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, board, *_HOME)
    assert board.calls == ["home", "ESTOP(1)", "close"]


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_termination_signal_stops_the_stage(monkeypatch, name):
    number = getattr(signal, name, None)
    if number is None:
        pytest.skip(f"no {name} here")

    class _Unhandled(Exception):
        """Raised in place of the signal's own action, which would end the test run."""

    def unhandled(*_args):
        raise _Unhandled

    before = signal.signal(number, unhandled)
    try:
        board = _Board(on_read=lambda: signal.raise_signal(number) or ())
        with pytest.raises(KeyboardInterrupt):
            _run(monkeypatch, board, *_HOME)
        assert board.calls == ["home", "STOP", "close"]
        assert signal.getsignal(number) is unhandled       # put back afterwards
    finally:
        signal.signal(number, before)


@pytest.mark.parametrize("flags", [("--action", "listen"), ("--action", "version"),
                                   ("--action", "move-load-servo", "--allow-motion"),
                                   ("--action", "set-x", "--allow-motion")],
                         ids=["listen", "version", "servo", "set-x"])
def test_an_interrupt_with_no_stage_motion_sends_no_stop(monkeypatch, flags):
    """No stop frame acts on a servo, set-x only stores a position on the board, and an
    ESTOP would latch the stage for nothing.
    """
    board = _Board(on_read=_interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, board, *flags)
    assert "STOP" not in board.calls and "ESTOP(1)" not in board.calls


# version and discover

@pytest.mark.parametrize("action", ["version", "discover"])
def test_version_and_discover_fail_when_nothing_answers(monkeypatch, action):
    with pytest.raises(RuntimeError, match="answer"):
        _run(monkeypatch, _Board(), "--action", action)


def test_version_fails_on_traffic_that_is_not_a_version(monkeypatch):
    with pytest.raises(RuntimeError, match="version"):
        _run(monkeypatch, _Board(on_read=lambda: [Acknowledge(uuid=3)]), "--action", "version")


@pytest.mark.parametrize("action", ["version", "discover"])
def test_version_and_discover_pass_when_the_board_answers(monkeypatch, action):
    board = _Board(on_read=lambda: [Version(version="2.4.0")])
    assert _run(monkeypatch, board, "--action", action) == 0
