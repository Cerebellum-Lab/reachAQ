import json
import multiprocessing
import queue
import threading
from types import SimpleNamespace

import pytest

from reachaq.app.model.session_validation_controller import (
    SessionValidationController,
)


def test_validation_controller_publishes_automatic_quick_report(tmp_path, monkeypatch):
    session = tmp_path / "session001"
    session.mkdir()

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "quick", "counts": self.counts}

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        lambda *_args, **_kwargs: Report(),
    )
    controller = SessionValidationController(mp_ctx=multiprocessing.get_context("fork"))
    output = controller.start(session, "quick", automatic=True, reduced_priority=False)
    state = controller.wait(5)

    assert state.status == "pass"
    assert output == session / "validation/quick.json"
    assert json.loads(output.read_text(encoding="utf-8"))["profile"] == "quick"


def test_validation_controller_uses_unique_manual_reports(tmp_path, monkeypatch):
    session = tmp_path / "session001"
    session.mkdir()

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "fast"}

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        lambda *_args, **_kwargs: Report(),
    )
    controller = SessionValidationController(mp_ctx=multiprocessing.get_context("fork"))
    first = controller.start(session, "fast", automatic=False, reduced_priority=False)
    controller.wait(5)
    second = controller.start(session, "fast", automatic=False, reduced_priority=False)
    controller.wait(5)
    assert first != second


def test_validation_controller_delivers_every_state_outside_its_lock(tmp_path, monkeypatch):
    session = tmp_path / "session001"
    session.mkdir()

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "quick", "counts": self.counts}

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        lambda *_args, **_kwargs: Report(),
    )
    taken = []

    def callback(state):
        # From another thread: an RLock answers its own holder, not the question.
        def probe():
            got = controller._lock.acquire(timeout=1)
            if got:
                controller._lock.release()
            taken.append((state.status, got))
        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()

    controller = SessionValidationController(callback, mp_ctx=multiprocessing.get_context("fork"))
    controller.start(session, "quick", automatic=True, reduced_priority=False)
    controller.wait(5)

    assert [status for status, _ in taken] == ["pending", "running", "pass"]
    assert all(got for _, got in taken), taken


def test_validation_controller_final_state_cannot_overtake_start_states(tmp_path, monkeypatch):
    session = tmp_path / "session001"
    session.mkdir()

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "quick", "counts": self.counts}

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        lambda *_args, **_kwargs: Report(),
    )
    delivered = []
    final_delivered = threading.Event()

    def callback(state):
        if state.status == "pending":
            # A monitor started before delivery would deliver "pass" during this wait.
            final_delivered.wait(0.5)
        delivered.append(state.status)
        if state.status == "pass":
            final_delivered.set()

    controller = SessionValidationController(callback, mp_ctx=multiprocessing.get_context("fork"))
    controller.start(session, "quick", automatic=True, reduced_priority=False)
    controller.wait(5)

    assert delivered == ["pending", "running", "pass"]


def test_validation_controller_monitors_the_process_when_a_callback_raises(tmp_path, monkeypatch):
    session = tmp_path / "session001"
    session.mkdir()

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "quick", "counts": self.counts}

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        lambda *_args, **_kwargs: Report(),
    )
    delivered = []

    def callback(state):
        delivered.append(state.status)
        if state.status == "pending":
            raise ValueError("callback failed")

    controller = SessionValidationController(callback, mp_ctx=multiprocessing.get_context("fork"))
    with pytest.raises(ValueError):
        controller.start(session, "quick", automatic=True, reduced_priority=False)
    state = controller.wait(5)

    assert state.status == "pass"
    assert delivered[-1] == "pass"


def test_a_validator_that_cannot_start_leaves_the_controller_inactive(tmp_path):
    session = tmp_path / "session001"
    session.mkdir()

    class UnstartableProcess:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise OSError("cannot fork")

    mp_ctx = SimpleNamespace(Queue=queue.Queue, Process=UnstartableProcess)
    delivered = []
    controller = SessionValidationController(delivered.append, mp_ctx=mp_ctx)

    with pytest.raises(OSError, match="cannot fork"):
        controller.start(session, "quick", automatic=True, reduced_priority=False)

    state = controller.state
    assert state.status == "error"
    assert state.error == "OSError: cannot fork"
    assert not state.active
    assert delivered[-1].status == "error"
    assert controller._monitor is None  # nothing to monitor
    # Notes no longer wait on it, and Record or close can cancel without raising.
    assert controller.cancel() is False


def test_an_automatic_quick_waits_for_a_running_manual_validation(tmp_path, monkeypatch):
    # B5-05: start() refused the automatic quick of the next session while a
    # manual validation of the previous one ran, and the app only logged it.
    import time

    older, newer = tmp_path / "session001", tmp_path / "session002"
    older.mkdir()
    newer.mkdir()
    release = tmp_path / "release"

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "x"}

    def slow_validate(session_path, profile):
        while profile == "full" and not release.exists():
            time.sleep(0.01)
        return Report()

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        slow_validate,
    )
    states = []
    controller = SessionValidationController(
        states.append, mp_ctx=multiprocessing.get_context("fork"))
    controller.start(older, "full", automatic=False, reduced_priority=False)

    queued = controller.start(newer, "quick", automatic=True, reduced_priority=False)

    assert queued == newer.resolve() / "validation/quick.json"
    assert controller.state.session_path == older.resolve().as_posix()
    assert controller.state.queued_session_path == newer.resolve().as_posix()
    with pytest.raises(RuntimeError, match="already running"):
        controller.start(newer, "fast", automatic=False, reduced_priority=False)

    release.touch()
    deadline = time.monotonic() + 10
    while not queued.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert queued.exists()
    controller.wait(5)
    assert controller.state.session_path == newer.resolve().as_posix()
    assert controller.state.queued_session_path == ""
    assert [state.status for state in states if state.profile == "full"][-1] == "pass"


def test_a_cancelled_validation_starts_the_queued_automatic_quick(tmp_path, monkeypatch):
    import time

    older, newer = tmp_path / "session001", tmp_path / "session002"
    older.mkdir()
    newer.mkdir()

    class Report:
        counts = {"pass": 1, "warning": 0, "fail": 0, "tool_error": 0, "not_applicable": 0}
        exit_code = 0
        def to_record(self):
            return {"profile": "x"}

    def slow_validate(session_path, profile):
        while profile == "full":
            time.sleep(0.01)
        return Report()

    monkeypatch.setattr(
        "reachaq.app.model.session_validation_controller.validate_session",
        slow_validate,
    )
    controller = SessionValidationController(mp_ctx=multiprocessing.get_context("fork"))
    controller.start(older, "full", automatic=False, reduced_priority=False)
    queued = controller.start(newer, "quick", automatic=True, reduced_priority=False)

    assert controller.cancel()
    deadline = time.monotonic() + 10
    while not queued.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert queued.exists()
