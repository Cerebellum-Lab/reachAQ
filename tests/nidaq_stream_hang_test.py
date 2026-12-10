"""An NI read that hangs without an error is reported, and nothing else is taken for one.

The monitor and its worker in processes of their own; only NI-DAQmx is faked.
"""

import os
import signal
import sys
import threading
import time

import pytest

import nidaq_hang_fakes
import nidaq_stream_fakes
from laser_stream_loss_process_test import _monitor, _running, _wait_for
from nidaq_stream_lifecycle_test import (  # noqa: F401  (nidaq_app is a fixture)
    _nidaq_state, _settle, _with_fake_worker, nidaq_app)
from reachaq.app.model import nidaq_signal_monitor_model as model
from reachaq.app.model.subsystem_status import SubsystemId, SubsystemState

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="stops processes by POSIX signal")


@pytest.fixture
def quick(monkeypatch):
    """Report a hang 0.5 s after the stream's clock calls it lost, itself 0.5 s."""
    monkeypatch.setattr(model, "STALL_REPORT_AFTER_S", 0.5, raising=False)


@pytest.fixture
def started():
    monitors = []

    def start(worker=nidaq_stream_fakes.reading_worker):
        monitor = _monitor(worker)
        monitors.append(monitor)
        monitor.errors = []
        monitor.property_changed += lambda name, value, _old: (
            monitor.errors.append(value) if name == monitor.ERROR_MESSAGE and value else None)
        _running(monitor)
        return monitor

    yield start
    for monitor in monitors:
        process = monitor._process
        if process is not None and process.is_alive() and sys.platform != "win32":
            os.kill(process.pid, signal.SIGCONT)      # a stopped one cannot be closed
        monitor.close()


class _Held:
    """A process stopped for the length of a `with`."""

    def __init__(self, pid):
        self.pid = pid

    def __enter__(self):
        os.kill(self.pid, signal.SIGSTOP)
        return self

    def __exit__(self, *_error):
        try:
            os.kill(self.pid, signal.SIGCONT)
        except ProcessLookupError:
            pass


# the hang, reported

def test_a_hung_read_is_an_error_and_not_running(quick, started):
    monitor = started(nidaq_hang_fakes.hung_read_worker)
    _wait_for(lambda: monitor.error_message, timeout=5.0)
    _wait_for(lambda: not monitor.is_running, timeout=1.0)
    assert "no samples" in monitor.error_message
    assert monitor.stream_state == "error"
    time.sleep(0.5)
    assert len(monitor.errors) == 1                       # said once, and not at every look
    assert monitor._process is not None and monitor._process.is_alive()


def test_the_shipped_grace_outlasts_the_drivers_own_read_timeout():
    """read_chunk times out after 1 s and names the task at fault; that error should come first."""
    from reachaq.device.nidaq_stream_clock import STALLED_AFTER_S

    assert STALLED_AFTER_S + model.STALL_REPORT_AFTER_S >= 2.0


def test_the_drivers_own_error_after_the_hang_is_the_one_kept(quick, started):
    monitor = started(nidaq_hang_fakes.hung_read_then_error_worker)
    _wait_for(lambda: "no samples" in monitor.error_message, timeout=5.0)
    _wait_for(lambda: monitor.error_message == "the read failed", timeout=5.0)
    _wait_for(lambda: monitor._process is None, timeout=5.0)
    assert not monitor.is_running and monitor.stream_state == "error"


@posix_only
def test_a_stream_that_delivers_again_is_running_with_no_error(quick, started):
    monitor = started()
    pid = monitor._process.pid
    with _Held(pid):
        _wait_for(lambda: not monitor.is_running, timeout=5.0)
        assert monitor.error_message
    _wait_for(lambda: monitor.status_message == "NI-DAQ signal stream running", timeout=5.0)
    assert monitor.is_running
    assert monitor.error_message == "" and monitor.stream_state == "running"
    assert monitor._process.pid == pid
    with _Held(pid):                                      # and it is watched again
        _wait_for(lambda: not monitor.is_running, timeout=5.0)


@posix_only
def test_a_hung_worker_killed_hard_stays_failed(quick, started):
    monitor = started()
    os.kill(monitor._process.pid, signal.SIGSTOP)
    _wait_for(lambda: not monitor.is_running, timeout=5.0)
    os.kill(monitor._process.pid, signal.SIGKILL)
    _wait_for(lambda: monitor._process is None, timeout=5.0)
    assert monitor.error_message and monitor.stream_state == "error"


def test_starting_over_a_hung_worker_replaces_it(quick, started):
    """Two workers on the same boards would be refused by the driver."""
    monitor = started(nidaq_hang_fakes.hung_read_worker)
    hung = monitor._process
    _wait_for(lambda: not monitor.is_running, timeout=5.0)
    monitor._worker_target = nidaq_stream_fakes.reading_worker
    _running(monitor)
    assert not hung.is_alive()
    assert monitor._process is not hung and monitor.error_message == ""
    time.sleep(1.5)
    assert monitor.is_running and monitor.error_message == ""


def test_stopping_a_hung_stream_stops_it(quick, started):
    monitor = started(nidaq_hang_fakes.hung_read_worker)
    hung = monitor._process
    _wait_for(lambda: not monitor.is_running, timeout=5.0)
    monitor.stop()
    assert monitor._process is None and not hung.is_alive()
    assert monitor.status_message == "NI-DAQ signal stream stopped"


# no false alarms

def test_a_running_stream_is_left_alone(quick, started):
    monitor = started()
    time.sleep(2.0)
    assert monitor.is_running and monitor.errors == []


def test_a_slow_start_is_not_a_hang(quick, started):
    monitor = started(nidaq_hang_fakes.slow_start_worker)
    time.sleep(1.5)
    assert monitor.is_running and monitor.errors == []


def test_a_stop_and_a_restart_are_not_hangs(quick, started):
    monitor = started()
    for _ in range(2):
        monitor.stop()
        _running(monitor)
    time.sleep(1.5)
    monitor.stop()
    time.sleep(1.5)
    assert monitor.errors == []


@posix_only
def test_a_worker_held_up_for_a_moment_is_not_a_hang(quick, started):
    monitor = started()
    for _ in range(3):
        with _Held(monitor._process.pid):
            time.sleep(0.75)                              # past the clock's 0.5 s, inside the grace
        time.sleep(0.2)
    assert monitor.is_running and monitor.errors == []


@posix_only
def test_a_monitor_that_was_held_up_itself_does_not_call_it_a_hang(quick, started):
    """As a whole machine held up does: both wake, and the last stamp is old."""
    monitor = started()
    clock, real = monitor.stream_clock, monitor.stream_clock.lost
    held_up = threading.Event()

    def lost(generation):
        answer = real(generation)
        if answer and not held_up.is_set():
            held_up.set()
            time.sleep(1.0)                               # the monitor's thread gets no time
        return answer

    with _Held(monitor._process.pid):
        clock.lost = lost
        assert held_up.wait(5.0)
        time.sleep(1.2)
    time.sleep(1.0)
    assert monitor.is_running and monitor.errors == []


# what the application tells the operator

def _hang_app(app):
    _with_fake_worker(app, nidaq_stream_fakes.reading_worker)
    assert app.load_configuration() is True
    return _settle(app)


@posix_only
@pytest.mark.parametrize("system_mode", [False, True], ids=["idle", "system-mode"])
def test_the_application_shows_the_hang_and_its_end(
        quick, nidaq_app, monkeypatch, system_mode):  # noqa: F811
    monkeypatch.setattr(nidaq_app, "_require_valid_nidaq_configuration", lambda: None)
    told = []
    monkeypatch.setattr(nidaq_app, "_handle_recording_subsystem_failure",
                        lambda subsystem, reason: told.append((subsystem, reason)))
    monitor = _hang_app(nidaq_app)
    try:
        if system_mode:
            assert nidaq_app.capture_start() is True
        before = _nidaq_state(nidaq_app)
        assert before.state is SubsystemState.READY
        with _Held(monitor._process.pid):
            _wait_for(lambda: _nidaq_state(nidaq_app).state is SubsystemState.FAILED, timeout=5.0)
            assert "no samples" in _nidaq_state(nidaq_app).error
            # What a recording in progress is told, as it is of a worker's failure.
            assert [subsystem for subsystem, _ in told] == [SubsystemId.NIDAQ_STREAM]
            if system_mode:
                assert nidaq_app.acquisition_started      # and it goes on
        _wait_for(lambda: _nidaq_state(nidaq_app).state is SubsystemState.READY, timeout=5.0)
        assert _nidaq_state(nidaq_app).reason == before.reason
    finally:
        if system_mode:
            nidaq_app.capture_stop()


@posix_only
def test_a_blocked_preview_that_hangs_and_recovers_is_blocked_again(
        quick, nidaq_app):  # noqa: F811
    """Independent device clocks: a run that Record refuses must not turn ready."""
    monitor = _hang_app(nidaq_app)
    nidaq_app._nidaq_stream_started_by_domain = True
    nidaq_app._set_subsystem_status(
        SubsystemId.NIDAQ_STREAM, SubsystemState.BLOCKED, reason="independent device clocks")
    with _Held(monitor._process.pid):
        _wait_for(lambda: _nidaq_state(nidaq_app).state is SubsystemState.FAILED, timeout=5.0)
    _wait_for(lambda: _nidaq_state(nidaq_app).state is not SubsystemState.FAILED, timeout=5.0)
    state = _nidaq_state(nidaq_app)
    assert state.state is SubsystemState.BLOCKED and state.reason == "independent device clocks"


@posix_only
def test_the_tone_source_is_not_changed_by_a_hang(quick, nidaq_app):  # noqa: F811
    """Which source opens a trial's tracking window is not this report's to change."""
    monitor = _hang_app(nidaq_app)
    name = monitor.configuration.channels[0].name
    assert nidaq_app._nidaq_tone_is_authoritative(name)
    with _Held(monitor._process.pid):
        _wait_for(lambda: not monitor.is_running, timeout=5.0)
        assert nidaq_app._nidaq_tone_is_authoritative(name)
