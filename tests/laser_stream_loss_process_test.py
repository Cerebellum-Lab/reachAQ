"""The NI input stream ends under a board-triggered pulse, with every process real.

The stream's worker and the laser are in processes of their own, as in the
application; only NI-DAQmx is faked (laser_process_fake, nidaq_stream_fakes).
What is measured is the time from what went wrong to the shutter's write, read
off the file the laser process leaves.
"""

import importlib.util
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

import nidaq_stream_fakes
from reachaq.app.model import nidaq_signal_monitor_model
from reachaq.app.model.nidaq_signal_monitor_model import NidaqSignalMonitorModel
from reachaq.core import NidaqSignalChannelConfiguration, NidaqSignalStreamConfiguration
from reachaq.device.laser import LaserPulseRefused, LaserStreamClockLost
from reachaq.device.laser_process import LaserProcessController
from reachaq.device.nidaq_laser import LaserOperationState
from reachaq.device.nidaq_stream_clock import STALLED_AFTER_S, NidaqStreamClockStamps

_spec = importlib.util.spec_from_file_location(
    "laser_process_fake", Path(__file__).parent / "device" / "laser_process_fake.py")
fake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake)

SHUTTER = "PXI1Slot5/port0/line4"
AO = "PXI1Slot4/ao0"
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="kills and stops processes by POSIX signal")


def _monitor(worker):
    monitor = NidaqSignalMonitorModel(
        worker_target=worker, device_discovery=nidaq_stream_fakes.discover_dev1,
        startup_timeout_seconds=30.0)
    monitor._configuration = NidaqSignalStreamConfiguration(
        is_enabled=True, sample_rate_hz=1000.0, read_chunk_size=10,
        channels=(NidaqSignalChannelConfiguration(
            name="sig", physical_channel="Dev1/port0/line0", kind="digital"),))
    monitor._hardware_enabled = True
    return monitor


def _wait_for(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met"
        time.sleep(0.005)


def _running(monitor):
    assert monitor.start()
    _wait_for(lambda: monitor.is_running)


@pytest.fixture
def opened(tmp_path):
    """A running stream, and a laser process that watches its clock."""
    things = []

    def open_(worker=nidaq_stream_fakes.reading_worker):
        monitor = _monitor(worker)
        log_path = tmp_path / "laser.jsonl"
        laser = LaserProcessController(
            fake.configuration(), factory=fake.FACTORY,
            factory_kwargs={"log_path": str(log_path)}, stream_clock=monitor.stream_clock)
        things.extend((laser, monitor))
        _running(monitor)
        return monitor, laser, log_path

    yield open_
    for thing in things:
        thing.close()


def _shut_after(log_path, since):
    """Seconds from `since` to the shutter closed, and to the command at 0 V."""
    after = [record for record in fake.read_log(log_path)
             if record["t"] >= since and record["event"] == "write"]
    closed = next(r["t"] for r in after if r["channels"] == [SHUTTER] and r["last"] is False)
    zero = next(r["t"] for r in after
                if r["channels"] == [AO] and not r["timed"] and r["last"] == 0.0)
    return closed - since, zero - since


def _ended_by_the_stream(operation, log_path, since, within):
    assert operation.wait_until_finished(5.0)
    assert operation.state is LaserOperationState.FAILED
    assert isinstance(operation.error, LaserStreamClockLost)
    closed, zero = _shut_after(log_path, since)
    print(f"shutter closed {closed * 1000:.0f} ms, command at 0 V {zero * 1000:.0f} ms")
    assert closed < within and closed <= zero


@posix_only
def test_a_worker_killed_hard_shuts_the_laser(opened):
    monitor, laser, log_path = opened()
    operation = laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())
    since = time.monotonic()
    os.kill(monitor._process.pid, signal.SIGKILL)
    _ended_by_the_stream(operation, log_path, since, STALLED_AFTER_S + 0.2)


@posix_only
def test_a_worker_that_stalls_with_no_error_shuts_the_laser(opened):
    """Stopped, it reports nothing, and the application takes it to be running."""
    monitor, laser, log_path = opened()
    operation = laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())
    pid = monitor._process.pid
    since = time.monotonic()
    os.kill(pid, signal.SIGSTOP)
    try:
        _ended_by_the_stream(operation, log_path, since, STALLED_AFTER_S + 0.2)
        assert monitor.is_running
        with pytest.raises(LaserPulseRefused, match="no samples"):
            laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())
    finally:
        os.kill(pid, signal.SIGCONT)


def test_a_worker_whose_close_hangs_after_its_error_shuts_the_laser(opened):
    monitor, laser, log_path = opened(nidaq_stream_fakes.read_error_then_hung_close_worker)
    operation = laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())
    _wait_for(lambda: monitor.stream_clock.refusal())
    _ended_by_the_stream(operation, log_path, time.monotonic() - 0.05, 0.3)
    # Told at the error, and not once the worker is gone.
    _wait_for(lambda: monitor.error_message == "the read failed", timeout=2.0)


def test_a_stream_stopped_on_purpose_shuts_the_laser_and_one_running_again_serves_it(opened):
    monitor, laser, log_path = opened()
    operation = laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())
    since = time.monotonic()
    monitor.stop()
    _ended_by_the_stream(operation, log_path, since, 0.3)
    with pytest.raises(LaserPulseRefused, match="stopped or restarted"):
        laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())

    _running(monitor)
    again = laser.run_synchronized_pulse_train(fake.stream_clocked_pulse())
    assert again.state is LaserOperationState.ARMED
    assert again.cancel()
    assert again.wait_until_finished(5.0)


def test_a_worker_that_dies_is_marked_by_the_monitor():
    monitor = _monitor(nidaq_stream_fakes.crashing_worker)
    try:
        _running(monitor)
        _wait_for(lambda: monitor.error_message)
        assert "worker process" in monitor.stream_clock.refusal()
    finally:
        monitor.close()


class _FailingBackend:
    def __init__(self, calls, stamps):
        self.calls, self.stamps = calls, stamps

    def start(self):
        self.calls.append("start")

    def read_chunk(self):
        self.calls.append(("read", self.stamps.clock.refusal()))
        raise RuntimeError("overrun")

    def close(self):
        self.calls.append(("close", self.stamps.clock.refusal()))


def test_the_worker_marks_its_failure_before_it_reports_or_closes(monkeypatch):
    """The close of the tasks, and a full message queue, both take their time."""
    monitor = _monitor(None)
    clock = monitor.stream_clock
    stamps = NidaqStreamClockStamps(clock, clock.begin())
    calls = []
    monkeypatch.setattr(
        nidaq_signal_monitor_model, "make_nidaq_input_backend",
        lambda *args, **kwargs: _FailingBackend(calls, stamps))
    monkeypatch.setattr(
        nidaq_signal_monitor_model, "_put_worker_message",
        lambda _queue, message: message[0] == "log" or calls.append(
            (message[0], clock.refusal())))
    monkeypatch.setattr(nidaq_signal_monitor_model.signal, "signal", lambda *args: None)
    monkeypatch.setattr(nidaq_signal_monitor_model, "install_log_exception_hook", lambda: None)
    root = logging.getLogger()
    # The worker takes the root logger over, as it may in a process of its own.
    handlers, level = root.handlers, root.level
    try:
        nidaq_signal_monitor_model._nidaq_signal_stream_worker(
            None, None, None, None, threading.Event(), stamps)
    finally:
        root.handlers = handlers
        root.setLevel(level)

    failed = "the NI-DAQ input stream failed"
    assert calls == [
        "start", ("ready", ""), ("read", ""), ("error", failed), ("close", failed),
        ("stopped", failed)]
    assert clock.lost(stamps.generation) == failed
