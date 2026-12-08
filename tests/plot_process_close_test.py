"""close() of the plot processes: bounded, releases its descriptors, and later calls do nothing."""
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

from reachaq.app.model import analysis_plot_process, laser_plot_process
from reachaq.app.model.analysis_plot_process import AnalysisPlotProcess
from reachaq.app.model.laser_plot_process import LaserPlotProcess
from reachaq.app.model.nidaq_sample_ring import SharedNidaqSampleRing
from reachaq.device.nidaq_signal_stream import (
    NidaqSignalChannelConfiguration, NidaqSignalStreamConfiguration,
)

FACADES = [AnalysisPlotProcess, LaserPlotProcess]


def _never_reads(*_args):
    time.sleep(60)


def _configuration():
    return NidaqSignalStreamConfiguration(
        channels=(NidaqSignalChannelConfiguration(
            name="laser1_diode", physical_channel="Dev1/ai0", kind="analog", unit="V"),),
        is_enabled=True,
        sample_rate_hz=1000.0,
        rolling_window_seconds=10.0,
    )


@pytest.fixture
def ring():
    return SharedNidaqSampleRing(_configuration())


@pytest.fixture
def worker_never_reads(monkeypatch):
    monkeypatch.setattr(analysis_plot_process, "_analysis_plot_worker", _never_reads)
    monkeypatch.setattr(laser_plot_process, "_laser_plot_worker", _never_reads)


def _fill_pipe(facade):
    """Queue more than the pipe holds (64 KiB), so the feeder thread blocks in its write."""
    if isinstance(facade, LaserPlotProcess):
        for _ in range(4):
            facade.submit_trace(np.zeros(100_000))
    else:
        for _ in range(10_000):
            facade.set_time_window(10.0)
    time.sleep(0.5)
    assert facade._control_queue._buffer, "the pipe did not fill"


def _close_in_bounded_time(facade):
    closer = threading.Thread(target=facade.close, daemon=True)
    closer.start()
    closer.join(5.0)
    assert not closer.is_alive(), "close() is blocked"


def _assert_queue_released(facade):
    control_queue = facade._control_queue
    assert not control_queue._thread.is_alive()
    assert control_queue._reader.closed
    assert control_queue._writer.closed


@pytest.mark.parametrize("facade_class", FACADES)
def test_close_releases_the_queue_and_the_process(facade_class, ring):
    facade = facade_class(ring)
    process = facade._process
    _close_in_bounded_time(facade)
    _assert_queue_released(facade)
    with pytest.raises(ValueError, match="process object is closed"):
        process.is_alive()


@pytest.mark.parametrize("worker_is_dead", [True, False], ids=["dead", "stuck"])
@pytest.mark.parametrize("facade_class", FACADES)
def test_close_returns_when_nobody_reads_a_full_pipe(
        facade_class, worker_is_dead, ring, worker_never_reads, capfd):
    facade = facade_class(ring)
    _fill_pipe(facade)
    if worker_is_dead:
        os.kill(facade.pid, signal.SIGKILL)
        facade._process.join(5.0)
    _close_in_bounded_time(facade)
    _assert_queue_released(facade)
    assert "BrokenPipeError" not in capfd.readouterr().err


@pytest.mark.parametrize("facade_class", FACADES)
def test_control_calls_after_close_do_nothing(facade_class, ring):
    facade = facade_class(ring)
    facade.close()
    if facade_class is LaserPlotProcess:
        facade.configure_channel(
            1, window_seconds=10.0, pixel_width=300, diode_name="laser1_diode", copy_name=None)
        facade.set_streaming(1, True)
        facade.submit_trace(np.zeros(8))
        facade.clear(1)
    else:
        facade.configure(_configuration(), 300)
        facade.set_time_window(10.0)
        facade.set_pixel_width(300)
        facade.clear()
    facade.close()
    assert not facade._control_queue._buffer


def test_the_interpreter_exits_after_closing_on_a_full_pipe():
    script = textwrap.dedent("""
        import os, signal, sys
        sys.path.insert(0, sys.argv[1])
        import plot_process_close_test as t

        if __name__ == "__main__":
            facade = t.LaserPlotProcess(t.SharedNidaqSampleRing(t._configuration()))
            os.kill(facade.pid, signal.SIGKILL)
            facade._process.join(5.0)
            t._fill_pipe(facade)
            facade.close()
            print("closed", flush=True)
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, os.path.dirname(os.path.abspath(__file__))],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "closed" in result.stdout
