"""Turning a second laser trace on does not replay the ring into a trace already on (B3-07)."""

import time
from types import SimpleNamespace

import numpy as np

from reachaq.app.model.laser_plot_process import LaserPlotProcess
from reachaq.app.model.nidaq_sample_ring import SharedNidaqSampleRing
from reachaq.device.nidaq_signal_stream import (
    NidaqSignalChannelConfiguration, NidaqSignalSampleBlock, NidaqSignalStreamConfiguration,
)


def _configuration():
    return NidaqSignalStreamConfiguration(
        channels=tuple(
            NidaqSignalChannelConfiguration(name=name, physical_channel=f"Dev1/ai{index}",
                                            kind="analog", unit="V")
            for index, name in enumerate(("d1", "d2"))),
        is_enabled=True,
        sample_rate_hz=1000.0,
        read_chunk_size=100,
        rolling_window_seconds=10.0,
    )


def test_turning_a_second_trace_on_does_not_replay_samples_into_the_first():
    configuration = _configuration()
    ring = SharedNidaqSampleRing(configuration)
    ring.reset()
    plot = LaserPlotProcess(ring)
    x = {(c, n): np.zeros(4096) for c in (1, 2, 3, 4) for n in plot.CURVE_NAMES}
    y = {k: v.copy() for k, v in x.items()}
    latest = SimpleNamespace(frame=None)

    def settle(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            frame = plot.copy_latest_into(x, y)
            if frame:
                latest.frame = frame
            time.sleep(0.01)

    def laser_1_diode():
        count = latest.frame.point_counts[plot.curve_slot(1, "diode")]
        return x[(1, "diode")][:count]

    try:
        for channel, name in ((1, "d1"), (2, "d2")):
            plot.configure_channel(channel, window_seconds=10, pixel_width=2000,
                                   diode_name=name, copy_name=None)
        plot.set_streaming(1, True)
        settle(3.0)
        index = 0
        for _ in range(30):
            ring.write_block(NidaqSignalSampleBlock(
                wall_time=time.time(), perf_time=time.perf_counter(), sample_rate_hz=1000.0,
                sample_index=index, channels=configuration.channels,
                values={"d1": (0.0,) * 100, "d2": (0.0,) * 100}))
            index += 100
            settle(0.03)
        settle(1.5)
        before = laser_1_diode()
        assert before.size and int((np.diff(before) < 0).sum()) == 0

        plot.set_streaming(2, True)
        settle(1.5)

        after = laser_1_diode()
        assert int((np.diff(after) < 0).sum()) == 0, "laser 1's trace jumps backwards"
        assert after.size == before.size
    finally:
        plot.close()
