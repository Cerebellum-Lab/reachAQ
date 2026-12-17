"""Workers that hang, for the stream and sample-ring tests.

A module of its own for the reason nidaq_stream_fakes is: the worker's child
process imports whatever module its target lives in.
"""

import time

from nidaq_stream_fakes import reading_worker
from reachaq.core import NidaqSignalChannelConfiguration, NidaqSignalStreamConfiguration
from reachaq.device import NidaqSignalSampleBlock


def ring_configuration():
    return NidaqSignalStreamConfiguration(
        is_enabled=True, sample_rate_hz=1000.0,
        channels=(NidaqSignalChannelConfiguration(name="a", physical_channel="Dev1/ai0"),))


def block(sample_index, count=17):
    """One read for ring_configuration(): each sample's value is its own index."""
    return NidaqSignalSampleBlock(
        wall_time=time.time(), perf_time=time.perf_counter(), sample_rate_hz=1000.0,
        sample_index=sample_index, channels=ring_configuration().channels,
        values={"a": tuple(float(i) for i in range(sample_index, sample_index + count))},
        epoch_perf_time=0.0, epoch_wall_time=0.0)


def hang_inside_a_write(ring, entered):
    """Write one block, then hang inside the second, to be killed there."""
    ring.write_block(block(0))

    def hang(_block):
        entered.set()
        time.sleep(60.0)

    ring._set_epoch_anchor = hang
    ring.write_block(block(1000))     # after a gap, so the anchor is set inside the write


def hung_read_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                     _stop_event, stamps):
    """Read for 0.3 s, then hang in a read that neither returns nor raises."""
    stamps.read()
    message_queue.put(("ready", None))
    ends = time.monotonic() + 0.3
    while time.monotonic() < ends:
        stamps.read()
        time.sleep(0.01)
    time.sleep(120.0)


def hung_read_then_error_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                                _stop_event, stamps):
    """Hang as hung_read_worker does, until the driver gives up and raises."""
    stamps.read()
    message_queue.put(("ready", None))
    time.sleep(2.0)
    stamps.failed()
    message_queue.put(("error", "the read failed"))
    message_queue.put(("stopped", None))


def slow_start_worker(configuration, timing_plan, message_queue, sample_ring,
                      stop_event, stamps):
    """Take 2 s to come up, as a busy driver does, and then read."""
    time.sleep(2.0)
    reading_worker(configuration, timing_plan, message_queue, sample_ring, stop_event, stamps)
