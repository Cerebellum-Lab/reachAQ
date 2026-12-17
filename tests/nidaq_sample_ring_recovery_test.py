"""The shared sample ring after its writer was killed in the middle of a write."""

import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

import nidaq_hang_fakes
from reachaq.app.model.nidaq_sample_ring import SharedNidaqSampleRing
from reachaq.core.multiproc import get_nidaq_mp_ctx


def _ring():
    return SharedNidaqSampleRing(nidaq_hang_fakes.ring_configuration())


def _destination(ring):
    return np.empty((1, ring.capacity), np.float32)


@pytest.fixture
def killed_ring():
    """A ring whose writer, a process of its own, was killed inside write_block."""
    ctx = get_nidaq_mp_ctx()
    ring = _ring()
    entered = ctx.Event()
    process = ctx.Process(target=nidaq_hang_fakes.hang_inside_a_write, args=(ring, entered))
    process.start()
    assert entered.wait(60.0)
    process.kill()
    process.join(10.0)
    assert process.exitcode not in (0, None)
    assert ring.copy_since(None, _destination(ring)) is None
    return ring


def test_the_next_stream_is_readable_after_a_worker_was_killed_in_a_write(killed_ring):
    ring = killed_ring
    ring.reset()                         # as NidaqSignalMonitorModel.start does
    destination, last, samples = _destination(ring), None, []
    for index in range(50):
        ring.write_block(nidaq_hang_fakes.block(index * 17))
        read = ring.copy_since(last, destination)
        if read is not None:
            samples.extend(destination[0, :read.sample_count])
            last = read.end_sample_index
    assert samples == list(range(850))


def test_a_reset_ring_reads_as_empty_after_a_killed_write(killed_ring):
    killed_ring.reset()
    read = killed_ring.copy_since(None, _destination(killed_ring))
    assert read is not None and read.sample_count == 0


def test_the_end_of_an_unreadable_ring_is_none_within_a_bound(killed_ring):
    result = []
    reader = threading.Thread(
        target=lambda: result.append(killed_ring.current_end_sample_index()), daemon=True)
    started = time.monotonic()
    reader.start()
    reader.join(5.0)
    try:
        assert result == [None]
        assert time.monotonic() - started < 1.0
    finally:
        killed_ring._write_sequence.value += 1           # lets a reader that spins end


@pytest.mark.parametrize("sequence", range(6))
def test_a_reset_always_leaves_the_sequence_even_and_new(sequence):
    ring = _ring()
    ring._write_sequence.value = sequence
    ring.reset()
    after = int(ring._write_sequence.value)
    assert after % 2 == 0 and after > sequence


@pytest.mark.parametrize("sequence", [4, 5], ids=["healthy", "killed"])
def test_a_reader_never_sees_a_ring_half_reset(sequence, monkeypatch):
    """The torn-read protection: odd for the whole of the reset."""
    ring = _ring()
    ring.write_block(nidaq_hang_fakes.block(0))
    ring._write_sequence.value = sequence
    destination = _destination(ring)
    seen = []

    class _Watched:
        def __init__(self, raw):
            self.raw = raw

        @property
        def value(self):
            return self.raw.value

        @value.setter
        def value(self, new):
            seen.append(ring.copy_since(None, destination))
            self.raw.value = new
            seen.append(ring.copy_since(None, destination))

    for name in ("_end_sample_index", "_valid_sample_count", "_epoch", "_generation", "_gap_count"):
        monkeypatch.setattr(ring, name, _Watched(getattr(ring, name)))
    ring.reset()
    assert seen and seen == [None] * len(seen)


def test_a_reader_caught_by_a_reset_discards_what_it_copied():
    """Its copy began before the reset and ended after it."""
    for sequence in (4, 5):
        ring = _ring()
        ring._write_sequence.value = sequence
        ring.reset()
        assert int(ring._write_sequence.value) != sequence


def test_a_write_in_progress_is_still_refused_to_a_reader(monkeypatch):
    ring = _ring()
    ring.write_block(nidaq_hang_fakes.block(0))
    seen = []
    monkeypatch.setattr(ring, "_set_epoch_anchor",
                        lambda block: seen.append(ring.copy_since(None, _destination(ring))))
    ring.write_block(nidaq_hang_fakes.block(1000))       # after a gap, so the anchor is set
    assert seen == [None]
    assert ring.current_end_sample_index() == 1017


def test_the_feedback_reader_says_no_sample_is_available(app_model):
    """The application's caller, with an end it cannot read."""
    ring = NS(channel_names=("a",), current_end_sample_index=lambda: None)
    monitor = NS(is_running=True, sample_ring=ring, runtime_device_aliases={},
                 configuration=NS(channels=(NS(physical_channel="Dev1/ai0"),)))
    real = app_model._nidaq_signal_monitor
    app_model._nidaq_signal_monitor = monitor
    try:
        with pytest.raises(RuntimeError, match="No current NI-DAQ feedback sample"):
            app_model._read_nidaq_feedback_channel("Dev1/ai0")
    finally:
        app_model._nidaq_signal_monitor = real
