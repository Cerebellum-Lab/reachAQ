"""The IO module's analog blocks, spooled to HDF5 without stalling the CAN reader.

The module streams 500 blocks a second from boot. ``IoAnalogSpool.append`` runs on the CAN decode
thread, so it only queues; a writer thread of the spool's own does the disk work, and a stalled
disk costs the oldest blocks rather than the reader. ``SessionDataRecorder._write_io_analog`` then
cuts the spool to the session and writes ``streams/io_analog.h5``. These tests pin both halves:
what is kept (raw counts, their gaps, their board times) and what is never done (padding,
interpolation, disk work in ``append``).
"""

import dataclasses
import threading
import time

import h5py
import numpy as np
import pytest

from reachaq.device.device_interface import IoAnalogBlock
from reachaq.app.model import session_data_recorder as recorder_module
from reachaq.app.model.io_analog_spool import IoAnalogSnapshot, IoAnalogSpool
from reachaq.app.model.session_data_recorder import SessionDataRecorder

#: Two scans 1,000 us apart per block, 500 blocks a second.
BLOCK_US = 2_000
#: The board's time zero on the host's clock, and how long a block takes to be read after its first scan.
BOARD_ZERO_PERF = 10.0
RECEIVE_LAG = 0.0015
VOLTS_FORMULA = "count / 4095 * 3.3 / divider_ratio"
NAMES = tuple(f"AI{n}" for n in range(1, 9))


def _block(sequence, *, board_us=None, boot=7, address=8, instance=0, channel_count=8, scan_count=2,
           scan_period_us=1_000, samples=None):
    """One ANALOG_BLOCK as the device layer hands it over, read RECEIVE_LAG after its first scan."""
    board_us = sequence * BLOCK_US if board_us is None else board_us
    if samples is None:
        samples = tuple((sequence + n) % 4096 for n in range(channel_count * scan_count))
    block = IoAnalogBlock(board_address=address, instance=instance, channel_count=channel_count,
                          scan_count=scan_count, scan_period_us=scan_period_us, samples=samples)
    event = BOARD_ZERO_PERF + board_us / 1e6
    block.index = round((event + RECEIVE_LAG) * 1e9)
    block.event_perf_time = event
    block.board_boot_id = boot
    block.board_sequence = sequence
    block.board_time_us = board_us
    block.board_timestamp_kind = "sampled"
    return block


def _perf(block):
    """What the handler is given as the receive time of a block."""
    return block.index / 1e9 + 0.0005


@pytest.fixture
def make_spool(tmp_path):
    made = []

    def make(**kwargs):
        spool = IoAnalogSpool(tmp_path / "streams" / "io_analog_capture.h5", **kwargs)
        made.append(spool)
        return spool

    yield make
    for spool in made:
        spool.close()
        # A close that timed out left its writer, released by the test afterwards, to finish alone.
        spool._thread.join(10)


def _spool_blocks(spool, blocks):
    for block in blocks:
        spool.append(block, _perf(block))
    return spool.close()


def _publish(tmp_path, snapshot, *, start=0.0, end=1e9, divider_ratio=1.0, modes=(), channel_names=NAMES):
    path = tmp_path / "io_analog.h5"
    SessionDataRecorder._write_io_analog(
        path, snapshot, start, end, divider_ratio=divider_ratio, modes=modes, channel_names=channel_names)
    return path


# --- append never waits for the disk ----------------------------------------------------------

def test_append_never_touches_disk(make_spool, monkeypatch):
    writers = []

    def failing_write(self, key, value):
        writers.append(threading.current_thread())
        raise OSError("disk full")

    monkeypatch.setattr(h5py.Dataset, "__setitem__", failing_write)
    spool = make_spool(flush_seconds=0.01)

    for n in range(200):
        block = _block(n)
        spool.append(block, _perf(block))
    snapshot = spool.close()

    assert writers, "the writer thread never reached the disk"
    assert threading.current_thread() not in writers
    assert all(thread.name == "io-analog-spool" for thread in writers)
    assert "disk full" in snapshot.error
    assert snapshot.block_count == 0


def test_a_failed_spool_stops_holding_blocks(make_spool, monkeypatch):
    def failing_write(self, key, value):
        raise OSError("disk full")

    monkeypatch.setattr(h5py.Dataset, "__setitem__", failing_write)
    spool = make_spool(flush_seconds=0.01)
    spool.append(_block(0), 10.0)
    deadline = time.monotonic() + 10
    while not spool.error and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "disk full" in spool.error

    for n in range(1, 1_000):
        spool.append(_block(n), 10.0)

    assert spool.queued_blocks == 0
    snapshot = spool.close()
    assert snapshot.overrun_blocks == 0 and snapshot.rejected_blocks == 0
    assert "disk full" in snapshot.error


def test_stalled_disk_bounds_memory_and_reports_overrun(make_spool, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = IoAnalogSpool._write_batch

    def stalled(self, batch):
        entered.set()
        release.wait(30)
        original(self, batch)

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", stalled)
    spool = make_spool(flush_seconds=0.01)
    later = [_block(n) for n in range(1, 31_001)]
    # On a thread, so that an append that waits for the writer fails the test instead of hanging it.
    reader = threading.Thread(target=lambda: [spool.append(block, 10.0) for block in later], daemon=True)
    try:
        spool.append(_block(0), 10.0)
        assert entered.wait(10), "the writer never took the first block"
        reader.start()
        reader.join(20)

        assert not reader.is_alive(), "append waited for the stalled writer"
        assert spool.queued_blocks == 30_000
    finally:
        release.set()
    snapshot = spool.close()

    # 31,000 blocks came while the writer was stuck on the first: the oldest 1,000 went.
    assert snapshot.overrun_blocks == 1_000
    assert snapshot.block_count == 1 + 30_000
    assert snapshot.error == ""
    with h5py.File(snapshot.path, "r") as capture:
        sequence = capture["board_8/instance_0/board_sequence"][:]
    assert sequence[:3].tolist() == [0, 1_001, 1_002]
    assert sequence[-1] == 31_000


def test_the_queue_limit_is_the_given_one(make_spool):
    spool = make_spool(flush_seconds=60, max_queued_blocks=5)

    snapshot = _spool_blocks(spool, [_block(n) for n in range(8)])

    assert snapshot.overrun_blocks == 3 and snapshot.block_count == 5
    with h5py.File(snapshot.path, "r") as capture:
        assert capture["board_8/instance_0/board_sequence"][:].tolist() == [3, 4, 5, 6, 7]


# --- what is kept --------------------------------------------------------------------------------

def test_blocks_round_trip_scan_major_with_their_board_times(make_spool, tmp_path):
    scan_major = tuple(range(100, 108)) + tuple(range(200, 208))
    blocks = [_block(n) for n in range(5)]
    blocks[2] = _block(2, samples=scan_major)
    spool = make_spool()

    snapshot = _spool_blocks(spool, blocks)
    path = _publish(tmp_path, snapshot)

    assert snapshot.error == "" and snapshot.block_count == 5
    assert snapshot.first_perf_time == pytest.approx(BOARD_ZERO_PERF)
    assert snapshot.last_perf_time == pytest.approx(BOARD_ZERO_PERF + 4 * BLOCK_US / 1e6)
    with h5py.File(path, "r") as published:
        assert list(published) == ["board_8"]
        group = published["board_8/instance_0"]
        samples = group["samples"][:]
        assert samples.dtype == np.uint16 and samples.shape == (5, 16)
        # One row per block: scan 0's eight channels, then scan 1's.
        assert samples[2].tolist() == list(scan_major)
        assert samples[2].reshape(2, 8)[1].tolist() == list(range(200, 208))
        assert samples[0].tolist() == list(blocks[0].samples)
        assert group["board_time_us"][:].tolist() == [0, 2_000, 4_000, 6_000, 8_000]
        assert group["board_boot_id"][:].tolist() == [7] * 5
        assert group["board_sequence"][:].tolist() == [0, 1, 2, 3, 4]
        assert group["event_perf_time"][:] == pytest.approx(BOARD_ZERO_PERF + np.arange(5) * BLOCK_US / 1e6)
        assert group["host_perf_time"][:] == pytest.approx(
            BOARD_ZERO_PERF + RECEIVE_LAG + np.arange(5) * BLOCK_US / 1e6)
        # The chain fills this in once it can; until then it says it does not know.
        assert group["board_ni_seconds"].dtype == np.float64
        assert np.isnan(group["board_ni_seconds"][:]).all()
        attrs = group.attrs
        assert attrs["channel_count"] == 8 and attrs["scan_count"] == 2 and attrs["scan_period_us"] == 1_000
        assert list(attrs["channel_names"]) == list(NAMES)
        assert attrs["divider_ratio"] == 1.0
        assert list(attrs["modes"]) == ["volts"] * 8
        assert attrs["volts_formula"] == VOLTS_FORMULA


def test_a_missing_board_value_is_stored_as_minus_one_and_the_event_time_falls_back_to_the_receive(
        make_spool, tmp_path):
    block = IoAnalogBlock(board_address=8, instance=0, channel_count=8, scan_count=2, scan_period_us=1_000,
                          samples=(5,) * 16)
    block.index = round(20.0 * 1e9)
    spool = make_spool()

    snapshot = _spool_blocks(spool, [block])
    path = _publish(tmp_path, snapshot)

    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        assert group["board_time_us"][:].tolist() == [-1]
        assert group["board_boot_id"][:].tolist() == [-1]
        assert group["board_sequence"][:].tolist() == [-1]
        assert group["host_perf_time"][:].tolist() == [20.0]
        assert group["event_perf_time"][:].tolist() == [20.0]
    assert snapshot.first_perf_time == 20.0


def test_a_block_without_a_receive_stamp_is_placed_at_the_handlers_time(make_spool, tmp_path):
    block = IoAnalogBlock(board_address=8, instance=0, channel_count=8, scan_count=2, scan_period_us=1_000,
                          samples=(5,) * 16)
    spool = make_spool()
    spool.append(block, 31.25)
    snapshot = spool.close()
    path = _publish(tmp_path, snapshot)

    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        assert group["host_perf_time"][:].tolist() == [31.25]
        assert group["event_perf_time"][:].tolist() == [31.25]


def test_gap_stays_a_gap(make_spool, tmp_path):
    # A pair the board skipped: sequence 2 is missing, so the board time steps 4,000 us once.
    blocks = [_block(0), _block(1), _block(3, board_us=6_000), _block(4, board_us=8_000)]
    spool = make_spool()

    snapshot = _spool_blocks(spool, blocks)
    path = _publish(tmp_path, snapshot)

    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        assert group["board_time_us"][:].tolist() == [0, 2_000, 6_000, 8_000]
        assert np.diff(group["board_time_us"][:]).tolist() == [2_000, 4_000, 2_000]
        assert np.diff(group["board_sequence"][:]).tolist() == [1, 2, 1]
        # Nothing stands in for the missing pair.
        assert group["samples"].shape == (4, 16)
        assert group["host_perf_time"].shape == (4,)


def test_two_modules_and_two_instances_are_groups_of_one_file(make_spool, tmp_path):
    blocks = [
        _block(0, address=8, instance=0),
        _block(0, address=9, instance=0, channel_count=4, scan_count=1, scan_period_us=500),
        _block(1, address=8, instance=0),
        _block(1, address=8, instance=1, channel_count=2),
    ]
    spool = make_spool()

    snapshot = _spool_blocks(spool, blocks)
    path = _publish(tmp_path, snapshot)

    assert snapshot.rejected_blocks == 0 and snapshot.block_count == 4
    with h5py.File(path, "r") as published:
        assert sorted(published) == ["board_8", "board_9"]
        assert sorted(published["board_8"]) == ["instance_0", "instance_1"]
        assert published["board_8/instance_0/samples"].shape == (2, 16)
        assert published["board_9/instance_0/samples"].shape == (1, 4)
        assert published["board_9/instance_0"].attrs["scan_period_us"] == 500
        assert published["board_8/instance_1/samples"].shape == (1, 4)
        # Names and modes are as long as the stream is wide.
        assert list(published["board_9/instance_0"].attrs["channel_names"]) == list(NAMES[:4])
        assert list(published["board_8/instance_1"].attrs["modes"]) == ["volts", "volts"]


@pytest.mark.parametrize("other", [
    dict(channel_count=4),
    dict(scan_count=1),
    dict(scan_period_us=500),
], ids=["channel_count", "scan_count", "scan_period_us"])
def test_a_new_shape_is_rejected_and_counted(make_spool, tmp_path, other):
    first = _block(0)
    # Samples that fit the other shape, so only the shape is wrong.
    channel_count = other.get("channel_count", 8)
    scan_count = other.get("scan_count", 2)
    differing = _block(1, samples=(7,) * (channel_count * scan_count), **other)
    spool = make_spool()

    snapshot = _spool_blocks(spool, [first, differing, _block(2)])
    path = _publish(tmp_path, snapshot)

    assert snapshot.rejected_blocks == 1
    assert snapshot.block_count == 2
    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        assert group["board_sequence"][:].tolist() == [0, 2]
        assert group["samples"].shape == (2, 16)


@pytest.mark.parametrize("samples", [(1, 2, 3), (), (0,) * 17], ids=["short", "none", "long"])
def test_a_block_whose_samples_do_not_fit_its_shape_is_rejected(make_spool, samples):
    spool = make_spool()

    snapshot = _spool_blocks(spool, [_block(0, samples=samples), _block(1)])

    assert snapshot.rejected_blocks == 1 and snapshot.block_count == 1


@pytest.mark.parametrize("shape", [dict(channel_count=0, samples=()), dict(scan_count=0, samples=())],
                         ids=["no_channels", "no_scans"])
def test_a_block_with_no_samples_in_its_shape_is_rejected(make_spool, shape):
    spool = make_spool()

    snapshot = _spool_blocks(spool, [_block(0, **shape)])

    assert snapshot.rejected_blocks == 1 and snapshot.block_count == 0


def test_something_that_is_not_a_block_is_rejected_and_never_raises(make_spool):
    spool = make_spool()

    spool.append(object(), 10.0)
    spool.append(None, 10.0)
    snapshot = spool.close()

    assert snapshot.rejected_blocks == 2 and snapshot.block_count == 0 and snapshot.error == ""


# --- the window -------------------------------------------------------------------------------

def test_window_trim_keeps_the_blocks_inside_the_session(make_spool, tmp_path):
    # Event times 9.998, 9.999, 10.0, 10.002, ..., 10.5, 11.0, 11.002.
    blocks = [_block(n, board_us=us) for n, us in enumerate(
        (-2_000, -1_000, 0, 2_000, 500_000, 1_000_000, 1_002_000))]
    spool = make_spool()

    snapshot = _spool_blocks(spool, blocks)
    path = _publish(tmp_path, snapshot, start=10.0, end=11.0)

    assert snapshot.block_count == 7
    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        # The ends are in; the blocks before the start and after the end are not.
        assert group["board_time_us"][:].tolist() == [0, 2_000, 500_000, 1_000_000]
        assert group["samples"].shape == (4, 16)
        assert np.isnan(group["board_ni_seconds"][:]).all() and group["board_ni_seconds"].shape == (4,)


def test_a_window_with_none_of_the_blocks_leaves_the_group_empty(make_spool, tmp_path):
    spool = make_spool()

    snapshot = _spool_blocks(spool, [_block(n) for n in range(3)])
    path = _publish(tmp_path, snapshot, start=50.0, end=60.0)

    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        assert group["samples"].shape == (0, 16)
        assert group.attrs["channel_count"] == 8


def test_a_long_capture_is_cut_in_slabs_without_losing_or_reordering_a_block(make_spool, tmp_path, monkeypatch):
    monkeypatch.setattr(recorder_module, "_IO_ANALOG_COPY_ROWS", 1_000)
    blocks = [_block(n) for n in range(5_321)]
    spool = make_spool()

    snapshot = _spool_blocks(spool, blocks)
    # Event time n * 2 ms: the window keeps 1,000 .. 4,500 (inclusive).
    path = _publish(tmp_path, snapshot, start=BOARD_ZERO_PERF + 2.0, end=BOARD_ZERO_PERF + 9.0)

    with h5py.File(path, "r") as published:
        group = published["board_8/instance_0"]
        sequence = group["board_sequence"][:]
        assert sequence.tolist() == list(range(1_000, 4_501))
        assert group["samples"][:, 0].tolist() == [n % 4096 for n in range(1_000, 4_501)]
        assert group["board_ni_seconds"].shape == sequence.shape


# --- the closing ---------------------------------------------------------------------------------

def test_close_writes_what_is_queued_and_a_later_block_is_counted_not_kept(make_spool):
    spool = make_spool(flush_seconds=60)
    for n in range(3):
        spool.append(_block(n), 10.0)

    snapshot = spool.close()
    spool.append(_block(3), 10.0)
    spool.append(_block(4), 10.0)
    again = spool.close()

    assert snapshot.block_count == 3 and snapshot.late_blocks == 0
    assert isinstance(snapshot, IoAnalogSnapshot)
    # Closing again answers the same, with the blocks that came since counted.
    assert again == dataclasses.replace(snapshot, late_blocks=2)
    with h5py.File(again.path, "r") as capture:
        assert capture["board_8/instance_0/board_sequence"][:].tolist() == [0, 1, 2]


def test_blocks_that_come_while_the_writer_finishes_are_counted(make_spool, monkeypatch):
    # close() has stopped taking blocks and is waiting for the writer, which is in its last write.
    entered, release = threading.Event(), threading.Event()
    original = IoAnalogSpool._write_batch

    def stalled(self, batch):
        entered.set()
        release.wait(30)
        original(self, batch)

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", stalled)
    spool = make_spool(flush_seconds=0.01)
    spool.append(_block(0), 10.0)
    assert entered.wait(10), "the writer never took the first block"
    closed = []
    closer = threading.Thread(target=lambda: closed.append(spool.close()), daemon=True)
    try:
        closer.start()
        deadline = time.monotonic() + 10
        while not spool._closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert spool._closed, "close() never stopped the spool taking blocks"
        for n in range(1, 6):
            spool.append(_block(n), 10.0)
    finally:
        release.set()
    closer.join(10)

    (snapshot,) = closed
    assert snapshot.block_count == 1
    assert snapshot.late_blocks == 5
    assert snapshot.overrun_blocks == 0 and snapshot.rejected_blocks == 0


def test_a_spool_that_saw_no_block_makes_no_file(make_spool, tmp_path):
    spool = make_spool()

    snapshot = spool.close()
    path = _publish(tmp_path, snapshot)

    assert snapshot.block_count == 0 and snapshot.error == ""
    assert snapshot.first_perf_time is None and snapshot.last_perf_time is None
    assert not snapshot.path.exists()
    with h5py.File(path, "r") as published:
        assert list(published) == []


def test_the_writer_thread_ends_with_the_spool(make_spool):
    # The spool's own thread: a name is shared by every spool in the process, and one released
    # by another test may not have finished.
    spool = make_spool()
    assert spool._thread.name == "io-analog-spool" and spool._thread.is_alive()

    spool.close()

    assert not spool._thread.is_alive()


def test_a_writer_that_will_not_stop_is_reported_not_waited_for(make_spool, monkeypatch):
    release = threading.Event()
    original = IoAnalogSpool._write_batch

    def stuck(self, batch):
        release.wait(30)
        original(self, batch)

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", stuck)
    monkeypatch.setattr("reachaq.app.model.io_analog_spool._CLOSE_TIMEOUT_SECONDS", 0.2)
    spool = make_spool(flush_seconds=0.01)
    spool.append(_block(0), 10.0)
    time.sleep(0.1)

    try:
        started = time.perf_counter()
        snapshot = spool.close()
        assert time.perf_counter() - started < 5
    finally:
        release.set()
        spool._thread.join(10)

    assert "did not stop" in snapshot.error


# --- the file the session publishes --------------------------------------------------------------

def test_modes_and_the_divider_ratio_are_written_for_every_channel(make_spool, tmp_path):
    spool = make_spool()
    snapshot = _spool_blocks(spool, [_block(0)])

    path = _publish(tmp_path, snapshot, divider_ratio=0.5952, modes=("volts", "fsr"))

    with h5py.File(path, "r") as published:
        attrs = published["board_8/instance_0"].attrs
        assert attrs["divider_ratio"] == 0.5952
        assert list(attrs["modes"]) == ["volts", "fsr"] + ["volts"] * 6
        assert attrs["volts_formula"] == VOLTS_FORMULA


def test_more_modes_than_channels_are_cut_to_the_stream(make_spool, tmp_path):
    spool = make_spool()
    snapshot = _spool_blocks(spool, [_block(0, channel_count=2, scan_count=1, samples=(1, 2))])

    path = _publish(tmp_path, snapshot, modes=("fsr", "volts", "fsr", "fsr"))

    with h5py.File(path, "r") as published:
        assert list(published["board_8/instance_0"].attrs["modes"]) == ["fsr", "volts"]


def test_channels_without_a_name_are_numbered(make_spool, tmp_path):
    spool = make_spool()
    snapshot = _spool_blocks(spool, [_block(0)])

    path = _publish(tmp_path, snapshot, channel_names=("a", "b", "c"))

    with h5py.File(path, "r") as published:
        assert list(published["board_8/instance_0"].attrs["channel_names"]) == [
            "a", "b", "c", "channel_3", "channel_4", "channel_5", "channel_6", "channel_7"]


def test_the_mapper_argument_is_accepted_and_the_ni_seconds_stay_unknown(make_spool, tmp_path):
    spool = make_spool()
    snapshot = _spool_blocks(spool, [_block(0), _block(1)])
    path = tmp_path / "io_analog.h5"

    SessionDataRecorder._write_io_analog(
        path, snapshot, 0.0, 1e9, mapper=None, divider_ratio=1.0, modes=(), channel_names=NAMES)

    with h5py.File(path, "r") as published:
        assert np.isnan(published["board_8/instance_0/board_ni_seconds"][:]).all()
