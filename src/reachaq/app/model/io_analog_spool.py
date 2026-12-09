"""Spooling of an IO module's analog blocks to HDF5 without stalling the CAN reader.

A module streams 500 ANALOG_BLOCKs a second from boot. They arrive on the MessageHandler thread, which
delivers every decoded message and must not wait for a disk, so ``IoAnalogSpool.append`` only queues. A writer thread of the spool's
own drains the queue into a capture file every half second. The spool's lock guards the queue and
the counters and is never held across a disk call, so a stalled disk costs the oldest queued blocks,
counted, and not the reader. The recorder's lock is not taken here at all.

The capture file keeps one group per board and instance, ``board_{address}/instance_{instance}``, in
arrival order and in what the board sent: raw 12-bit counts, scan-major, with the board's clock.
Nothing is padded or interpolated. A pair the board skipped is a missing row and a step in
``board_time_us``. ``SessionDataRecorder._write_io_analog`` cuts the capture to the session and
publishes ``streams/io_analog.h5`` from it.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from reachaq.core.hdf5_inheritance import mark_close_on_exec

logger = logging.getLogger(__name__)

#: How long ``close`` waits for the writer. The NI-DAQ recorder thread is given the same.
_CLOSE_TIMEOUT_SECONDS = 10.0

#: Rows per HDF5 chunk. A row is one block: 32 B of samples and 40 B of times.
_CHUNK_ROWS = 1024

#: The per-block columns of a group besides ``samples``, in the order a queued block holds them.
#: A missing board value is -1, as in the pressure ring, so every dataset is numeric.
CAPTURE_COLUMNS = (
    ("board_time_us", np.int64),
    ("board_boot_id", np.int64),
    ("board_sequence", np.int64),
    ("host_perf_time", np.float64),
    ("event_perf_time", np.float64),
)

#: What a group's blocks all share, kept as attributes of the group.
SHAPE_ATTRIBUTES = ("channel_count", "scan_count", "scan_period_us")


@dataclass(frozen=True)
class IoAnalogSnapshot:
    """What a closed spool kept. ``error`` is empty unless the capture can no longer be trusted.

    ``block_count`` is the blocks in the capture file. ``rejected_blocks`` is those that did not fit
    the shape their group began with, or were not a block at all. ``overrun_blocks`` is the oldest
    queued blocks given up because the writer fell behind. ``late_blocks`` is those handed to the
    spool after ``close`` stopped it taking any, which the reader still delivers while the writer
    finishes and after: counted, not kept. ``first_perf_time`` and ``last_perf_time`` bound the
    event times of the blocks kept.
    """

    path: Path
    block_count: int
    rejected_blocks: int
    overrun_blocks: int
    first_perf_time: Optional[float]
    last_perf_time: Optional[float]
    error: str = ""
    late_blocks: int = 0


def _number(value, fallback):
    """`value` as an int, or `fallback` when the board did not give one."""
    if value is None or isinstance(value, bool):
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback


def _finite(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class IoAnalogSpool:
    """Queue ANALOG_BLOCKs on the MessageHandler thread; write them to ``path`` on a thread of its own.

    The file is made by the writer when the first block reaches it, so a spool that is opened and
    sees nothing leaves nothing on disk. ``close`` ends the writer after a last drain and says what
    was kept; it can be called again and keeps the same blocks, with those that came since counted
    as ``late_blocks`` (so that count is the one thing two answers can differ in).
    """

    def __init__(self, path: Path, *, flush_seconds: float = 0.5, max_queued_blocks: int = 30_000):
        self._path = Path(path)
        self._flush_seconds = float(flush_seconds)
        self._max_queued = max(1, int(max_queued_blocks))
        # Guards everything below up to the writer's own state. Held for a few instructions only.
        self._lock = threading.Lock()
        self._queue = deque()
        self._shapes = {}
        self._rejected = 0
        self._overrun = 0
        self._late = 0
        self._written = 0
        self._first = None
        self._last = None
        self._error = ""
        self._failed = False
        self._closed = False
        # The writer's alone.
        self._file = None
        self._closing = threading.Event()
        self._close_lock = threading.Lock()
        self._writer_ended = False
        self._thread = threading.Thread(target=self._run, name="io-analog-spool", daemon=True)
        self._thread.start()

    @property
    def queued_blocks(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def error(self) -> str:
        """Why the spool stopped keeping blocks, or empty while it has not."""
        with self._lock:
            return self._error

    def append(self, block, perf_time: float) -> None:
        """Queue one block. No disk, O(1), and it never raises: what cannot be a block is counted.

        `perf_time` is when the host handled the block, and stands in for the Source's own receive
        stamp when it has none.
        """
        try:
            item = self._item(block, perf_time)
        except Exception:
            item = None
        with self._lock:
            if self._closed:
                self._late += 1
                return
            if self._failed:
                return
            if item is None:
                self._rejected += 1
                return
            if self._shapes.setdefault(item[0], item[1]) != item[1]:
                self._rejected += 1
                return
            if len(self._queue) >= self._max_queued:
                self._queue.popleft()
                self._overrun += 1
            self._queue.append(item)

    @staticmethod
    def _item(block, perf_time):
        """(group key, shape, the CAPTURE_COLUMNS values, samples) of a block, or None if it is no block."""
        channel_count = int(block.channel_count)
        scan_count = int(block.scan_count)
        samples = block.samples
        if channel_count <= 0 or scan_count <= 0 or len(samples) != channel_count * scan_count:
            return None
        host_index = getattr(block, "index", None)
        host_perf = (
            host_index / 1e9 if isinstance(host_index, int) and host_index > 0 else float(perf_time)
        )
        event_perf = _finite(getattr(block, "event_perf_time", None))
        return (
            (int(block.board_address), int(block.instance)),
            (channel_count, scan_count, int(block.scan_period_us)),
            _number(getattr(block, "board_time_us", None), -1),
            _number(getattr(block, "board_boot_id", None), -1),
            _number(getattr(block, "board_sequence", None), -1),
            host_perf,
            host_perf if event_perf is None else event_perf,
            samples,
        )

    def close(self) -> IoAnalogSnapshot:
        """Stop taking blocks, write those queued, and say what the spool kept. A block handed over
        from here on is counted, in this snapshot and in the next call's."""
        with self._close_lock:
            if not self._writer_ended:
                with self._lock:
                    self._closed = True
                self._closing.set()
                self._thread.join(_CLOSE_TIMEOUT_SECONDS)
                if self._thread.is_alive():
                    self._fail(RuntimeError(
                        f"the analog writer did not stop within {_CLOSE_TIMEOUT_SECONDS:g} seconds"))
                self._writer_ended = True
            with self._lock:
                return IoAnalogSnapshot(
                    path=self._path,
                    block_count=self._written,
                    rejected_blocks=self._rejected,
                    overrun_blocks=self._overrun,
                    first_perf_time=self._first,
                    last_perf_time=self._last,
                    error=self._error,
                    late_blocks=self._late,
                )

    def _run(self) -> None:
        try:
            while True:
                closing = self._closing.wait(self._flush_seconds)
                self._drain()
                if closing or self._failed:
                    break
        finally:
            self._close_file()

    def _drain(self) -> None:
        with self._lock:
            batch, self._queue = self._queue, deque()
        if not batch or self._failed:
            return
        try:
            self._write_batch(batch)
        except Exception as error:
            self._fail(error)
            return
        events = [item[6] for item in batch]
        with self._lock:
            self._written += len(batch)
            low, high = min(events), max(events)
            self._first = low if self._first is None else min(self._first, low)
            self._last = high if self._last is None else max(self._last, high)

    def _fail(self, error: Exception) -> None:
        """Keep the first error, and give up the queue: the capture can no longer be trusted."""
        message = f"{type(error).__name__}: {error}"
        with self._lock:
            self._error = self._error or message
            self._failed = True
            self._queue.clear()
        logger.error(
            "The IO module analog spool failed and keeps no more blocks: %s", message, exc_info=error)

    def _write_batch(self, batch) -> None:
        """Append a drained batch to its groups. Called on the writer thread, with no lock held."""
        if self._file is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._file = h5py.File(self._path, "w")
            # Open for the whole recording, in the process where NI-DAQmx's CEIP client starts
            # processes, as the NI spool is (hdf5_inheritance says why).
            mark_close_on_exec(self._file)
        by_group = {}
        for item in batch:
            by_group.setdefault(item[0], []).append(item)
        for (address, instance), items in by_group.items():
            group = self._file.require_group(f"board_{address}/instance_{instance}")
            if "samples" not in group:
                self._create_group(group, items[0][1])
            start = group["board_time_us"].shape[0]
            end = start + len(items)
            self._extend(group["samples"], start, end, np.array([item[7] for item in items], dtype=np.uint16))
            for position, (name, dtype) in enumerate(CAPTURE_COLUMNS):
                self._extend(
                    group[name], start, end,
                    np.array([item[2 + position] for item in items], dtype=dtype))
        self._file.flush()

    @staticmethod
    def _create_group(group, shape) -> None:
        for name, value in zip(SHAPE_ATTRIBUTES, shape):
            group.attrs[name] = value
        width = shape[0] * shape[1]
        group.create_dataset(
            "samples", shape=(0, width), maxshape=(None, width), dtype=np.uint16,
            chunks=(_CHUNK_ROWS, width))
        for name, dtype in CAPTURE_COLUMNS:
            group.create_dataset(
                name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(_CHUNK_ROWS,))

    @staticmethod
    def _extend(dataset, start, end, values) -> None:
        dataset.resize(end, axis=0)
        dataset[start:end] = values

    def _close_file(self) -> None:
        output, self._file = self._file, None
        if output is None:
            return
        try:
            output.flush()
            output.close()
        except Exception as error:
            self._fail(error)
