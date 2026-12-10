from __future__ import annotations

import dataclasses
import math
import time
from typing import Optional, Tuple

import numpy as np

from reachaq.core import NidaqSignalStreamConfiguration
from reachaq.core.multiproc import get_nidaq_mp_ctx
from reachaq.device import NidaqSignalSampleBlock


#: How long current_end_sample_index waits for a write to end. One takes microseconds;
#: the rest is for a writer that loses the processor in the middle of it.
_END_READ_TIMEOUT_S = 0.1


@dataclasses.dataclass(frozen=True)
class SharedSampleRead:
    start_sample_index: int
    end_sample_index: int
    sample_rate_hz: float
    epoch: int
    generation: int
    source_perf_time: float
    source_wall_time: float
    epoch_start_sample_index: int
    epoch_start_perf_time: float
    epoch_start_wall_time: float
    overrun_samples: int
    gap_count: int
    source_raw_time: float = math.nan
    source_start_sample_index: int = -1
    """The first sample index of the newest block (one NI read), whose stamps these are;
    -1 when unknown."""

    @property
    def sample_count(self) -> int:
        return self.end_sample_index - self.start_sample_index

    def perf_times(self, sample_indices: np.ndarray) -> np.ndarray:
        return self.epoch_start_perf_time + (
            np.asarray(sample_indices, dtype=np.float64)
            - self.epoch_start_sample_index
        ) / self.sample_rate_hz

    def wall_times(self, sample_indices: np.ndarray) -> np.ndarray:
        return self.epoch_start_wall_time + (
            np.asarray(sample_indices, dtype=np.float64)
            - self.epoch_start_sample_index
        ) / self.sample_rate_hz


class SharedNidaqSampleRing:
    """Single-producer, multi-reader ring for raw NI-DAQ sample blocks.

    The NI worker is the only writer. Readers use the sequence counter as a
    seqlock: an odd value means a write is in progress, and a changed value
    means their snapshot must be retried. Sample indices are absolute within a
    worker run, so timestamps never depend on queue delivery cadence.
    """

    def __init__(
        self,
        configuration: NidaqSignalStreamConfiguration,
        *,
        mp_ctx=None,
        capacity: Optional[int] = None,
    ):
        self._mp_ctx = get_nidaq_mp_ctx() if mp_ctx is None else mp_ctx
        self.channel_names: Tuple[str, ...] = tuple(
            channel.name for channel in configuration.channels
        )
        self.sample_rate_hz = float(configuration.sample_rate_hz)
        minimum_capacity = max(
            configuration.read_chunk_size * 4,
            int(np.ceil(
                configuration.sample_rate_hz * configuration.rolling_window_seconds,
            )),
        )
        self.capacity = max(1, minimum_capacity if capacity is None else int(capacity))
        self.channel_count = max(1, len(self.channel_names))
        self._raw_values = self._mp_ctx.RawArray(
            "f", self.channel_count * self.capacity,
        )
        self._write_sequence = self._mp_ctx.RawValue("Q", 0)
        self._epoch = self._mp_ctx.RawValue("Q", 0)
        self._generation = self._mp_ctx.RawValue("Q", 0)
        self._end_sample_index = self._mp_ctx.RawValue("q", 0)
        self._valid_sample_count = self._mp_ctx.RawValue("Q", 0)
        self._source_perf_time = self._mp_ctx.RawValue("d", 0.0)
        self._source_wall_time = self._mp_ctx.RawValue("d", 0.0)
        self._source_raw_time = self._mp_ctx.RawValue("d", math.nan)
        self._source_start_sample_index = self._mp_ctx.RawValue("q", -1)
        self._epoch_start_sample_index = self._mp_ctx.RawValue("q", 0)
        self._epoch_start_perf_time = self._mp_ctx.RawValue("d", 0.0)
        self._epoch_start_wall_time = self._mp_ctx.RawValue("d", 0.0)
        self._gap_count = self._mp_ctx.RawValue("Q", 0)
        self._values_view = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_values_view"] = None
        return state

    @property
    def values(self) -> np.ndarray:
        if self._values_view is None:
            self._values_view = np.frombuffer(self._raw_values, dtype=np.float32).reshape(
                self.channel_count, self.capacity,
            )
        return self._values_view

    @property
    def signature(self) -> Tuple[Tuple[str, ...], float, int]:
        return self.channel_names, self.sample_rate_hz, self.capacity

    @property
    def generation(self) -> int:
        return int(self._generation.value)

    @property
    def gap_count(self) -> int:
        return int(self._gap_count.value)

    def reset(self) -> None:
        """Empty the ring for the next stream, readable whatever the last writer left.

        No writer may be running. One killed inside write_block leaves the
        sequence odd, so it is made odd here and even at the end, not stepped
        twice: that would keep every later stream unreadable.
        """
        sequence = int(self._write_sequence.value) | 1
        self._write_sequence.value = sequence
        self._end_sample_index.value = 0
        self._valid_sample_count.value = 0
        self._source_perf_time.value = 0.0
        self._source_wall_time.value = 0.0
        self._source_raw_time.value = math.nan
        self._source_start_sample_index.value = -1
        self._epoch_start_sample_index.value = 0
        self._epoch_start_perf_time.value = 0.0
        self._epoch_start_wall_time.value = 0.0
        self._gap_count.value = 0
        self._epoch.value += 1
        self._generation.value = 0
        self._write_sequence.value = sequence + 1

    def write_block(self, block: NidaqSignalSampleBlock) -> None:
        if not math.isclose(float(block.sample_rate_hz), self.sample_rate_hz):
            raise ValueError(
                f"sample block rate {block.sample_rate_hz:g} does not match "
                f"shared ring rate {self.sample_rate_hz:g}"
            )
        count = block.sample_count
        if count <= 0:
            return
        source_offset = max(0, count - self.capacity)
        write_count = count - source_offset
        start_sample_index = int(block.sample_index) + source_offset
        sources = tuple(
            np.asarray(block.values.get(channel_name, ()), dtype=np.float32).reshape(-1)
            for channel_name in self.channel_names
        )

        self._write_sequence.value += 1
        try:
            previous_valid = int(self._valid_sample_count.value)
            previous_end = int(self._end_sample_index.value)
            if previous_valid and int(block.sample_index) != previous_end:
                self._gap_count.value += 1
                previous_valid = 0
                self._epoch.value += 1
                self._set_epoch_anchor(block)
            elif previous_valid == 0:
                self._set_epoch_anchor(block)

            position = start_sample_index % self.capacity
            first_count = min(write_count, self.capacity - position)
            target = self.values
            for channel_index, source in enumerate(sources):
                available = max(0, min(write_count, source.size - source_offset))
                if available:
                    first_available = min(available, first_count)
                    target[channel_index, position:position + first_available] = source[
                        source_offset:source_offset + first_available
                    ]
                    if available > first_available:
                        target[channel_index, :available - first_available] = source[
                            source_offset + first_available:source_offset + available
                        ]
                if available < write_count:
                    missing_start = (position + available) % self.capacity
                    missing_count = write_count - available
                    missing_first = min(missing_count, self.capacity - missing_start)
                    target[
                        channel_index,
                        missing_start:missing_start + missing_first,
                    ] = np.nan
                    if missing_count > missing_first:
                        target[channel_index, :missing_count - missing_first] = np.nan

            self._end_sample_index.value = start_sample_index + write_count
            self._valid_sample_count.value = min(
                self.capacity,
                write_count if previous_valid == 0 else previous_valid + write_count,
            )
            self._source_perf_time.value = float(block.perf_time)
            self._source_wall_time.value = float(block.wall_time)
            self._source_raw_time.value = float(getattr(block, "raw_time", math.nan))
            self._source_start_sample_index.value = int(block.sample_index)
            self._generation.value += 1
        except BaseException:
            self._valid_sample_count.value = 0
            raise
        finally:
            self._write_sequence.value += 1

    def copy_since(
        self,
        last_sample_index: Optional[int],
        destination: np.ndarray,
    ) -> Optional[SharedSampleRead]:
        """Copy every unread sample, returning None during a concurrent write."""
        sequence_before = int(self._write_sequence.value)
        if sequence_before & 1:
            return None
        end_sample_index = int(self._end_sample_index.value)
        valid_count = int(self._valid_sample_count.value)
        oldest_sample_index = end_sample_index - valid_count
        requested = oldest_sample_index if last_sample_index is None else int(last_sample_index)
        overrun_samples = max(0, oldest_sample_index - requested)
        start_sample_index = max(oldest_sample_index, min(requested, end_sample_index))
        count = end_sample_index - start_sample_index
        if destination.ndim != 2 or destination.shape[0] < len(self.channel_names):
            raise ValueError("destination does not have enough NI-DAQ channel rows")
        if destination.shape[1] < count:
            raise ValueError(f"destination holds {destination.shape[1]} samples; {count} required")

        position = start_sample_index % self.capacity
        first_count = min(count, self.capacity - position)
        if count:
            destination[:len(self.channel_names), :first_count] = self.values[
                :len(self.channel_names), position:position + first_count
            ]
            if count > first_count:
                destination[:len(self.channel_names), first_count:count] = self.values[
                    :len(self.channel_names), :count - first_count
                ]
        generation = int(self._generation.value)
        epoch = int(self._epoch.value)
        source_perf_time = float(self._source_perf_time.value)
        source_wall_time = float(self._source_wall_time.value)
        source_raw_time = float(self._source_raw_time.value)
        source_start_sample_index = int(self._source_start_sample_index.value)
        epoch_start_sample_index = int(self._epoch_start_sample_index.value)
        epoch_start_perf_time = float(self._epoch_start_perf_time.value)
        epoch_start_wall_time = float(self._epoch_start_wall_time.value)
        gap_count = int(self._gap_count.value)
        sequence_after = int(self._write_sequence.value)
        if sequence_before != sequence_after or sequence_after & 1:
            return None
        return SharedSampleRead(
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
            sample_rate_hz=self.sample_rate_hz,
            epoch=epoch,
            generation=generation,
            source_perf_time=source_perf_time,
            source_wall_time=source_wall_time,
            epoch_start_sample_index=epoch_start_sample_index,
            epoch_start_perf_time=epoch_start_perf_time,
            epoch_start_wall_time=epoch_start_wall_time,
            overrun_samples=overrun_samples,
            gap_count=gap_count,
            source_raw_time=source_raw_time,
            source_start_sample_index=source_start_sample_index,
        )

    def current_end_sample_index(self) -> Optional[int]:
        """The index after the newest sample, or None if no write ended in time to read it.

        None means the writer was killed or stopped inside a write, and lasts
        until reset().
        """
        deadline = time.monotonic() + _END_READ_TIMEOUT_S
        while True:
            sequence_before = int(self._write_sequence.value)
            if not sequence_before & 1:
                end_sample_index = int(self._end_sample_index.value)
                if sequence_before == int(self._write_sequence.value):
                    return end_sample_index
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.0001)

    def _set_epoch_anchor(self, block: NidaqSignalSampleBlock) -> None:
        sample_index = int(block.sample_index)
        count = block.sample_count
        if block.epoch_perf_time is not None and block.epoch_wall_time is not None:
            anchor_sample_index = 0
            anchor_perf_time = float(block.epoch_perf_time)
            anchor_wall_time = float(block.epoch_wall_time)
        else:
            # Compatibility fallback for producers that predate the explicit
            # task-start anchor. It is used once per epoch, never once per block.
            anchor_sample_index = sample_index
            newest_offset = max(0, count - 1) / self.sample_rate_hz
            anchor_perf_time = float(block.perf_time) - newest_offset
            anchor_wall_time = float(block.wall_time) - newest_offset
        self._epoch_start_sample_index.value = anchor_sample_index
        self._epoch_start_perf_time.value = anchor_perf_time
        self._epoch_start_wall_time.value = anchor_wall_time
