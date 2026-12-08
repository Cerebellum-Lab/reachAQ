"""Whether the NI-DAQ input stream's sample clock is running, for an output that runs on it.

A board-triggered laser pulse (hardware_stim3) is clocked by the input
stream's sample clock. When the stream ends, that clock stops, and the output
stays on whatever sample it had reached. The laser may run in a process of its
own, and neither the GUI nor the application's process may be what tells it,
so the state is in shared memory which the stream's worker stamps itself and
the laser controller looks at itself:

- the monitor begins a generation for each stream it starts;
- the worker stamps it once its tasks run and after every read, and marks it
  ended before it does anything else about a failure;
- the monitor marks it ended as it asks the worker to stop, and when it finds
  the worker gone.

A stream that stalls without an error is found by its stamps: the clock reads
as lost once the last is older than STALLED_AFTER_S. Plain shared doubles and
no lock: a worker killed while it held one would hold every reader too.
perf_counter is one clock for every process on Linux and on Windows.
"""

from __future__ import annotations

import time
from typing import Optional

from reachaq.core.multiproc import get_nidaq_mp_ctx

#: How old the worker's last stamp may be. A read is one display frame's
#: samples, some 17 ms, and a missing clock fails it only after 1 s
#: (NidaqSignalStreamController.read_chunk). Longer than the pauses a loaded
#: machine gives a process, as a false alarm costs a trial.
STALLED_AFTER_S = 0.5
#: The same for a stream whose reads are long, in reads.
_STALLED_AFTER_READS = 5.0

#: Why a stream ended, as mark_ended() is told.
STOPPED = 1
FAILED = 2
DIED = 3
_WHY = {
    STOPPED: "was stopped or restarted",
    FAILED: "failed",
    DIED: "lost its worker process",
}

#: Generations kept apart, so that a worker its monitor has let go of stamps
#: its own and not the one that replaced it.
_SLOTS = 8
_LAST_READ, _ENDED, _STALLED_AFTER = range(3)
_FIELDS = 3


class NidaqStreamClockStamps:
    """One worker's hold on the clock: what it stamps its own generation with."""

    def __init__(self, clock: "NidaqStreamClock", generation: int):
        self.clock = clock
        self.generation = generation

    def read(self) -> None:
        self.clock.mark_read(self.generation)

    def failed(self) -> None:
        self.clock.mark_ended(self.generation, FAILED)


class NidaqStreamClock:
    """The input stream's sample clock, as its worker last reported it."""

    def __init__(self, mp_ctx=None):
        ctx = get_nidaq_mp_ctx() if mp_ctx is None else mp_ctx
        self._current = ctx.RawValue("d", 0.0)
        self._slots = ctx.RawArray("d", _SLOTS * _FIELDS)

    @staticmethod
    def _slot(generation: int) -> int:
        return (int(generation) % _SLOTS) * _FIELDS

    # The monitor and its worker --------------------------------------------------

    def begin(self, read_seconds: float = 0.0) -> int:
        """A new stream, whose reads take `read_seconds`; its generation.

        It is not running until its worker's first mark_read().
        """
        previous = int(self._current.value)
        if previous:
            self.mark_ended(previous, STOPPED)
        generation = previous + 1
        slot = self._slot(generation)
        self._slots[slot + _LAST_READ] = 0.0
        self._slots[slot + _ENDED] = 0.0
        self._slots[slot + _STALLED_AFTER] = max(
            STALLED_AFTER_S, _STALLED_AFTER_READS * float(read_seconds))
        self._current.value = float(generation)
        return generation

    def mark_read(self, generation: int) -> None:
        """The worker's tasks run, and it has just read from them."""
        self._slots[self._slot(generation) + _LAST_READ] = time.perf_counter()

    def mark_ended(self, generation: int, why: int) -> None:
        """The stream has ended or is about to; the first reason given stands."""
        slot = self._slot(generation) + _ENDED
        if not self._slots[slot]:
            self._slots[slot] = float(why)

    # The laser -------------------------------------------------------------------

    def running(self) -> Optional[int]:
        """The generation whose clock runs now, or None."""
        generation = int(self._current.value)
        return generation if generation and not self.lost(generation) else None

    def lost(self, generation: int) -> str:
        """Why `generation`'s clock no longer runs, or "" while it does."""
        if int(self._current.value) != int(generation):
            return f"the NI-DAQ input stream {_WHY[STOPPED]}"
        slot = self._slot(generation)
        ended = int(self._slots[slot + _ENDED])
        if ended:
            return f"the NI-DAQ input stream {_WHY.get(ended, _WHY[FAILED])}"
        last_read = self._slots[slot + _LAST_READ]
        if not last_read:
            return "the NI-DAQ input stream has not started yet"
        silent = time.perf_counter() - last_read
        if silent > self._slots[slot + _STALLED_AFTER]:
            return f"the NI-DAQ input stream has delivered no samples for {silent:.1f} s"
        return ""

    def refusal(self) -> str:
        """Why nothing can run on the stream's clock now, or ""."""
        generation = int(self._current.value)
        if not generation:
            return "the NI-DAQ input stream has not been started"
        return self.lost(generation)
