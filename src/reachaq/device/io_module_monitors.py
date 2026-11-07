"""What the host works out about an IO module from its frames, beyond what one frame says.

``PulseTracker`` follows each TTL pulse from its start to its end. ``AnalogStreamMonitor``
finds the analog stream stopped, by the board's flag or by silence in board time.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from typing import Dict, List, Optional, Tuple

from .device_interface import IoPulseStatus
from .io_module_protocol import ZEPHYR_ERRNO, IoChannelMap

logger = logging.getLogger(__name__)

#: How far past a pulse's end, in board time, a sampled read must be before a pin read low says
#: anything about the pulse having ended. Its own COMPLETED is queued within microseconds of the
#: edge but can be held behind higher-priority frames, and the edge can be late.
_INFERENCE_MARGIN_US = 5_000

#: How much board time with no sample block, while other frames come, is taken as the analog
#: stream having stopped. Blocks come every 2 ms, so this is 125 of them missing.
_ANALOG_SILENCE_US = 250_000
#: The reasons of a stop the host found by silence. The board gave none.
_REASON_SILENT = "unknown"
_REASON_NEVER_STARTED = "never_started"


@dataclasses.dataclass(frozen=True)
class AnalogStop:
    """One stop of the analog stream, as the host found it.

    ``detected_by`` is "flag" when the board said so in its last ``ANALOG_BLOCK`` (``reason_code``
    and ``reason`` are then the board's), or "silence" when the host found the blocks gone. The
    board gave no reason then: ``reason_code`` is 0 and ``reason`` is "unknown", or "never_started"
    when no block came at all in the boot. ``board_us`` is the board time of the frame that showed
    the stop and ``host_perf`` the host time (``perf_counter`` seconds) that frame arrived.
    ``resumed_board_us`` is the board time of the block that showed a stop found by silence to have
    been a gap, and None for one that stands: a recording treats the first as a gap in its data.
    """

    boot_id: int
    board_us: int
    reason_code: int
    reason: str
    detected_by: str
    host_perf: Optional[float] = None
    resumed_board_us: Optional[int] = None


class AnalogStreamMonitor:
    """Tells a stopped analog stream from a running one: by its flag, or by silence in board time.

    The board streams ``ANALOG_BLOCK`` from boot, 500 a second, and stops the stream itself on
    an error, for good until it resets. It then sends one last block with a flag and the reason,
    but that frame is best-effort and a full TX queue drops it. So the flag is the early notice
    with the reason, and silence is the rule: a stream is stopped once ``silence_us`` of board
    time has passed since its last block, on the evidence of any other frame from the board.

    Silence is judged in board time, from the trailers, never in host time. A reader that
    stalls delivers its frames late but in board order, so the gap it leaves between a block
    and the frame after it is the board's own. The state is:

    - ``waiting``: no block yet in this boot. The window opens with the first other frame.
    - ``running``: a block has come, and the last is less than ``silence_us`` behind.
    - ``stopped``: a stop is held. A flagged one stays until the board resets. One found by silence
      stays until then, or until a block of the same boot comes: the board does not restart a
      stopped stream, so that block shows the silence was a gap, and the state is running again.

    One stop is held at a time. A new boot clears the state, and ``stops`` keeps them all. The
    reader thread feeds it and other threads read, so it is under one lock.
    """

    def __init__(self, *, silence_us: int = _ANALOG_SILENCE_US, board_address: int = 0):
        self._silence_us = silence_us
        #: The address on what it logs.
        self._board_address = board_address
        self._lock = threading.Lock()
        self._stops: List[AnalogStop] = []
        self._boot_id: Optional[int] = None
        self._state = "waiting"
        #: Board time of the first frame seen of this boot, and of the last block.
        self._first_us: Optional[int] = None
        self._last_block_us: Optional[int] = None
        self._block_after_flag_logged = False

    @property
    def status(self) -> Tuple[str, Optional[str]]:
        """The state and why the stream is stopped (None while it is not), at one moment: a stop can
        clear, so a reader that wants both must not read them apart."""
        with self._lock:
            return self._state, self._stops[-1].reason if self._state == "stopped" else None

    @property
    def state(self) -> str:
        return self.status[0]

    @property
    def stop_reason(self) -> Optional[str]:
        """Why the stream is stopped, or None while it is not."""
        return self.status[1]

    @property
    def stops(self) -> Tuple[AnalogStop, ...]:
        """Every stop found, oldest first, across boots."""
        with self._lock:
            return tuple(self._stops)

    def on_block(self, boot_id: int, board_us: int) -> None:
        """A block of samples came, stamped ``board_us`` (the time of its first scan). After a stop
        found by silence it shows that was a gap. After a flagged one it is not what the board said
        would happen, which is logged once a boot, and the stop holds."""
        with self._lock:
            self._enter_boot(boot_id)
            if self._state != "stopped":
                self._state = "running"
                self._last_block_us = board_us
                return
            stop = self._stops[-1]
            if stop.detected_by == "silence":
                self._stops[-1] = dataclasses.replace(stop, resumed_board_us=board_us)
                self._state = "running"
                self._last_block_us = board_us
            elif self._block_after_flag_logged:
                return
            else:
                self._block_after_flag_logged = True
        if stop.detected_by == "silence":
            logger.warning(
                "IO module %d: analog blocks are coming again at board time %d us, so the stop found by silence "
                "at %d us was a gap of at least %d us in the stream", self._board_address, board_us, stop.board_us,
                board_us - stop.board_us,
            )
        else:
            logger.warning(
                "IO module %d: an analog block came at board time %d us, after the board said at %d us that its "
                "stream had stopped (%s) until it resets. The stop holds", self._board_address, board_us,
                stop.board_us, stop.reason,
            )

    def on_stopped_flag(self, boot_id: int, board_us: int, reason_code: int, reason: str, *,
                        host_perf: Optional[float] = None) -> Optional[AnalogStop]:
        """The board's stopped frame came. Returns the stop it makes, or None if one is held already."""
        with self._lock:
            self._enter_boot(boot_id)
            if self._state == "stopped":
                return None
            return self._stop(AnalogStop(boot_id, board_us, reason_code, reason, "flag", host_perf))

    def on_other_frame(self, boot_id: int, board_us: int, *,
                       host_perf: Optional[float] = None) -> Optional[AnalogStop]:
        """Any other frame from the board, stamped ``board_us``. Returns the stop it shows by silence, if any.

        Before the first block the window runs from the first frame of the boot.
        """
        with self._lock:
            self._enter_boot(boot_id)
            if self._state == "stopped":
                return None
            if self._state == "running":
                silent_us, reason = board_us - self._last_block_us, _REASON_SILENT
            elif self._first_us is None:
                self._first_us = board_us
                return None
            else:
                silent_us, reason = board_us - self._first_us, _REASON_NEVER_STARTED
            if silent_us < self._silence_us:
                return None
            return self._stop(AnalogStop(boot_id, board_us, 0, reason, "silence", host_perf))

    def on_new_boot(self, boot_id: int) -> None:
        """The board has reset to ``boot_id``: its stream starts again, and the stops it had are kept."""
        with self._lock:
            self._begin_boot(boot_id)

    def _enter_boot(self, boot_id: int) -> None:
        """A frame of another boot ends this one even if nobody said so: board time starts again at 0."""
        if boot_id != self._boot_id:
            self._begin_boot(boot_id)

    def _begin_boot(self, boot_id: int) -> None:
        self._boot_id = boot_id
        self._state = "waiting"
        self._first_us = None
        self._last_block_us = None
        self._block_after_flag_logged = False

    def _stop(self, stop: AnalogStop) -> AnalogStop:
        self._state = "stopped"
        self._stops.append(stop)
        return stop


@dataclasses.dataclass
class _Pulse:
    """One pulse as far as its statuses have said. It ends when it has both edges."""

    uuid: int
    gpio_idx: int
    duration_us: int
    boot_id: Optional[int] = None
    asserted: bool = False
    asserted_us: Optional[int] = None
    completed: bool = False
    completed_us: Optional[int] = None
    #: Board time of a sampled read past its end that found the pin low, with none since to say otherwise.
    low_read_us: Optional[int] = None


class PulseTracker:
    """Follows each TTL pulse from its start to its end, by (uuid, gpio_idx) rather than arrival order.

    The board sends ASSERTED when the pulse starts and COMPLETED when it ends, each stamped with
    the time of its edge, but they do not always arrive in that order: for a pulse of a few
    hundred microseconds COMPLETED is queued from the timer interrupt before the thread that
    sends ASSERTED has run. So each status is matched to its pulse by key, and the pulse's width
    is the difference of the two stamps, whichever came first.

    The statuses reach ``on_status`` with their board time on them. A COMPLETED that never
    arrives is found by ``on_sampled_state``, and a reset ends every pulse in ``on_reset``. The
    reader thread calls all of these and others read, so everything is under one lock. What it
    holds is bounded by the uuids (255) times the outputs.
    """

    def __init__(self, channel_map: IoChannelMap, *, board_address: int = 0):
        self._channel_map = channel_map
        #: The address on the statuses the tracker makes itself.
        self._board_address = board_address
        self._lock = threading.Lock()
        self._open: Dict[Tuple[int, int], _Pulse] = {}
        #: Pulses that have ended, by key, with their width in us (None when it is not known).
        #: Kept so that an ACK read after its pulse ended does not open the pulse again. A key
        #: is dropped when a new pulse of it starts.
        self._closed: Dict[Tuple[int, int], Optional[int]] = {}
        #: The start stamp of each pulse whose end was inferred, so that a late COMPLETED gives its width.
        self._inferred_from: Dict[Tuple[int, int], int] = {}

    @property
    def in_flight(self) -> Tuple[Tuple[int, int], ...]:
        """The (uuid, gpio_idx) of every pulse that has started and not ended, in the order first seen."""
        with self._lock:
            return tuple(key for key, pulse in self._open.items() if not pulse.completed)

    def width_us(self, uuid: int, gpio_idx: int) -> Optional[int]:
        """How long the pulse of ``uuid`` on ``gpio_idx`` held the line high, from the board's stamps.

        The COMPLETED edge minus the ASSERTED edge. None while the pulse is running, when a
        stamp is missing, and for a pulse whose end was inferred and whose COMPLETED has not come since.
        """
        with self._lock:
            return self._closed.get((int(uuid), int(gpio_idx)))

    def forget(self, uuid: int, gpio_idx: int) -> None:
        """The key's uuid is about to be used again. Its request table gave it out because it is not
        in flight, so what is remembered of it belongs to an earlier use, and would make ``started``
        take this use for one that has ended. A pulse with no end yet is left: nothing says it is over.
        """
        key = (int(uuid), int(gpio_idx))
        with self._lock:
            self._closed.pop(key, None)
            self._inferred_from.pop(key, None)
            pulse = self._open.get(key)
            if pulse is not None and pulse.completed:
                del self._open[key]

    def started(self, uuid: int, gpio_idx: int, duration_us: int) -> None:
        """The board acknowledged a pulse: it has started. Opens it, unless a status has already told of it.

        The ACK comes after ASSERTED, and for a short pulse after COMPLETED too, so a pulse
        that has begun or ended is not opened again. This is what follows a pulse whose
        ASSERTED was lost.
        """
        key = (int(uuid), int(gpio_idx))
        with self._lock:
            if key in self._open or key in self._closed:
                return
            self._open[key] = _Pulse(key[0], key[1], int(duration_us))

    def on_status(self, status: IoPulseStatus) -> List[IoPulseStatus]:
        """Take one GPIO_PULSE_STATUS. Returns the statuses to report for it, its own first."""
        if status.phase == "asserted":
            self._asserted(status)
        elif status.phase == "completed":
            self._completed(status)
        # A rejected pulse never started, so there is nothing of it to touch. Its uuid can be that
        # of a pulse still running (the uuids wrap), which is why it must not close anything.
        return [status]

    def on_sampled_state(self, state: int, board_us: int) -> List[IoPulseStatus]:
        """Close every pulse whose COMPLETED never came, when two reads in a row show its pin low.

        ``state`` is a GPIO_READ state (bit n is GPIO index n), and ``board_us`` the time its
        pins were read. A read counts once that time is ``_INFERENCE_MARGIN_US`` past where the pulse
        should have ended. One that finds the pin low only arms the pulse: the firmware queues a
        GPIO_READ ahead of each COMPLETED, and its failsafe ends a pulse 20 ms late (README), so
        COMPLETED may be next. The next read, later in board time and still low, ends it. A pulse
        with no start stamp cannot be judged. Returns the statuses it made, as ``completed_inferred``.
        """
        if not self._open:
            return []
        inferred = []
        with self._lock:
            for key, pulse in list(self._open.items()):
                if pulse.completed or pulse.asserted_us is None:
                    continue
                if board_us < pulse.asserted_us + pulse.duration_us + _INFERENCE_MARGIN_US:
                    continue
                if (int(state) >> pulse.gpio_idx) & 1:
                    pulse.low_read_us = None
                    continue
                if pulse.low_read_us is None:
                    pulse.low_read_us = board_us
                    continue
                if board_us <= pulse.low_read_us:
                    continue
                del self._open[key]
                self._closed[key] = None
                self._inferred_from[key] = pulse.asserted_us
                inferred.append(self._status(pulse, "completed_inferred", board_us=board_us, kind="sampled"))
        for status in inferred:
            logger.warning(
                "IO module %d: no COMPLETED came for the %d us pulse on %s (uuid %d); its pin read low "
                "at board time %d us, so it is taken as ended",
                self._board_address, status.duration_us, self._name(status.gpio_idx), status.uuid, board_us,
            )
        return inferred

    def on_reset(self, boot_id: Optional[int]) -> List[IoPulseStatus]:
        """The board has reset (to ``boot_id``): close every pulse still running, as ``board_reset``.

        A reset puts every TTL output back low, and the new boot starts its stamps again, so
        nothing of the old boot is kept.
        """
        with self._lock:
            lost = [pulse for pulse in self._open.values() if not pulse.completed]
            self._open.clear()
            self._closed.clear()
            self._inferred_from.clear()
        closed = [self._status(pulse, "board_reset") for pulse in lost]
        if closed:
            logger.warning(
                "IO module %d reset (boot %s) with %d TTL pulse(s) running, which it cut short: %s",
                self._board_address, boot_id, len(closed),
                ", ".join(f"{self._name(s.gpio_idx)} (uuid {s.uuid})" for s in closed),
            )
        return closed

    def _asserted(self, status: IoPulseStatus) -> None:
        key = (int(status.uuid), int(status.gpio_idx))
        at = status.board_time_us
        with self._lock:
            self._closed.pop(key, None)
            self._inferred_from.pop(key, None)
            pulse = self._open.get(key)
            if pulse is None:
                pulse = self._open[key] = _Pulse(key[0], key[1], int(status.duration_us))
            elif pulse.completed and at is not None and pulse.completed_us is not None and pulse.completed_us < at:
                # An end stamped before this start is that of an earlier pulse, whose start was lost.
                pulse.completed, pulse.completed_us = False, None
            pulse.duration_us = int(status.duration_us)
            pulse.boot_id = status.board_boot_id
            pulse.asserted, pulse.asserted_us = True, at
            pulse.low_read_us = None
            self._settle(key, pulse)

    def _completed(self, status: IoPulseStatus) -> None:
        key = (int(status.uuid), int(status.gpio_idx))
        at = status.board_time_us
        if int(status.error) == -ZEPHYR_ERRNO["ETIME"]:
            logger.error(
                "IO module %d: its failsafe forced %s low (-ETIME) after a %d us pulse (uuid %d): the timer "
                "that should have ended the pulse did not, so it ran long",
                self._board_address, self._name(status.gpio_idx), status.duration_us, status.uuid,
            )
        elif status.error:
            logger.warning(
                "IO module %d: the pulse on %s (uuid %d) completed with error %d",
                self._board_address, self._name(status.gpio_idx), status.uuid, status.error,
            )
        with self._lock:
            started_at = self._inferred_from.get(key)
            if started_at is not None:  # its end was inferred, and this may be the real one come late
                if at is not None and at >= started_at:
                    del self._inferred_from[key]
                    self._closed[key] = at - started_at
                return
            pulse = self._open.get(key)
            if pulse is None:
                pulse = self._open[key] = _Pulse(
                    key[0], key[1], int(status.duration_us), boot_id=status.board_boot_id)
            elif pulse.asserted and at is not None and pulse.asserted_us is not None and at < pulse.asserted_us:
                return  # stamped before the start it would end, so it is another pulse's
            pulse.completed, pulse.completed_us = True, at
            self._settle(key, pulse)

    def _settle(self, key: Tuple[int, int], pulse: _Pulse) -> None:
        """End the pulse once it has both edges. Called with the lock held."""
        if not (pulse.asserted and pulse.completed):
            return
        del self._open[key]
        width = None
        if pulse.asserted_us is not None and pulse.completed_us is not None:
            width = pulse.completed_us - pulse.asserted_us
        self._closed[key] = width

    def _status(self, pulse: _Pulse, phase: str, *, board_us: Optional[int] = None,
                kind: Optional[str] = None) -> IoPulseStatus:
        """A status the host makes for a pulse, for an end the board did not report."""
        status = IoPulseStatus(
            board_address=self._board_address, gpio_idx=pulse.gpio_idx,
            channel=self._channel_map.channel_of_index(pulse.gpio_idx), uuid=pulse.uuid,
            duration_us=pulse.duration_us, phase=phase, error=0,
        )
        status.board_boot_id = pulse.boot_id
        status.board_time_us = board_us
        status.board_timestamp_kind = kind
        return status

    def _name(self, gpio_idx: int) -> str:
        return self._channel_map.channel_of_index(gpio_idx) or f"GPIO {gpio_idx}"
