"""What the host works out about an IO module from its frames, beyond what one frame says.

``PulseTracker`` follows each TTL pulse from its start to its end. ``AnalogStreamMonitor``
holds no behaviour yet.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from typing import Dict, List, Optional, Tuple

from .device_interface import IoPulseStatus
from .io_module_protocol import ZEPHYR_ERRNO, IoChannelMap

logger = logging.getLogger(__name__)

#: How far past a pulse's end, in board time, a sampled read must be before a pin read low is
#: taken as the pulse having ended. Its own COMPLETED is queued within microseconds of the edge
#: but can be held behind higher-priority frames, and the edge can be late.
_INFERENCE_MARGIN_US = 5_000


class AnalogStreamMonitor:
    """Tells a stopped analog stream from a running one: by its flag, or by silence in board time."""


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

    @property
    def in_flight(self) -> Tuple[Tuple[int, int], ...]:
        """The (uuid, gpio_idx) of every pulse that has started and not ended, in the order first seen."""
        with self._lock:
            return tuple(key for key, pulse in self._open.items() if not pulse.completed)

    def width_us(self, uuid: int, gpio_idx: int) -> Optional[int]:
        """How long the pulse of ``uuid`` on ``gpio_idx`` held the line high, from the board's stamps.

        The COMPLETED edge minus the ASSERTED edge. None while the pulse is running, when a
        stamp is missing, and for a pulse whose end was inferred.
        """
        with self._lock:
            return self._closed.get((int(uuid), int(gpio_idx)))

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
        """Close every pulse whose COMPLETED never came, when a read shows its pin low.

        ``state`` is a GPIO_READ state (bit n is GPIO index n), and ``board_us`` the time its
        pins were read. A pulse is ended when that time is ``_INFERENCE_MARGIN_US`` past where it
        should have ended and its pin is low. A pulse with no start stamp cannot be judged.
        Returns the statuses it made, as ``completed_inferred``.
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
                    continue
                del self._open[key]
                self._closed[key] = None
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
            pulse = self._open.get(key)
            if pulse is None:
                pulse = self._open[key] = _Pulse(key[0], key[1], int(status.duration_us))
            elif pulse.completed and at is not None and pulse.completed_us is not None and pulse.completed_us < at:
                # An end stamped before this start is that of an earlier pulse, whose start was lost.
                pulse.completed, pulse.completed_us = False, None
            pulse.duration_us = int(status.duration_us)
            pulse.boot_id = status.board_boot_id
            pulse.asserted, pulse.asserted_us = True, at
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
