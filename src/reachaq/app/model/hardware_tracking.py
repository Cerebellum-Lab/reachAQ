"""Connection history of the rig's hardware: a timestamped log of connect, disconnect, fault
and recovery events, built from the model's own state changes (docs/design/hardware-section.md).

Nothing here talks to a device. HardwareTracker is fed the values the models already publish
(subsystem statuses, the CAN connection state, the pellet board's properties, the refresh
scan) and records a change of state, never a repeat of the same one.
"""
from __future__ import annotations

import collections
import dataclasses
import enum
import threading
import time
from typing import Callable, Deque, Dict, Iterable, List, Mapping, Optional, Tuple

from reachaq.app.model.subsystem_status import SubsystemState
from reachaq.core.logging import get_verbose_logger


logger = get_verbose_logger(__name__)

#: Events the ring keeps for the panel and the local API; a session's own go to its metadata.
DEFAULT_HISTORY_LENGTH = 500

#: Subsystems whose state is a device's connection. can_pellet is left out: the CAN
#: connection state says the same, finer, and outside a recording too.
_TRACKED_SUBSYSTEMS = frozenset({
    "nidaq_stream",
    "laser",
    "rfid_reader",
    "live_inference",
    "reach_synchronization",
    "top_capture",
})
_CAMERA_PREFIX = "camera."
_FAULT_STATES = frozenset({SubsystemState.FAILED, SubsystemState.BLOCKED})
_DOWN_STATES = frozenset({SubsystemState.STOPPED, SubsystemState.DISABLED})
#: Passing states: not remembered as "previous", so READY -> STOPPING -> STOPPED is a disconnect
#: and FAILED -> STARTING -> READY (a retry) is a recovery.
_TRANSIENT_STATES = frozenset({SubsystemState.STARTING, SubsystemState.STOPPING})


class HardwareEventKind(str, enum.Enum):
    CONNECT = "connect"
    DISCONNECT = "disconnect"
    FAULT = "fault"
    RECOVER = "recover"
    INFO = "info"


@dataclasses.dataclass(frozen=True)
class HardwareEvent:
    wall_time: float
    perf_time: float
    source: str
    kind: HardwareEventKind
    detail: str = ""

    def to_record(self) -> dict:
        """The event as session metadata records it (hardware.events)."""
        return {
            "wallTime": self.wall_time,
            "perfTime": self.perf_time,
            "source": self.source,
            "kind": self.kind.value,
            "detail": self.detail,
        }

    @property
    def time_text(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.wall_time))


class HardwareEventLog:
    """A bounded, thread-safe ring of HardwareEvents. Listeners run outside the lock, on the
    thread that recorded the event."""

    def __init__(
        self,
        maxlen: int = DEFAULT_HISTORY_LENGTH,
        *,
        wall_clock: Callable[[], float] = time.time,
        perf_clock: Callable[[], float] = time.perf_counter,
    ):
        self._lock = threading.Lock()
        self._events: Deque[HardwareEvent] = collections.deque(maxlen=maxlen)
        self._listeners: List[Callable[[HardwareEvent], None]] = []
        self._wall_clock = wall_clock
        self._perf_clock = perf_clock

    def subscribe(self, listener: Callable[[HardwareEvent], None]) -> None:
        with self._lock:
            self._listeners = [*self._listeners, listener]

    def events(self) -> Tuple[HardwareEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def record(self, source: str, kind: HardwareEventKind, detail: str = "") -> HardwareEvent:
        event = HardwareEvent(
            wall_time=float(self._wall_clock()),
            perf_time=float(self._perf_clock()),
            source=str(source),
            kind=HardwareEventKind(kind),
            detail=" ".join(str(detail or "").split()),
        )
        with self._lock:
            self._events.append(event)
            listeners = self._listeners
        logger.info("hardware event | %s | %s | %s", event.source, event.kind.value, event.detail)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                logger.exception("hardware event listener failed")
        return event


_Pending = List[Tuple[str, HardwareEventKind, str]]


class HardwareTracker:
    """Turns published state into HardwareEvents. Each observe_* is safe from any thread;
    the diff runs under one lock and the events are recorded after it is released."""

    def __init__(self, log: HardwareEventLog):
        self._log = log
        self._lock = threading.Lock()
        self._subsystems: Dict[str, SubsystemState] = {}
        self._can_state: Optional[str] = None
        self._can_state_record: dict = {}
        self._pellet_version: Optional[str] = None
        self._status_timeout = False
        self._estop = False
        self._pellet_ready: Optional[bool] = None
        self._driver_faults: Tuple[str, ...] = ()
        self._presence: Dict[str, bool] = {}
        self._calibration_id: Optional[str] = None
        self._dcs_state: Optional[str] = None
        self._dcs_stale_reason: Optional[str] = None

    @property
    def log(self) -> HardwareEventLog:
        return self._log

    @property
    def can_state(self) -> Optional[dict]:
        """The last CAN connection state observed ({state, error}), or None before one."""
        with self._lock:
            return dict(self._can_state_record) if self._can_state_record else None

    def _flush(self, pending: _Pending) -> None:
        for source, kind, detail in pending:
            self._log.record(source, kind, detail)

    # -- subsystems --------------------------------------------------------

    def observe_subsystems(self, statuses: Mapping[str, object]) -> None:
        pending: _Pending = []
        with self._lock:
            for key, status in statuses.items():
                key = str(key)
                if key.startswith(_CAMERA_PREFIX):
                    source = key[len(_CAMERA_PREFIX):]
                elif key in _TRACKED_SUBSYSTEMS:
                    source = key
                else:
                    continue
                state = getattr(status, "state", None)
                if not isinstance(state, SubsystemState):
                    continue
                detail = str(getattr(status, "error", "") or getattr(status, "reason", "") or "")
                if state in _TRANSIENT_STATES:
                    continue
                previous = self._subsystems.get(key)
                self._subsystems[key] = state
                if state is previous:
                    continue
                if state is SubsystemState.READY:
                    kind = (
                        HardwareEventKind.RECOVER
                        if previous in _FAULT_STATES
                        else HardwareEventKind.CONNECT
                    )
                    pending.append((source, kind, detail or "ready"))
                elif state in _FAULT_STATES:
                    if previous in _FAULT_STATES:
                        continue
                    pending.append((source, HardwareEventKind.FAULT, f"{state.value}: {detail}"))
                elif state in _DOWN_STATES and previous is SubsystemState.READY:
                    pending.append((source, HardwareEventKind.DISCONNECT, detail or state.value))
        self._flush(pending)

    # -- CAN and the pellet board -----------------------------------------

    def observe_can_state(self, value: Optional[Mapping]) -> None:
        state = str((value or {}).get("state", "") or "")
        error = str((value or {}).get("error", "") or "")
        pending: _Pending = []
        with self._lock:
            self._can_state_record = {"state": state, "error": error}
            # "connecting" passes, so recovering -> connecting -> ready is a recovery.
            previous = self._can_state
            if state not in ("", "connecting"):
                self._can_state = state
            if state == previous or state in ("", "connecting"):
                pass
            elif state == "ready":
                kind = (
                    HardwareEventKind.RECOVER
                    if previous in ("recovering", "failed")
                    else HardwareEventKind.CONNECT
                )
                pending.append(("can", kind, "CAN connection ready"))
            elif state == "recovering":
                pending.append(("can", HardwareEventKind.DISCONNECT, f"recovering: {error}".rstrip(": ")))
            elif state == "failed":
                pending.append(("can", HardwareEventKind.FAULT, f"failed: {error}".rstrip(": ")))
            elif state == "stopped" and previous in ("ready", "recovering"):
                pending.append(("can", HardwareEventKind.DISCONNECT, "CAN connection stopped"))
        self._flush(pending)

    def observe_pellet_version(self, version: Optional[str]) -> None:
        version = str(version or "")
        pending: _Pending = []
        with self._lock:
            previous, self._pellet_version = self._pellet_version, version
            if version == (previous or "") and previous is not None:
                pass
            elif version and not previous:
                pending.append(("pellet", HardwareEventKind.CONNECT, f"firmware {version}"))
            elif version:
                pending.append(("pellet", HardwareEventKind.INFO, f"firmware {previous} -> {version}"))
            elif previous:
                pending.append(("pellet", HardwareEventKind.DISCONNECT, "board disconnected"))
        self._flush(pending)

    def observe_pellet_ready(self, ready: bool) -> None:
        """HardwareModel.pellet_ready: the connection's configuration and HOME are done."""
        ready = bool(ready)
        pending: _Pending = []
        with self._lock:
            previous, self._pellet_ready = self._pellet_ready, ready
            if ready and not previous:
                pending.append(("pellet", HardwareEventKind.INFO, "ready: motion allowed"))
            elif previous and not ready:
                pending.append(("pellet", HardwareEventKind.INFO, "not ready: connecting, homing, reloading or disconnecting"))
        self._flush(pending)

    def observe_status_timeout(self, engaged: bool) -> None:
        engaged = bool(engaged)
        pending: _Pending = []
        with self._lock:
            previous, self._status_timeout = self._status_timeout, engaged
            if engaged and not previous:
                pending.append(("pellet", HardwareEventKind.FAULT, "status frames stopped (stale)"))
            elif previous and not engaged:
                pending.append(("pellet", HardwareEventKind.RECOVER, "status frames resumed"))
        self._flush(pending)

    def observe_estop(self, record: Optional[Mapping]) -> None:
        pending: _Pending = []
        with self._lock:
            previous, self._estop = self._estop, record is not None
            if record is not None:
                event = record.get("event", record) if isinstance(record, Mapping) else {}
                reason = str((event or {}).get("reason", "") or "")
                pending.append(("pellet", HardwareEventKind.FAULT, f"ESTOP: {reason}".rstrip(": ")))
            elif previous:
                pending.append(("pellet", HardwareEventKind.RECOVER, "homed after ESTOP"))
        self._flush(pending)

    def observe_driver_faults(self, axes: Iterable[str]) -> None:
        axes = tuple(sorted(str(axis) for axis in (axes or ())))
        pending: _Pending = []
        with self._lock:
            previous, self._driver_faults = self._driver_faults, axes
            added = tuple(axis for axis in axes if axis not in previous)
            if added:
                pending.append(("pellet", HardwareEventKind.FAULT, f"driver fault on {', '.join(added)}"))
            elif previous and not axes:
                pending.append(("pellet", HardwareEventKind.RECOVER, "driver faults cleared"))
        self._flush(pending)

    def observe_stepper_fault(self, record: Optional[Mapping]) -> None:
        if not record:
            return
        axis = record.get("axis", "?")
        reason = record.get("reasonName") or record.get("reason") or "fault"
        self._log.record("pellet", HardwareEventKind.FAULT, f"stepper fault {axis}: {reason}")

    # -- refresh scan ------------------------------------------------------

    def observe_presence(self, present: Mapping[str, bool]) -> None:
        """Devices a refresh looked for (an enabled camera by its id, whose serial the refresh
        matched; a configured NI-DAQ device by name): found or missing. A device is recorded the first time it is seen and when it changes."""
        pending: _Pending = []
        with self._lock:
            for source, is_present in present.items():
                is_present = bool(is_present)
                previous = self._presence.get(source)
                self._presence[source] = is_present
                if previous is is_present:
                    continue
                if is_present:
                    pending.append((
                        source,
                        HardwareEventKind.CONNECT,
                        "found by refresh" if previous is None else "back at refresh",
                    ))
                else:
                    pending.append((
                        source,
                        HardwareEventKind.FAULT if previous is None else HardwareEventKind.DISCONNECT,
                        "missing at refresh",
                    ))
        self._flush(pending)

    # -- calibration -------------------------------------------------------

    def observe_calibration(
        self,
        calibration_id: Optional[str],
        dcs_state: Optional[str],
        stale_reason: Optional[str] = None,
    ) -> None:
        calibration_id = calibration_id or None
        dcs_state = dcs_state or None
        stale_reason = stale_reason or None
        pending: _Pending = []
        with self._lock:
            previous_id, self._calibration_id = self._calibration_id, calibration_id
            previous_dcs, self._dcs_state = self._dcs_state, dcs_state
            previous_reason, self._dcs_stale_reason = self._dcs_stale_reason, stale_reason
            if calibration_id != previous_id and (calibration_id or previous_id):
                pending.append((
                    "calibration",
                    HardwareEventKind.INFO,
                    f"active calibration {calibration_id}" if calibration_id else "no active calibration",
                ))
            if dcs_state == "stale" and (previous_dcs != "stale" or stale_reason != previous_reason):
                # A new reason while still stale (the stage scale, not the calibration) is news too.
                pending.append(("dcs", HardwareEventKind.FAULT, f"DCS stale: {stale_reason or 'out of date'}"))
            elif dcs_state == "valid" and previous_dcs == "stale":
                pending.append(("dcs", HardwareEventKind.RECOVER, "DCS valid"))
        self._flush(pending)
