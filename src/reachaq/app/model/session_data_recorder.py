from __future__ import annotations

import csv
import dataclasses
import inspect
import json
import logging
import math
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Iterable, Optional, Tuple
from uuid import UUID

import h5py
import numpy as np

from reachaq.core import ProjectInfo
from reachaq.core.hdf5_inheritance import mark_close_on_exec
from reachaq.app.model import board_clock_chain
from reachaq.app.model.io_analog_spool import (
    CAPTURE_COLUMNS,
    SHAPE_ATTRIBUTES,
    IoAnalogSnapshot,
    IoAnalogSpool,
)
from reachaq.app.model.session_boundary import SessionBoundary
from reachaq.app.model.latency_event_log import LatencyEventLog
from reachaq.latency import clocks, finalize_session_latency
from reachaq.latency.finalize import read_raw_stream
from reachaq.app.model.atomic_session_io import (
    atomic_publish_file,
    atomic_write_json,
    file_manifest_entry,
    remove_empty_staging_generation,
)


@dataclass(frozen=True)
class _NidaqSpoolSnapshot:
    path: Path
    channel_names: Tuple[str, ...]
    sample_rate_hz: float
    sample_count: int
    first_sample_index: Optional[int]
    last_sample_index: Optional[int]
    first_perf_time: Optional[float]
    last_perf_time: Optional[float]
    gap_count: int
    overrun_samples: int
    first_error: Optional[str]
    last_error: Optional[str]
    error_count: int
    worker_failed: bool


# The pellet board samples the FSRs on a 12-bit ADC referenced to 3V3.
_PRESSURE_ADC_FULL_SCALE = 4095
_PRESSURE_REFERENCE_VOLTS = 3.3

# Pressure columns, in the order _PressureRing stores and replays them.
_PRESSURE_FIELDS = (
    ("perf_time", np.float64),
    ("wall_time", np.float64),
    ("instance", np.int16),
    ("counts", np.int32),
    ("event_perf_time", np.float64),
    ("board_aligned_perf_time", np.float64),
    ("board_sequence", np.int64),
    ("board_time_us", np.int64),
    ("board_boot_id", np.int64),
)

# Threads that deflate nidaq.h5's chunks. Deflated one chunk at a time inside
# h5py, a 45-minute session's 27M samples took 17 s of Stop on the reference rig;
# on eight threads it took under 3 s.
_NIDAQ_DEFLATE_THREADS = 8

# How far past the recording's last frame the NI copies run. Until stop() they
# ran on through the finalization: 60.75 s on a 45-minute session, with the
# copies starved and late. The fit reads stamps only up to the end, and the
# published file holds samples only up to it. The board clock chain reads the
# spool's post-roll and gets this second of it.
_NIDAQ_TAIL_SECONDS = 1.0
# The IO module's GPIO_READ columns, in the order the same ring stores them.
# state is the module's read of every pin (bit n is GPIO index n); kind_code is
# the board's timestamp kind by _BOARD_TIMESTAMP_KINDS position, -1 for a frame
# with no timing trailer. Missing board times and ids are -1, as for pressure.
_IO_DIGITAL_FIELDS = (
    ("perf_time", np.float64),
    ("wall_time", np.float64),
    ("board_address", np.int16),
    ("state", np.int64),
    ("kind_code", np.int8),
    ("coalesced", np.int8),
    ("event_perf_time", np.float64),
    ("board_aligned_perf_time", np.float64),
    ("board_boot_id", np.int64),
    ("board_sequence", np.int64),
    ("board_time_us", np.int64),
)

# The board's timestamp kinds by wire number (JerryCANTimestampKind), spelled as
# the Source names them. A GPIO_READ is "observed" when an input changed and
# "sampled" for the periodic read.
_BOARD_TIMESTAMP_KINDS = (
    "tx_queue", "observed", "command_received", "physical_start", "completed", "sampled",
)

# io_analog.h5 is cut from the spool in slabs of this many blocks, so a long
# session is never held in memory whole.
_IO_ANALOG_COPY_ROWS = 65536
# What io_analog.h5 holds beyond the capture's columns: the chain's NI seconds and, because the
# chain moves event_perf_time, the event time as captured (TIME_SYNC's, or the receive time),
# which is the file's only copy of it.
_IO_ANALOG_ADDED_COLUMNS = (("board_ni_seconds", np.float64), ("captured_event_perf_time", np.float64))
# io_digital.csv is written from the ring this many rows at a time: every column of
# the whole ring as Python lists at once is about 1 GB at its cap.
_IO_DIGITAL_ROW_CHUNK = 65536
_IO_ANALOG_CHUNK_ROWS = 1024
# The ADC's counts to volts at the connector, as the firmware README gives it.
_IO_ANALOG_VOLTS_FORMULA = "count / 4095 * 3.3 / divider_ratio"
# Board time between two blocks that came one after the other: two scans 1000 us
# apart (README, Analog inputs). src/reachaq/session_validation/engine.py states it again.
_IO_ANALOG_BLOCK_US = 2000
# A run of missing blocks this long (0.1 s) is data lost, and makes the session incomplete. A shorter
# one is the board skipping a pair of scans under a late interrupt, and warns.
_IO_ANALOG_LOST_SPAN_BLOCKS = 50
# A module sends a periodic GPIO_READ every 100 ms. This long with none is data lost.
_IO_DIGITAL_LOST_SPAN_S = 1.0

_IO_DIGITAL_CSV_HEADER = (
    "perf_time",
    "offset_seconds",
    "wall_time",
    "board_address",
    "state",
    "changed",
    "board_timestamp_kind",
    "coalesced",
    "board_boot_id",
    "board_sequence",
    "board_time_us",
    "board_aligned_perf_time",
    "board_ni_seconds",
    "event_perf_time",
    "event_timestamp_method",
    "frame_id",
    "recorded_frame_index",
    "frame_relation",
    "frame_start_perf_time",
    "frame_start_offset_seconds",
    "frame_start_wall_time",
    "event_to_frame_start_seconds",
    "alignment_method",
    "alignment_confidence",
)


class _PressureRing:
    """A bounded, numeric buffer for pellet-board FSR samples.

    The board sends roughly 166 samples a second across its two sensors, two
    orders of magnitude above every other device message. Held as row tuples
    like the rest of the device stream that is about 120 MB an hour, so these
    samples get numeric columns instead: the same hour costs about 37 MB.

    The columns start small and double on demand up to ``capacity``, after
    which the buffer wraps and keeps the newest samples. Sizing the full cap up
    front would cost 186 MB at construction whether or not a long session was
    ever recorded, which is most of a short session's footprint for nothing.

    Every field the board supplies is numeric, so nothing is lost by storing
    columns rather than tuples.

    ``fields`` names the columns. The IO module's digital reads use the same
    buffer with their own, for the same reason: they arrive far faster than
    the device ring can hold.
    """

    INITIAL_CAPACITY = 8192

    def __init__(self, capacity: int, fields=_PRESSURE_FIELDS):
        self._fields = tuple(fields)
        self._capacity = max(1, int(capacity))
        self._held = min(self._capacity, self.INITIAL_CAPACITY)
        self._columns = {
            name: np.zeros(self._held, dtype=dtype)
            for name, dtype in self._fields
        }
        self._next = 0
        self._written = 0

    @property
    def capacity(self) -> int:
        """The most samples this buffer will ever retain."""
        return self._capacity

    @property
    def allocated(self) -> int:
        """Rows currently reserved, which grows towards ``capacity``."""
        return self._held

    @property
    def written(self) -> int:
        """Samples appended over this buffer's life, including evicted ones."""
        return self._written

    def clear(self) -> None:
        self._next = 0
        self._written = 0

    def _grow(self) -> None:
        self._held = min(self._capacity, self._held * 2)
        for (name, dtype) in self._fields:
            grown = np.zeros(self._held, dtype=dtype)
            grown[:self._columns[name].size] = self._columns[name]
            self._columns[name] = grown

    def append(self, values) -> None:
        # The cursor is allowed to reach _held so that filling the columns is
        # distinguishable from wrapping them; taking the modulo first hid that
        # and the buffer never grew.
        if self._next == self._held:
            if self._held < self._capacity:
                self._grow()
            else:
                self._next = 0
        position = self._next
        for (name, _), value in zip(self._fields, values):
            self._columns[name][position] = value
        self._next = position + 1
        self._written += 1

    def count_at_or_after(self, name: str, value: float) -> int:
        """How many retained samples have ``name`` at or above ``value``."""
        return int(np.count_nonzero(
            self._columns[name][:min(self._written, self._held)] >= value
        ))

    def snapshot(self):
        """Return the retained samples, oldest first, as a column dict."""
        held = min(self._written, self._held)
        if held == 0:
            return {
                name: np.zeros(0, dtype=dtype)
                for name, dtype in self._fields
            }
        if self._written <= self._held:
            return {
                name: column[:held].copy()
                for name, column in self._columns.items()
            }
        # The buffer has wrapped, so the oldest retained sample sits at the
        # write cursor and the columns have to be rotated back into order.
        cursor = self._next % self._held
        return {
            name: np.concatenate((column[cursor:], column[:cursor]))
            for name, column in self._columns.items()
        }


@dataclass(frozen=True)
class _NidaqPerfSummary:
    count: int
    first: Optional[float]
    last: Optional[float]

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not self.count:
            raise IndexError(index)
        if index in (0, -self.count):
            return self.first
        if index in (-1, self.count - 1):
            return self.last
        raise IndexError(
            "bounded NI-DAQ timeline exposes only its first and last sample"
        )


_PELLET_STIMULUS_CHANNEL_NAMES = ("tone1", "tone2", "stim2", "stim3")
_LIVE_TONE_CHANNEL_NAMES = ("tone1", "tone2")
_MINIMUM_VALID_TONE_PULSE_SECONDS = 0.002
# The anchor reads the primary camera's latency stream on the stop path, before
# the latency finalizer does with its own 5 s retry; it has a fallback, so it
# waits less for a stream the capture process is still closing.
_ANCHOR_STREAM_RETRY_SECONDS = 1.0


def _delivery_calibration_record(calibration) -> Optional[dict]:
    """alignment.json's deliveryCalibration: the NI delivery calibration the latch
    residual band was centred on, with what it covered, or None without one. The
    latency rebuild reads offsetSeconds and spreadSeconds back from it."""
    if calibration is None:
        return None
    try:
        return _delivery_calibration_fields(calibration)
    except Exception:
        # The configuration validates every field; whatever slipped past costs the
        # record of it, never the session's finalization.
        logging.getLogger(__name__).exception("NI delivery calibration could not be recorded")
        return None


def _delivery_calibration_fields(calibration) -> dict:
    floor_min = calibration.delivery_floor_min_seconds
    floor_max = calibration.delivery_floor_max_seconds
    return {
        "offsetSeconds": float(calibration.offset_seconds),
        "spreadSeconds": float(calibration.spread_seconds),
        "sessions": int(calibration.sessions),
        "measured": str(calibration.measured),
        "readChunkSamples": [int(value) for value in calibration.read_chunk_samples],
        "frameRatesHz": [float(value) for value in calibration.frame_rates_hz],
        "exposuresSeconds": [float(value) for value in calibration.exposures_seconds],
        "cameraSerials": [str(value) for value in calibration.camera_serials],
        "deliveryFloorMinSeconds": None if floor_min is None else float(floor_min),
        "deliveryFloorMaxSeconds": None if floor_max is None else float(floor_max),
    }


def _finite_or(value, fallback):
    """`value` as a float when it is a finite number, else `fallback`."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


def _optional_int(value):
    """`value` as an int, or None when there is none."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _board_envelope(value) -> int:
    """A device row's board boot or time for a numeric column: -1 when it has none, as in the rings."""
    value = _optional_int(value)
    return value if value is not None and 0 <= value < 1 << 63 else -1


#: What a module's `silent` means, as a fault of the session. It is also the detail silence leaves.
_IO_MODULE_SILENT = "module silent"


def _io_module_wrong(state) -> tuple:
    """What an IO module's state says is wrong with it: its detail, then its silence. Empty if nothing is."""
    detail = str(getattr(state, "detail", "") or "")
    wrong = (detail,) if detail else ()
    if getattr(state, "silent", False) and detail != _IO_MODULE_SILENT:
        wrong += (_IO_MODULE_SILENT,)
    return wrong


def _persistence_reason(source) -> str:
    """Why a source that was not cleanly written leaves the session incomplete.

    A source can fail with its data on disk - live pose that ends early because
    inference stopped mid-recording, camera frames only partly synchronized -
    and "persistence failed" then says the opposite of what happened. A failed
    source with samples is called incomplete; persistenceStatus is unchanged.
    """
    source_id = source.get("id", "unknown")
    status = source["persistenceStatus"]
    if status == "failed" and source.get("sampleCount", 0) > 0:
        head = f"{source_id} incomplete"
    else:
        head = f"{source_id} persistence {status}"
    failure = source.get("failure")
    return head if not failure else f"{head}: {failure}"


class _SessionLogHandler(logging.Handler):
    def __init__(self, recorder: "SessionDataRecorder"):
        super().__init__(logging.NOTSET)
        self._recorder = recorder
        self.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
        ))

    def emit(self, record: logging.LogRecord) -> None:
        # Raw python-can frame dumps can arrive hundreds of times per second.
        # They remain available in the acquisition-wide diagnostic log, while
        # the session log keeps warnings/errors and higher-level decoded events.
        if record.name.startswith("can.bus") and record.levelno < logging.WARNING:
            return
        try:
            self._recorder.add_current_log(record.created, self.format(record))
        except Exception:
            self.handleError(record)


class SessionDataRecorder:
    """Capture auxiliary streams against the recorded primary-camera boundary."""

    def __init__(
        self,
        nidaq_monitor,
        laser_model,
        *,
        system_message_handler=None,
        hardware_model=None,
        event_manager=None,
        nidaq_tone_edge_callback=None,
        # A session with an IO module gets twice this (see _size_device_ring).
        device_event_capacity: int = 100_000,
        # Five hours of both FSR sensors at the board's ~83 Hz each, so a
        # long session keeps every sample it acquired.
        pressure_sample_capacity: int = 3_000_000,
        # An IO module reads its pins ten times a second, and reports every
        # input edge besides, up to 2,000 a second. The periodic read alone
        # takes 83 hours to fill this; edges at their cap, 25 minutes. After
        # that the oldest reads go and the loss is reported as retention.
        io_digital_capacity: int = 3_000_000,
        structured_event_capacity: int = 100_000,
    ):
        self._nidaq_monitor = nidaq_monitor
        self._laser_model = laser_model
        self._lock = threading.RLock()
        self._armed = False
        self._project: Optional[ProjectInfo] = None
        self._start_perf: Optional[float] = None
        self._start_wall: Optional[float] = None
        self._boundary: Optional[SessionBoundary] = None
        self._device_rows = deque(maxlen=device_event_capacity)
        self._device_event_capacity = int(device_event_capacity)
        self._base_device_event_capacity = int(device_event_capacity)
        self._device_event_overruns = 0
        self._device_events_since_start = 0
        # Per board boot: [first, latest] gap_total the live sequence tracker
        # reported since the session started (see _note_board_gap_total).
        self._board_gap_marks = {}
        self._pressure = _PressureRing(pressure_sample_capacity)
        self._pressure_samples_since_start = 0
        self._io_digital = _PressureRing(io_digital_capacity, fields=_IO_DIGITAL_FIELDS)
        self._io_digital_samples_since_start = 0
        # The IO modules' channel names as plain data, from the hardware model at arm.
        self._io_channel_map = None
        # The IO modules' analog blocks are spooled to disk by a writer of their own, opened at
        # arm when the model has modules. Read by the message handler's thread without the lock: a reference.
        self._io_analog_spool: Optional[IoAnalogSpool] = None
        # The session's analog stops, oldest first, as dicts (see _record_io_analog_stop).
        self._io_analog_stops = []
        # What the IO modules' states have said is wrong since arm, oldest first (see _note_io_module_fault),
        # and what the last state read since arm said for each module.
        self._io_module_faults = []
        self._io_module_last_wrong = {}
        self._io_analog_divider_ratio = 1.0
        self._io_analog_modes = ()
        self._laser_rows = []
        self._event_queue = Queue(maxsize=max(1, int(structured_event_capacity)))
        self._structured_event_overruns = 0
        # Rows a stop() has drained but no snapshot holds yet; see stop().
        self._stop_event_rows = ()
        self._event_capture_lock = threading.Lock()
        self._event_capture_enabled = False
        self._event_manager = event_manager
        self._log_rows = []
        self._nidaq_chunks = []  # compatibility-only; production uses a spool
        self._nidaq_last_index = None
        self._nidaq_scratch = None
        self._nidaq_spool = None
        self._nidaq_spool_path: Optional[Path] = None
        self._nidaq_stats = self._new_nidaq_stats()
        self._nidaq_stop = threading.Event()
        self._nidaq_thread: Optional[threading.Thread] = None
        # The perf time the NI copies may stop at, once the recording has ended.
        self._nidaq_copy_until: Optional[float] = None
        self._source_manifest = ()
        self._source_results = {}
        self._trial_records = ()
        self._trial_summary = {}
        self._metadata_generation_id: Optional[str] = None
        self._pending_finalization: Optional[dict] = None
        self._pending_stop_end_perf: Optional[float] = None
        # The session whose files were published and must not be rewritten by a
        # late ledger or tracking write; arm() lifts it for the next session.
        self._sealed_session_id: Optional[str] = None
        # Held by a ledger or tracking write from its seal check to the end of
        # its file I/O, and by seal_session, so a seal waits for a write in
        # flight. Taken before self._lock, never while holding it.
        self._ledger_write_lock = threading.Lock()
        # Each camera's exposure (s) from the app at arm, for the frame anchor.
        self._camera_exposure_seconds = {}
        self._nidaq_tone_edge_callback = nidaq_tone_edge_callback
        self._live_tone_states = {}
        # GUI-process latency rows for the recording; the finalizer joins them
        # with the per-process streams.
        self._latency_events = LatencyEventLog()

        self._system_message_handler = system_message_handler
        self._hardware_model = hardware_model
        if system_message_handler is not None:
            system_message_handler.decoded_message_received += self._on_device_message
        if hardware_model is not None:
            hardware_model.device_event += self._on_hardware_device_event
            # Looked up on the class: an Events-based model answers a missing
            # instance attribute with EventsException (or a fresh slot), never
            # AttributeError, so getattr's default would not guard it.
            if hasattr(type(hardware_model), "set_can_latency_observer"):
                hardware_model.set_can_latency_observer(self._latency_events.record_can)
        if event_manager is not None:
            event_manager.register_post_observer(self._on_structured_event)
        laser_model.trace_received += self._on_laser_trace
        laser_model.property_changed += self._on_laser_property_changed
        self._log_handler = _SessionLogHandler(self)
        logging.getLogger().addHandler(self._log_handler)

    @property
    def latency_events(self) -> LatencyEventLog:
        return self._latency_events

    def arm(
        self,
        project: ProjectInfo,
        *,
        source_manifest=(),
        metadata_generation_id: Optional[str] = None,
        camera_exposure_seconds=None,
    ) -> None:
        with self._event_capture_lock:
            self._event_capture_enabled = False
            self._drain_event_queue()
            self._stop_event_rows = ()
            self._structured_event_overruns = 0
            self._event_capture_enabled = True
        # Asked of the hardware model with the recorder's lock free.
        io_channel_map = self._io_channel_map_record()
        io_analog_divider_ratio, io_analog_modes = self._io_analog_settings()
        with self._lock:
            if self._armed:
                raise RuntimeError("session recorder is already armed")
            if self._pending_finalization is not None:
                raise RuntimeError(
                    "previous session finalization is still pending; retry or abort it"
                )
            self._armed = True
            self._sealed_session_id = None
            self._latency_events.begin()
            # BehaviorAlgorithm assigns the next session index immediately
            # after arming and before enabling the shared camera trigger.
            # Keep this object reference so the recorder follows that atomic
            # session assignment without racing the first camera frame.
            self._project = project
            self._device_events_since_start = 0
            self._pressure_samples_since_start = 0
            # Cleared here, not at commit_start where pressure's is: the reads
            # between the two are cut from the file with the rest of the
            # window, but the last of them is the state the first read after
            # the start is compared with.
            self._io_digital.clear()
            self._io_digital_samples_since_start = 0
            self._io_channel_map = io_channel_map
            self._size_device_ring(io_session=io_channel_map is not None)
            self._laser_rows = []
            self._log_rows = []
            self._nidaq_chunks = []
            self._nidaq_last_index = None
            self._nidaq_scratch = None
            self._nidaq_stats = self._new_nidaq_stats()
            self._live_tone_states = {}
            self._source_manifest = tuple(source_manifest)
            self._source_results = {}
            self._trial_records = ()
            self._trial_summary = {}
            self._start_perf = None
            self._start_wall = None
            self._boundary = None
            self._metadata_generation_id = str(
                metadata_generation_id
                or f"{project.short_id}-g{getattr(project, 'session_generation', 0)}"
            )
            self._nidaq_stop.clear()
            self._nidaq_copy_until = None
            self._camera_exposure_seconds = dict(camera_exposure_seconds or {})
            self._io_analog_stops = []
            self._io_module_faults = []
            self._io_module_last_wrong = {}
            self._io_analog_divider_ratio = io_analog_divider_ratio
            self._io_analog_modes = io_analog_modes
            # Only a session with IO modules has the spool, so a pellet-only one starts no thread.
            # It makes no file and does no disk work here: its writer creates the capture on the
            # first block.
            self._io_analog_spool = (
                None if io_channel_map is None else IoAnalogSpool(
                    Path(project.get_session_path().location) / ".staging"
                    / self._metadata_generation_id / "streams" / "io_analog_capture.h5"
                )
            )
        self._seed_io_module_faults()
        thread = threading.Thread(
            target=self._poll_nidaq,
            name="session-nidaq-recorder",
            daemon=True,
        )
        self._nidaq_thread = thread
        thread.start()

    def seal_session(self, session_id: str) -> None:
        """Refuse late ledger and tracking writes for a published session.

        Call it before the session's final metadata save: that save hashes the
        stream manifest, and the validation then reads the session's files, so
        a late write would leave the manifest stale or rewrite files under the
        validation. A write already in flight finishes before this returns.
        arm() lifts the seal for the next session.
        """
        if not session_id:
            logging.getLogger(__name__).warning(
                "Session seal ignored: no session id was given")
            return
        with self._ledger_write_lock:
            with self._lock:
                self._sealed_session_id = str(session_id)
        logging.getLogger(__name__).info(
            "Session %s sealed against late ledger and tracking writes", session_id)

    def _refuses_late_write(self, project, what: str) -> bool:
        """True, after logging the refusal, when `project` is the sealed session.

        The caller holds self._ledger_write_lock. The refusal is logged with
        self._lock released; the session log handler takes only that one.
        """
        with self._lock:
            sealed = self._sealed_session_id == project.short_id
        if sealed:
            logging.getLogger(__name__).error(
                "Late %s write for %s refused: "
                "the session's files were published and sealed",
                what, project.short_id)
        return sealed

    def commit_start(
        self,
        perf_time: float,
        wall_time: float,
        *,
        boundary: Optional[SessionBoundary] = None,
    ) -> None:
        with self._lock:
            if not self._armed:
                return
            self._start_perf = float(perf_time)
            self._start_wall = float(wall_time)
            self._boundary = boundary
            if self._nidaq_spool is None:
                self._open_nidaq_spool_locked()
            self._device_events_since_start = sum(
                1
                for row in self._device_rows
                if row[0] >= self._start_perf
            )
            # The pressure ring also runs before the session starts, so
            # count from here rather than from the ring's own total.
            self._pressure_samples_since_start = 0
            self._pressure.clear()
            # The IO digital ring is not cleared: the last read before the start is what
            # the first read after it is compared with. The reads at or after the start
            # that came in before this are counted from the ring, as the device ring's are.
            self._io_digital_samples_since_start = self._io_digital.count_at_or_after(
                "perf_time", self._start_perf)
            self._board_gap_marks = {}

    @contextmanager
    def _locked_then_log(self):
        """Hold the recorder lock; log what the block collected once it is released.

        The session log handler takes this lock, so logging while holding it can
        deadlock against a thread that is mid-emit and holds the handler's own
        lock. The block appends (message, error) pairs to the list it is given.
        """
        failures = []
        try:
            with self._lock:
                yield failures
        finally:
            for message, error in failures:
                logging.getLogger(__name__).error(message, exc_info=error)

    def _end_latency_events(
        self, failures: list, consequence: str,
    ) -> Tuple[Optional[dict], str]:
        """End the latency log; return (tables, "") or (None, why it failed).

        A log that cannot be ended must not cost the session its finalization
        or leave the recorder armed, so the caller carries on. The loss is not
        silent: the text is carried into the finalizer's status, which marks
        the session incomplete. Call with the recorder lock held: the failure
        is added to `failures` to be logged after the lock is released.
        """
        try:
            return self._latency_events.end(), ""
        except Exception as error:
            failures.append((
                f"Latency event log could not be ended; {consequence}", error))
            return None, f"{type(error).__name__}: {error}"

    def stop(self, end_perf: float):
        with self._event_capture_lock:
            self._event_capture_enabled = False
            # A stop that raises below is retried by calling stop() again,
            # when the queue is already empty, so what this attempt drains is
            # kept until a snapshot holds it.
            self._stop_event_rows += self._drain_event_queue()
            event_rows = self._stop_event_rows
        with self._lock:
            self._pending_stop_end_perf = float(end_perf)
        self._stop_nidaq_thread()
        io_channel_map = self._io_channel_map_record()
        io_analog_resumptions = self._io_analog_monitor_resumptions()
        # Closed with the recorder's lock free: it waits for the spool's writer, which is
        # writing to disk. Closing again is safe, so a stop that is retried is: it answers with the same
        # blocks kept, and with `late_blocks` (a count) as it has become.
        io_analog_snapshot = self._close_io_analog_spool()
        with self._locked_then_log() as failures:
            if not self._armed or self._project is None or self._start_perf is None:
                self._pending_stop_end_perf = None
                self._stop_event_rows = ()
                self._end_latency_events(
                    failures, "the recorder is cleared without it")
                if io_analog_snapshot is not None:
                    io_analog_snapshot.path.unlink(missing_ok=True)
                self._clear_locked()
                return None
            project = self._project
            start_perf = self._start_perf
            start_wall = self._start_wall
            end_perf = max(start_perf, float(end_perf))
            boundary = self._boundary
            if boundary is not None:
                boundary = boundary.with_end(end_perf)
            device_rows = tuple(self._device_rows)
            device_event_overruns = max(
                0,
                self._device_events_since_start - self._device_event_capacity,
            )
            board_sequence_gaps = self._board_sequence_gap_records()
            pressure_columns = self._pressure.snapshot()
            pressure_overruns = max(
                0,
                self._pressure_samples_since_start - self._pressure.capacity,
            )
            io_digital_columns = self._io_digital.snapshot()
            io_digital_overruns = max(
                0,
                self._io_digital_samples_since_start - self._io_digital.capacity,
            )
            laser_rows = tuple(self._laser_rows)
            log_rows = tuple(self._log_rows)
            nidaq_chunks = self._snapshot_nidaq_locked()
            timing_plan = self._nidaq_monitor.timing_plan
            delivery_calibration = getattr(
                getattr(self._nidaq_monitor, "configuration", None), "delivery_calibration", None)
            source_manifest = self._source_manifest
            source_results = dict(self._source_results)
            if self._laser_model.configuration.backend != "disabled":
                laser_result = dict(source_results.get("laser_outputs", {}))
                laser_result["diagnostics"] = {
                    **dict(laser_result.get("diagnostics", {})),
                    "timing": self._laser_model.timing_status,
                }
                source_results["laser_outputs"] = laser_result
            trial_records = tuple(self._trial_records)
            trial_summary = dict(self._trial_summary)
            # end() either way, so the log stops. None when the switch was off
            # at arm: _write_session then writes no events.h5, and a session
            # recorded with the record off carries no latency files at all.
            latency_events, latency_events_failure = self._end_latency_events(
                failures, "the session is finalized without it")
            if not self._latency_events.enabled:
                latency_events, latency_events_failure = None, ""
            snapshot = {
                "project": project,
                "start_perf": start_perf,
                "start_wall": start_wall,
                "end_perf": end_perf,
                "device_rows": device_rows,
                "pressure_columns": pressure_columns,
                "pressure_overruns": pressure_overruns,
                "io_digital_columns": io_digital_columns,
                "io_digital_overruns": io_digital_overruns,
                # What the model says now, else what it said at arm: the
                # connection may be gone by the time the session stops.
                "io_channel_map": io_channel_map or self._io_channel_map,
                "io_analog_snapshot": io_analog_snapshot,
                "io_analog_stops": self._io_analog_stops_with_resumption(
                    self._io_analog_stops, io_analog_resumptions),
                "io_module_faults": tuple(self._io_module_faults),
                "io_analog_divider_ratio": self._io_analog_divider_ratio,
                "io_analog_modes": self._io_analog_modes,
                "event_rows": event_rows,
                "structured_event_overruns": self._structured_event_overruns,
                "laser_rows": laser_rows,
                "log_rows": log_rows,
                "nidaq_chunks": nidaq_chunks,
                "timing_plan": timing_plan,
                "device_event_overruns": device_event_overruns,
                "board_sequence_gaps": board_sequence_gaps,
                "source_manifest": source_manifest,
                "source_results": source_results,
                "boundary": boundary,
                "trial_records": trial_records,
                "trial_summary": trial_summary,
                "metadata_generation_id": self._metadata_generation_id,
                "latency_events": latency_events,
                "latency_events_failure": latency_events_failure,
                "camera_exposure_seconds": dict(self._camera_exposure_seconds),
                "delivery_calibration": delivery_calibration,
            }
            self._armed = False
            self._pending_stop_end_perf = None
            self._stop_event_rows = ()
            self._io_analog_spool = None
            self._pending_finalization = snapshot
        return self._publish_pending_finalization(max_attempts=2)

    def retry_pending_finalization(self):
        """Retry a retained auxiliary snapshot without reacquiring any data."""
        with self._lock:
            pending_stop_end_perf = self._pending_stop_end_perf
        if pending_stop_end_perf is not None:
            return self.stop(pending_stop_end_perf)
        return self._publish_pending_finalization(max_attempts=1)

    @property
    def has_pending_finalization(self) -> bool:
        with self._lock:
            return (
                self._pending_stop_end_perf is not None
                or self._pending_finalization is not None
            )

    @property
    def pending_finalization_session_id(self) -> Optional[str]:
        with self._lock:
            snapshot = self._pending_finalization
            project = (
                None if snapshot is None else snapshot["project"]
            ) or self._project
            return None if project is None else project.short_id

    @property
    def pending_finalization_project(self) -> Optional[ProjectInfo]:
        """Return an isolated project snapshot for metadata republication."""
        with self._lock:
            snapshot = self._pending_finalization
            project = (
                None if snapshot is None else snapshot["project"]
            ) or self._project
            return None if project is None else project.to_local_value()

    def _publish_pending_finalization(self, *, max_attempts: int):
        with self._lock:
            snapshot = self._pending_finalization
        if snapshot is None:
            return None
        first_error = None
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            try:
                result = self._write_session(**snapshot)
            except Exception as error:
                first_error = first_error or error
                logging.getLogger(__name__).exception(
                    "Session auxiliary finalization attempt %d/%d failed",
                    attempt,
                    max_attempts,
                )
                continue
            with self._lock:
                if self._pending_finalization is snapshot:
                    nidaq_source = snapshot.get("nidaq_chunks")
                    if isinstance(nidaq_source, _NidaqSpoolSnapshot):
                        nidaq_source.path.unlink(missing_ok=True)
                    # A failed spool's capture stays in staging, like any staged file that failed.
                    io_analog_source = snapshot.get("io_analog_snapshot")
                    if isinstance(io_analog_source, IoAnalogSnapshot) and not io_analog_source.error:
                        io_analog_source.path.unlink(missing_ok=True)
                    remove_empty_staging_generation(
                        Path(snapshot["project"].get_session_path().location),
                        str(snapshot["metadata_generation_id"]),
                    )
                    self._pending_finalization = None
                    self._clear_locked()
            return result
        raise RuntimeError(
            "Session auxiliary finalization failed; staged files and the recorder "
            "snapshot were retained for retry"
        ) from first_error

    def abort(self, *, keep_spool: bool = False) -> None:
        """Clear the recorder; keep_spool keeps an unfinished recording's spool."""
        with self._event_capture_lock:
            self._event_capture_enabled = False
            self._drain_event_queue()
            self._stop_event_rows = ()
        self._stop_nidaq_thread()
        # With the recorder's lock free, as in stop().
        io_analog_snapshot = self._close_io_analog_spool()
        with self._locked_then_log() as failures:
            spool_path = self._nidaq_spool_path
            pending = self._pending_finalization
            io_analog_paths = []
            if io_analog_snapshot is not None:
                io_analog_paths.append(io_analog_snapshot.path)
            if pending is not None:
                pending_source = pending.get("nidaq_chunks")
                if isinstance(pending_source, _NidaqSpoolSnapshot):
                    spool_path = pending_source.path
                pending_analog = pending.get("io_analog_snapshot")
                if isinstance(pending_analog, IoAnalogSnapshot):
                    io_analog_paths.append(pending_analog.path)
            # A stopped session whose finalization is retained for retry keeps
            # its spool, as it keeps its other staged files; v3.0.1 deleted it
            # as the app closed and the session's NI data was lost for good.
            # Only an unfinished recording's spool is removed.
            retained = (
                keep_spool
                or pending is not None
                or self._pending_stop_end_perf is not None
            )
            project = (None if pending is None else pending.get("project")) or self._project
            self._pending_finalization = None
            self._pending_stop_end_perf = None
            self._end_latency_events(
                failures, "the recorder is cleared without it")
            self._clear_locked()
        # The IO analog capture follows the NI spool: kept while a finalization is
        # retained for retry, removed only for an unfinished recording.
        if not retained:
            for path in io_analog_paths:
                path.unlink(missing_ok=True)
        if spool_path is None:
            return
        if retained:
            logging.getLogger(__name__).warning(
                "Session %s was not finalized; its NI-DAQ spool is kept at %s",
                "(unknown)" if project is None else project.short_id, spool_path)
        else:
            spool_path.unlink(missing_ok=True)

    def request_abort(self) -> None:
        """Request recorder shutdown without blocking the operator/UI thread."""
        self._nidaq_stop.set()

    def close(self, *, keep_spool: bool = False) -> None:
        self.abort(keep_spool=keep_spool)
        if self._system_message_handler is not None:
            self._system_message_handler.decoded_message_received -= self._on_device_message
        if self._hardware_model is not None:
            self._hardware_model.device_event -= self._on_hardware_device_event
        if self._event_manager is not None:
            self._event_manager.unregister_post_observer(
                self._on_structured_event,
            )
        logging.getLogger().removeHandler(self._log_handler)
        with self._lock:
            self._device_rows.clear()
            self._pressure.clear()
            self._io_digital.clear()

    def add_log(self, perf_time: float, wall_time: float, message: str) -> None:
        with self._lock:
            if self._armed:
                self._log_rows.append((float(perf_time), float(wall_time), message))

    def add_current_log(self, wall_time: float, message: str) -> None:
        """Timestamp a log only when a session is actively collecting it."""
        with self._lock:
            if not self._armed:
                return
            self._log_rows.append((
                time.perf_counter(),
                float(wall_time),
                message,
            ))

    def set_source_result(
        self,
        source_id: str,
        *,
        sample_count: Optional[int] = None,
        path: Optional[str] = None,
        failure: str = "",
        warnings: Tuple[str, ...] = (),
        diagnostics: Optional[dict] = None,
    ) -> None:
        with self._lock:
            if not self._armed:
                return
            source_id = str(source_id)
            previous = self._source_results.get(source_id, {})
            previous_warnings = tuple(previous.get("warnings", ()))
            combined_warnings = tuple(
                dict.fromkeys((*previous_warnings, *(str(item) for item in warnings)))
            )
            combined_diagnostics = dict(previous.get("diagnostics", {}))
            combined_diagnostics.update(diagnostics or {})
            self._source_results[source_id] = {
                "sampleCount": (
                    previous.get("sampleCount")
                    if sample_count is None
                    else int(sample_count)
                ),
                "path": previous.get("path") if path is None else path,
                "failure": str(failure or previous.get("failure", "")),
                "warnings": combined_warnings,
                "diagnostics": combined_diagnostics,
            }

    def capture_external_event(
        self,
        kind: str,
        payload,
        *,
        perf_time: float,
        timestamp_method: str,
        event_index: Optional[int] = None,
    ) -> bool:
        """Capture a precisely timestamped process event without dispatcher delay."""
        with self._event_capture_lock:
            if not self._event_capture_enabled:
                return False
            with self._lock:
                start_perf = self._start_perf
                start_wall = self._start_wall
            wall_time = (
                time.time()
                if start_perf is None or start_wall is None
                else float(start_wall) + (float(perf_time) - float(start_perf))
            )
            try:
                self._event_queue.put_nowait((
                    float(perf_time),
                    float(wall_time),
                    str(kind),
                    None,
                    event_index,
                    self._payload_json(payload),
                    str(timestamp_method),
                ))
            except Full:
                self._structured_event_overruns += 1
                return False
            return True

    def set_trial_ledger(self, records, summary) -> None:
        """Snapshot the authoritative trial ledger for the current session."""
        with self._lock:
            if not self._armed:
                return
            self._trial_records = tuple(dict(record) for record in records)
            self._trial_summary = dict(summary)

    def persist_trial_ledger(self, project, records, summary) -> None:
        """Publish live trial progress, or update the closed-session ledger."""
        # Held from the seal check to the end of the file I/O: a seal waits
        # for this write rather than letting it rewrite published files.
        with self._ledger_write_lock:
            if self._refuses_late_write(project, "trial ledger"):
                return
            self.set_trial_ledger(records, summary)
            streams_dir = Path(project.get_session_path().location) / "streams"
            alignment_path = streams_dir / "alignment.json"
            if alignment_path.is_file():
                self.update_persisted_trial_ledger(project, records, summary)
                return
            with self._lock:
                if not self._armed or self._start_perf is None:
                    return
                start_perf = self._start_perf
                generation_id = (
                    self._metadata_generation_id or f"{project.short_id}-live"
                )
            session_dir = Path(project.get_session_path().location)
            streams_dir.mkdir(parents=True, exist_ok=True)
            live_records = []
            for original in records:
                record = dict(original)
                if float(record["send_perf_time"]) < start_perf:
                    continue
                record["metadata_generation_id"] = generation_id
                record["send_offset_seconds"] = (
                    float(record["send_perf_time"]) - start_perf
                )
                live_records.append(record)
            self._atomic_write_json_lines(
                streams_dir / "trials.jsonl",
                session_dir,
                generation_id,
                live_records,
            )
            live_summary = dict(summary)
            live_summary["metadata_generation_id"] = generation_id
            atomic_write_json(
                streams_dir / "trial_summary.json",
                live_summary,
                session_dir=session_dir,
                generation_id=generation_id,
            )

    def trial_stream_references(self, start_perf: float, end_perf: float):
        """Return decoded tone and laser records inside one pellet window."""
        with self._lock:
            tones = tuple(
                {
                    "perf_time": row[0],
                    "wall_time": row[1],
                    "kind": row[3],
                    "context": row[5],
                    "payload_json": row[8],
                }
                for row in self._device_rows
                if start_perf <= row[0] <= end_perf
                and row[3] == "STIMULUS_INPUTS"
            )
            lasers = tuple(
                {
                    "perf_time": row[0],
                    "wall_time": row[1],
                    "record_type": row[2],
                    "channel": row[3],
                    "source": row[4],
                    "command_volts": row[5],
                    "diode_volts": row[6],
                    "command_copy_volts": row[7],
                    "output_name": row[8],
                    "output_value": row[9],
                }
                for row in self._laser_rows
                if start_perf <= row[0] <= end_perf
            )
        return tones, lasers

    def persist_trial_tracking(self, project, request, result=None) -> Path:
        """Atomically retain the exact live data used for one trial result."""
        session_dir = Path(project.get_session_path().location)
        tracking_dir = session_dir / "streams" / "tracking"
        trial = "unindexed" if request.trial_id is None else f"{request.trial_id:06d}"
        path = tracking_dir / f"trial_{trial}_attempt_{request.attempt_id:03d}.json"
        # Held from the seal check to the end of the file I/O: a seal waits
        # for this write rather than letting it rewrite published files.
        with self._ledger_write_lock:
            if self._refuses_late_write(project, "trial tracking"):
                return path
            from reachaq.app.model.intertrial_analysis import (
                tracking_request_record,
            )

            tracking_dir.mkdir(parents=True, exist_ok=True)
            generation_id = self._metadata_generation_id
            alignment_path = session_dir / "streams" / "alignment.json"
            if alignment_path.is_file():
                try:
                    with alignment_path.open("r", encoding="utf-8") as stream:
                        generation_id = json.load(stream).get("metadataGenerationId")
                except (OSError, ValueError, TypeError):
                    pass
            generation_id = generation_id or f"{project.short_id}-live"
            record = tracking_request_record(
                request,
                result,
                metadata_generation_id=generation_id,
            )
            if path.is_file():
                try:
                    with path.open("r", encoding="utf-8") as stream:
                        previous = json.load(stream)
                    if "eventAlignment" in previous:
                        record["eventAlignment"] = previous["eventAlignment"]
                except (OSError, TypeError, ValueError):
                    pass
            atomic_write_json(
                path,
                record,
                session_dir=session_dir,
                generation_id=generation_id,
            )
            return path

    @staticmethod
    def load_trial_tracking_requests(project):
        """Read final-validation inputs; isolate one corrupt attempt file."""
        from reachaq.app.model.intertrial_analysis import (
            tracking_request_from_record,
        )

        tracking_dir = (
            Path(project.get_session_path().location) / "streams" / "tracking"
        )
        alignment_path = tracking_dir.parent / "alignment.json"
        expected_generation_id = None
        try:
            with alignment_path.open("r", encoding="utf-8") as stream:
                expected_generation_id = json.load(stream).get(
                    "metadataGenerationId"
                )
        except (OSError, ValueError, TypeError):
            pass
        requests = []
        errors = []
        for path in sorted(tracking_dir.glob("trial_*_attempt_*.json")):
            try:
                with path.open("r", encoding="utf-8") as stream:
                    requests.append(tracking_request_from_record(
                        json.load(stream),
                        expected_metadata_generation_id=expected_generation_id,
                    ))
            except Exception as error:
                errors.append(f"{path.name}: {error}")
        return tuple(requests), tuple(errors)

    @staticmethod
    def update_persisted_trial_ledger(project, records, summary) -> None:
        """Atomically replace the post-analysis trial ledger and summary."""
        streams_dir = Path(project.get_session_path().location) / "streams"
        alignment_path = streams_dir / "alignment.json"
        with alignment_path.open("r", encoding="utf-8") as stream:
            alignment = json.load(stream)
        boundary = alignment["canonicalBoundary"]
        metadata_generation_id = str(
            alignment.get("metadataGenerationId", f"{project.short_id}-legacy")
        )
        start_perf = float(boundary["startPerfTime"])
        end_perf = float(boundary["endPerfTime"])
        start_wall = float(boundary["startWallTime"])
        recorded_boundary = (
            None
            if boundary.get("primaryFrameId") is None
            else SessionBoundary(
                session_id=project.short_id,
                primary_camera=str(boundary.get("primaryCamera") or ""),
                primary_frame_id=int(boundary["primaryFrameId"]),
                start_perf_time=start_perf,
                start_wall_time=start_wall,
                camera_when=float(boundary.get("cameraWhen") or 0.0),
            )
        )
        frame_timeline = SessionDataRecorder._load_recorded_frame_timeline(
            project,
            start_perf=start_perf,
            start_wall=start_wall,
            boundary=recorded_boundary,
            nidaq_source=streams_dir / "nidaq.h5",
            camera_alignment=alignment.get("cameraNidaqAlignment"),
        )
        records = tuple(
            dict(record)
            for record in records
            if start_perf <= float(record["send_perf_time"]) <= end_perf
        )
        for record in records:
            record["metadata_generation_id"] = metadata_generation_id
            record["send_offset_seconds"] = (
                float(record["send_perf_time"]) - start_perf
            )
            SessionDataRecorder._annotate_trial_record_events(
                record,
                start_perf=start_perf,
                start_wall=start_wall,
                frame_timeline=frame_timeline,
            )

        trial_path = streams_dir / "trials.jsonl"
        SessionDataRecorder._atomic_write_json_lines(
            trial_path,
            Path(project.get_session_path().location),
            metadata_generation_id,
            records,
        )

        summary_path = streams_dir / "trial_summary.json"
        summary = dict(summary)
        summary["metadata_generation_id"] = metadata_generation_id
        atomic_write_json(
            summary_path,
            summary,
            session_dir=Path(project.get_session_path().location),
            generation_id=metadata_generation_id,
        )
        manifest_path = streams_dir / "stream_manifest.json"
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            session_dir = streams_dir.parent
            # Only these change after _write_session published the manifest: this method
            # rewrites the ledger and its summary, and persist_trial_tracking rewrites a
            # tracking file before every call. Every other entry keeps the size and hash
            # _write_session recorded, in the order it wrote them. Re-hashing them here
            # would drop what this list does not name (pressure, camera alignment, the
            # frame timing, nidaq.h5), and would accept a later edit to a published file
            # as if it had been published that way. Nothing else is added either, so a
            # raw latency stream _write_session left out, still being closed by its
            # writer then, stays out.
            rewritten = {
                path.relative_to(session_dir).as_posix(): path
                for path in (
                    trial_path,
                    summary_path,
                    *sorted((streams_dir / "tracking").glob("*.json")),
                )
                if path.is_file()
            }
            files = []
            for entry in manifest.get("files", ()):
                path = rewritten.pop(entry.get("path"), None)
                files.append(
                    entry
                    if path is None
                    else file_manifest_entry(path, relative_to=session_dir)
                )
            files.extend(
                file_manifest_entry(path, relative_to=session_dir)
                for path in rewritten.values()
            )
            manifest["files"] = files
            atomic_write_json(
                manifest_path,
                manifest,
                session_dir=streams_dir.parent,
                generation_id=metadata_generation_id,
            )

    def _clear_locked(self) -> None:
        self._armed = False
        self._project = None
        self._start_perf = None
        self._start_wall = None
        self._boundary = None
        self._device_events_since_start = 0
        self._board_gap_marks = {}
        self._pressure_samples_since_start = 0
        self._io_digital_samples_since_start = 0
        self._io_channel_map = None
        self._io_analog_spool = None
        self._io_analog_stops = []
        self._io_module_faults = []
        self._io_module_last_wrong = {}
        self._io_analog_divider_ratio = 1.0
        self._io_analog_modes = ()
        self._laser_rows = []
        self._log_rows = []
        self._nidaq_chunks = []
        self._nidaq_last_index = None
        self._nidaq_scratch = None
        self._nidaq_spool = None
        self._nidaq_spool_path = None
        self._nidaq_stats = self._new_nidaq_stats()
        self._live_tone_states = {}
        self._source_manifest = ()
        self._source_results = {}
        self._trial_records = ()
        self._trial_summary = {}
        self._metadata_generation_id = None
        self._pending_stop_end_perf = None
        self._nidaq_copy_until = None
        self._camera_exposure_seconds = {}

    def _drain_event_queue(self) -> tuple:
        rows = []
        while True:
            try:
                rows.append(self._event_queue.get_nowait())
            except Empty:
                return tuple(rows)

    def _on_structured_event(self, info, enqueued_perf_time: float) -> None:
        """Capture every accepted API event without dispatcher coalescing."""
        with self._event_capture_lock:
            if not self._event_capture_enabled:
                return
            perf_time = float(enqueued_perf_time)
            timestamp_method = "event_manager_enqueue_perf_counter"
            event_index = getattr(info, "index", None)
            try:
                indexed_perf = int(event_index) / 1e9
                if (
                    math.isfinite(indexed_perf)
                    and abs(indexed_perf - perf_time) <= 5.0
                ):
                    perf_time = indexed_perf
                    timestamp_method = "event_info_perf_counter_ns"
            except (TypeError, ValueError, OverflowError):
                pass
            event_when = getattr(info, "when", None)
            try:
                wall_time = float(event_when.timestamp())
            except (AttributeError, OSError, OverflowError, TypeError, ValueError):
                wall_time = time.time()
                timestamp_method += "_with_capture_wall_time"
            kind = getattr(info, "kind", "")
            try:
                event_id = int(kind)
            except (TypeError, ValueError):
                event_id = None
            kind_name = getattr(kind, "name", str(kind))
            try:
                self._event_queue.put_nowait((
                    perf_time,
                    wall_time,
                    str(kind_name),
                    event_id,
                    event_index,
                    self._payload_json(getattr(info, "context", None)),
                    timestamp_method,
                ))
            except Full:
                self._structured_event_overruns += 1

    def _on_device_message(
        self,
        kind,
        data,
        perf_time: float,
        wall_time: float,
    ) -> None:
        # The IO module's streams leave before any row work. Pressure leaves in
        # _append_device_event, after the payload has been JSON-encoded; at an
        # IO module's rate that encoding is most of the cost.
        name = getattr(kind, "name", None)
        if name == "IO_DIGITAL_STATE":
            return self._record_io_digital(data, perf_time, wall_time)
        if name == "IO_ANALOG_BLOCK":
            return self._record_io_analog(data, perf_time, wall_time)
        event_perf, event_wall = self._event_times(data, perf_time, wall_time)
        if name == "IO_ANALOG_STOPPED":
            # Rare, and kept in the device ring too, with its payload: this is the session's list.
            self._record_io_analog_stop(data, event_perf)
        elif name == "IO_MODULE_STATE":
            # Rare too, and it keeps its row below: this is the session's list of what went wrong.
            self._note_io_module_fault(data, event_perf)
        context = None
        if (
            getattr(kind, "name", None) == "STIMULUS_INPUTS"
            and isinstance(data, (tuple, list))
        ):
            data = {
                name: bool(value)
                for name, value in zip(_PELLET_STIMULUS_CHANNEL_NAMES, data)
            }
        if (
            getattr(kind, "name", None) in {"ACKNOWLEDGE", "COMMAND_REFUSED"}
            and isinstance(data, (tuple, list))
            and data
        ):
            context = data[0]
        self._append_device_event(
            event_perf,
            event_wall,
            "inbound",
            kind,
            data,
            context,
            None,
        )

    def _size_device_ring(self, *, io_session: bool) -> None:
        """Give the device ring the capacity this session needs, under the lock.

        An IO module adds its commands, results and clock-sync exchanges to the
        ring: at that traffic 100,000 rows last about 3.6 hours and 200,000 about
        seven. Without one the ring is as it was constructed.
        """
        capacity = self._base_device_event_capacity * (2 if io_session else 1)
        if capacity != self._device_event_capacity:
            self._device_event_capacity = capacity
            self._device_rows = deque(self._device_rows, maxlen=capacity)

    @staticmethod
    def _event_times(data, perf_time, wall_time):
        """(perf, wall) of the event a decoded message reports.

        The board-aligned time the Source carries, else when the host received
        it: the Source's own stamps from the CAN reader, else the handler's.
        """
        source_index = getattr(data, "index", None)
        source_timestamp_ns = getattr(data, "timestamp_ns", None)
        host_receive_perf = (
            source_index / 1e9
            if isinstance(source_index, int) and source_index > 0
            else float(perf_time)
        )
        host_receive_wall = (
            source_timestamp_ns / 1e9
            if isinstance(source_timestamp_ns, int) and source_timestamp_ns > 0
            else float(wall_time)
        )
        event_perf = getattr(data, "event_perf_time", None)
        try:
            event_perf = float(event_perf)
        except (TypeError, ValueError):
            event_perf = host_receive_perf
        if not math.isfinite(event_perf):
            event_perf = host_receive_perf
        # Preserve a wall-clock value on the same host/performance-clock model
        # used for the event. Raw receive clocks are stored separately by
        # _append_device_event.
        return event_perf, host_receive_wall + event_perf - host_receive_perf

    def _record_io_digital(self, data, perf_time, wall_time) -> None:
        """Append one GPIO_READ of an IO module to the digital ring.

        Called on the MessageHandler thread, which delivers the decoded messages
        and is not the CAN decode thread, so like _record_pressure it takes only
        the recorder's lock and does no formatting: every value goes in numeric
        and is rendered once, at finalization. The ring is the module's alone;
        commands, results and pulse status are rare and stay in the device ring.
        """
        event_perf, event_wall = self._event_times(data, perf_time, wall_time)
        boot_id = getattr(data, "board_boot_id", None)
        self._note_board_gap_total(boot_id, getattr(data, "board_sequence_status", None))
        kind = getattr(data, "board_timestamp_kind", None)
        with self._lock:
            self._io_digital.append((
                event_perf,
                event_wall,
                int(getattr(data, "board_address", 0) or 0),
                int(getattr(data, "state", 0) or 0),
                _BOARD_TIMESTAMP_KINDS.index(kind) if kind in _BOARD_TIMESTAMP_KINDS else -1,
                int(bool(getattr(data, "coalesced", False))),
                event_perf,
                _finite_or(getattr(data, "board_aligned_perf_time", None), -1.0),
                int(_finite_or(boot_id, -1)),
                int(_finite_or(getattr(data, "board_sequence", None), -1)),
                int(_finite_or(getattr(data, "board_time_us", None), -1)),
            ))
            if (
                self._start_perf is not None
                and event_perf >= self._start_perf
            ):
                self._io_digital_samples_since_start += 1

    def _record_io_analog(self, data, perf_time, wall_time) -> None:
        """Hand an ANALOG_BLOCK to the analog spool, out of the device ring.

        The blocks come 500 a second, on the MessageHandler thread, which delivers
        the decoded messages and is not the CAN decode thread. The spool only
        queues, so this does no disk work, and the one lock it takes is the gap
        note's. Between sessions, and for a session with no IO modules, there is
        no spool and the block is dropped. What the sequence tracker saw is
        counted either way, since a loss shows on whichever frame arrives next.
        """
        self._note_board_gap_total(
            getattr(data, "board_boot_id", None),
            getattr(data, "board_sequence_status", None),
        )
        spool = self._io_analog_spool
        if spool is not None:
            spool.append(data, perf_time)

    def _record_io_analog_stop(self, data, event_perf) -> None:
        """Add an IO_ANALOG_STOPPED to the session's stops.

        A stop is a dict of what the board or the host said: module, boot, board
        time of the frame that showed it, why, by which means ("flag" when the
        board said so, "silence" when the blocks stopped coming), the host's time
        for it, and `resumed_board_us`, the board time of the block that showed a
        stop found by silence to have been a gap in the stream, else None. That
        is the module's monitor's to say: it is filled in at stop() from the
        monitor (see _io_analog_stops_with_resumption), not from the blocks that
        come after the message, which can be many ms behind the frame that showed
        the stop. A flagged stop holds, as it does in the monitor.
        """
        stop = {
            "board_address": int(getattr(data, "board_address", 0) or 0),
            "board_boot_id": _optional_int(getattr(data, "board_boot_id", None)),
            "board_time_us": _optional_int(getattr(data, "board_time_us", None)),
            "reason": str(getattr(data, "reason", "") or ""),
            "reason_code": int(getattr(data, "reason_code", 0) or 0),
            "detected_by": str(getattr(data, "detected_by", "") or ""),
            "perf_time": event_perf,
            "resumed_board_us": None,
        }
        with self._lock:
            if not self._armed:
                return
            self._io_analog_stops.append(stop)

    def _note_io_module_fault(self, data, event_perf) -> None:
        """Note what an IO_MODULE_STATE says is wrong with its module now, as (module, what, time).

        `what` is a tuple, empty for a healthy module, since a later state clears what an earlier one said
        and what stands at the start counts. What the notes mean for the session is settled at finalization,
        since the start is committed after the first frames it is timed by (see _io_module_fault_failure). A
        state is posted on any change, the duties included, so a note is added only when what is wrong
        with that module differs from its last.
        """
        wrong = _io_module_wrong(data)
        address = int(getattr(data, "board_address", 0) or 0)
        with self._lock:
            if not self._armed:
                return
            if wrong != self._io_module_last_wrong.get(address, ()):
                self._io_module_faults.append((address, wrong, event_perf))
            self._io_module_last_wrong[address] = wrong

    def _seed_io_module_faults(self) -> None:
        """Note what the hardware model holds wrong with the IO modules, as this session is armed.

        A fault posted between the Record check and arm was dropped by _note_io_module_fault, and no state
        comes again until something changes. So this goes after arm and with the recorder's lock free: the
        model reads each message before the recorder does, so what the recorder dropped is in its answer.
        It goes in with arm's own time, which is before the start, so it stands at the start. A module
        with a state read since arm keeps that: it is newer than this answer. Looked up as the channel map
        is. A model that has gone or cannot answer seeds nothing and costs arm nothing.
        """
        arm_perf = time.perf_counter()
        model = self._hardware_model
        if model is None or inspect.getattr_static(model, "io_module_states", None) is None:
            return
        try:
            seeds = [(int(address), _io_module_wrong(state)) for address, state in model.io_module_states.items()]
        except Exception:
            logging.getLogger(__name__).exception(
                "The IO modules' states could not be read at arm; "
                "a fault posted just before it is not known to the session")
            return
        with self._lock:
            for address, wrong in seeds:
                if wrong and address not in self._io_module_last_wrong:
                    self._io_module_last_wrong[address] = wrong
                    self._io_module_faults.append((address, wrong, arm_perf))

    def _io_analog_monitor_resumptions(self) -> dict:
        """What the IO modules' analog monitors say of their stops: (module, boot, board time of the frame
        that showed the stop) -> the board time of the block that showed it a gap, or None.

        Looked up as the channel map is, and with the recorder's lock free, since the model has locks of
        its own. A model that has gone, or cannot answer, gives {}: every stop is then reported as a
        stop, the safe error.
        """
        model = self._hardware_model
        if model is None or inspect.getattr_static(model, "io_analog_stops", None) is None:
            return {}
        try:
            return {
                (address, stop.boot_id, stop.board_us): stop.resumed_board_us
                for address, stops in model.io_analog_stops().items()
                for stop in stops
            }
        except Exception:
            logging.getLogger(__name__).exception(
                "The IO module analog stops could not be read; "
                "every stop is recorded as one the stream did not come back from")
            return {}

    @staticmethod
    def _io_analog_stops_with_resumption(stops, resumptions) -> tuple:
        """The stops as copies, each with the monitor's `resumed_board_us` where it names the stop."""
        resumed = []
        for stop in stops:
            stop = dict(stop)
            stop["resumed_board_us"] = resumptions.get(
                (stop["board_address"], stop["board_boot_id"], stop["board_time_us"]))
            resumed.append(stop)
        return tuple(resumed)

    def _close_io_analog_spool(self) -> Optional[IoAnalogSnapshot]:
        """End the analog spool, if one is open, and say what it kept.

        The spool stays where it is until the session is cleared, so a second call
        is safe and keeps the same blocks; only its `late_blocks` can differ, being
        the blocks that came after the first call. Call it with the recorder's lock
        free: the first call waits for the spool's writer, which is writing to disk.
        """
        spool = self._io_analog_spool
        return None if spool is None else spool.close()

    def _io_analog_settings(self):
        """(divider ratio, modes) of the IO modules' analog inputs, from the hardware configuration.

        A ratio of 1.0 and no modes, which means every input reads volts, when the
        model has no such settings or cannot answer. Looked up as the channel map is.
        """
        model = self._hardware_model
        if model is None:
            return 1.0, ()
        try:
            ratio, modes = 1.0, ()
            if inspect.getattr_static(model, "io_module_analog_divider_ratio", None) is not None:
                ratio = float(model.io_module_analog_divider_ratio)
            if inspect.getattr_static(model, "io_module_analog_modes", None) is not None:
                modes = tuple(str(mode) for mode in model.io_module_analog_modes)
            return ratio, modes
        except Exception:
            logging.getLogger(__name__).exception(
                "The IO module analog settings could not be read; the session is recorded "
                "with a divider ratio of 1 and every input in volts")
            return 1.0, ()

    def _io_channel_map_record(self) -> Optional[dict]:
        """The IO modules' channel map as plain data, or None when there are none.

        Looked up without calling the model's __getattr__: an Events-based model
        answers a missing instance attribute with EventsException (or a fresh
        slot), never AttributeError. A model that cannot answer costs the
        session its map and nothing else.
        """
        model = self._hardware_model
        if model is None or inspect.getattr_static(model, "io_channel_map", None) is None:
            return None
        try:
            channel_map = model.io_channel_map
            return None if channel_map is None else channel_map.as_record()
        except Exception:
            logging.getLogger(__name__).exception(
                "The IO module channel map could not be read; "
                "the session is recorded without it")
            return None

    def _record_pressure(
        self, perf_time, wall_time, data, event_perf, board_aligned_perf,
    ) -> None:
        """Append one FSR sample to the pressure ring.

        Called on the CAN decode thread, so it takes the same lock the device
        ring uses and does no formatting: every value goes in numeric and is
        rendered once, at finalization.
        """
        def numeric(value, fallback=-1):
            try:
                value = float(value)
            except (TypeError, ValueError):
                return fallback
            return value if math.isfinite(value) else fallback

        with self._lock:
            self._pressure.append((
                float(perf_time),
                float(wall_time),
                int(getattr(data, "instance", 0) or 0),
                int(getattr(data, "pressure", 0) or 0),
                numeric(event_perf, float(perf_time)),
                numeric(board_aligned_perf, numeric(event_perf, float(perf_time))),
                int(numeric(getattr(data, "board_sequence", None))),
                int(numeric(getattr(data, "board_time_us", None))),
                int(numeric(getattr(data, "board_boot_id", None))),
            ))
            if (
                self._start_perf is not None
                and float(perf_time) >= self._start_perf
            ):
                self._pressure_samples_since_start += 1

    def _on_hardware_device_event(
        self,
        direction,
        kind,
        data,
        context,
        target,
        perf_time,
        wall_time,
    ) -> None:
        self._append_device_event(
            perf_time,
            wall_time,
            direction,
            kind,
            data,
            context,
            target,
        )

    def _append_device_event(
        self,
        perf_time,
        wall_time,
        direction,
        kind,
        data,
        context,
        target,
    ) -> None:
        kind_name = kind.name if isinstance(kind, Enum) else str(kind)
        target_name = target.name if isinstance(target, Enum) else target
        device_timestamp = getattr(
            data, "timestamp_ns", getattr(data, "timestamp", None),
        )
        device_index = getattr(data, "index", None)
        # Containers such as list expose ``index`` as a method. Only a concrete
        # device-provided value belongs in the CSV column.
        if callable(device_index):
            device_index = None
        payload_json = self._payload_json(data)
        host_receive_perf = getattr(data, "index", None)
        if isinstance(host_receive_perf, int) and host_receive_perf > 0:
            host_receive_perf = host_receive_perf / 1e9
        else:
            host_receive_perf = float(perf_time)
        kernel_receive_wall_ns = getattr(data, "timestamp_ns", None)
        if not isinstance(kernel_receive_wall_ns, int) or kernel_receive_wall_ns <= 0:
            kernel_receive_wall_ns = None
        host_receive_wall = (
            kernel_receive_wall_ns / 1e9
            if kernel_receive_wall_ns is not None
            else float(wall_time)
        )
        board_aligned_perf = getattr(data, "board_aligned_perf_time", None)
        event_perf = getattr(data, "event_perf_time", perf_time)
        try:
            event_perf = float(event_perf)
        except (TypeError, ValueError):
            event_perf = float(perf_time)
        if not math.isfinite(event_perf):
            event_perf = float(perf_time)
        sequence_status = getattr(data, "board_sequence_status", None)
        self._note_board_gap_total(
            getattr(data, "board_boot_id", None), sequence_status,
        )
        if kind_name == "PRESSURE_READING":
            # Pressure is ~166 Hz across the two sensors and made up 98% of
            # every device row a session wrote, which overran the shared
            # ring in about ten minutes and buried the readings in a 93 MB
            # CSV of mostly-empty columns. It gets its own compact stream.
            self._record_pressure(
                perf_time, wall_time, data, event_perf, board_aligned_perf,
            )
            return
        with self._lock:
            if len(self._device_rows) == self._device_rows.maxlen:
                self._device_event_overruns += 1
            if (
                self._start_perf is not None
                and float(perf_time) >= self._start_perf
            ):
                self._device_events_since_start += 1
            self._device_rows.append((
                float(perf_time),
                float(wall_time),
                str(direction),
                kind_name,
                "" if target_name is None else str(target_name),
                "" if context is None else str(context),
                device_timestamp,
                device_index,
                payload_json,
                host_receive_perf,
                host_receive_wall,
                kernel_receive_wall_ns,
                getattr(data, "board_boot_id", None),
                getattr(data, "board_sequence", None),
                getattr(data, "board_time_us", None),
                getattr(data, "board_timestamp_kind", None),
                board_aligned_perf,
                getattr(data, "board_clock_model_id", None),
                getattr(data, "board_clock_uncertainty_seconds", None),
                self._payload_json(sequence_status or {}),
                event_perf,
                getattr(data, "timestamp_method", "host_receive_perf_time"),
                getattr(data, "timing_confidence", "host_timestamp"),
            ))

    def _note_board_gap_total(self, boot_id, status) -> None:
        """Remember how many messages the live tracker found a board boot missing.

        The tracker sees every frame a board sends with a timing trailer. A loss
        shows up on whichever frame arrives next, and not every frame is a
        device.csv row: pressure readings go to their own stream and the
        no-op frames are never recorded, so the rows alone cannot total the
        loss. Each frame's status carries the tracker's running total for the
        boot (gap_total), so this keeps the first and the latest total seen
        since the session started; their difference is the loss counted during
        the session, and it does not depend on which frames were recorded. A
        loss shown on the first frame of a boot is not counted, since it may
        have happened before the session.
        """
        if boot_id is None or not isinstance(status, dict):
            return
        total = status.get("gap_total")
        if not isinstance(total, int) or isinstance(total, bool):
            return
        with self._lock:
            marks = self._board_gap_marks.get(boot_id)
            if marks is None:
                self._board_gap_marks[boot_id] = [total, total]
            elif total > marks[1]:
                marks[1] = total

    def _board_sequence_gap_records(self) -> list:
        """alignment.json's boardSequenceGaps: [{bootId, missing}], one per boot seen.

        The caller holds self._lock."""
        return [
            {"bootId": int(boot_id), "missing": int(latest - first)}
            for boot_id, (first, latest) in sorted(self._board_gap_marks.items())
        ]

    @classmethod
    def _payload_json(cls, value) -> str:
        return json.dumps(
            cls._json_safe(value),
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def _json_safe(cls, value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, UUID):
            return str(value)
        if dataclasses.is_dataclass(value):
            return {
                field.name: cls._json_safe(getattr(value, field.name))
                for field in dataclasses.fields(value)
            }
        if isinstance(value, dict):
            return {
                str(key): cls._json_safe(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [cls._json_safe(item) for item in value]
        if hasattr(value, "__dict__"):
            return {
                str(key): cls._json_safe(item)
                for key, item in vars(value).items()
                if not str(key).startswith("_")
            }
        return str(value)

    def _on_laser_trace(self, trace) -> None:
        perf_time = (
            time.perf_counter()
            if getattr(trace, "origin_perf_time", None) is None
            else float(trace.origin_perf_time)
        )
        wall_time = (
            time.time()
            if getattr(trace, "origin_wall_time", None) is None
            else float(trace.origin_wall_time)
        )
        x_values = trace.x_values or (0.0,)
        count = max(
            len(x_values),
            len(trace.command_volts),
            len(trace.diode_volts),
            len(trace.command_copy_volts),
            1,
        )
        with self._lock:
            if not self._armed:
                return
            for index in range(count):
                offset = float(x_values[index]) if index < len(x_values) else 0.0
                self._laser_rows.append((
                    perf_time + offset,
                    wall_time + offset,
                    getattr(trace, "event", "trace"),
                    trace.channel_id.value,
                    trace.source,
                    self._value_at(trace.command_volts, index),
                    self._value_at(trace.diode_volts, index),
                    self._value_at(trace.command_copy_volts, index),
                    trace.output_name,
                    trace.output_value,
                    getattr(trace, "operation_id", ""),
                    getattr(trace, "context_json", "{}"),
                    getattr(
                        trace, "timestamp_method", "laser_event_perf_counter"
                    ),
                    getattr(trace, "timing_confidence", "host_timestamp"),
                ))

    def _on_laser_property_changed(self, name, value, _) -> None:
        if name != self._laser_model.LAST_FEEDBACK_SAMPLE or value is None:
            return
        with self._lock:
            if self._armed:
                self._laser_rows.append((
                    time.perf_counter(),
                    time.time(),
                    "feedback",
                    value.channel_id.value,
                    "",
                    value.command_volts,
                    value.diode_volts,
                    value.command_copy_volts,
                    "",
                    None,
                    "",
                    "{}",
                    "laser_feedback_perf_counter",
                    "host_timestamp",
                ))

    @staticmethod
    def _value_at(values, index):
        return values[index] if index < len(values) else math.nan

    def end_nidaq_capture_after(self, end_perf: float) -> None:
        """Let the NI copies end once the spool holds samples
        _NIDAQ_TAIL_SECONDS past end_perf, the recording's last frame, rather
        than at stop(). stop() still joins the thread and closes the spool."""
        with self._lock:
            self._nidaq_copy_until = float(end_perf) + _NIDAQ_TAIL_SECONDS

    def _nidaq_copies_done(self) -> bool:
        with self._lock:
            last = self._nidaq_stats["last_perf_time"]
            return (
                self._nidaq_copy_until is not None
                and last is not None
                and last >= self._nidaq_copy_until
            )

    def _poll_nidaq(self) -> None:
        while not self._nidaq_stop.wait(0.01):
            self._copy_nidaq_once()
            if self._nidaq_copies_done():
                return
        self._copy_nidaq_once()

    def _copy_nidaq_once(self) -> None:
        tone_edges = ()
        try:
            ring = self._nidaq_monitor.sample_ring
            destination = self._nidaq_scratch
            expected_shape = (max(1, len(ring.channel_names)), ring.capacity)
            if destination is None or destination.shape != expected_shape:
                destination = np.empty(expected_shape, dtype=np.float32)
                self._nidaq_scratch = destination
            read = ring.copy_since(self._nidaq_last_index, destination)
            if read is None:
                return
            if read.sample_count <= 0:
                return
            indices = np.arange(
                read.start_sample_index,
                read.end_sample_index,
                dtype=np.int64,
            )
            # One task-start anchor defines the whole hardware epoch. Block
            # publication timestamps remain diagnostics and never re-anchor the
            # sample timeline.
            perf_times = read.perf_times(indices)
            wall_times = read.wall_times(indices)
            with self._lock:
                if self._armed and self._nidaq_spool is not None:
                    if (
                        read.overrun_samples
                        or (
                            self._nidaq_last_index is not None
                            and read.start_sample_index != self._nidaq_last_index
                        )
                    ):
                        self._live_tone_states = {}
                    self._append_nidaq_spool_locked(
                        indices,
                        perf_times,
                        wall_times,
                        destination[:len(ring.channel_names), :read.sample_count],
                        tuple(ring.channel_names),
                        read,
                    )
                    tone_edges = self._validated_live_tone_edges(
                        indices,
                        perf_times,
                        wall_times,
                        destination[:len(ring.channel_names), :read.sample_count],
                        tuple(ring.channel_names),
                        float(ring.sample_rate_hz),
                    )
                    self._nidaq_last_index = read.end_sample_index
            callback = self._nidaq_tone_edge_callback
            if callback is not None:
                for edge in tone_edges:
                    try:
                        callback(**edge)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Unable to publish validated NI-DAQ tone edge",
                        )
        except Exception as error:
            with self._lock:
                message = f"{type(error).__name__}: {error}"
                stats = self._nidaq_stats
                stats["first_error"] = stats["first_error"] or message
                stats["last_error"] = message
                stats["error_count"] += 1
            logging.getLogger(__name__).exception("Unable to collect NI-DAQ session samples")

    def _validated_live_tone_edges(
        self, indices, perf_times, wall_times, values, channel_names, sample_rate,
    ):
        """Return exact onsets after rejecting sub-2 ms digital glitches."""
        minimum_samples = max(
            2,
            int(math.ceil(sample_rate * _MINIMUM_VALID_TONE_PULSE_SECONDS)),
        )
        start_perf = self._start_perf
        stop_perf = self._pending_stop_end_perf
        edges = []
        for channel in _LIVE_TONE_CHANNEL_NAMES:
            if channel not in channel_names:
                continue
            state = self._live_tone_states.setdefault(channel, {
                "high": False,
                "count": 0,
                "emitted": False,
                "sample_index": None,
                "perf_time": None,
                "wall_time": None,
            })
            samples = np.asarray(
                values[channel_names.index(channel)], dtype=np.float32,
            ) >= 0.5
            for position, high in enumerate(samples):
                if not high:
                    state.update(high=False, count=0, emitted=False)
                    continue
                if not state["high"]:
                    state.update(
                        high=True,
                        count=0,
                        emitted=False,
                        sample_index=int(indices[position]),
                        perf_time=float(perf_times[position]),
                        wall_time=float(wall_times[position]),
                    )
                state["count"] += 1
                if state["emitted"] or state["count"] < minimum_samples:
                    continue
                state["emitted"] = True
                edge_perf = state["perf_time"]
                if start_perf is not None and edge_perf < start_perf:
                    continue
                if stop_perf is not None and edge_perf > stop_perf:
                    continue
                edges.append({
                    "channel": channel,
                    "perf_time": edge_perf,
                    "wall_time": state["wall_time"],
                    "sample_index": state["sample_index"],
                })
        return tuple(edges)

    def _stop_nidaq_thread(self) -> None:
        thread = self._nidaq_thread
        if thread is None:
            return
        self._nidaq_stop.set()
        if thread is not threading.current_thread():
            thread.join(10.0)
        if thread.is_alive():
            with self._lock:
                message = "NI-DAQ recorder thread did not stop within 10 seconds"
                self._nidaq_stats["worker_failed"] = True
                self._nidaq_stats["last_error"] = message
                self._nidaq_stats["first_error"] = (
                    self._nidaq_stats["first_error"] or message
                )
            raise RuntimeError(message)
        with self._lock:
            self._close_nidaq_spool_locked()
        self._nidaq_thread = None
        self._nidaq_stop.clear()

    @staticmethod
    def _new_nidaq_stats():
        return {
            "sample_count": 0,
            "first_sample_index": None,
            "last_sample_index": None,
            "first_perf_time": None,
            "last_perf_time": None,
            "gap_count": 0,
            "overrun_samples": 0,
            "first_error": None,
            "last_error": None,
            "error_count": 0,
            "worker_failed": False,
        }

    def _open_nidaq_spool_locked(self) -> None:
        ring = self._nidaq_monitor.sample_ring
        if not tuple(ring.channel_names):
            return
        if self._project is None or self._metadata_generation_id is None:
            return
        session_dir = Path(self._project.get_session_path().location)
        path = (
            session_dir / ".staging" / self._metadata_generation_id
            / "streams" / "nidaq_capture.h5"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        output = h5py.File(path, "w")
        # Open for the whole recording, in the process where NI-DAQmx's CEIP
        # client starts processes (hdf5_inheritance says why).
        mark_close_on_exec(output)
        channel_count = len(ring.channel_names)
        for name, dtype in (
            ("sample_index", np.int64),
            ("perf_time", np.float64),
            ("wall_time", np.float64),
            ("epoch", np.uint64),
            ("block_observation_perf_time", np.float64),
            ("block_observation_wall_time", np.float64),
            ("block_observation_raw_time", np.float64),
            ("block_newest_read_start_index", np.int64),
        ):
            output.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype,
                                  chunks=True)
        output.create_dataset(
            "values",
            shape=(channel_count, 0),
            maxshape=(channel_count, None),
            dtype=np.float32,
            chunks=(channel_count, max(1, min(ring.capacity, 65536))),
        )
        output.attrs["channel_names"] = tuple(ring.channel_names)
        output.attrs["sample_rate_hz"] = float(ring.sample_rate_hz)
        self._nidaq_spool = output
        self._nidaq_spool_path = path

    def _append_nidaq_spool_locked(
        self, indices, perf_times, wall_times, values, channel_names, read,
    ) -> None:
        output = self._nidaq_spool
        if output is None:
            return
        count = len(indices)
        start = int(output["sample_index"].shape[0])
        end = start + count
        observations = {
            "sample_index": indices,
            "perf_time": perf_times,
            "wall_time": wall_times,
            "epoch": np.full(count, read.epoch, dtype=np.uint64),
            "block_observation_perf_time": np.full(
                count, read.source_perf_time, dtype=np.float64,
            ),
            "block_observation_wall_time": np.full(
                count, read.source_wall_time, dtype=np.float64,
            ),
            "block_observation_raw_time": np.full(
                count, getattr(read, "source_raw_time", math.nan), dtype=np.float64,
            ),
            # Which read the stamps are: a copy can hold several, and the stamps
            # bound the sample before the newest (clocks.block_stamps_from_runs).
            "block_newest_read_start_index": np.full(
                count, int(getattr(read, "source_start_sample_index", -1)), dtype=np.int64,
            ),
        }
        dataset_names = (*observations, "values")
        try:
            for name, data in observations.items():
                dataset = output[name]
                dataset.resize((end,))
                dataset[start:end] = data
            dataset = output["values"]
            dataset.resize((len(channel_names), end))
            dataset[:, start:end] = values
            output.flush()
        except Exception:
            # All datasets share one committed length. Restore it before the
            # caller retries the same ring range.
            for name in dataset_names:
                dataset = output[name]
                shape = (len(channel_names), start) if name == "values" else (start,)
                dataset.resize(shape)
            output.flush()
            raise
        stats = self._nidaq_stats
        stats["sample_count"] += count
        stats["first_sample_index"] = (
            int(indices[0]) if stats["first_sample_index"] is None
            else stats["first_sample_index"]
        )
        stats["last_sample_index"] = int(indices[-1])
        stats["first_perf_time"] = (
            float(perf_times[0]) if stats["first_perf_time"] is None
            else stats["first_perf_time"]
        )
        stats["last_perf_time"] = float(perf_times[-1])
        stats["gap_count"] = max(stats["gap_count"], int(read.gap_count))
        stats["overrun_samples"] += int(read.overrun_samples)

    def _close_nidaq_spool_locked(self) -> None:
        output, self._nidaq_spool = self._nidaq_spool, None
        if output is not None:
            output.flush()
            output.close()

    def _snapshot_nidaq_locked(self):
        if self._nidaq_spool_path is None:
            return tuple(self._nidaq_chunks)
        ring = self._nidaq_monitor.sample_ring
        stats = self._nidaq_stats
        return _NidaqSpoolSnapshot(
            path=self._nidaq_spool_path,
            channel_names=tuple(ring.channel_names),
            sample_rate_hz=float(ring.sample_rate_hz),
            **stats,
        )

    @staticmethod
    def _write_session(
        project,
        start_perf,
        start_wall,
        end_perf,
        device_rows,
        laser_rows,
        log_rows,
        nidaq_chunks,
        timing_plan=None,
        *,
        event_rows=(),
        pressure_columns=None,
        pressure_overruns=0,
        structured_event_overruns=0,
        device_event_overruns=0,
        board_sequence_gaps=(),
        source_manifest=(),
        source_results=None,
        boundary: Optional[SessionBoundary] = None,
        trial_records=(),
        trial_summary=None,
        metadata_generation_id=None,
        latency_events=None,
        latency_events_failure: str = "",
        camera_exposure_seconds=None,
        delivery_calibration=None,
        io_digital_columns=None,
        io_digital_overruns=0,
        io_channel_map=None,
        io_analog_snapshot: Optional[IoAnalogSnapshot] = None,
        io_analog_stops=(),
        io_module_faults=(),
        io_analog_divider_ratio=1.0,
        io_analog_modes=(),
    ):
        session_dir = Path(project.get_session_path().location)
        streams_dir = session_dir / "streams"
        logs_dir = session_dir / "logs"
        streams_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        metadata_generation_id = str(
            metadata_generation_id or f"{project.short_id}-legacy"
        )

        # The board clock chain is a fit, and pre-roll and post-roll rows are as
        # good as any, so it reads the rows from before the window trim. They are
        # not normalized here: a row of an unsupported shape outside the window
        # has always been dropped by the trim, and must not start failing
        # finalization now. The chain normalizes them inside its own guard.
        untrimmed_device_rows = tuple(device_rows)
        device_rows = tuple(
            row for row in untrimmed_device_rows if start_perf <= row[0] <= end_perf
        )
        event_rows = tuple(
            row for row in event_rows if start_perf <= row[0] <= end_perf
        )
        device_rows = tuple(
            SessionDataRecorder._normalize_device_row(row)
            for row in device_rows
        )
        # Rows arrive in the order the decoded-message callback fires, and
        # message kinds reach it by different paths: a stepper status received
        # before a servo status can be recorded after it. device.csv is a time
        # series on perf_time, the host receive time, so write it in that order.
        # The sort is stable, so rows with equal times keep their arrival order.
        device_rows = tuple(sorted(device_rows, key=lambda row: row[0]))
        # Rows arrive in the order the laser model tells them, and a manual
        # Run Pulse's waveform is told once the train has ended, stamped with
        # the time the pulse was asked for (LaserModel.run_pulse_train):
        # after any row told while it ran. laser.csv is a time series on
        # perf_time too; the sort is stable, so rows at the same time keep
        # the order they were told.
        laser_rows = tuple(sorted(
            (row for row in laser_rows if start_perf <= row[0] <= end_perf),
            key=lambda row: row[0],
        ))
        log_rows = tuple(
            row for row in log_rows if start_perf <= row[0] <= end_perf
        )
        pressure_columns = SessionDataRecorder._trim_pressure(
            pressure_columns, start_perf, end_perf,
        )
        io_digital = SessionDataRecorder._trim_io_digital(
            io_digital_columns, start_perf, end_perf,
        )
        # A session with an IO module has the file even when nothing was read
        # in it, so an empty stream is told from a missing one. One without has
        # no such file.
        io_digital_written = io_channel_map is not None or (
            io_digital_columns is not None
            and len(io_digital_columns["perf_time"]) > 0
        )
        # Only a session with an IO module gets the chain's event times, the columns that
        # say so and alignment.json schema 5. Any other session is written as it always was.
        io_session = io_digital_written or io_analog_snapshot is not None
        nidaq_perf = SessionDataRecorder._nidaq_perf_values(
            nidaq_chunks, start_perf, end_perf,
        )
        # The drift-corrected NI-to-host map of the session's stamps. Invalid,
        # with its reason, rather than raised when the spool cannot support one;
        # the anchor and every timeline below then use the epoch mapping as before.
        ni_fit = SessionDataRecorder._fit_nidaq_to_host(nidaq_chunks, end_perf=end_perf)
        board_clock_chain_record = SessionDataRecorder._board_clock_chain(
            untrimmed_device_rows, nidaq_chunks, ni_fit=ni_fit,
        )
        primary_exposure = (
            None
            if boundary is None or not camera_exposure_seconds
            else camera_exposure_seconds.get(boundary.primary_camera)
        )
        camera_nidaq_alignment = SessionDataRecorder._match_camera_nidaq_edge(
            boundary,
            start_perf,
            nidaq_chunks,
            ni_fit=ni_fit,
            # Read where the latches are used, not before: on a stream the
            # capture process still holds that costs up to a second.
            read_latency_stream=lambda: (
                SessionDataRecorder._read_primary_latency_stream(project, boundary)
            ),
            exposure_seconds=primary_exposure,
            delivery_calibration=delivery_calibration,
        )
        recorded_frame_timeline = (
            SessionDataRecorder._load_recorded_frame_timeline(
                project,
                start_perf=start_perf,
                start_wall=start_wall,
                boundary=boundary,
                nidaq_source=nidaq_chunks,
                camera_alignment=camera_nidaq_alignment,
            )
        )
        chain_frame_confidence = SessionDataRecorder._frame_association_confidence(
            recorded_frame_timeline, camera_nidaq_alignment,
        )
        tone_confirmation = SessionDataRecorder._correlate_tone_confirmations(
            device_rows,
            nidaq_chunks,
            start_perf=start_perf,
            end_perf=end_perf,
            start_wall=start_wall,
            boundary=boundary,
            camera_alignment=camera_nidaq_alignment,
            frame_timeline=recorded_frame_timeline,
            ni_fit=ni_fit,
        )
        # Everything above read the rows as they were captured. From here on, a
        # row the chain covers has the chain's event time. Which rows the session
        # holds and their order are settled by the captured times, which stay.
        chain_mapper, chain_refusal = (
            SessionDataRecorder._chain_event_mapper(board_clock_chain_record, ni_fit)
            if io_session else (None, "")
        )
        # Each stream is moved into a copy first, so that a mapper that fails part way leaves no
        # stream moved and the others not: finalization never fails on the chain, and the rows
        # keep their tier. The record then says the chain was not applied, and why.
        try:
            moved_device_rows, device_ni_seconds = SessionDataRecorder._apply_chain_tier(
                device_rows, chain_mapper,
            )
            moved_pressure = SessionDataRecorder._with_chain_times(pressure_columns, chain_mapper)
            moved_io_digital = SessionDataRecorder._with_chain_times(io_digital, chain_mapper)
            chain_applied = SessionDataRecorder._chain_tier_summary(
                moved_device_rows, device_ni_seconds, chain_mapper, chain_refusal,
            )
        except Exception as error:
            logging.getLogger(__name__).exception("The board clock chain could not be applied to the rows")
            chain_mapper, chain_refusal = None, SessionDataRecorder._chain_not_applied_reason(error)
            moved_device_rows, device_ni_seconds = device_rows, [None] * len(device_rows)
            moved_pressure = SessionDataRecorder._with_chain_times(pressure_columns, None)
            moved_io_digital = SessionDataRecorder._with_chain_times(io_digital, None)
            chain_applied = board_clock_chain.not_applied(chain_refusal)
        device_rows, pressure_columns, io_digital = moved_device_rows, moved_pressure, moved_io_digital
        if io_session:
            board_clock_chain_record = {**board_clock_chain_record, "applied": chain_applied}
        trial_records = tuple(
            dict(record)
            for record in trial_records
            if start_perf <= float(record["send_perf_time"]) <= end_perf
        )
        for record in trial_records:
            record["metadata_generation_id"] = metadata_generation_id
            record["send_offset_seconds"] = (
                float(record["send_perf_time"]) - start_perf
            )
            SessionDataRecorder._annotate_trial_record_events(
                record,
                start_perf=start_perf,
                start_wall=start_wall,
                frame_timeline=recorded_frame_timeline,
            )
        trial_perf = tuple(
            float(record["send_perf_time"])
            for record in trial_records
        )

        SessionDataRecorder._atomic_write_csv(
            streams_dir / "device.csv", session_dir, metadata_generation_id,
            (
                "perf_time",
                "offset_seconds",
                "wall_time",
                "direction",
                "kind",
                "target",
                "context",
                "device_timestamp",
                "device_index",
                "payload_json",
                "host_receive_perf_time",
                "host_receive_wall_time",
                "kernel_receive_wall_time_ns",
                "board_boot_id",
                "board_sequence",
                "board_time_us",
                "board_timestamp_kind",
                "board_aligned_perf_time",
                "board_aligned_wall_time",
                "board_recording_offset_seconds",
                "board_clock_model_id",
                "board_clock_uncertainty_seconds",
                "estimated_transport_delay_seconds",
                "board_sequence_status_json",
                "event_perf_time",
                "event_timestamp_method",
                "event_timing_confidence",
                "frame_id",
                "recorded_frame_index",
                "frame_relation",
                "frame_start_perf_time",
                "frame_start_offset_seconds",
                "frame_start_wall_time",
                "event_to_frame_start_seconds",
                "alignment_method",
                "alignment_confidence",
                *(("board_ni_seconds",) if io_session else ()),
            ),
            (
                (
                    perf,
                    perf - start_perf,
                    wall,
                    direction,
                    kind,
                    target,
                    context,
                    device_timestamp,
                    device_index,
                    payload,
                    host_receive_perf,
                    host_receive_wall,
                    kernel_receive_wall_ns,
                    board_boot_id,
                    board_sequence,
                    board_time_us,
                    board_timestamp_kind,
                    board_aligned_perf,
                    (
                        None
                        if board_aligned_perf is None
                        else start_wall + float(board_aligned_perf) - start_perf
                    ),
                    (
                        None
                        if board_aligned_perf is None
                        else float(board_aligned_perf) - start_perf
                    ),
                    board_clock_model_id,
                    board_clock_uncertainty,
                    SessionDataRecorder._transport_delay(
                        host_receive_perf, board_aligned_perf, event_perf, event_timestamp_method,
                    ),
                    board_sequence_status_json,
                    event_perf,
                    event_timestamp_method,
                    event_timing_confidence,
                    *SessionDataRecorder._csv_frame_alignment_fields(
                        SessionDataRecorder._event_alignment_record(
                            event_perf,
                            start_wall + event_perf - start_perf,
                            start_perf=start_perf,
                            start_wall=start_wall,
                            frame_timeline=recorded_frame_timeline,
                            method=event_timestamp_method,
                            confidence=SessionDataRecorder._association_confidence(
                                event_timing_confidence, chain_frame_confidence,
                            ),
                        )
                    ),
                    *((board_ni_seconds,) if io_session else ()),
                )
                for (
                    perf,
                    wall,
                    direction,
                    kind,
                    target,
                    context,
                    device_timestamp,
                    device_index,
                    payload,
                    host_receive_perf,
                    host_receive_wall,
                    kernel_receive_wall_ns,
                    board_boot_id,
                    board_sequence,
                    board_time_us,
                    board_timestamp_kind,
                    board_aligned_perf,
                    board_clock_model_id,
                    board_clock_uncertainty,
                    board_sequence_status_json,
                    event_perf,
                    event_timestamp_method,
                    event_timing_confidence,
                ), board_ni_seconds in zip(device_rows, device_ni_seconds)
            ),
        )
        SessionDataRecorder._atomic_write_csv(
            streams_dir / "events.csv", session_dir, metadata_generation_id,
            (
                "perf_time",
                "offset_seconds",
                "wall_time",
                "event_name",
                "event_id",
                "event_index",
                "context_json",
                "timestamp_method",
                "frame_id",
                "recorded_frame_index",
                "frame_relation",
                "frame_start_perf_time",
                "frame_start_offset_seconds",
                "frame_start_wall_time",
                "event_to_frame_start_seconds",
                "alignment_method",
                "alignment_confidence",
            ),
            (
                (
                    perf,
                    perf - start_perf,
                    wall,
                    event_name,
                    event_id,
                    event_index,
                    context,
                    timestamp_method,
                    *SessionDataRecorder._csv_frame_alignment_fields(
                        SessionDataRecorder._event_alignment_record(
                            perf,
                            wall,
                            start_perf=start_perf,
                            start_wall=start_wall,
                            frame_timeline=recorded_frame_timeline,
                            method=timestamp_method,
                            confidence="host_timestamp",
                        )
                    ),
                )
                for (
                    perf,
                    wall,
                    event_name,
                    event_id,
                    event_index,
                    context,
                    timestamp_method,
                ) in event_rows
            ),
        )
        SessionDataRecorder._atomic_write_json_lines(
            streams_dir / "trials.jsonl", session_dir, metadata_generation_id,
            trial_records,
        )
        trial_summary = {} if trial_summary is None else dict(trial_summary)
        trial_summary["metadata_generation_id"] = metadata_generation_id
        atomic_write_json(
            streams_dir / "trial_summary.json",
            trial_summary,
            session_dir=session_dir,
            generation_id=metadata_generation_id,
        )
        # The NI-DAQ timeline is read once for both streams that name their
        # NI sample: on a spooled session that is the whole spool's sample
        # index and time.
        pressure_perf = pressure_columns["perf_time"]
        nidaq_index = SessionDataRecorder._pressure_nidaq_indices(
            np.concatenate((
                pressure_perf,
                np.fromiter(
                    (row[0] for row in laser_rows), dtype=np.float64,
                    count=len(laser_rows)),
            )),
            nidaq_chunks,
            ni_fit=ni_fit,
        )
        pressure_nidaq_index = nidaq_index[:pressure_perf.size]
        laser_nidaq_index = nidaq_index[pressure_perf.size:]
        SessionDataRecorder._atomic_write_csv(
            streams_dir / "laser.csv", session_dir, metadata_generation_id,
            ("perf_time", "offset_seconds", "wall_time", "event", "channel", "source",
             "command_volts", "diode_volts", "command_copy_volts", "output_name",
             "output_value", "operation_id", "context_json", "timestamp_method",
             "timing_confidence", "frame_id", "recorded_frame_index",
             "frame_relation", "frame_start_perf_time",
             "frame_start_offset_seconds", "frame_start_wall_time",
             "event_to_frame_start_seconds", "alignment_method",
             "alignment_confidence", "nidaq_sample_index"),
            (
                (
                    perf,
                    perf - start_perf,
                    wall,
                    event,
                    channel,
                    source,
                    command,
                    diode,
                    copy,
                    output_name,
                    output_value,
                    operation_id,
                    context_json,
                    timestamp_method,
                    timing_confidence,
                    *SessionDataRecorder._csv_frame_alignment_fields(
                        SessionDataRecorder._event_alignment_record(
                            perf,
                            wall,
                            start_perf=start_perf,
                            start_wall=start_wall,
                            frame_timeline=recorded_frame_timeline,
                            method=timestamp_method,
                            confidence=timing_confidence,
                        )
                    ),
                    None if nidaq_sample < 0 else int(nidaq_sample),
                )
                for (
                    perf,
                    wall,
                    event,
                    channel,
                    source,
                    command,
                    diode,
                    copy,
                    output_name,
                    output_value,
                    operation_id,
                    context_json,
                    timestamp_method,
                    timing_confidence,
                ), nidaq_sample in zip(
                    (
                        SessionDataRecorder._normalize_laser_row(row)
                        for row in laser_rows
                    ),
                    laser_nidaq_index,
                )
            ),
        )
        SessionDataRecorder._atomic_write_csv(
            streams_dir / "pressure.csv", session_dir, metadata_generation_id,
            ("perf_time", "offset_seconds", "wall_time", "instance",
             "counts", "volts", "event_perf_time",
             "event_offset_seconds", "board_aligned_perf_time",
             "board_sequence", "board_time_us", "nidaq_sample_index",
             *(("board_ni_seconds", "board_boot_id") if io_session else ())),
            (
                (
                    float(perf),
                    float(perf) - start_perf,
                    float(wall),
                    int(instance),
                    int(counts),
                    # The board reports raw 12-bit ADC counts; the volts
                    # column saves every reader repeating the conversion.
                    int(counts) / _PRESSURE_ADC_FULL_SCALE
                    * _PRESSURE_REFERENCE_VOLTS,
                    float(event_perf),
                    float(event_perf) - start_perf,
                    None if board_perf < 0 else float(board_perf),
                    None if sequence < 0 else int(sequence),
                    None if board_us < 0 else int(board_us),
                    None if nidaq_index < 0 else int(nidaq_index),
                    *((
                        None if math.isnan(ni_seconds) else float(ni_seconds),
                        None if boot_id < 0 else int(boot_id),
                    ) if io_session else ()),
                )
                for perf, wall, instance, counts, event_perf, board_perf,
                    sequence, board_us, nidaq_index, ni_seconds, boot_id in zip(
                        pressure_columns["perf_time"],
                        pressure_columns["wall_time"],
                        pressure_columns["instance"],
                        pressure_columns["counts"],
                        pressure_columns["event_perf_time"],
                        pressure_columns["board_aligned_perf_time"],
                        pressure_columns["board_sequence"],
                        pressure_columns["board_time_us"],
                        pressure_nidaq_index,
                        pressure_columns["board_ni_seconds"],
                        pressure_columns["board_boot_id"],
                    )
            ),
        )
        # A failure to write either IO file fails its source, never the finalization of the session.
        io_digital_publish_error = ""
        if io_digital_written:
            try:
                atomic_publish_file(
                    streams_dir / "io_digital.csv",
                    # The rows are made anew on each call and never held as a
                    # tuple: the ring can hold millions of them.
                    lambda staged: SessionDataRecorder._write_csv(
                        staged,
                        _IO_DIGITAL_CSV_HEADER,
                        SessionDataRecorder._io_digital_rows(
                            io_digital,
                            start_perf=start_perf,
                            start_wall=start_wall,
                            frame_timeline=recorded_frame_timeline,
                            chain_frame_confidence=chain_frame_confidence,
                        ),
                    ),
                    session_dir=session_dir,
                    generation_id=metadata_generation_id,
                )
            except Exception as error:
                logging.getLogger(__name__).exception("streams/io_digital.csv could not be written")
                io_digital_publish_error = f"io_digital.csv could not be written: {type(error).__name__}: {error}"
        # As for io_digital.csv, an IO session has the file even with no block in
        # it. A spool that failed has none: it cannot be trusted, and the session
        # is finalized without it. The analog source's report is made from the
        # published file, the spool's counts and the session's stops, below.
        io_analog_error = "" if io_analog_snapshot is None else io_analog_snapshot.error
        io_analog_blocks, io_analog_gap_blocks, io_analog_longest_gap = _NidaqPerfSummary(0, None, None), 0, 0
        io_analog_file_error = io_analog_write_error = ""
        if io_analog_error:
            logging.getLogger(__name__).error(
                "The IO module analog spool failed (%s); streams/io_analog.h5 is not written",
                io_analog_error)
        elif io_analog_snapshot is not None or io_channel_map is not None:
            analog_names = () if io_channel_map is None else tuple(
                name for name, _ in sorted(
                    io_channel_map.get("analog", {}).items(), key=lambda item: item[1])
            )
            try:
                atomic_publish_file(
                    streams_dir / "io_analog.h5",
                    lambda staged: SessionDataRecorder._write_io_analog(
                        staged,
                        io_analog_snapshot,
                        start_perf,
                        end_perf,
                        mapper=chain_mapper,
                        divider_ratio=io_analog_divider_ratio,
                        modes=io_analog_modes,
                        channel_names=analog_names,
                    ),
                    session_dir=session_dir,
                    generation_id=metadata_generation_id,
                    validate=SessionDataRecorder._validate_io_analog_h5,
                )
            except Exception as error:
                logging.getLogger(__name__).exception("streams/io_analog.h5 could not be written")
                io_analog_write_error = f"io_analog.h5 could not be written: {type(error).__name__}: {error}"
            else:
                io_analog_blocks, io_analog_gap_blocks, io_analog_file_error, io_analog_longest_gap = (
                    SessionDataRecorder._io_analog_file_stats(streams_dir / "io_analog.h5")
                )
        SessionDataRecorder._annotate_tracking_event_files(
            streams_dir / "tracking",
            session_dir=session_dir,
            generation_id=metadata_generation_id,
            start_perf=start_perf,
            start_wall=start_wall,
            frame_timeline=recorded_frame_timeline,
        )

        def write_log(path):
            with path.open("w", encoding="utf-8") as stream:
                stream.write(
                    f"# metadata_generation_id={metadata_generation_id}\n"
                    f"# recording_start_perf={start_perf:.9f} "
                    f"recording_start_wall={start_wall:.9f} "
                    f"recording_end_perf={end_perf:.9f}\n"
                )
                for perf, _, message in log_rows:
                    stream.write(f"[+{perf - start_perf:.6f}s] {message}\n")

        atomic_publish_file(
            logs_dir / "session.log",
            write_log,
            session_dir=session_dir,
            generation_id=metadata_generation_id,
        )

        atomic_publish_file(
            streams_dir / "nidaq.h5",
            lambda path: SessionDataRecorder._write_nidaq(
                path, start_perf, start_wall, end_perf, nidaq_chunks, timing_plan,
            ),
            session_dir=session_dir,
            generation_id=metadata_generation_id,
            validate=SessionDataRecorder._validate_h5,
        )
        latency_dir = streams_dir / "latency"
        if latency_events is not None:
            # A failure here does not hold the session back: it is logged, the
            # session publishes without these rows, and the loss is handed to
            # the finalizer below so the latency status names it and the
            # session is marked incomplete.
            try:
                LatencyEventLog.write(latency_dir / "events.h5", latency_events)
            except Exception as error:
                latency_events_failure = f"{type(error).__name__}: {error}"
                logging.getLogger(__name__).exception(
                    "Latency events were not written; the latency status carries "
                    "the loss and the session publishes without them")
        # The latency analysis. It does not raise, and a failure becomes a
        # status in the metadata rather than a reason to hold the session back.
        # A lost events.h5 is passed in as `unwritten`, so the status reports
        # it instead of "absent".
        try:
            latency_status = finalize_session_latency(
                session_dir,
                primary_camera="" if boundary is None else str(boundary.primary_camera),
                session_id=project.short_id,
                unwritten=(
                    {"events": latency_events_failure} if latency_events_failure else None),
                exposure_seconds=primary_exposure,
                delivery_offset_seconds=(
                    None if delivery_calibration is None else delivery_calibration.offset_seconds),
                delivery_spread_seconds=(
                    None if delivery_calibration is None else delivery_calibration.spread_seconds),
                delivery_sessions=(
                    None if delivery_calibration is None else delivery_calibration.sessions),
            )
        except Exception as error:
            logging.getLogger(__name__).exception("Latency finalization failed")
            latency_status = {"status": "failed", "reasons": [f"{type(error).__name__}: {error}"]}
        # The capture and pose processes close their raw streams with no handshake, so
        # a close slower than the finalizer's open retry leaves a stream that is still
        # changing. Hashing it into the manifest would record bytes that then change,
        # and session.manifest would fail on the mismatch. A stream the finalizer could
        # not read is left unlisted; it stays on disk for the rebuild CLI.
        unlisted_latency = {
            str(item.get("path")) for item in (latency_status.get("unreadable") or ())
            if isinstance(item, dict)
        }
        if unlisted_latency:
            logging.getLogger(__name__).warning(
                "Latency streams left out of the stream manifest because they could not be read: %s",
                ", ".join(sorted(unlisted_latency)))
        source_results = {} if source_results is None else dict(source_results)
        nidaq_health = SessionDataRecorder._nidaq_stream_health(
            nidaq_chunks,
            start_perf=start_perf,
            end_perf=end_perf,
            saved_perf=nidaq_perf,
        )
        for source in source_manifest:
            source_id = str(source.get("id", ""))
            if not source_id.startswith("nidaq."):
                continue
            existing = dict(source_results.get(source_id, {}))
            existing_warnings = tuple(existing.get("warnings", ()))
            existing["warnings"] = tuple(dict.fromkeys(
                (*existing_warnings, *nidaq_health["warnings"])
            ))
            existing["diagnostics"] = {
                **nidaq_health["diagnostics"],
                **dict(existing.get("diagnostics", {})),
            }
            if not existing.get("failure"):
                existing["failure"] = nidaq_health["failure"]
            source_results[source_id] = existing
        if any(str(source.get("id", "")) == "io_module.analog" for source in source_manifest):
            analog_health = SessionDataRecorder._io_analog_health(
                io_analog_snapshot,
                io_analog_stops,
                start_perf=start_perf,
                end_perf=end_perf,
                blocks=len(io_analog_blocks),
                gap_blocks=io_analog_gap_blocks,
                file_error=io_analog_file_error,
                longest_gap_blocks=io_analog_longest_gap,
                write_error=io_analog_write_error,
            )
            existing = dict(source_results.get("io_module.analog", {}))
            existing["warnings"] = tuple(dict.fromkeys(
                (*tuple(existing.get("warnings", ())), *analog_health["warnings"])
            ))
            existing["diagnostics"] = {
                **analog_health["diagnostics"],
                **dict(existing.get("diagnostics", {})),
            }
            if not existing.get("failure"):
                existing["failure"] = analog_health["failure"]
            source_results["io_module.analog"] = existing
        io_module_failure = SessionDataRecorder._io_module_fault_failure(
            io_module_faults, start_perf=start_perf, end_perf=end_perf,
        )
        io_module_failure = "; ".join(filter(None, (
            io_module_failure,
            io_digital_publish_error,
            SessionDataRecorder._io_digital_lost_spans(
                io_digital, start_perf=start_perf, end_perf=end_perf, ring_rolled=io_digital_overruns > 0,
            ) if io_digital_written else "",
        )))
        has_digital_source = any(str(source.get("id", "")) == "io_module.digital" for source in source_manifest)
        if io_module_failure and has_digital_source:
            existing = dict(source_results.get("io_module.digital", {}))
            existing["failure"] = "; ".join(filter(None, (existing.get("failure"), io_module_failure)))
            source_results["io_module.digital"] = existing
        finalized_sources = SessionDataRecorder._finalize_source_manifest(
            session_dir,
            source_manifest,
            source_results,
            start_perf=start_perf,
            end_perf=end_perf,
            device_perf=tuple(row[0] for row in device_rows),
            laser_perf=tuple(row[0] for row in laser_rows),
            log_perf=tuple(row[0] for row in log_rows),
            trial_perf=trial_perf,
            nidaq_perf=nidaq_perf,
            nidaq_chunks=nidaq_chunks,
            device_event_overruns=device_event_overruns,
            io_digital_perf=io_digital["perf_time"],
            io_digital_overruns=io_digital_overruns,
            io_analog_perf=io_analog_blocks,
            io_analog_overruns=0 if io_analog_snapshot is None else io_analog_snapshot.overrun_blocks,
            io_analog_gaps=io_analog_gap_blocks,
        )
        incomplete_reasons = []
        # The decoded device ring is a retention window, not an acquisition
        # fault. It rolls once a session outlives the window - about ten
        # minutes at the 171 events/s this rig produces - and a session was
        # then marked incomplete purely for having run long, which says
        # nothing about whether the cameras, the pose path or the writers
        # did their job. Reported as retention below so the loss stays
        # visible without being confused for a failure.
        retention = []
        if device_event_overruns:
            retention.append({
                "source": "device_events",
                "stream": "device.csv",
                "dropped": int(device_event_overruns),
                "reason": "session outlived the decoded device event ring",
            })
            logging.getLogger(__name__).warning(
                "device event ring rolled; the newest events were kept "
                "and %s older one(s) were dropped", device_event_overruns)
        if pressure_overruns:
            retention.append({
                "source": "pressure_samples",
                "stream": "pressure.csv",
                "dropped": int(pressure_overruns),
                "reason": "session outlived the pellet-board FSR ring",
            })
            logging.getLogger(__name__).warning(
                "pressure ring rolled; the newest samples were kept "
                "and %s older one(s) were dropped", pressure_overruns)
        if io_digital_overruns:
            retention.append({
                "source": "io_digital",
                "stream": "io_digital.csv",
                "dropped": int(io_digital_overruns),
                "reason": "session outlived the IO module digital ring",
            })
            logging.getLogger(__name__).warning(
                "IO module digital ring rolled; the newest reads were kept "
                "and %s older one(s) were dropped", io_digital_overruns)
        if structured_event_overruns:
            incomplete_reasons.append(
                "structured application event queue overran by "
                f"{structured_event_overruns} event(s)"
            )
        for source in finalized_sources:
            source_id = source.get("id", "unknown")
            if source["persistenceStatus"] != "written":
                incomplete_reasons.append(_persistence_reason(source))
            # NI-DAQ and the IO module's streams carry their gaps as warnings. For
            # the IO module a stop is the failure, and it is the source's own.
            if source["gapCount"] and not str(source_id).startswith(("nidaq.", "io_module.")):
                incomplete_reasons.append(
                    f"{source_id} reported {source['gapCount']} acquisition gap(s)"
                )
            if (source["overrunCount"]
                    and not str(source_id).startswith(("nidaq.", "io_module."))
                    and source_id != "device"):
                # Same reasoning as the ring above: the device source's
                # overrun is that ring rolling, counted a second time, and the
                # IO module digital ring's is retention too. Analog blocks the
                # spool gave up are gaps in the file, and warn.
                incomplete_reasons.append(
                    f"{source_id} overran by {source['overrunCount']} sample/event(s)"
                )
        if io_module_failure and not has_digital_source:
            # IO enabled after the manifest was made: no source to carry it, and data was lost all the same.
            incomplete_reasons.append(io_module_failure)
        if latency_events_failure:
            # The latency record is part of the session: a lost events.h5 makes
            # the session incomplete, however the rest of it was written.
            incomplete_reasons.append(
                f"streams/latency/events.h5 not written: {latency_events_failure}")
        alignment = {
            # 5 is 4 with the chain's event times in the streams, and only an IO session has those.
            "schemaVersion": 5 if io_session else 4,
            "metadataGenerationId": metadata_generation_id,
            "canonicalBoundary": {
                "source": "primary_camera_recorded_frames",
                "clock": "time.perf_counter",
                "startPerfTime": start_perf,
                "endPerfTime": end_perf,
                "startWallTime": start_wall,
                "endWallTime": start_wall + (end_perf - start_perf),
                "primaryCamera": (
                    None if boundary is None else boundary.primary_camera
                ),
                "primaryFrameId": (
                    None if boundary is None else boundary.primary_frame_id
                ),
                "cameraWhen": None if boundary is None else boundary.camera_when,
                "nidaqSampleIndex": camera_nidaq_alignment.get(
                    "matchedSampleIndex"
                ),
            },
            "streams": {
                "nidaq": SessionDataRecorder._alignment_entry(
                    "nidaq.h5",
                    nidaq_perf,
                    start_perf,
                    "NI-DAQ ring reconstructed on time.perf_counter",
                ),
                "device": SessionDataRecorder._alignment_entry(
                    "device.csv",
                    tuple(row[0] for row in device_rows),
                    start_perf,
                    "device monotonic timestamp",
                ),
                "events": SessionDataRecorder._alignment_entry(
                    "events.csv",
                    tuple(row[0] for row in event_rows),
                    start_perf,
                    "EventInfo performance index or EventManager enqueue time",
                ),
                "pressure": SessionDataRecorder._alignment_entry(
                    "pressure.csv",
                    pressure_columns["perf_time"],
                    start_perf,
                    "pellet-board FSR sample on time.perf_counter",
                ),
                "laser": SessionDataRecorder._alignment_entry(
                    "laser.csv",
                    tuple(row[0] for row in laser_rows),
                    start_perf,
                    "time.perf_counter",
                ),
                "logs": SessionDataRecorder._alignment_entry(
                    "../logs/session.log",
                    tuple(row[0] for row in log_rows),
                    start_perf,
                    "time.perf_counter",
                ),
                "trials": SessionDataRecorder._alignment_entry(
                    "trials.jsonl",
                    trial_perf,
                    start_perf,
                    "pellet send dispatch on time.perf_counter",
                ),
            },
            "nidaqTiming": (
                None if timing_plan is None else dataclasses.asdict(timing_plan)
            ),
            "deviceEventOverruns": int(device_event_overruns),
            "structuredEventOverruns": int(structured_event_overruns),
            "retentionLimited": retention,
            "boardSequenceGaps": [dict(item) for item in board_sequence_gaps],
            "sessionComplete": not incomplete_reasons,
            "incompleteReasons": incomplete_reasons,
            "enabledSources": finalized_sources,
            "cameraNidaqAlignment": camera_nidaq_alignment,
            "toneConfirmation": tone_confirmation,
            "boardClockChain": board_clock_chain_record,
            "eventAlignmentContract": {
                "scope": (
                    "all discrete structured API/application, device, laser, "
                    "trial lifecycle, tracking-boundary, and validated tone "
                    "events"
                ),
                "continuousSources": (
                    "NI samples and pose samples retain their native sample/frame "
                    "indices and are not expanded into duplicate event rows"
                ),
                "frameRelation": "first_recorded_frame_at_or_after_event",
                "hardwareMethod": (
                    "nidaq_same_task_tone_edge_to_primary_camera_"
                    "exposure_counter_transition"
                ),
                "genericMethod": (
                    "event_perf_counter_to_nidaq_camera_exposure_timeline_"
                    "verified_by_writer"
                ),
                "genericFallback": (
                    "finalized recorded-camera writer timeline when NI camera "
                    "transitions are unavailable"
                ),
            },
        }
        if io_digital_written:
            alignment["streams"]["io_digital"] = SessionDataRecorder._alignment_entry(
                "io_digital.csv",
                io_digital["perf_time"],
                start_perf,
                "IO module GPIO_READ event on time.perf_counter",
            )
        if io_channel_map is not None:
            alignment["ioModule"] = {"channelMap": dict(io_channel_map)}
        atomic_write_json(
            streams_dir / "alignment.json",
            alignment,
            session_dir=session_dir,
            generation_id=metadata_generation_id,
        )
        critical_paths = (
            streams_dir / "device.csv",
            streams_dir / "events.csv",
            streams_dir / "trials.jsonl",
            streams_dir / "trial_summary.json",
            streams_dir / "laser.csv",
            streams_dir / "pressure.csv",
            logs_dir / "session.log",
            streams_dir / "alignment.json",
            streams_dir / "camera_alignment.json",
            Path(project.get_frame_timing_path()),
            streams_dir / "nidaq.h5",
            streams_dir / "io_digital.csv",
            streams_dir / "io_analog.h5",
            *sorted((streams_dir / "tracking").glob("*.json")),
            streams_dir / "latency.h5",
            *(path for path in sorted(latency_dir.glob("*.h5"))
              if path.relative_to(session_dir).as_posix() not in unlisted_latency),
        )
        stream_manifest = {
            "schemaVersion": 1,
            "metadataGenerationId": metadata_generation_id,
            "sessionId": project.short_id,
            "sessionComplete": not incomplete_reasons,
            "enabledSources": finalized_sources,
            "files": [
                file_manifest_entry(path, relative_to=session_dir)
                for path in critical_paths
                if path.is_file()
            ],
        }
        atomic_write_json(
            streams_dir / "stream_manifest.json",
            stream_manifest,
            session_dir=session_dir,
            generation_id=metadata_generation_id,
        )
        return {
            "metadataGenerationId": metadata_generation_id,
            "cameraNidaqAlignment": camera_nidaq_alignment,
            "toneConfirmation": tone_confirmation,
            "boardClockChain": board_clock_chain_record,
            "deviceEventOverruns": int(device_event_overruns),
            "structuredEventOverruns": int(structured_event_overruns),
            "retentionLimited": retention,
            "sessionComplete": not incomplete_reasons,
            "incompleteReasons": tuple(incomplete_reasons),
            "enabledSources": finalized_sources,
            "latency": latency_status,
        }

    @staticmethod
    def _nidaq_stream_health(chunks, *, start_perf, end_perf, saved_perf):
        diagnostics = {
            "expectedStartPerfTime": float(start_perf),
            "expectedEndPerfTime": float(end_perf),
            "savedSampleCount": int(len(saved_perf)),
        }
        warnings = []
        failure = ""
        if isinstance(chunks, _NidaqSpoolSnapshot):
            diagnostics.update({
                "collectionSampleCount": chunks.sample_count,
                "firstSampleIndex": chunks.first_sample_index,
                "lastSampleIndex": chunks.last_sample_index,
                "firstPerfTime": chunks.first_perf_time,
                "lastPerfTime": chunks.last_perf_time,
                "collectionErrorCount": chunks.error_count,
                "firstCollectionError": chunks.first_error,
                "lastCollectionError": chunks.last_error,
                "workerFailed": chunks.worker_failed,
            })
            if chunks.error_count:
                warnings.append(
                    f"NI-DAQ recovered from {chunks.error_count} collection error(s); "
                    f"first: {chunks.first_error}"
                )
            if chunks.worker_failed:
                failure = chunks.last_error or "NI-DAQ session recorder failed"
        if not len(saved_perf):
            failure = failure or "enabled NI-DAQ stream saved zero samples"
            return {
                "failure": failure,
                "warnings": tuple(warnings),
                "diagnostics": diagnostics,
            }
        first_missing = max(0.0, float(saved_perf[0]) - float(start_perf))
        last_missing = max(0.0, float(end_perf) - float(saved_perf[-1]))
        diagnostics["startCoverageMissingSeconds"] = first_missing
        diagnostics["endCoverageMissingSeconds"] = last_missing
        # The saved samples are the ones inside the boundary, so the first can
        # fall up to one sample period after it, and the last one period
        # before, with none lost: 88 us at 10 kHz on the reference rig on
        # 2026-09-24 was reported as missing coverage. perf_time advances by
        # exactly one period per sample, so a gap of a period or more is a
        # sample that is not there.
        sample_period = SessionDataRecorder._nidaq_sample_period(chunks)
        for edge, missing in (("start", first_missing), ("end", last_missing)):
            if missing <= 0 or missing < sample_period:
                continue
            message = f"NI-DAQ {edge} boundary coverage missing by {missing:.6f} seconds"
            if missing > 5.0:
                failure = failure or message
            else:
                warnings.append(message)
        gap_count, overrun_samples = SessionDataRecorder._nidaq_diagnostics(chunks)
        diagnostics["gapCount"] = gap_count
        diagnostics["overrunSamples"] = overrun_samples
        if gap_count:
            warnings.append(f"NI-DAQ reported {gap_count} recovered acquisition gap(s)")
        if overrun_samples:
            warnings.append(
                f"NI-DAQ session reader overran by {overrun_samples} sample(s)"
            )
        return {
            "failure": failure,
            "warnings": tuple(warnings),
            "diagnostics": diagnostics,
        }

    @staticmethod
    def _io_analog_file_stats(path):
        """(the event times of a published io_analog.h5's blocks, the blocks missing from it, an error).

        The error is empty unless the file could not be read back, as _h5_primary_row_count
        cannot read one: the times and the count are then of nothing, and the source fails with
        the error, where an exception here would have aborted the finalization of the session.

        The times are a _NidaqPerfSummary, so a long session's are not held. Blocks
        are missing where two blocks that came one after the other in a boot are
        more than one block period apart in board time by a whole number of periods.
        Blocks with no board time or boot are not compared. A step that is not a
        whole number of periods is not counted: io_module.streams fails the file for it.
        The file is read in slabs, each starting one row early so that the step on
        the edge between two is looked at.
        """
        count, first, last, missing, longest = 0, None, None, 0, 0
        try:
            with h5py.File(path, "r") as stream:
                for board in stream.values():
                    for group in board.values():
                        rows = int(group["captured_event_perf_time"].shape[0])
                        count += rows
                        for start in range(0, rows, _IO_ANALOG_COPY_ROWS):
                            end = min(rows, start + _IO_ANALOG_COPY_ROWS)
                            event = group["captured_event_perf_time"][start:end]
                            low, high = float(event.min()), float(event.max())
                            first = low if first is None else min(first, low)
                            last = high if last is None else max(last, high)
                            begin = max(0, start - 1)
                            board_us = group["board_time_us"][begin:end]
                            boot = group["board_boot_id"][begin:end]
                            known = (board_us >= 0) & (boot >= 0)
                            step = np.diff(board_us)
                            step = step[known[1:] & known[:-1] & (boot[1:] == boot[:-1])]
                            skipped = step[(step > _IO_ANALOG_BLOCK_US) & (step % _IO_ANALOG_BLOCK_US == 0)]
                            lost = skipped // _IO_ANALOG_BLOCK_US - 1
                            missing += int(lost.sum())
                            longest = max(longest, int(lost.max())) if lost.size else longest
        except (OSError, ValueError, KeyError) as error:
            logging.getLogger(__name__).warning(
                "The published io_analog.h5 could not be read back: %s: %s", type(error).__name__, error)
            return _NidaqPerfSummary(count=0, first=None, last=None), 0, f"{type(error).__name__}: {error}", 0
        return _NidaqPerfSummary(count=count, first=first, last=last), missing, "", longest

    @staticmethod
    def _io_analog_health(snapshot, stops, *, start_perf, end_perf, blocks, gap_blocks, file_error="",
                          longest_gap_blocks=0, write_error=""):
        """The failure, warnings and diagnostics of the io_module.analog source.

        A stop the stream never came back from is the source's failure, named by board,
        time, reason and who found it. A stop found by silence that blocks of the same
        boot then followed (`resumed_board_us`) was a gap, and only warns, as a gap in
        board time does. Stops outside the recorded window are not this session's.
        A spool that failed fails the source with its error; one that did not has an
        empty error, which says nothing. So does a file that could not be read back
        (`file_error`), and one with no block in the window at all, as NI-DAQ's does:
        a stream that stopped before the session started has no stop in it to say so.
        """
        diagnostics = {
            "blocks": int(blocks),
            "gapBlocks": int(gap_blocks),
            "rejectedBlocks": 0,
            "overrunBlocks": 0,
            "lateBlocks": 0,
            "stops": [],
        }
        failures, warnings = [], []
        if snapshot is not None:
            diagnostics["rejectedBlocks"] = int(snapshot.rejected_blocks)
            diagnostics["overrunBlocks"] = int(snapshot.overrun_blocks)
            # Counted, not warned of: Stop closes the spool on a thread of its own while the module
            # streams every 2 ms, so a healthy session has some, and they are past its end.
            diagnostics["lateBlocks"] = int(snapshot.late_blocks)
            if snapshot.error:
                failures.append(f"the analog spool failed: {snapshot.error}")
            if snapshot.rejected_blocks:
                warnings.append(
                    f"{snapshot.rejected_blocks} analog block(s) did not fit the shape of their "
                    "stream and were not recorded")
            if snapshot.overrun_blocks:
                failures.append(
                    f"{snapshot.overrun_blocks} analog block(s) were dropped because the disk "
                    "writer fell behind")
        if write_error:
            failures.append(write_error)
        elif file_error:
            failures.append(f"io_analog.h5 could not be read back: {file_error}")
        elif not blocks and not (snapshot is not None and snapshot.error):
            failures.append("enabled IO module analog stream saved zero blocks")
        if longest_gap_blocks >= _IO_ANALOG_LOST_SPAN_BLOCKS:
            # Data lost mid-session, a CAN loss and its recovery for one, makes the session incomplete.
            failures.append(
                f"{gap_blocks} analog block(s) missing in board time, the longest run "
                f"{longest_gap_blocks * _IO_ANALOG_BLOCK_US / 1e6:.3f} s")
        elif gap_blocks:
            # A pair of scans the board skipped under a late interrupt costs a block or a few.
            warnings.append(f"{gap_blocks} analog block(s) missing in board time: gaps in the stream")
        for stop in stops:
            perf = _finite_or(stop.get("perf_time"), None)
            if perf is None or not start_perf <= perf <= end_perf:
                continue
            offset = perf - start_perf
            address = int(stop.get("board_address") or 0)
            resumed = stop.get("resumed_board_us")
            if resumed is not None:
                warnings.append(
                    f"board {address} analog blocks stopped at {offset:+.3f} s and came back at "
                    f"board time {resumed} us: a gap in the stream, not a stop")
                continue
            reason = stop.get("reason") or "unknown"
            detected_by = stop.get("detected_by") or "unknown"
            diagnostics["stops"].append({
                "boardAddress": address,
                "bootId": stop.get("board_boot_id"),
                "boardTimeUs": stop.get("board_time_us"),
                "reason": reason,
                "detectedBy": detected_by,
                "offsetSeconds": offset,
            })
            failures.append(
                f"board {address} analog stream stopped at {offset:+.3f} s: {reason} "
                f"(found by {detected_by})")
        return {
            "failure": "; ".join(failures),
            "warnings": tuple(warnings),
            "diagnostics": diagnostics,
        }

    @staticmethod
    def _io_digital_lost_spans(columns, *, start_perf, end_perf, ring_rolled=False) -> str:
        """The spans of the session in which a module sent no digital read, as the failure of the
        io_module.digital source, or empty. A module reads its pins every 100 ms, so a span of
        _IO_DIGITAL_LOST_SPAN_S without one, from the start, between reads or to the end, is data lost.
        A module with no read at all is sources.contract's to report.

        With ``ring_rolled`` the ring dropped the session's oldest reads, which retention reports. Those
        were sent, so the spans are measured from the oldest read kept, not from the start."""
        perf = np.asarray(columns["perf_time"], dtype=np.float64)
        address = np.asarray(columns["board_address"], dtype=np.int64)
        since = float(perf.min()) if ring_rolled and perf.size else start_perf
        lost = []
        for board in np.unique(address).tolist():
            times = np.sort(perf[address == board])
            edges = np.concatenate(([since], times, [end_perf]))
            for gap in np.flatnonzero(np.diff(edges) > _IO_DIGITAL_LOST_SPAN_S).tolist():
                lost.append(f"board {board} sent no digital reads from {edges[gap] - start_perf:+.3f} s "
                            f"to {edges[gap + 1] - start_perf:+.3f} s")
        return "; ".join(lost)

    @staticmethod
    def _io_module_fault_failure(notes, *, start_perf, end_perf) -> str:
        """The IO modules' faults as the failure of the io_module.digital source, or empty if none is
        this session's. Each is named once per board and detail. What a board's last note before the start
        says stands at the start, so it is named first, at +0.000 s, whether or not it then recovers: one
        cleared before the start has an empty last note. Then what is first seen in the recorded window, at
        that time. A note past the end is not this session's.
        """
        standing = {}
        for address, wrong, perf in notes:
            if perf < start_perf:
                standing[address] = wrong
        first_seen = {(address, detail): 0.0 for address, wrong in standing.items() for detail in wrong}
        for address, wrong, perf in notes:
            if start_perf <= perf <= end_perf:
                for detail in wrong:
                    first_seen.setdefault((address, detail), perf - start_perf)
        return "; ".join(
            f"board {address} failed at {offset:+.3f} s: {detail}"
            for (address, detail), offset in first_seen.items()
        )

    @staticmethod
    def _finalize_source_manifest(
        session_dir,
        source_manifest,
        source_results,
        *,
        start_perf,
        end_perf,
        device_perf,
        laser_perf,
        log_perf,
        trial_perf,
        nidaq_perf,
        nidaq_chunks,
        device_event_overruns,
        io_digital_perf=(),
        io_digital_overruns=0,
        io_analog_perf=(),
        io_analog_overruns=0,
        io_analog_gaps=0,
    ):
        gap_count = max(
            SessionDataRecorder._nidaq_diagnostics(nidaq_chunks)[0],
            0,
        )
        nidaq_overruns = SessionDataRecorder._nidaq_diagnostics(nidaq_chunks)[1]
        stream_stats = {
            "device": (
                device_perf,
                int(device_event_overruns),
                0,
            ),
            "laser_outputs": (laser_perf, 0, 0),
            "session_logs": (log_perf, 0, 0),
            "trials": (trial_perf, 0, 0),
            "io_module.digital": (io_digital_perf, int(io_digital_overruns), 0),
            # The blocks are a _NidaqPerfSummary, so the times are not held.
            "io_module.analog": (io_analog_perf, int(io_analog_overruns), int(io_analog_gaps)),
        }
        finalized = []
        for raw_source in source_manifest:
            source = dict(raw_source)
            source_id = str(source.get("id", ""))
            result = source_results.get(source_id, {})
            perf_times = ()
            overrun_count = 0
            source_gap_count = 0
            if source_id.startswith("nidaq."):
                perf_times = nidaq_perf
                overrun_count = nidaq_overruns
                source_gap_count = gap_count
            elif source_id in stream_stats:
                (
                    perf_times,
                    overrun_count,
                    source_gap_count,
                ) = stream_stats[source_id]

            if source_id == "pose":
                pose_paths = sorted(session_dir.glob("*_raw2D_live.h5"))
                source["paths"] = [
                    path.relative_to(session_dir).as_posix()
                    for path in pose_paths
                ]
                sample_count = sum(
                    SessionDataRecorder._h5_primary_row_count(path)
                    for path in pose_paths
                )
                path_exists = bool(pose_paths)
            else:
                result_path = result.get("path")
                if result_path:
                    source["path"] = result_path
                path_text = source.get("path")
                path = (
                    None
                    if not path_text
                    else session_dir / str(path_text)
                )
                path_exists = path is not None and path.exists()
                sample_count = result.get("sampleCount")
                if sample_count is None:
                    sample_count = len(perf_times)

            failure = result.get("failure", "")
            source["warnings"] = list(result.get("warnings", ()))
            source["diagnostics"] = dict(result.get("diagnostics", {}))
            source["sampleCount"] = int(sample_count or 0)
            if (
                (source_id.startswith("camera.") or source_id == "pose")
                and source["sampleCount"] > 0
                and len(perf_times) == 0
            ):
                perf_times = (float(start_perf), float(end_perf))
                source["timingSource"] = "canonical_camera_boundary"
            source["firstOffsetSeconds"] = (
                None
                if len(perf_times) == 0
                else float(perf_times[0] - start_perf)
            )
            source["lastOffsetSeconds"] = (
                None
                if len(perf_times) == 0
                else float(perf_times[-1] - start_perf)
            )
            source["gapCount"] = int(source_gap_count)
            source["overrunCount"] = int(overrun_count)
            source["failure"] = failure or None
            source["persistenceStatus"] = (
                "failed"
                if failure
                else "written"
                if path_exists
                else "missing"
            )
            finalized.append(source)
        return finalized

    @staticmethod
    def _h5_primary_row_count(path: Path) -> int:
        try:
            with h5py.File(path, "r") as stream:
                counts = []
                stream.visititems(
                    lambda _name, item: (
                        counts.append(int(item.shape[0]))
                        if isinstance(item, h5py.Dataset) and item.shape
                        else None
                    )
                )
                return max(counts, default=0)
        except (OSError, ValueError):
            return 0

    @staticmethod
    def _iter_nidaq_chunks(chunks, *, block_size=65536):
        if not isinstance(chunks, _NidaqSpoolSnapshot):
            yield from chunks
            return
        with h5py.File(chunks.path, "r") as source:
            count = int(source["sample_index"].shape[0])
            for start in range(0, count, block_size):
                end = min(count, start + block_size)
                yield (
                    source["sample_index"][start:end],
                    source["perf_time"][start:end],
                    source["wall_time"][start:end],
                    source["values"][:, start:end],
                    chunks.channel_names,
                    chunks.sample_rate_hz,
                    int(source["epoch"][end - 1]) if end > start else 0,
                    chunks.gap_count,
                    chunks.overrun_samples,
                    float(source["block_observation_perf_time"][end - 1]),
                    float(source["block_observation_wall_time"][end - 1]),
                )

    @staticmethod
    def _trim_pressure(columns, start_perf, end_perf):
        """Keep only the FSR samples inside the recorded boundary."""
        empty = {name: np.zeros(0, dtype=dtype) for name, dtype in _PRESSURE_FIELDS}
        if not columns:
            return empty
        perf = columns["perf_time"]
        if perf.size == 0:
            return empty
        # The ring is appended in acquisition order, so the window is a slice.
        first = int(np.searchsorted(perf, start_perf, side="left"))
        last = int(np.searchsorted(perf, end_perf, side="right"))
        return {name: column[first:last] for name, column in columns.items()}

    @staticmethod
    def _trim_io_digital(columns, start_perf, end_perf):
        """The IO modules' digital reads inside the recorded boundary, in time order, with `changed`.

        `changed` is a read's state xor the previous state of the same module in
        the same boot, or -1 where there is none: a boot's first retained read,
        or a frame with no boot id. It is worked out over every retained read,
        in arrival order, before the window is cut, so the first read inside
        the window is compared with the last state before it.

        The window is a mask and the rows are sorted on perf_time, where
        pressure's is a search of an array already in order: each module's
        clock places its reads a little differently, so arrival order is not
        quite time order.
        """
        if not columns or len(columns["perf_time"]) == 0:
            kept = {name: np.zeros(0, dtype=dtype) for name, dtype in _IO_DIGITAL_FIELDS}
            kept["changed"] = np.zeros(0, dtype=np.int64)
            return kept
        perf = np.asarray(columns["perf_time"], dtype=np.float64)
        state = np.asarray(columns["state"], dtype=np.int64)
        address = np.asarray(columns["board_address"], dtype=np.int64)
        boot = np.asarray(columns["board_boot_id"], dtype=np.int64)
        changed = np.full(perf.shape, -1, dtype=np.int64)
        known = np.flatnonzero(boot >= 0)
        key = address[known] * (1 << 33) + boot[known]
        # Stable, so each module-and-boot run is still in arrival order.
        by_key = np.argsort(key, kind="stable")
        order, key = known[by_key], key[by_key]
        same = key[1:] == key[:-1]
        later, earlier = order[1:][same], order[:-1][same]
        changed[later] = state[later] ^ state[earlier]
        inside = np.flatnonzero((perf >= start_perf) & (perf <= end_perf))
        inside = inside[np.argsort(perf[inside], kind="stable")]
        kept = {name: np.asarray(columns[name])[inside] for name, _ in _IO_DIGITAL_FIELDS}
        kept["changed"] = changed[inside]
        return kept

    @staticmethod
    def _column_rows(columns, names):
        """The named columns' values as row tuples, converted to Python ``_IO_DIGITAL_ROW_CHUNK`` rows at a time."""
        for begin in range(0, len(columns[names[0]]), _IO_DIGITAL_ROW_CHUNK):
            end = begin + _IO_DIGITAL_ROW_CHUNK
            yield from zip(*(columns[name][begin:end].tolist() for name in names))

    @staticmethod
    def _io_digital_rows(columns, *, start_perf, start_wall, frame_timeline, chain_frame_confidence):
        """io_digital.csv's rows, one at a time.

        Only an observed read, one made because an input changed, is placed
        against a recorded frame. The periodic read restates a level that has
        not necessarily changed, and is not an event.
        """
        observed = _BOARD_TIMESTAMP_KINDS.index("observed")
        no_frame = (None,) * 9
        for (
            perf, wall, address, state, kind, coalesced, event_perf, board_perf,
            boot_id, sequence, board_us, changed, ni_seconds,
        ) in SessionDataRecorder._column_rows(
            columns, [name for name, _ in _IO_DIGITAL_FIELDS] + ["changed", "board_ni_seconds"],
        ):
            # The ring does not keep the Source's method. The chain gives a read
            # NI seconds exactly when it moved its event time, and the device layer
            # gives it a board-aligned time exactly when it timed it by the board's
            # clock, so that is how the three are told apart here.
            board_timed = board_perf >= 0
            chained = not math.isnan(ni_seconds)
            if chained:
                method = board_clock_chain.EVENT_TIMESTAMP_METHOD
                confidence = board_clock_chain.EVENT_TIMING_CONFIDENCE
            else:
                method = "board_clock_affine" if board_timed else "host_receive_perf_time"
                confidence = "board_timestamp" if board_timed else "host_timestamp"
            frame = no_frame
            if kind == observed:
                frame = SessionDataRecorder._csv_frame_alignment_fields(
                    SessionDataRecorder._event_alignment_record(
                        event_perf,
                        start_wall + event_perf - start_perf,
                        start_perf=start_perf,
                        start_wall=start_wall,
                        frame_timeline=frame_timeline,
                        method=method,
                        confidence=SessionDataRecorder._association_confidence(
                            confidence, chain_frame_confidence,
                        ),
                    )
                )
            yield (
                perf,
                perf - start_perf,
                wall,
                address,
                state,
                None if changed < 0 else changed,
                _BOARD_TIMESTAMP_KINDS[kind] if 0 <= kind < len(_BOARD_TIMESTAMP_KINDS) else None,
                coalesced,
                None if boot_id < 0 else boot_id,
                None if sequence < 0 else sequence,
                None if board_us < 0 else board_us,
                board_perf if board_timed else None,
                ni_seconds if chained else None,
                event_perf,
                method,
                *frame,
            )

    @staticmethod
    def _pressure_nidaq_indices(perf, chunks, *, ni_fit=None):
        """Map each pressure sample onto the NI-DAQ sample it landed within.

        And each laser row: any perf times map the same way. Both clocks are
        time.perf_counter, so without an NI-to-host fit this is a lookup in the
        NI-DAQ epoch timeline directly, and with one it is the lookup the last
        paragraph describes. Samples outside the NI-DAQ window get -1, which
        keeps the column integral and honest about not having a match: before
        the first NI sample, or more than one sample period after the last. A
        time after the last took the last however long after, at the tail of
        every session and through the rest of one whose NI stream stopped
        early. Inside the window a gap is not looked for: a time in one takes
        the sample before it.

        With a valid NI-to-host fit the host time is taken back through its
        inverse onto the NI clock and looked up there; the epoch timeline is
        only the fallback, since it carries the epoch's offset and the drift.
        """
        missing = np.full(perf.shape, -1, dtype=np.int64)
        if perf.size == 0:
            return missing
        _, indices, nidaq_perf, _, _ = SessionDataRecorder._nidaq_arrays(
            chunks, requested_names=(),
        )
        if indices.size == 0 or nidaq_perf.size == 0:
            return missing
        period = SessionDataRecorder._nidaq_sample_period(chunks)
        perf = np.asarray(perf, dtype=np.float64)
        position = inside = None
        if ni_fit is not None and getattr(ni_fit, "valid", False) and 0 < period < math.inf:
            try:
                # The event's host time taken back onto the NI clock as a sample
                # index and looked up in the stored indices: only the events are
                # mapped, nothing the length of the spool is built.
                event_index = ni_fit.inverse(perf) / period
                known = np.isfinite(event_index)
                if not known[np.isfinite(perf)].all():
                    raise ArithmeticError("the NI-to-host inverse is not finite for a finite time")
                # Searched as integers: a float key would make numpy promote the
                # whole stored index (8 bytes a sample) to float64 for the search.
                # Samples are whole, so index[j] <= x is index[j] <= floor(x), and
                # the clip to one sample either side of the stored range keeps the
                # cast to int64 in range without moving any answer.
                first, last = float(indices[0]), float(indices[-1])
                lookup = np.floor(np.clip(
                    np.where(known, event_index, first - 1.0), first - 1.0, last + 2.0,
                )).astype(np.int64)
                position = np.searchsorted(indices, lookup, side="right") - 1
                inside = known & (position >= 0) & (event_index <= last + 1)
            except Exception as error:
                # Including MemoryError: finalization goes on with the epoch lookup.
                logging.getLogger(__name__).warning(
                    "NI sample indices through the NI-to-host fit failed; "
                    "using the epoch timeline: %s: %s",
                    error.__class__.__name__,
                    error,
                )
                position = inside = None
        if position is None:
            position = np.searchsorted(nidaq_perf, perf, side="right") - 1
            inside = (position >= 0) & (perf <= nidaq_perf[-1] + period)
        missing[inside] = indices[position[inside]]
        return missing

    @staticmethod
    def _nidaq_block_stamps(chunks) -> "clocks.BlockStamps":
        """Every run of equal block stamps, paired as the NI-to-host fit wants."""
        return SessionDataRecorder._nidaq_block_stamps_and_raw_problem(chunks)[0]

    @staticmethod
    def _nidaq_block_stamps_and_raw_problem(chunks):
        """(the block stamps, why the RAW column was not used or "").

        block_observation_perf_time is read whole, as the latency finalizer
        reads it, then dropped for its run ends before block_observation_raw_time
        is read whole in turn, and sample_index is not read at all when it is one
        unbroken run (the usual case), so this holds one float64 array of the
        spool's length at a time and nothing per channel.

        A RAW column that is there but not as long as the perf one is left out,
        as the latency finalizer leaves it out: its values cannot be paired with
        the stamps' run ends, and it costs the RAW bridge, not the fit.
        """
        if isinstance(chunks, _NidaqSpoolSnapshot):
            raw_problem = ""
            with h5py.File(chunks.path, "r") as source:
                perf_column = source["block_observation_perf_time"]
                seen = perf_column[()]
                ends = clocks.run_ends(seen)
                perf_at_ends = seen[ends]
                del seen
                stored = source["sample_index"]
                count = int(stored.shape[0])
                first = int(stored[0]) if count else 0
                consecutive = count > 0 and int(stored[count - 1]) - first == count - 1
                index_at_ends = first + ends if consecutive else stored[()][ends]
                raw_at_ends = None
                if "block_observation_raw_time" in source:
                    raw_column = source["block_observation_raw_time"]
                    if raw_column.shape == perf_column.shape:
                        raw_at_ends = raw_column[()][ends]
                    else:
                        raw_problem = (f"{raw_column.size} values against {perf_column.size} "
                                       "block_observation_perf_time stamps")
                newest_at_ends = SessionDataRecorder._newest_read_at_ends(
                    source, perf_column.shape, ends)
            return (clocks.block_stamps_from_runs(index_at_ends, perf_at_ends, raw_at_ends,
                                                  newest_at_ends),
                    raw_problem)
        index, perf, raw, newest = [], [], [], []
        for chunk in chunks:
            count = len(chunk[0])
            index.append(np.asarray(chunk[0], dtype=np.int64))
            perf.append(np.full(count, float(chunk[9]) if len(chunk) > 9 else math.nan))
            raw.append(np.full(count, float(chunk[11]) if len(chunk) > 11 else math.nan))
            newest.append(np.full(count, int(chunk[12]) if len(chunk) > 12 else -1,
                                  dtype=np.int64))
        if not index:
            return clocks.block_stamps_from_runs(np.empty(0, dtype=np.int64), np.empty(0)), ""
        return clocks.ni_block_stamps(np.concatenate(index), np.concatenate(perf),
                                      np.concatenate(raw), np.concatenate(newest)), ""

    @staticmethod
    def _newest_read_at_ends(source, shape, ends):
        """block_newest_read_start_index at the run ends, or None: a spool from before the
        column has none, and one of another length cannot be paired with the run ends."""
        if "block_newest_read_start_index" not in source:
            return None
        column = source["block_newest_read_start_index"]
        if column.shape != shape:
            logging.getLogger(__name__).warning(
                "block_newest_read_start_index has %d values against %d stamps; pairing the "
                "stamps with the previous copy's end", column.size, int(np.prod(shape)))
            return None
        return column[()][ends]

    @staticmethod
    def _nidaq_perf_values(chunks, start_perf, end_perf):
        if isinstance(chunks, _NidaqSpoolSnapshot):
            with h5py.File(chunks.path, "r") as source:
                perf = source["perf_time"]
                first_index = SessionDataRecorder._h5_searchsorted(
                    perf, start_perf, side="left",
                )
                end_index = SessionDataRecorder._h5_searchsorted(
                    perf, end_perf, side="right",
                )
                count = max(0, end_index - first_index)
                return _NidaqPerfSummary(
                    count=count,
                    first=(None if not count else float(perf[first_index])),
                    last=(None if not count else float(perf[end_index - 1])),
                )
        return np.asarray(tuple(
            float(sample_perf)
            for chunk in chunks
            for sample_perf in chunk[1]
            if start_perf <= sample_perf <= end_perf
        ), dtype=np.float64)

    @staticmethod
    def _h5_searchsorted(dataset, value, *, side):
        low, high = 0, int(dataset.shape[0])
        while low < high:
            middle = (low + high) // 2
            observed = float(dataset[middle])
            if observed < value or (side == "right" and observed == value):
                low = middle + 1
            else:
                high = middle
        return low

    @staticmethod
    def _nidaq_diagnostics(chunks):
        if isinstance(chunks, _NidaqSpoolSnapshot):
            return chunks.gap_count, chunks.overrun_samples
        return (
            max((int(chunk[7]) for chunk in chunks), default=0),
            sum(int(chunk[8]) for chunk in chunks),
        )

    @staticmethod
    def _nidaq_sample_period(chunks) -> float:
        """Seconds between NI samples, or 0.0 when the rate is not known."""
        if isinstance(chunks, _NidaqSpoolSnapshot):
            rate = float(chunks.sample_rate_hz)
        else:
            rate = next((float(chunk[5]) for chunk in chunks if chunk[5]), 0.0)
        return 1.0 / rate if math.isfinite(rate) and rate > 0 else 0.0

    @staticmethod
    def _nidaq_arrays(chunks, requested_names=None):
        if isinstance(chunks, _NidaqSpoolSnapshot):
            names = chunks.channel_names
            selected_names = (
                names if requested_names is None
                else tuple(name for name in requested_names if name in names)
            )
            rows = [names.index(name) for name in selected_names]
            with h5py.File(chunks.path, "r") as source:
                indices = source["sample_index"][:]
                perf = source["perf_time"][:]
                if rows:
                    # These rows are in the order the caller asked for, not the
                    # order the channels were stored in. Those differ on a real
                    # rig - tone1 is stored after cam_frames but requested
                    # before it - and once a strictly increasing fancy index
                    # raised on them and took the whole session finalization
                    # down with it. A fancy index across the (channels, 65536)
                    # chunks was also slow: 2.5 s of Stop for three channels
                    # of a 45-minute session.
                    #
                    # So read each distinct channel once, as a row of its own,
                    # then put the rows back in the requested order. np.unique
                    # collapses a repeated channel and its inverse restores it.
                    ascending, restore = np.unique(rows, return_inverse=True)
                    values = np.stack([
                        source["values"][row, :] for row in ascending.tolist()
                    ])[restore]
                else:
                    values = np.empty((0, len(indices)), dtype=np.float32)
            return selected_names, indices, perf, values, chunks.sample_rate_hz
        names = next((tuple(chunk[4]) for chunk in chunks if chunk[4]), tuple())
        selected = tuple(
            (chunk[0], chunk[1], chunk[3])
            for chunk in chunks
            if len(chunk[0]) and len(chunk[1])
        )
        if not selected:
            return (
                names,
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty((len(names), 0), dtype=np.float32),
                None,
            )
        rate = float(next(chunk[5] for chunk in chunks if len(chunk[0])))
        return (
            names,
            np.concatenate([item[0] for item in selected]),
            np.concatenate([item[1] for item in selected]),
            np.concatenate([item[2] for item in selected], axis=1),
            rate,
        )

    @staticmethod
    def _rising_edge_positions(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            return np.empty(0, dtype=np.int64)
        high = np.isfinite(values) & (values > 0.5)
        return np.flatnonzero(high & np.concatenate(([False], ~high[:-1])))

    @staticmethod
    def _transition_positions(values: np.ndarray) -> np.ndarray:
        """Return observed digital transitions, excluding the initial state."""
        values = np.asarray(values, dtype=np.float64)
        if values.size < 2:
            return np.empty(0, dtype=np.int64)
        high = np.isfinite(values) & (values > 0.5)
        return np.flatnonzero(high[1:] != high[:-1]) + 1

    @staticmethod
    def _host_perf_of(indices, perf, rate, ni_fit):
        """Host time of NI samples: through the fit when it is valid, else the epoch timeline.

        For the samples in use (transitions, pulse onsets), never a whole
        spool: the mapping makes about 48 bytes of temporaries a sample,
        1.7 GB an hour at 10 kHz, on the live app's stop path.
        """
        if ni_fit is None or not getattr(ni_fit, "valid", False) or not rate:
            return np.asarray(perf, dtype=np.float64)
        return ni_fit.map(np.asarray(indices, dtype=np.float64) / float(rate))

    @staticmethod
    def _fit_nidaq_to_host(chunks, *, end_perf=math.inf):
        """The NI-to-host map of the stamps up to end_perf; invalid with a reason rather than raised.

        The spool runs on past the last frame until Stop closes it. Copies made
        there can be late while Stop is busy, and one late stamp alone at the
        end cost a 45-minute session its whole fit (2026-11-05). The latency
        finalizer fits nidaq.h5, which ends at the last frame too.
        """
        try:
            period = SessionDataRecorder._nidaq_sample_period(chunks)
            if period <= 0:
                return clocks.invalid_piecewise_fit("NI sample rate unknown")
            stamps, raw_problem = SessionDataRecorder._nidaq_block_stamps_and_raw_problem(chunks)
            within = stamps.perf <= end_perf
            stamps = clocks.BlockStamps(stamps.end_index[within], stamps.perf[within], stamps.raw[within])
            fit = clocks.fit_ni_to_host_timeline(stamps, 1.0 / period)
            if raw_problem:
                # As the selector names a RAW that failed: the perf stamps were fitted alone.
                fit = dataclasses.replace(
                    fit, reason=f"RAW stamps unusable ({raw_problem}); {fit.reason}".rstrip("; "),
                )
            return fit
        except Exception as error:
            logging.getLogger(__name__).exception(
                "NI-to-host fit failed; the alignment falls back to the epoch timeline",
            )
            return clocks.invalid_piecewise_fit(f"{type(error).__name__}: {error}")

    @staticmethod
    def _ni_host_endpoints(indices, perf, rate):
        """((NI seconds, host perf seconds) of the first NI sample with a finite stamp, and of the last), or None.

        The host reference the board clock chain falls back on when the session has
        no NI-to-host fit. Four floats: the per-sample stamps are not kept.
        """
        try:
            finite = np.isfinite(np.asarray(perf, dtype=np.float64))
            if not finite.size or not rate:
                return None
            first = int(np.argmax(finite))
            last = int(finite.size - 1 - np.argmax(finite[::-1]))
            if not finite[first]:
                return None
            return tuple(
                (float(indices[position]) / float(rate), float(perf[position])) for position in (first, last)
            )
        except (TypeError, ValueError, IndexError):
            return None

    @staticmethod
    def _board_clock_chain(device_rows, nidaq_chunks, ni_fit=None):
        """Pellet-to-NI clock chain, or why there is none; never raised.

        Read from the whole spool and the untrimmed rows: the chain is a fit,
        and pre-roll and post-roll claps and barcodes are as good as any.
        ni_fit, the session's NI-to-host map, tells the chain which host time
        each barcode frame was played at, and so which timekeeper boot its
        tick belongs to. When it is not valid, the host times of the first and
        last NI samples stand in. The per-sample host stamps are never passed.
        """
        try:
            rows = tuple(
                SessionDataRecorder._normalize_device_row(row) for row in device_rows
            )
            if board_clock_chain.has_barcode_reports(rows):
                names, indices, perf, values, rate = SessionDataRecorder._nidaq_arrays(
                    nidaq_chunks, requested_names=board_clock_chain.NIDAQ_CHANNELS,
                )
                ni_host_endpoints = SessionDataRecorder._ni_host_endpoints(indices, perf, rate)
                # The chain needs only those two points; 8 bytes a sample, 288 MB an
                # hour at 10 kHz, is not held while it decodes the barcode.
                del perf
                channels = {name: values[row] for row, name in enumerate(names)}
            else:
                # No timekeeper was on the bus, as in most sessions: there is
                # nothing to decode, so the spool is not read for it.
                indices, rate, channels, ni_host_endpoints = (), None, {}, None
            record = board_clock_chain.board_clock_chain(
                rows, sample_indices=indices, sample_rate_hz=rate, channels=channels,
                ni_to_host=ni_fit, ni_host_endpoints=ni_host_endpoints,
            )
            # alignment.json is written with allow_nan=False and sort_keys=True, so
            # a NaN, a numpy scalar or keys that cannot be sorted in the record
            # would fail the write, not just this section.
            json.dumps(record, allow_nan=False, sort_keys=True)
            return record
        except Exception as error:  # finalization must never fail on this evidence
            logging.getLogger(__name__).exception("Board clock chain failed")
            return board_clock_chain.unavailable(
                f"board clock chain failed: {type(error).__name__}: {error}",
            )

    @staticmethod
    def _chain_event_mapper(record, ni_fit):
        """(The chain's event mapper or None, why it is None). Raises nothing, as _board_clock_chain does not."""
        try:
            mapper = board_clock_chain.event_mapper(record, ni_fit)
            return mapper, "" if mapper is not None else board_clock_chain.mapper_refusal(record, ni_fit)
        except Exception as error:  # finalization must never fail on this evidence
            logging.getLogger(__name__).exception("The board clock chain could not be applied")
            return None, SessionDataRecorder._chain_not_applied_reason(error)

    @staticmethod
    def _chain_not_applied_reason(error) -> str:
        return f"board clock chain not applied: {type(error).__name__}: {error}"

    @staticmethod
    def _apply_chain_tier(device_rows, mapper) -> Tuple[tuple, list]:
        """(device_rows with the chain's event times, each row's NI seconds or None).

        A row the chain covers gets the chain's event_perf_time, method and
        confidence. Every other column stays, perf_time and the raw board, TIME_SYNC
        and host times among them, and so does the order of the rows. A row with no
        board time, of a boot with no link or outside its evidence keeps its tier.
        The NI seconds are a list beside the rows, so a row keeps its 23 fields.
        """
        if mapper is None:
            return device_rows, [None] * len(device_rows)
        ni_seconds = mapper.ni_seconds_array(
            np.fromiter((_board_envelope(row[12]) for row in device_rows), np.int64, len(device_rows)),
            np.fromiter((_board_envelope(row[14]) for row in device_rows), np.int64, len(device_rows)),
        )
        covered = np.flatnonzero(np.isfinite(ni_seconds))
        rows = list(device_rows)
        for position, event_perf in zip(covered.tolist(), mapper.perf_times(ni_seconds[covered]).tolist()):
            rows[position] = (
                *rows[position][:20],
                event_perf,
                board_clock_chain.EVENT_TIMESTAMP_METHOD,
                board_clock_chain.EVENT_TIMING_CONFIDENCE,
            )
        return tuple(rows), [None if math.isnan(value) else value for value in ni_seconds.tolist()]

    @staticmethod
    def _transport_delay(host_receive_perf, board_aligned_perf, event_perf, event_timestamp_method):
        """device.csv's estimated_transport_delay_seconds: receive minus the board's time for the event,
        which on a chain row is the chain's, and on any other TIME_SYNC's. Blank with neither."""
        on_chain = event_timestamp_method == board_clock_chain.EVENT_TIMESTAMP_METHOD
        event = event_perf if on_chain else board_aligned_perf
        return None if event is None else float(host_receive_perf) - float(event)

    @staticmethod
    def _chain_tier_summary(device_rows, ni_seconds, mapper, refusal) -> dict:
        """alignment.json's boardClockChain.applied. The counts are of device.csv's rows that have a board time."""
        if mapper is None:
            return board_clock_chain.not_applied(refusal)
        summary = mapper.as_summary()
        for row, row_ni_seconds in zip(device_rows, ni_seconds):
            if row_ni_seconds is not None:
                summary["rows"] += 1
                continue
            boot_id = _board_envelope(row[12])
            if boot_id < 0 or _board_envelope(row[14]) < 0:
                continue
            summary["skippedOutsideSpan" if mapper.has_boot(boot_id) else "skippedNoLink"] += 1
        return summary

    @staticmethod
    def _with_chain_times(columns, mapper):
        """`columns` with board_ni_seconds and, where the chain covers a row, its event_perf_time.

        board_ni_seconds is NaN where the chain does not. The columns given are not
        written to: they can be the ring's snapshot or a view of it.
        """
        if mapper is None:
            return {**columns, "board_ni_seconds": np.full(len(columns["event_perf_time"]), np.nan)}
        ni_seconds = mapper.ni_seconds_array(columns["board_boot_id"], columns["board_time_us"])
        covered = np.isfinite(ni_seconds)
        event_perf = np.array(columns["event_perf_time"], dtype=np.float64)
        event_perf[covered] = mapper.perf_times(ni_seconds[covered])
        return {**columns, "event_perf_time": event_perf, "board_ni_seconds": ni_seconds}

    @staticmethod
    def _read_primary_latency_stream(project, boundary):
        """The primary camera's raw latency stream, or (None, why).

        The capture process closes it with no handshake, so this uses the
        latency finalizer's retrying reader; a stream still changing after
        the retry is simply absent here, and the anchor falls back.
        """
        if boundary is None or not boundary.primary_camera:
            return None, "no primary camera boundary"
        path = (
            Path(project.get_session_path().location) / "streams" / "latency"
            / f"camera_{boundary.primary_camera}.h5"
        )
        try:
            # Inside the try: even an existence check can raise (a PermissionError
            # on a locked share), and finalization goes on without the latches.
            if not path.is_file():
                return None, f"no latency stream for camera {boundary.primary_camera!r}"
            return read_raw_stream(path, retry_seconds=_ANCHOR_STREAM_RETRY_SECONDS), ""
        except Exception as error:
            return None, f"{path.name} unreadable: {type(error).__name__}: {error}"

    @staticmethod
    def _frames_in_spool(frames, transition_host, period):
        """Mask of the latency frames that arrived while the spool held transitions."""
        return clocks.frames_within_transitions(frames["arrival_perf"], transition_host, period)

    @staticmethod
    def _latch_anchor(boundary, stream, stream_reason, transition_host, period, *,
                      ni_residual_rms, transition_raw, exposure_seconds=None,
                      delivery_calibration=None):
        """(evidence, the first recorded frame's transition number or None), by camera clock.

        The latency finalizer's pairing: each frame's camera timestamp, placed
        on a host clock by the latches, is matched to the nearest transition on
        that clock and the majority shift wins. Transition number = frame id -
        shift. Only the frames _frames_in_spool admits take part.

        The caller chooses the clock with clocks.latch_clock, the finalizer's
        rule, and says which by transition_raw: the transitions on
        CLOCK_MONOTONIC_RAW, where no slew is, so one latch line holds all
        session; or None for perf_counter (transition_host), where that line
        ignores the slews. The evidence names the clock, the map's uncertainty,
        the latches it left out, the residual band (its centre, the rig's NI
        delivery calibration minus exposure_seconds, and its half-width) and any
        slip. Without a calibration or an exposure the band cannot be judged and
        the pairing is ambiguous.
        """
        if stream is None:
            return {"status": "unavailable", "reason": stream_reason}, None
        try:
            frames = stream.get("frames")
            latches = stream.get("clock_latches")
            rows = 0 if latches is None else int(len(latches))
            clock, transitions = (("perf", transition_host) if transition_raw is None
                                  else ("raw", transition_raw))
            fit = clocks.fit_latches(latches, clock=clock)
            usable = int(clocks.usable_latches(latches, clock=clock)[0].size)
            if frames is None or len(frames) == 0:
                return {"status": "unavailable", "reason": "no frames in the latency stream",
                        "latches": rows, "usableLatches": usable, "clock": clock}, None
            if not usable:
                return {"status": "unavailable", "latches": rows, "usableLatches": 0,
                        "clock": clock,
                        "reason": (f"{rows} clock latches, none usable" if rows
                                   else "no clock latches")}, None
            # The frames are chosen by host arrival, on perf whatever clock the latches pair on.
            kept = SessionDataRecorder._frames_in_spool(frames, transition_host, period)
            pairing = clocks.choose_pairing_by_camera_clock(
                frames["frame_id"][kept], frames["camera_ts_ns"][kept], latches, transitions,
                math.nan if period is None else float(period), ni_residual_rms=ni_residual_rms,
                clock=clock,
                exposure=math.nan if exposure_seconds is None else float(exposure_seconds),
                delivery_offset=(math.nan if delivery_calibration is None
                                 else float(delivery_calibration.offset_seconds)),
                delivery_spread=(math.nan if delivery_calibration is None
                                 else float(delivery_calibration.spread_seconds)),
                delivery_sessions=(None if delivery_calibration is None
                                   else int(delivery_calibration.sessions)),
            )
            residual = float(pairing.median_residual)
            uncertainty, limit = float(fit.uncertainty), float(pairing.limit)
            expected = float(pairing.expected_residual)
            # The pairing refits the same latches; the fit's own reason is what names the
            # latches it left out, and nothing else carries it.
            dropped_reason = fit.reason if fit.dropped else ""
            evidence = {
                "status": "ambiguous" if pairing.ambiguous else "paired",
                "shift": int(pairing.shift),
                "agreement": float(pairing.agreement),
                "medianResidualSeconds": residual if math.isfinite(residual) else None,
                "ambiguous": bool(pairing.ambiguous),
                "reason": "; ".join(part for part in (pairing.reason, dropped_reason) if part),
                "latches": rows,
                "usableLatches": usable,
                "frames": int(kept.sum()),
                "clock": pairing.clock,
                "uncertaintySeconds": uncertainty if math.isfinite(uncertainty) else None,
                "limitSeconds": limit if math.isfinite(limit) else None,
                "expectedResidualSeconds": expected if math.isfinite(expected) else None,
                "slip": pairing.slip,
                "dropped": [int(row) for row in fit.dropped],
            }
            if pairing.ambiguous:
                return evidence, None
            number = int(boundary.primary_frame_id) - int(pairing.shift)
            if not 0 <= number < transition_host.size:
                evidence["status"] = "outside"
                evidence["reason"] = "; ".join(part for part in (
                    f"the first recorded frame's transition ({number}) is outside the spool",
                    dropped_reason,
                ) if part)
                return evidence, None
            return evidence, number
        except Exception as error:
            logging.getLogger(__name__).exception("Camera-latch anchor failed")
            return {"status": "failed", "reason": f"{type(error).__name__}: {error}"}, None

    @staticmethod
    def _arrival_anchor(boundary, stream, stream_reason, transition_host, period, *,
                        ni_residual_rms):
        """(evidence, the first recorded frame's transition number or None), by host arrival.

        The latency finalizer's other pairing, which needs no camera clock: each
        frame's candidate is the latest transition at or before its host arrival,
        and the majority shift wins. Transition number = frame id - shift.

        It rests on one assumption, that a frame arrives within one frame period
        of its exposure edge. A longer lag pairs every frame with a later edge
        and shows up as a disagreement with the camera-clock match. Only the
        frames _frames_in_spool admits take part. The evidence names the
        measured margin the median lag was judged against, and any slip.
        """
        if stream is None:
            return {"status": "unavailable", "reason": stream_reason}, None
        try:
            frames = stream.get("frames")
            if frames is None or len(frames) == 0:
                return {"status": "unavailable", "reason": "no frames in the latency stream"}, None
            kept = SessionDataRecorder._frames_in_spool(frames, transition_host, period)
            pairing = clocks.choose_pairing(
                frames["frame_id"][kept], frames["arrival_perf"][kept], transition_host,
                math.nan if period is None else float(period), ni_residual_rms=ni_residual_rms,
            )
            lag, limit = float(pairing.median_lag), float(pairing.limit)
            evidence = {
                "status": "ambiguous" if pairing.ambiguous else "paired",
                "shift": int(pairing.shift),
                "agreement": float(pairing.agreement),
                "medianLagSeconds": lag if math.isfinite(lag) else None,
                "ambiguous": bool(pairing.ambiguous),
                "reason": pairing.reason,
                "frames": int(kept.sum()),
                "limitSeconds": limit if math.isfinite(limit) else None,
                "slip": pairing.slip,
            }
            if pairing.ambiguous:
                return evidence, None
            number = int(boundary.primary_frame_id) - int(pairing.shift)
            if not 0 <= number < transition_host.size:
                evidence["status"] = "outside"
                evidence["reason"] = (
                    f"the first recorded frame's transition ({number}) is outside the spool"
                )
                return evidence, None
            return evidence, number
        except Exception as error:
            logging.getLogger(__name__).exception("Host-arrival anchor failed")
            return {"status": "failed", "reason": f"{type(error).__name__}: {error}"}, None

    @staticmethod
    def _first_frame_stamp_anchor(start_perf, transition_host, period):
        """The first recorded frame's transition number by its own host stamp, or None.

        The stamp is taken after the exposure starts, so the frame's transition
        is the latest one at or before it. None when the stamp precedes every
        transition, or (with the period known) is over a period past the one
        found: then no transition can be the frame's.
        """
        number = int(np.searchsorted(transition_host, start_perf, side="right")) - 1
        if number < 0:
            return None
        if period is not None and not (start_perf - transition_host[number] <= period):
            return None
        return number

    @staticmethod
    def _match_camera_nidaq_edge(boundary, start_perf, chunks, *, ni_fit=None,
                                 read_latency_stream=None,
                                 exposure_seconds=None,
                                 delivery_calibration=None) -> dict:
        """The cam_frames transition of the first recorded frame.

        On the drift-corrected NI-to-host fit, two measured matches over the
        primary camera's latency stream: the camera-clock latch pairing and the
        host-arrival pairing. Neither takes a lag as an input. The latch
        pairing anchors; the arrival pairing must name the same transition for
        hardware_edge, and a disagreement is kept and flagged. With one match
        the anchor is that one, and with neither it is the transition at or
        before the first frame's own host stamp; both at lower confidence.
        The arrival pairing assumes only that a frame arrives within one frame
        period of its exposure edge, and a longer lag shows as a disagreement.
        The latch pairing is judged against a band centred on the rig's NI
        delivery calibration minus the exposure (clocks.latch_residual_band);
        with either missing it is refused, so the arrival pairing anchors, below
        hardware_edge. Both are recorded.
        read_latency_stream, a callable returning (stream, why not), is called
        only where the matches are about to be used: a locked stream costs its
        whole retry budget, which the epoch method has no use for.
        Without a valid fit the epoch-timeline method this replaces runs, at a
        lower confidence: the epoch is stamped 1.5-7 ms before the task starts
        and drifts about 10 ppm, which put 15 of 36 sessions a frame off
        (drift report, 2026-10-07). Nothing here raises into finalization.
        """
        names, indices, perf, values, rate = SessionDataRecorder._nidaq_arrays(
            chunks, requested_names=("cam_frames",),
        )
        resolution = None if rate is None else 1.0 / rate
        # alignment.json is written with allow_nan=False, so an exposure that
        # is not a finite number would cost the session its finalization; it
        # counts as unknown instead, as the app's own reading of it does.
        try:
            exposure_seconds = (
                None if exposure_seconds is None else float(exposure_seconds)
            )
        except (TypeError, ValueError):
            exposure_seconds = None
        if exposure_seconds is not None and not math.isfinite(exposure_seconds):
            exposure_seconds = None
        base = {
            "cameraFrameId": (
                None if boundary is None else boundary.primary_frame_id
            ),
            "cameraPerfTime": float(start_perf),
            "cameraTimestamp": (
                None if boundary is None else boundary.camera_when
            ),
            "channel": "cam_frames",
            "matchedSampleIndex": None,
            "matchedNidaqPerfTime": None,
            "signedOffsetSeconds": None,
            "resolutionSeconds": resolution,
            "ambiguitySeconds": None,
            "edgePolarity": None,
            # schemaVersion 4: how the anchor was chosen, and the two matches behind it.
            # The exposure and the delivery calibration centre the latch residual band.
            "anchorMethod": None,
            "niToHost": None if ni_fit is None else ni_fit.as_record(include_knots=True),
            "exposureSeconds": exposure_seconds,
            "deliveryCalibration": _delivery_calibration_record(delivery_calibration),
            "impliedLagSeconds": None,
            "framePeriodSeconds": None,
            "latch": None,
            "arrival": None,
            "arrivalSampleIndex": None,
            "anchorsAgree": None,
        }
        if indices.size == 0 or rate is None:
            return {
                **base,
                "status": "unavailable",
                "confidence": "none",
                "reason": "No NI-DAQ samples were saved for the session",
            }
        if "cam_frames" not in names:
            nearest = int(np.argmin(np.abs(perf - start_perf)))
            return {
                **base,
                "status": "host_estimated",
                "confidence": "host_estimated",
                "anchorMethod": "host_estimated",
                "matchedSampleIndex": int(indices[nearest]),
                "matchedNidaqPerfTime": float(perf[nearest]),
                "signedOffsetSeconds": float(perf[nearest] - start_perf),
                "reason": (
                    "cam_frames was not configured; alignment uses the "
                    "single NI-DAQ epoch anchor"
                ),
            }

        channel_values = values[names.index("cam_frames")]
        edge_positions = SessionDataRecorder._transition_positions(
            channel_values
        )
        if edge_positions.size == 0:
            return {
                **base,
                "status": "unmatched",
                "confidence": "none",
                "reason": "cam_frames contained no observed transition",
            }
        if ni_fit is None or not ni_fit.valid:
            fit_reason = "no NI-to-host fit" if ni_fit is None else ni_fit.reason
            return SessionDataRecorder._match_camera_nidaq_edge_on_epoch(
                base, start_perf, indices, perf, rate, channel_values, edge_positions,
                f"NI-to-host fit unavailable ({fit_reason})",
            )
        try:
            return SessionDataRecorder._match_camera_nidaq_edge_on_fit(
                base, boundary, start_perf, indices, rate, channel_values, edge_positions,
                ni_fit, read_latency_stream,
                exposure_seconds=exposure_seconds, delivery_calibration=delivery_calibration,
            )
        except Exception as error:
            logging.getLogger(__name__).exception(
                "Fitted camera anchor failed; falling back to the epoch timeline",
            )
            # The fit itself is fine and stays in the record (base.niToHost), so the
            # frame timeline still maps through it, from this epoch-picked edge.
            return SessionDataRecorder._match_camera_nidaq_edge_on_epoch(
                base, start_perf, indices, perf, rate, channel_values, edge_positions,
                f"fitted anchor failed ({type(error).__name__}: {error})",
            )

    @staticmethod
    def _match_camera_nidaq_edge_on_fit(base, boundary, start_perf, indices, rate,
                                        channel_values, edge_positions, ni_fit,
                                        read_latency_stream, *, exposure_seconds=None,
                                        delivery_calibration=None) -> dict:
        ni_seconds = indices[edge_positions] / float(rate)
        transition_host = ni_fit.map(ni_seconds)
        # The median interval, as the epoch method and the latency finalizer
        # take it (it reads 6.7 ms at 150 fps on 0.1 ms samples; close enough
        # for the arrival window and a quarter-period latch tolerance).
        period = (
            None if edge_positions.size < 2
            else float(np.median(np.diff(transition_host)))
        )
        details = {**base, "framePeriodSeconds": period}
        # The only read of the stream, here, where the matches are used.
        latency_stream, stream_reason = (
            (None, "no latency stream reader") if read_latency_stream is None
            else read_latency_stream()
        )
        # The latch match's clock, by the rule the latency finalizer uses: the transitions on
        # CLOCK_MONOTONIC_RAW when the fit and the latches both carry it, else on perf.
        latches = None if latency_stream is None else latency_stream.get("clock_latches")
        transition_raw = (ni_fit.to_raw(ni_seconds)
                          if clocks.latch_clock(latches, ni_fit) == "raw" else None)
        latch, latched = SessionDataRecorder._latch_anchor(
            boundary, latency_stream, stream_reason, transition_host, period,
            ni_residual_rms=ni_fit.residual_rms, transition_raw=transition_raw,
            exposure_seconds=exposure_seconds, delivery_calibration=delivery_calibration,
        )
        arrival, arrived = SessionDataRecorder._arrival_anchor(
            boundary, latency_stream, stream_reason, transition_host, period,
            ni_residual_rms=ni_fit.residual_rms,
        )
        if latched is not None:
            anchor, method = latched, "camera_latch"
        elif arrived is not None:
            anchor, method = arrived, "host_arrival"
        else:
            anchor = SessionDataRecorder._first_frame_stamp_anchor(
                start_perf, transition_host, period,
            )
            method = None if anchor is None else "first_frame_stamp"
        missing = []
        if latched is None:
            missing.append(
                f"camera-clock match not available ({latch['status']}: {latch.get('reason', '')})"
            )
        if arrived is None:
            missing.append(
                f"arrival match not available ({arrival['status']}: {arrival.get('reason', '')})"
            )
        if anchor is None:
            return {
                **details,
                "status": "unmatched",
                "confidence": "none",
                "latch": latch,
                "arrival": arrival,
                "reason": "; ".join([
                    "No cam_frames transition could be matched to the first recorded frame",
                    *missing,
                    "no transition lies at or before the first frame's host stamp within "
                    "a frame period",
                ]),
            }
        implied = float(start_perf) - float(transition_host[anchor])
        agree = None if latched is None or arrived is None else bool(latched == arrived)
        problems = []
        if agree is False:
            problems.append(
                f"the camera-clock anchor (sample {int(indices[edge_positions[latched]])}) "
                f"and the arrival anchor (sample {int(indices[edge_positions[arrived]])}) "
                "disagree"
            )
        problems.extend(missing)
        position = int(edge_positions[anchor])
        if method == "camera_latch":
            how = f"Camera-clock latch pairing on the fitted NI timeline (shift {latch['shift']})"
        elif method == "host_arrival":
            how = f"Host-arrival pairing on the fitted NI timeline (shift {arrival['shift']})"
        else:
            how = (
                "cam_frames transition at or before the first frame's host stamp on the "
                "fitted NI timeline"
            )
        lag = arrival.get("medianLagSeconds")
        if agree is True and lag is not None:
            how += ("; confirmed by the arrival pairing "
                    f"(median exposure to arrival {lag * 1e3:.3f} ms)")
        return {
            **details,
            "status": "matched",
            "confidence": "hardware_edge" if agree is True else "ambiguous_hardware_edge",
            "anchorMethod": method,
            "matchedSampleIndex": int(indices[position]),
            "matchedNidaqPerfTime": float(transition_host[anchor]),
            "signedOffsetSeconds": float(transition_host[anchor] - start_perf),
            # How far the arrival pick is from flipping to a neighbouring transition: its
            # median lag from one edge, or the rest of the period from the next.
            "ambiguitySeconds": (
                None if lag is None or period is None else float(min(lag, period - lag))
            ),
            "edgePolarity": "rising" if channel_values[position] > 0.5 else "falling",
            "impliedLagSeconds": implied,
            "latch": latch,
            "arrival": arrival,
            "arrivalSampleIndex": (
                None if arrived is None else int(indices[edge_positions[arrived]])
            ),
            "anchorsAgree": agree,
            "reason": "; ".join([how, *problems]),
        }

    @staticmethod
    def _match_camera_nidaq_edge_on_epoch(base, start_perf, indices, perf, rate,
                                          channel_values, edge_positions,
                                          fallback_reason) -> dict:
        """The method this file used before the fit: the transition nearest
        start_perf on the epoch timeline. Kept as the fallback, at a lower
        confidence, because that timeline is off by the epoch offset and the
        drift and anchored a frame off in 15 of 36 sessions. The caller says
        why it fell back (fallback_reason); it leads the reason recorded."""
        distances = np.abs(perf[edge_positions] - start_perf)
        order = np.argsort(distances)
        best_position = int(edge_positions[order[0]])
        second_distance = (
            None if order.size < 2 else float(distances[order[1]])
        )
        edge_intervals = np.diff(perf[edge_positions])
        half_frame_period = (
            0.05
            if edge_intervals.size == 0
            else max(2.0 / rate, float(np.median(edge_intervals)) / 2.0)
        )
        best_distance = float(distances[order[0]])
        why = f"{fallback_reason}; "
        if best_distance > half_frame_period:
            return {
                **base,
                "status": "unmatched",
                "confidence": "none",
                "anchorMethod": "epoch_nearest_edge",
                "reason": why + (
                    "Nearest cam_frames edge was outside half of the "
                    "observed frame period"
                ),
                "ambiguitySeconds": second_distance,
            }
        ambiguity = (
            None
            if second_distance is None
            else second_distance - best_distance
        )
        return {
            **base,
            "status": "matched",
            "confidence": "ambiguous_hardware_edge",
            "anchorMethod": "epoch_nearest_edge",
            "matchedSampleIndex": int(indices[best_position]),
            "matchedNidaqPerfTime": float(perf[best_position]),
            "signedOffsetSeconds": float(perf[best_position] - start_perf),
            "ambiguitySeconds": ambiguity,
            "edgePolarity": (
                "rising" if channel_values[best_position] > 0.5 else "falling"
            ),
            "reason": why + (
                "nearest cam_frames transition on the NI-DAQ epoch timeline"
            ),
        }

    @staticmethod
    def _correlate_tone_confirmations(
        device_rows,
        chunks,
        *,
        start_perf=-math.inf,
        end_perf=math.inf,
        start_wall=None,
        boundary=None,
        camera_alignment=None,
        frame_timeline=None,
        ni_fit=None,
    ) -> dict:
        names, indices, perf, values, rate = SessionDataRecorder._nidaq_arrays(
            chunks,
            requested_names=(
                "tone1", "tone2", "tone3_r", "tone3_l", "cam_frames",
            ),
        )
        tone_channels = tuple(
            name
            for name in ("tone1", "tone2", "tone3_r", "tone3_l")
            if name in names
        )
        minimum_samples = (
            2
            if rate is None
            else max(2, int(math.ceil(
                rate * _MINIMUM_VALID_TONE_PULSE_SECONDS,
            )))
        )
        # NI edges land on the fitted host timeline, the one the frames are on,
        # so a tone and the exposure it precedes keep their order. Only the
        # samples in use are mapped, the pulse onsets and the camera transitions
        # (in the annotation): mapping the whole spool costs about 48 bytes
        # a sample in temporaries, 1.7 GB an hour at 10 kHz, on the stop path.
        if not (
            ni_fit is not None
            and getattr(ni_fit, "valid", False)
            and rate is not None
            and math.isfinite(float(rate))
            and float(rate) > 0
        ):
            ni_fit = None

        def on_timeline(timeline_fit):
            return SessionDataRecorder._tone_confirmations_on_timeline(
                device_rows, names, indices, perf, values, rate,
                tone_channels, minimum_samples,
                start_perf=start_perf,
                end_perf=end_perf,
                start_wall=start_wall,
                boundary=boundary,
                camera_alignment=camera_alignment,
                frame_timeline=frame_timeline,
                ni_fit=timeline_fit,
            )

        if ni_fit is None:
            return on_timeline(None)
        try:
            return on_timeline(ni_fit)
        except Exception as error:
            # Including MemoryError: whichever of the onsets or the camera
            # transitions the fit could not map, the tones are recomputed whole
            # on the epoch timeline, onsets and transitions together, so a tone is
            # never put on one timeline against frames on the other and always
            # keeps a frame to name. A ready frame timeline is the exception to
            # the frames: it is built from the stored fit, so an epoch onset sits
            # beside fitted frames there, and the confidence below says so.
            fallback_reason = f"{error.__class__.__name__}: {error}"
            logging.getLogger(__name__).warning(
                "Tone confirmations through the NI-to-host fit failed; "
                "using the epoch timeline: %s",
                fallback_reason,
            )
        confirmation = on_timeline(None)
        confirmation["hostTimeFallbackReason"] = fallback_reason
        for event in confirmation["matched"]:
            frame = event.get("frameAssociation")
            # The camera anchor was on the fit; this association no longer is, which is
            # what the epoch fallback of the anchor itself is rated at.
            if frame and frame.get("confidence") == "hardware_edge":
                frame["confidence"] = "ambiguous_hardware_edge"
        return confirmation

    @staticmethod
    def _tone_confirmations_on_timeline(
        device_rows,
        names,
        indices,
        perf,
        values,
        rate,
        tone_channels,
        minimum_samples,
        *,
        start_perf,
        end_perf,
        start_wall,
        boundary,
        camera_alignment,
        frame_timeline,
        ni_fit,
    ) -> dict:
        """The tone confirmations with host times from ni_fit, or from the
        epoch perf_time when it is None. A failure of the fit's mapping, of the
        onsets or of the camera transitions, raises to the caller, which
        recomputes with None."""
        def fitted_host_of(position):
            host = float(ni_fit.map(float(indices[position]) / float(rate)))
            if not math.isfinite(host):
                # A NaN here would drop the pulse at the window test, unseen.
                raise ArithmeticError(
                    f"NI sample {int(indices[position])} has no finite host time"
                )
            return host

        host_of = None if ni_fit is None else fitted_host_of
        pulses = {
            channel: SessionDataRecorder._digital_pulses(
                values[names.index(channel)], indices, perf,
                start_perf=start_perf,
                end_perf=end_perf,
                minimum_samples=minimum_samples,
                sample_rate=rate,
                host_of=host_of,
            )
            for channel in tone_channels
        }
        events = []
        previous_states = {channel: False for channel in tone_channels}
        tone_status_states = {channel: False for channel in tone_channels}
        for row_index, row in enumerate(sorted(device_rows, key=lambda item: item[0])):
            (
                perf_time,
                wall_time,
                direction,
                kind,
                target,
                context,
                _,
                _,
                payload,
            ) = row[:9]
            try:
                decoded = json.loads(payload)
            except (TypeError, json.JSONDecodeError):
                decoded = None
            if kind == "STIMULUS_INPUTS" and isinstance(decoded, dict):
                for channel in tone_channels:
                    if channel not in decoded:
                        continue
                    state = bool(decoded[channel])
                    if state and not previous_states[channel]:
                        events.append({
                            "channel": channel,
                            "eventPerfTime": float(perf_time),
                            "direction": direction,
                            "kind": kind,
                            "target": target,
                            "context": context,
                            "rowIndex": row_index,
                            "eventWallTimeUnixSeconds": float(wall_time),
                            "eventWallTimeUtc": SessionDataRecorder._utc_timestamp(
                                wall_time,
                            ),
                            "eventRecordingOffsetSeconds": (
                                None
                                if not math.isfinite(start_perf)
                                else float(perf_time) - start_perf
                            ),
                        })
                    previous_states[channel] = state
            elif kind == "TONE_STATUS" and isinstance(decoded, dict):
                frequency = int(decoded.get("frequency_hz", 0))
                remaining_ms = int(decoded.get("time_remaining_ms", 0))
                if remaining_ms <= 0:
                    # The board reports an idle generator as frequency zero, so
                    # this single status ends whichever named tone was active.
                    for known_channel in tone_status_states:
                        tone_status_states[known_channel] = False
                    continue
                channel = {5000: "tone1", 6000: "tone2"}.get(frequency)
                if channel not in tone_channels:
                    continue
                state = True
                if state and not tone_status_states[channel]:
                    events.append({
                        "channel": channel,
                        "eventPerfTime": float(perf_time),
                        "direction": direction,
                        "kind": kind,
                        "target": target,
                        "context": context,
                        "rowIndex": row_index,
                        "eventWallTimeUnixSeconds": float(wall_time),
                        "eventWallTimeUtc": SessionDataRecorder._utc_timestamp(
                            wall_time,
                        ),
                        "eventRecordingOffsetSeconds": (
                            None
                            if not math.isfinite(start_perf)
                            else float(perf_time) - start_perf
                        ),
                    })
                tone_status_states[channel] = state
            elif kind == "PLAY_TONE":
                frequency = None
                if isinstance(decoded, (tuple, list)) and decoded:
                    frequency = int(decoded[0])
                elif isinstance(decoded, dict):
                    frequency = int(decoded.get("frequency_hz", 0))
                channel = {5000: "tone1", 6000: "tone2"}.get(frequency)
                events.append({
                    "channel": channel,
                    "eventPerfTime": float(perf_time),
                    "direction": direction,
                    "kind": kind,
                    "target": target,
                    "context": context,
                    "payload": decoded,
                    "rowIndex": row_index,
                    "eventWallTimeUnixSeconds": float(wall_time),
                    "eventWallTimeUtc": SessionDataRecorder._utc_timestamp(
                        wall_time,
                    ),
                    "eventRecordingOffsetSeconds": (
                        None
                        if not math.isfinite(start_perf)
                        else float(perf_time) - start_perf
                    ),
                })

        matched_events = {channel: {} for channel in tone_channels}
        unmatched_events = []
        for event in events:
            channel = event["channel"]
            if channel is None:
                unmatched_events.append({
                    **event,
                    "reason": "Tone frequency does not identify a confirmation line",
                })
                continue
            candidates = [
                (pulse_index, pulse)
                for pulse_index, pulse in enumerate(pulses[channel])
                if pulse["valid"]
            ]
            if not candidates:
                unmatched_events.append({
                    **event,
                    "reason": f"{channel} contained no valid pulse in the session",
                })
                continue
            pulse_index, pulse = min(
                candidates,
                key=lambda item: abs(
                    item[1]["perfTime"] - event["eventPerfTime"]
                ),
            )
            latency = pulse["perfTime"] - event["eventPerfTime"]
            if abs(latency) > 0.25:
                unmatched_events.append({
                    **event,
                    "nearestEdgePerfTime": pulse["perfTime"],
                    "reason": "Nearest electrical edge was more than 250 ms away",
                })
                continue
            matched_events[channel].setdefault(pulse_index, []).append({
                **event,
                "latencySeconds": latency,
            })

        preference = {"TONE_STATUS": 0, "PLAY_TONE": 1, "STIMULUS_INPUTS": 2}
        matched = []
        for channel in tone_channels:
            for pulse_index, observations in matched_events[channel].items():
                pulse = pulses[channel][pulse_index]
                observations = sorted(
                    observations,
                    key=lambda item: (
                        preference.get(item["kind"], 99),
                        abs(item["latencySeconds"]),
                    ),
                )
                primary = observations[0]
                matched.append({
                    **primary,
                    "sampleIndex": pulse["sampleIndex"],
                    "edgePerfTime": pulse["perfTime"],
                    "alignedEventPerfTime": pulse["perfTime"],
                    "physicalEventPerfTime": pulse["perfTime"],
                    "pulseDurationSeconds": pulse["durationSeconds"],
                    "resolutionSeconds": None if rate is None else 1.0 / rate,
                    "observations": observations,
                })

        SessionDataRecorder._annotate_tone_timestamps_and_frames(
            matched,
            names=names,
            indices=indices,
            perf=perf,
            values=values,
            rate=rate,
            start_perf=start_perf,
            start_wall=start_wall,
            boundary=boundary,
            camera_alignment=camera_alignment,
            frame_timeline=frame_timeline,
            ni_fit=ni_fit,
        )

        unmatched_edges = [
            {
                "channel": channel,
                **pulse,
            }
            for channel in tone_channels
            for pulse_index, pulse in enumerate(pulses[channel])
            if pulse["valid"] and pulse_index not in matched_events[channel]
        ]
        artifacts = [
            {"channel": channel, **pulse}
            for channel in tone_channels
            for pulse in pulses[channel]
            if not pulse["valid"]
        ]
        return {
            "status": (
                "unavailable"
                if not tone_channels
                else "complete"
                if not unmatched_events and not unmatched_edges
                else "partial"
            ),
            "signalQuality": "artifacts_detected" if artifacts else "clean",
            "channels": list(tone_channels),
            "matched": matched,
            "unmatchedEvents": unmatched_events,
            "unmatchedEdges": unmatched_edges,
            "artifacts": artifacts,
            "artifactCount": len(artifacts),
            "resolutionSeconds": None if rate is None else 1.0 / rate,
            "canonicalEventSource": "validated_nidaq_tone_pulse_onset",
            "frameRelation": "first_recorded_frame_at_or_after_event",
        }

    @staticmethod
    def _utc_timestamp(value):
        try:
            value = float(value)
            if not math.isfinite(value):
                return None
            return datetime.fromtimestamp(
                value,
                tz=timezone.utc,
            ).isoformat().replace("+00:00", "Z")
        except (OSError, OverflowError, TypeError, ValueError):
            return None

    @staticmethod
    def _load_recorded_frame_timeline(
        project,
        *,
        start_perf,
        start_wall,
        boundary,
        nidaq_source=None,
        camera_alignment=None,
    ) -> dict:
        """Load saved frames, preferring their hardware exposure transitions."""
        timeline = {
            "status": "unavailable",
            "reason": "recorded camera timing ledger is unavailable",
            "primaryCamera": (
                None if boundary is None else boundary.primary_camera
            ),
            "frameIds": np.empty(0, dtype=np.int64),
            "perfTimes": np.empty(0, dtype=np.float64),
            "wallTimes": np.empty(0, dtype=np.float64),
            "recordedFrameIndices": np.empty(0, dtype=np.int64),
            "resolutionSeconds": None,
            "method": "unavailable",
        }
        if boundary is None:
            timeline["reason"] = "primary recorded-camera boundary is unavailable"
            return timeline
        path = Path(project.get_frame_timing_path())
        if not path.is_file():
            timeline["reason"] = f"recorded camera timing ledger is missing: {path}"
            return timeline
        frame_ids = []
        wall_times = []
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    frame_ids.append(int(row["frame_id"]))
                    wall_times.append(float(row["utc_when"]))
        except (KeyError, OSError, TypeError, ValueError) as error:
            timeline["reason"] = (
                "recorded camera timing ledger could not be read: "
                f"{error.__class__.__name__}: {error}"
            )
            return timeline
        if not frame_ids:
            timeline["reason"] = "recorded camera timing ledger is empty"
            return timeline
        frame_ids = np.asarray(frame_ids, dtype=np.int64)
        wall_times = np.asarray(wall_times, dtype=np.float64)
        if frame_ids[0] != int(boundary.primary_frame_id):
            timeline["reason"] = (
                f"recorded frame ledger begins at {frame_ids[0]}, expected "
                f"{boundary.primary_frame_id}"
            )
            return timeline
        if (
            np.any(np.diff(frame_ids) <= 0)
            or not np.all(np.isfinite(wall_times))
            or np.any(np.diff(wall_times) <= 0)
        ):
            timeline["reason"] = (
                "recorded frame IDs/timestamps are not finite and strictly increasing"
            )
            return timeline
        perf_times = float(start_perf) + (
            wall_times - float(start_wall)
        )
        resolution = (
            None
            if len(perf_times) < 2
            else float(np.median(np.diff(perf_times)))
        )
        timeline.update({
            "status": "ready",
            "reason": "finalized primary-camera writer timing ledger",
            "frameIds": frame_ids,
            "perfTimes": perf_times,
            "wallTimes": wall_times,
            "recordedFrameIndices": np.arange(
                len(frame_ids), dtype=np.int64,
            ),
            "resolutionSeconds": resolution,
            "method": "finalized_recorded_camera_writer_timeline",
        })

        if (
            nidaq_source is None
            or not isinstance(camera_alignment, dict)
            or camera_alignment.get("status") != "matched"
        ):
            return timeline

        try:
            if isinstance(nidaq_source, (str, Path)):
                with h5py.File(nidaq_source, "r") as source:
                    names = tuple(
                        name.decode() if isinstance(name, bytes) else str(name)
                        for name in source.attrs.get("channel_names", ())
                    )
                    indices = source["sample_index"][:]
                    hardware_perf = source["perf_time"][:]
                    rate = float(source.attrs.get("sample_rate_hz", math.nan))
                    if "cam_frames" not in names:
                        return timeline
                    camera_values = source["values"][
                        names.index("cam_frames"), :
                    ]
            else:
                names, indices, hardware_perf, values, rate = (
                    SessionDataRecorder._nidaq_arrays(
                        nidaq_source,
                        requested_names=("cam_frames",),
                    )
                )
                if "cam_frames" not in names:
                    return timeline
                camera_values = values[names.index("cam_frames")]

            transitions = SessionDataRecorder._transition_positions(
                camera_values,
            )
            if len(transitions) < 2:
                return timeline
            transition_index = np.asarray(indices[transitions], dtype=np.int64)
            matched_sample = int(camera_alignment["matchedSampleIndex"])
            anchor_matches = np.flatnonzero(transition_index == matched_sample)
            if anchor_matches.size == 1:
                anchor = int(anchor_matches[0])
            elif matched_sample < int(transition_index[0]):
                # The anchor edge sits about a millisecond before the first
                # recorded frame's stamp, and the trimmed nidaq.h5 starts at
                # or after that stamp on the epoch timeline, so the edge is
                # usually not in it (it is when that timeline runs late by
                # more than the lag, as it does far from the NI start). Both
                # are NI sample indices: counting whole frame periods back
                # from the first transition the file holds is exact.
                period_samples = float(np.mean(np.diff(transition_index)))
                if not period_samples > 0:
                    # Indices that do not increase (a restarted task) give no
                    # period to count back by; the writer timeline stands.
                    return timeline
                anchor = -int(round(
                    (int(transition_index[0]) - matched_sample) / period_samples
                ))
            else:
                return timeline
            hardware_ids = (
                int(boundary.primary_frame_id)
                + np.arange(len(transitions), dtype=np.int64)
                - anchor
            )
            writer_positions = np.searchsorted(frame_ids, hardware_ids)
            present = writer_positions < len(frame_ids)
            valid_positions = np.flatnonzero(present)
            present[valid_positions] &= (
                frame_ids[writer_positions[valid_positions]]
                == hardware_ids[valid_positions]
            )
            transitions = transitions[present]
            transition_index = transition_index[present]
            hardware_ids = hardware_ids[present]
            writer_positions = writer_positions[present]
            if len(transitions) < 2:
                return timeline
            # The stored fit, so this timeline is the one finalization used
            # whether it is built from the spool now or from the trimmed
            # nidaq.h5 after analysis; the epoch timeline only without one.
            ni_fit = clocks.fit_from_record(camera_alignment.get("niToHost"))
            usable_rate = (
                rate is not None and math.isfinite(float(rate)) and float(rate) > 0
            )
            if ni_fit is not None and usable_rate:
                hardware_perf = ni_fit.map(transition_index / float(rate))
                host_method = ni_fit.method
            else:
                hardware_perf = np.asarray(
                    hardware_perf[transitions], dtype=np.float64,
                )
                host_method = "epoch"
            if (
                not np.all(np.isfinite(hardware_perf))
                or np.any(np.diff(hardware_perf) <= 0)
                or np.any(np.diff(hardware_ids) <= 0)
            ):
                return timeline
            hardware_wall = float(start_wall) + (
                hardware_perf - float(start_perf)
            )
            timeline.update({
                "reason": (
                    "NI camera-exposure transitions verified against the "
                    "finalized primary-camera writer ledger"
                ),
                "frameIds": hardware_ids,
                "perfTimes": hardware_perf,
                "wallTimes": hardware_wall,
                "recordedFrameIndices": writer_positions.astype(np.int64),
                "resolutionSeconds": float(
                    np.median(np.diff(hardware_perf)),
                ),
                "method": (
                    "nidaq_camera_exposure_timeline_verified_by_writer"
                ),
                "hostTimeMethod": host_method,
            })
        except (KeyError, MemoryError, OSError, TypeError, ValueError) as error:
            logging.getLogger(__name__).warning(
                "Unable to use NI camera transitions for event-to-frame "
                "alignment; retaining writer timeline: %s: %s",
                error.__class__.__name__,
                error,
            )
        return timeline

    @staticmethod
    def _event_alignment_record(
        perf_time,
        wall_time,
        *,
        start_perf,
        start_wall,
        frame_timeline,
        method,
        confidence,
    ) -> dict:
        perf_time = float(perf_time)
        recording_offset = perf_time - float(start_perf)
        if wall_time is None:
            wall_time = float(start_wall) + recording_offset
            timestamp_method = "recording_wall_anchor_plus_perf_counter_offset"
        else:
            wall_time = float(wall_time)
            timestamp_method = "event_source_wall_and_perf_counter_timestamps"
        result = {
            "perfTime": perf_time,
            "wallTimeUnixSeconds": wall_time,
            "wallTimeUtc": SessionDataRecorder._utc_timestamp(wall_time),
            "recordingOffsetSeconds": recording_offset,
            "timestampMethod": timestamp_method,
        }
        association = {
            "status": "unavailable",
            "method": (
                f"{method}_via_{frame_timeline.get('method', 'unavailable')}"
            ),
            "confidence": str(confidence),
            "relation": "first_recorded_frame_at_or_after_event",
            "primaryCamera": frame_timeline.get("primaryCamera"),
            "frameId": None,
            "recordedFrameIndex": None,
            "frameStartPerfTime": None,
            "frameStartRecordingOffsetSeconds": None,
            "frameStartWallTimeUnixSeconds": None,
            "frameStartWallTimeUtc": None,
            "eventToFrameStartSeconds": None,
            "nearestFrameId": None,
            "nearestFrameSignedOffsetSeconds": None,
            "resolutionSeconds": frame_timeline.get("resolutionSeconds"),
        }
        if frame_timeline.get("status") != "ready":
            association["reason"] = frame_timeline.get("reason", "unavailable")
            result["frameAssociation"] = association
            return result
        frame_ids = frame_timeline["frameIds"]
        frame_perf = frame_timeline["perfTimes"]
        frame_wall = frame_timeline["wallTimes"]
        recorded_indices = frame_timeline["recordedFrameIndices"]
        following = int(np.searchsorted(frame_perf, perf_time, side="left"))
        if following >= len(frame_perf):
            following = len(frame_perf) - 1
            association["relation"] = "last_recorded_frame_before_event"
        nearest = SessionDataRecorder._nearest_frame_index(frame_perf, perf_time)
        association.update({
            "status": "matched",
            "reason": (
                "Event timestamp was mapped onto the finalized recorded-frame ledger"
            ),
            "frameId": int(frame_ids[following]),
            "recordedFrameIndex": int(recorded_indices[following]),
            "frameStartPerfTime": float(frame_perf[following]),
            "frameStartRecordingOffsetSeconds": (
                float(frame_perf[following]) - float(start_perf)
            ),
            "frameStartWallTimeUnixSeconds": float(frame_wall[following]),
            "frameStartWallTimeUtc": SessionDataRecorder._utc_timestamp(
                frame_wall[following],
            ),
            "eventToFrameStartSeconds": float(frame_perf[following]) - perf_time,
            "nearestFrameId": int(frame_ids[nearest]),
            "nearestFrameSignedOffsetSeconds": (
                perf_time - float(frame_perf[nearest])
            ),
        })
        result["frameAssociation"] = association
        return result

    @staticmethod
    def _nearest_frame_index(frame_perf, perf_time: float) -> int:
        """``argmin(|frame_perf - perf_time|)`` for the strictly increasing ``frame_perf`` of a ready
        timeline, from the two frames around where ``perf_time`` would go rather than every frame.
        The earlier frame on a tie, as argmin picks it, so every caller gets what it got."""
        if not math.isfinite(perf_time):
            return int(np.argmin(np.abs(frame_perf - perf_time)))
        following = int(np.searchsorted(frame_perf, perf_time, side="left"))
        before = max(following - 1, 0)
        after = min(following, len(frame_perf) - 1)
        if abs(frame_perf[after] - perf_time) < abs(frame_perf[before] - perf_time):
            return after
        return before

    @staticmethod
    def _frame_association_confidence(frame_timeline, camera_alignment) -> str:
        """How far an event placed on ``frame_timeline`` can be trusted to be at its frame.

        The camera alignment's confidence (hardware_edge, as a rule) where the timeline is the NI
        camera-exposure one that the writer's ledger verified; the writer's own timestamps are what
        any other timeline stands on, so writer_timestamp. This is the rule the tone confirmations
        use, and a row on the clock chain: its event time is on the NI timeline, but the frames it
        is looked up in are not unless this says so.
        """
        hardware_verified = (
            frame_timeline.get("method") == "nidaq_camera_exposure_timeline_verified_by_writer"
        )
        if hardware_verified and camera_alignment:
            return camera_alignment.get("confidence", "hardware_edge")
        return "writer_timestamp"

    @staticmethod
    def _association_confidence(event_confidence, frame_confidence) -> str:
        """The confidence a row's frame association carries: the event's own, except on the clock
        chain, where it is the frame side's (see _frame_association_confidence)."""
        if event_confidence == board_clock_chain.EVENT_TIMING_CONFIDENCE:
            return frame_confidence
        return event_confidence

    @staticmethod
    def _csv_frame_alignment_fields(event_alignment):
        frame = event_alignment["frameAssociation"]
        return (
            frame.get("frameId"),
            frame.get("recordedFrameIndex"),
            frame.get("relation"),
            frame.get("frameStartPerfTime"),
            frame.get("frameStartRecordingOffsetSeconds"),
            frame.get("frameStartWallTimeUnixSeconds"),
            frame.get("eventToFrameStartSeconds"),
            frame.get("method"),
            frame.get("confidence"),
        )

    @staticmethod
    def _annotate_trial_record_events(
        record,
        *,
        start_perf,
        start_wall,
        frame_timeline,
    ) -> None:
        fields = (
            ("send", "send_perf_time", "send_wall_time"),
            ("sendAcknowledged", "send_ack_perf_time", "send_ack_wall_time"),
            ("captureEnded", "capture_end_perf_time", "capture_end_wall_time"),
            ("finalized", "finalized_perf_time", "finalized_wall_time"),
            ("analysisWindowStart", "analysis_window_start_perf", None),
            ("analysisWindowEnd", "analysis_window_end_perf", None),
        )
        events = {}
        for name, perf_key, wall_key in fields:
            perf_value = record.get(perf_key)
            if perf_value is None:
                continue
            events[name] = SessionDataRecorder._event_alignment_record(
                perf_value,
                None if wall_key is None else record.get(wall_key),
                start_perf=start_perf,
                start_wall=start_wall,
                frame_timeline=frame_timeline,
                method="trial_lifecycle_perf_counter",
                confidence="host_timestamp",
            )
        record["event_alignment"] = events

    @staticmethod
    def _annotate_tracking_event_files(
        tracking_dir,
        *,
        session_dir,
        generation_id,
        start_perf,
        start_wall,
        frame_timeline,
    ) -> None:
        if not tracking_dir.is_dir():
            return
        for path in sorted(tracking_dir.glob("trial_*_attempt_*.json")):
            try:
                with path.open("r", encoding="utf-8") as stream:
                    record = json.load(stream)
                window = record["window"]
                record["eventAlignment"] = {
                    "windowStart": SessionDataRecorder._event_alignment_record(
                        window["startPerf"],
                        None,
                        start_perf=start_perf,
                        start_wall=start_wall,
                        frame_timeline=frame_timeline,
                        method="tracking_window_perf_counter",
                        confidence="canonical_timeline",
                    ),
                    "windowEnd": SessionDataRecorder._event_alignment_record(
                        window["endPerf"],
                        None,
                        start_perf=start_perf,
                        start_wall=start_wall,
                        frame_timeline=frame_timeline,
                        method="tracking_window_perf_counter",
                        confidence="canonical_timeline",
                    ),
                }
                atomic_write_json(
                    path,
                    record,
                    session_dir=session_dir,
                    generation_id=generation_id,
                )
            except Exception:
                logging.getLogger(__name__).exception(
                    "Unable to annotate tracking event timestamps: %s",
                    path,
                )

    @staticmethod
    def _annotate_tone_timestamps_and_frames(
        matched,
        *,
        names,
        indices,
        perf,
        values,
        rate,
        start_perf,
        start_wall,
        boundary,
        camera_alignment,
        frame_timeline=None,
        ni_fit=None,
    ) -> None:
        """Attach final wall-clock and recorded-frame identity to NI tones."""
        wall_anchor_available = (
            start_wall is not None
            and math.isfinite(float(start_wall))
            and math.isfinite(float(start_perf))
        )
        for event in matched:
            event_perf = float(event["physicalEventPerfTime"])
            recording_offset = (
                None
                if not math.isfinite(float(start_perf))
                else event_perf - float(start_perf)
            )
            event_wall = (
                None
                if not wall_anchor_available
                else float(start_wall) + recording_offset
            )
            event["recordingOffsetSeconds"] = recording_offset
            event["wallTimeUnixSeconds"] = event_wall
            event["wallTimeUtc"] = SessionDataRecorder._utc_timestamp(event_wall)
            event["timestampMethod"] = (
                "recording_wall_anchor_plus_nidaq_sample_offset"
            )

        method = (
            "nidaq_same_task_tone_edge_to_primary_camera_"
            "exposure_counter_transition"
        )
        if frame_timeline and frame_timeline.get("status") == "ready":
            for event in matched:
                aligned = SessionDataRecorder._event_alignment_record(
                    event["physicalEventPerfTime"],
                    None,
                    start_perf=start_perf,
                    start_wall=start_wall,
                    frame_timeline=frame_timeline,
                    method="nidaq_same_task_tone_edge",
                    confidence=SessionDataRecorder._frame_association_confidence(
                        frame_timeline, camera_alignment,
                    ),
                )
                event["frameAssociation"] = aligned["frameAssociation"]
            return

        unavailable_reason = None
        if "cam_frames" not in names:
            unavailable_reason = "cam_frames is not configured in the NI task"
        elif boundary is None:
            unavailable_reason = "primary recorded-camera boundary is unavailable"
        elif not camera_alignment or camera_alignment.get("status") != "matched":
            unavailable_reason = "recorded-camera boundary has no matched NI edge"

        transition_positions = np.empty(0, dtype=np.int64)
        anchor_ordinal = None
        if unavailable_reason is None:
            camera_values = values[names.index("cam_frames")]
            transition_positions = SessionDataRecorder._transition_positions(
                camera_values,
            )
            anchor_sample_index = camera_alignment.get("matchedSampleIndex")
            anchor_matches = np.flatnonzero(
                indices[transition_positions] == anchor_sample_index
            )
            if anchor_matches.size != 1:
                unavailable_reason = (
                    "matched camera boundary is not a unique NI transition"
                )
            else:
                anchor_ordinal = int(anchor_matches[0])

        # A fit that cannot map the transitions raises, MemoryError included: the
        # onsets are on the fit, and epoch transitions beside them would name a
        # frame a few ms off, so the caller recomputes both on the epoch timeline.
        transition_perf = SessionDataRecorder._host_perf_of(
            indices[transition_positions], perf[transition_positions], rate, ni_fit,
        )
        for event in matched:
            association = {
                "status": "unavailable",
                "method": method,
                "confidence": (
                    "none"
                    if not camera_alignment
                    else camera_alignment.get("confidence", "none")
                ),
                "relation": "first_recorded_frame_at_or_after_event",
                "primaryCamera": (
                    None if boundary is None else boundary.primary_camera
                ),
                "frameId": None,
                "recordedFrameIndex": None,
                "frameStartPerfTime": None,
                "frameStartRecordingOffsetSeconds": None,
                "frameStartWallTimeUnixSeconds": None,
                "frameStartWallTimeUtc": None,
                "eventToFrameStartSeconds": None,
                "nearestFrameId": None,
                "nearestFrameSignedOffsetSeconds": None,
                "resolutionSeconds": None if rate is None else 1.0 / rate,
            }
            if unavailable_reason is not None:
                association["reason"] = unavailable_reason
                event["frameAssociation"] = association
                continue

            event_perf = float(event["physicalEventPerfTime"])
            following = int(np.searchsorted(
                transition_perf,
                event_perf,
                side="left",
            ))
            if following >= transition_perf.size:
                following = transition_perf.size - 1
                association["relation"] = "last_recorded_frame_before_event"
            frame_id = int(
                boundary.primary_frame_id + following - anchor_ordinal
            )
            frame_perf = float(transition_perf[following])
            frame_offset = frame_perf - float(start_perf)
            frame_wall = (
                None
                if not wall_anchor_available
                else float(start_wall) + frame_offset
            )
            nearest = int(np.argmin(np.abs(transition_perf - event_perf)))
            association.update({
                "status": "matched",
                "reason": (
                    "Tone and primary-camera exposure counter were sampled "
                    "by the same NI task"
                ),
                "frameId": frame_id,
                "recordedFrameIndex": frame_id - boundary.primary_frame_id,
                "frameStartPerfTime": frame_perf,
                "frameStartRecordingOffsetSeconds": frame_offset,
                "frameStartWallTimeUnixSeconds": frame_wall,
                "frameStartWallTimeUtc": (
                    SessionDataRecorder._utc_timestamp(frame_wall)
                ),
                "eventToFrameStartSeconds": frame_perf - event_perf,
                "nearestFrameId": int(
                    boundary.primary_frame_id + nearest - anchor_ordinal
                ),
                "nearestFrameSignedOffsetSeconds": (
                    event_perf - float(transition_perf[nearest])
                ),
            })
            event["frameAssociation"] = association

    @staticmethod
    def _digital_pulses(
        values,
        indices,
        perf,
        *,
        start_perf,
        end_perf,
        minimum_samples,
        sample_rate,
        host_of=None,
    ):
        binary = np.asarray(values, dtype=np.float32) >= 0.5
        if not binary.size:
            return []
        starts = list(np.flatnonzero((~binary[:-1]) & binary[1:]) + 1)
        if binary[0]:
            starts.insert(0, 0)
        ends = list(np.flatnonzero(binary[:-1] & (~binary[1:])) + 1)
        if binary[-1]:
            ends.append(len(binary))
        pulses = []
        for position, end_position in zip(starts, ends):
            # The onset's host time through the fit when the caller gives one,
            # else the epoch timeline, as before.
            pulse_perf = float(perf[position]) if host_of is None else host_of(position)
            if not start_perf <= pulse_perf <= end_perf:
                continue
            sample_count = int(end_position - position)
            pulses.append({
                "sampleIndex": int(indices[position]),
                "perfTime": pulse_perf,
                "sampleCount": sample_count,
                "durationSeconds": (
                    None
                    if sample_rate is None
                    else sample_count / sample_rate
                ),
                "valid": sample_count >= minimum_samples,
                "classification": (
                    "valid_pulse"
                    if sample_count >= minimum_samples
                    else "short_pulse_artifact"
                ),
            })
        return pulses

    @staticmethod
    def _alignment_entry(path, perf_times, start_perf, clock):
        if len(perf_times):
            first_perf = float(perf_times[0])
            last_perf = float(perf_times[-1])
            first_offset = first_perf - start_perf
            last_offset = last_perf - start_perf
        else:
            first_perf = last_perf = first_offset = last_offset = None
        return {
            "path": path,
            "clock": clock,
            "sampleCount": len(perf_times),
            "firstPerfTime": first_perf,
            "lastPerfTime": last_perf,
            "firstOffsetSeconds": first_offset,
            "lastOffsetSeconds": last_offset,
        }

    @staticmethod
    def _normalize_device_row(row):
        if len(row) == 23:
            return row
        if len(row) == 9:
            perf, wall, *_ = row
            return (*row, perf, wall, None, None, None, None, None, None,
                    None, None, "{}", perf, "host_receive_perf_time",
                    "host_timestamp")
        if len(row) == 6:
            perf, wall, switch, pressure, temperature, humidity = row
            legacy = (
                perf,
                wall,
                "inbound",
                "MEASUREMENT_SAMPLE",
                "",
                "",
                None,
                None,
                SessionDataRecorder._payload_json({
                    "switch": switch,
                    "pressure": pressure,
                    "temperature": temperature,
                    "humidity": humidity,
                }),
            )
            return SessionDataRecorder._normalize_device_row(legacy)
        raise ValueError(f"Unsupported structured device row with {len(row)} fields")

    @staticmethod
    def _normalize_laser_row(row):
        if len(row) == 14:
            return row
        if len(row) == 10:
            return (*row, "", "{}", "laser_event_perf_counter", "host_timestamp")
        if len(row) == 8:
            return (
                *row, "", None, "", "{}", "laser_event_perf_counter",
                "host_timestamp",
            )
        raise ValueError(f"Unsupported laser event row with {len(row)} fields")

    @staticmethod
    def _write_csv(path: Path, header, rows) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    @staticmethod
    def _write_json_lines(path: Path, records) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                json.dump(record, stream, sort_keys=True)
                stream.write("\n")

    @staticmethod
    def _atomic_write_csv(path, session_dir, generation_id, header, rows) -> None:
        rows = tuple(rows)
        atomic_publish_file(
            path,
            lambda staged: SessionDataRecorder._write_csv(staged, header, rows),
            session_dir=session_dir,
            generation_id=generation_id,
        )

    @staticmethod
    def _atomic_write_json_lines(
        path, session_dir, generation_id, records,
    ) -> None:
        records = tuple(records)

        def validate(staged):
            with staged.open("r", encoding="utf-8") as stream:
                for line in stream:
                    json.loads(line)

        atomic_publish_file(
            path,
            lambda staged: SessionDataRecorder._write_json_lines(staged, records),
            session_dir=session_dir,
            generation_id=generation_id,
            validate=validate,
        )

    @staticmethod
    def _validate_h5(path: Path) -> None:
        with h5py.File(path, "r") as stream:
            for required in ("sample_index", "perf_time", "values"):
                if required not in stream:
                    raise RuntimeError(f"NI-DAQ output lacks required dataset {required}")

    @staticmethod
    def _validate_io_analog_h5(path: Path) -> None:
        columns = (
            *(column for column, _ in CAPTURE_COLUMNS), *(column for column, _ in _IO_ANALOG_ADDED_COLUMNS))

        def check(group_name, item):
            if isinstance(item, h5py.Group) and "samples" in item:
                rows = item["samples"].shape[0]
                for column in columns:
                    if column not in item or item[column].shape[0] != rows:
                        raise RuntimeError(
                            f"IO analog output {group_name} lacks {column} for its {rows} block(s)")

        with h5py.File(path, "r") as stream:
            stream.visititems(check)

    @staticmethod
    def _write_io_analog(
        path,
        snapshot: Optional[IoAnalogSnapshot],
        start_perf,
        end_perf,
        *,
        mapper=None,
        divider_ratio,
        modes,
        channel_names=(),
    ) -> None:
        """Write io_analog.h5 from the spool's capture: the blocks inside the recorded window.

        One group per board and instance, `board_{address}/instance_{instance}`. Its
        `samples` holds a row per block, `scan_count * channel_count` raw counts
        scan-major, and the other datasets hold that block's times and ids, all in
        arrival order. A block is kept when its event time as captured, the board-aligned
        time of its first scan, falls in [start_perf, end_perf]. Nothing is padded or
        interpolated: a skipped pair is a missing row, and shows as a step in
        `board_time_us`. The group's attributes carry what turns counts into volts, and
        what the channels are.

        `mapper`, the board clock chain's event mapper, fills `board_ni_seconds` with the
        NI-DAQ time of each block it covers and moves that block's `event_perf_time` to
        it. The rest are NaN and keep their time. `captured_event_perf_time` is the time
        as captured, whatever the chain does, so the board-aligned time is not lost.

        With no snapshot, or a spool that never wrote a capture, the file has no groups.
        """
        with h5py.File(path, "w") as output:
            if snapshot is None or not snapshot.path.is_file():
                return
            with h5py.File(snapshot.path, "r") as capture:
                for board_name in sorted(capture):
                    for instance_name in sorted(capture[board_name]):
                        SessionDataRecorder._copy_io_analog_group(
                            output.require_group(f"{board_name}/{instance_name}"),
                            capture[board_name][instance_name],
                            start_perf,
                            end_perf,
                            mapper=mapper,
                            divider_ratio=divider_ratio,
                            modes=modes,
                            channel_names=channel_names,
                        )

    @staticmethod
    def _copy_io_analog_group(
        target, source, start_perf, end_perf, *, mapper, divider_ratio, modes, channel_names,
    ) -> None:
        channel_count = int(source.attrs["channel_count"])
        for name in SHAPE_ATTRIBUTES:
            target.attrs[name] = source.attrs[name]
        names = [str(name) for name in channel_names][:channel_count]
        names += [f"channel_{index}" for index in range(len(names), channel_count)]
        target.attrs["channel_names"] = names
        target.attrs["divider_ratio"] = float(divider_ratio)
        # Short lists are filled with volts, the default; a longer one is cut to the stream.
        target.attrs["modes"] = ([str(mode) for mode in modes] + ["volts"] * channel_count)[:channel_count]
        target.attrs["volts_formula"] = _IO_ANALOG_VOLTS_FORMULA
        width = source["samples"].shape[1]
        target.create_dataset(
            "samples", shape=(0, width), maxshape=(None, width), dtype=np.uint16,
            chunks=(_IO_ANALOG_CHUNK_ROWS, width))
        for name, dtype in (*CAPTURE_COLUMNS, *_IO_ANALOG_ADDED_COLUMNS):
            target.create_dataset(
                name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(_IO_ANALOG_CHUNK_ROWS,))
        total = source["event_perf_time"].shape[0]
        for first in range(0, total, _IO_ANALOG_COPY_ROWS):
            last = min(total, first + _IO_ANALOG_COPY_ROWS)
            event = source["event_perf_time"][first:last]
            keep = np.flatnonzero((event >= start_perf) & (event <= end_perf))
            if keep.size == 0:
                continue
            start = target["samples"].shape[0]
            end = start + keep.size
            slabs = {"samples": source["samples"][first:last][keep]}
            for name, _ in CAPTURE_COLUMNS:
                slabs[name] = source[name][first:last][keep]
            slabs["captured_event_perf_time"] = slabs["event_perf_time"]
            try:
                slabs = SessionDataRecorder._with_chain_times(slabs, mapper)
            except Exception:  # the file is written either way: these blocks keep their tier
                logging.getLogger(__name__).exception(
                    "The board clock chain could not be applied to the analog blocks of %s", target.name)
                slabs = SessionDataRecorder._with_chain_times(slabs, None)
            for name, values in slabs.items():
                target[name].resize(end, axis=0)
                target[name][start:end] = values

    @staticmethod
    def _write_nidaq(
        path,
        start_perf,
        start_wall,
        end_perf,
        chunks,
        timing_plan=None,
    ) -> None:
        if isinstance(chunks, _NidaqSpoolSnapshot):
            SessionDataRecorder._write_nidaq_spool_selection(
                path,
                start_perf,
                start_wall,
                end_perf,
                chunks,
                timing_plan,
            )
            return
        channel_names = next((chunk[4] for chunk in chunks if chunk[4]), tuple())
        selected = []
        for chunk in chunks:
            (
                indices,
                perf,
                wall,
                values,
                names,
                rate,
                epoch,
                gaps,
                overrun,
                *observation,
            ) = chunk
            observation_perf = (
                float(observation[0]) if len(observation) > 0 else math.nan
            )
            observation_wall = (
                float(observation[1]) if len(observation) > 1 else math.nan
            )
            observation_raw = (
                float(observation[2]) if len(observation) > 2 else math.nan
            )
            newest_read = int(observation[3]) if len(observation) > 3 else -1
            mask = (perf >= start_perf) & (perf <= end_perf)
            if np.any(mask):
                selected.append((
                    indices[mask],
                    perf[mask],
                    wall[mask],
                    values[:, mask],
                    rate,
                    epoch,
                    gaps,
                    overrun,
                    np.full(np.count_nonzero(mask), epoch, dtype=np.uint64),
                    np.full(
                        np.count_nonzero(mask),
                        observation_perf,
                        dtype=np.float64,
                    ),
                    np.full(
                        np.count_nonzero(mask),
                        observation_wall,
                        dtype=np.float64,
                    ),
                    np.full(
                        np.count_nonzero(mask),
                        observation_raw,
                        dtype=np.float64,
                    ),
                    np.full(np.count_nonzero(mask), newest_read, dtype=np.int64),
                ))
        with h5py.File(path, "w") as output:
            mark_close_on_exec(output)
            output.attrs["recording_start_perf"] = start_perf
            output.attrs["recording_start_wall"] = start_wall
            output.attrs["recording_end_perf"] = end_perf
            output.attrs["alignment"] = "first sample at or after primary camera first frame"
            output.attrs["source_clock"] = "NI-DAQ ring reconstructed on time.perf_counter"
            output.attrs["channel_names"] = channel_names
            output.attrs["timing_plan_json"] = json.dumps(
                None if timing_plan is None else dataclasses.asdict(timing_plan),
                sort_keys=True,
            )
            if not selected:
                output.create_dataset("sample_index", data=np.empty(0, dtype=np.int64))
                output.create_dataset("perf_time", data=np.empty(0, dtype=np.float64))
                output.create_dataset("offset_seconds", data=np.empty(0, dtype=np.float64))
                output.create_dataset("epoch", data=np.empty(0, dtype=np.uint64))
                output.create_dataset(
                    "block_observation_perf_time",
                    data=np.empty(0, dtype=np.float64),
                )
                output.create_dataset(
                    "block_observation_wall_time",
                    data=np.empty(0, dtype=np.float64),
                )
                output.create_dataset(
                    "block_observation_raw_time",
                    data=np.empty(0, dtype=np.float64),
                )
                output.create_dataset(
                    "block_newest_read_start_index",
                    data=np.empty(0, dtype=np.int64),
                )
                output.create_dataset(
                    "values",
                    data=np.empty((len(channel_names), 0), dtype=np.float32),
                )
                return
            indices = np.concatenate([item[0] for item in selected])
            perf = np.concatenate([item[1] for item in selected])
            values = np.concatenate([item[3] for item in selected], axis=1)
            epochs = np.concatenate([item[8] for item in selected])
            observation_perf = np.concatenate([item[9] for item in selected])
            observation_wall = np.concatenate([item[10] for item in selected])
            observation_raw = np.concatenate([item[11] for item in selected])
            newest_read = np.concatenate([item[12] for item in selected])
            if indices.size > 1 and not np.all(np.diff(indices) == 1):
                raise RuntimeError(
                    "NI-DAQ session sample indices are not strictly consecutive"
                )
            if perf.size > 1 and not np.all(np.diff(perf) > 0):
                raise RuntimeError(
                    "NI-DAQ session timestamps are not strictly increasing"
                )
            output.create_dataset("sample_index", data=indices, compression="gzip")
            output.create_dataset("perf_time", data=perf, compression="gzip")
            output.create_dataset("offset_seconds", data=perf - start_perf, compression="gzip")
            output.create_dataset("epoch", data=epochs, compression="gzip")
            output.create_dataset(
                "block_observation_perf_time",
                data=observation_perf,
                compression="gzip",
            )
            output.create_dataset(
                "block_observation_wall_time",
                data=observation_wall,
                compression="gzip",
            )
            output.create_dataset(
                "block_observation_raw_time",
                data=observation_raw,
                compression="gzip",
            )
            output.create_dataset(
                "block_newest_read_start_index",
                data=newest_read,
                compression="gzip",
            )
            output.create_dataset(
                "wall_time",
                data=start_wall + (perf - start_perf),
                compression="gzip",
            )
            output.create_dataset("values", data=values, compression="gzip")
            output.attrs["first_perf_time"] = perf[0]
            output.attrs["last_perf_time"] = perf[-1]
            output.attrs["first_offset_seconds"] = perf[0] - start_perf
            output.attrs["last_offset_seconds"] = perf[-1] - start_perf
            output.attrs["sample_rate_hz"] = selected[0][4]
            output.attrs["epoch"] = selected[-1][5]
            output.attrs["gap_count"] = selected[-1][6]
            output.attrs["overrun_samples"] = sum(item[7] for item in selected)

    @staticmethod
    def _write_nidaq_spool_selection(
        path,
        start_perf,
        start_wall,
        end_perf,
        snapshot: _NidaqSpoolSnapshot,
        timing_plan=None,
    ) -> None:
        with h5py.File(snapshot.path, "r") as source, h5py.File(path, "w") as output, \
                ThreadPoolExecutor(_NIDAQ_DEFLATE_THREADS, thread_name_prefix="NidaqDeflate") as pool:
            mark_close_on_exec(output)
            perf_source = source["perf_time"]
            count = int(perf_source.shape[0])
            if count:
                # The sample-index reconstruction is strictly monotonic, so
                # binary search finds the camera-boundary slice without loading
                # the complete values matrix into Python memory.
                first = SessionDataRecorder._h5_searchsorted(
                    perf_source, start_perf, side="left",
                )
                last = SessionDataRecorder._h5_searchsorted(
                    perf_source, end_perf, side="right",
                )
            else:
                first = last = 0
            selected_count = max(0, last - first)
            output.attrs["recording_start_perf"] = start_perf
            output.attrs["recording_start_wall"] = start_wall
            output.attrs["recording_end_perf"] = end_perf
            output.attrs["alignment"] = (
                "first sample at or after primary camera first frame"
            )
            output.attrs["source_clock"] = (
                "NI-DAQ ring reconstructed on time.perf_counter"
            )
            output.attrs["channel_names"] = snapshot.channel_names
            output.attrs["timing_plan_json"] = json.dumps(
                None if timing_plan is None else dataclasses.asdict(timing_plan),
                sort_keys=True,
            )
            output.attrs["collection_error_count"] = snapshot.error_count
            output.attrs["collection_first_error"] = snapshot.first_error or ""
            output.attrs["collection_last_error"] = snapshot.last_error or ""
            output.attrs["collection_worker_failed"] = snapshot.worker_failed
            output.attrs["gap_count"] = snapshot.gap_count
            output.attrs["overrun_samples"] = snapshot.overrun_samples

            one_dimensional = (
                "sample_index",
                "perf_time",
                "epoch",
                "block_observation_perf_time",
                "block_observation_wall_time",
                "block_observation_raw_time",
                "block_newest_read_start_index",
            )
            # A spool from before the RAW stamp or the newest-read index has no such
            # column; the published file still gets it, unknown throughout (NaN, -1).
            # No other column may be missing: that is a damaged spool, and it fails
            # here rather than publishing an unknown for it.
            optional = {"block_observation_raw_time": (np.float64, np.nan),
                        "block_newest_read_start_index": (np.int64, -1)}
            for name in one_dimensional:
                source_dataset = source.get(name) if name in optional else source[name]
                output_dataset = output.create_dataset(
                    name,
                    shape=(selected_count,),
                    dtype=(optional[name][0] if source_dataset is None
                           else source_dataset.dtype),
                    compression="gzip" if selected_count else None,
                )
                if source_dataset is None:
                    if selected_count:
                        output_dataset[...] = optional[name][1]
                    continue
                if selected_count:
                    SessionDataRecorder._write_deflated(
                        output_dataset,
                        lambda start, stop, column=source_dataset: (
                            column[first + start:first + stop]
                        ),
                        pool,
                    )
            values = output.create_dataset(
                "values",
                shape=(len(snapshot.channel_names), selected_count),
                dtype=np.float32,
                compression="gzip" if selected_count else None,
            )
            if selected_count:
                SessionDataRecorder._write_deflated(
                    values,
                    lambda start, stop: source["values"][:, first + start:first + stop],
                    pool,
                )
            perf_dataset = output["perf_time"]
            offsets = output.create_dataset(
                "offset_seconds",
                shape=(selected_count,),
                dtype=np.float64,
                compression="gzip" if selected_count else None,
            )
            wall = output.create_dataset(
                "wall_time",
                shape=(selected_count,),
                dtype=np.float64,
                compression="gzip" if selected_count else None,
            )
            if selected_count:
                # From the spool's perf_time, the slice perf_dataset holds, so
                # nothing inflates the just-written column back.
                SessionDataRecorder._write_deflated(
                    offsets,
                    lambda start, stop: perf_source[first + start:first + stop] - start_perf,
                    pool,
                )
                SessionDataRecorder._write_deflated(
                    wall,
                    lambda start, stop: (
                        start_wall + perf_source[first + start:first + stop] - start_perf
                    ),
                    pool,
                )
            if selected_count:
                first_perf = float(perf_dataset[0])
                last_perf = float(perf_dataset[-1])
                output.attrs["first_perf_time"] = first_perf
                output.attrs["last_perf_time"] = last_perf
                output.attrs["first_offset_seconds"] = first_perf - start_perf
                output.attrs["last_offset_seconds"] = last_perf - start_perf
                output.attrs["sample_rate_hz"] = snapshot.sample_rate_hz
                output.attrs["epoch"] = int(output["epoch"][-1])

    @staticmethod
    def _write_deflated(dataset, read, pool, *, chunks_per_read=64):
        """Fill a gzip dataset with read(start, stop), its values from start to
        stop along the last axis, in the dataset's own chunks and at its own
        gzip level: the file HDF5's filter would write, deflated on pool."""
        level = int(dataset.compression_opts)
        chunk = dataset.chunks
        length = chunk[-1]
        total = dataset.shape[-1]
        pending = deque()

        def write(limit):
            while len(pending) > limit:
                offset, deflated = pending.popleft()
                dataset.id.write_direct_chunk(offset, deflated.result())

        for start in range(0, total, length * chunks_per_read):
            block = read(start, min(total, start + length * chunks_per_read))
            rows = range(0, block.shape[0], chunk[0]) if block.ndim == 2 else (None,)
            for column in range(0, block.shape[-1], length):
                for row in rows:
                    piece = (
                        block[column:column + length] if row is None
                        else block[row:row + chunk[0], column:column + length]
                    )
                    if piece.shape != chunk:
                        # An edge chunk is stored whole; nothing reads past the shape.
                        whole = np.zeros(chunk, dtype=dataset.dtype)
                        whole[tuple(slice(0, size) for size in piece.shape)] = piece
                        piece = whole
                    offset = (start + column,) if row is None else (row, start + column)
                    pending.append((offset, pool.submit(
                        zlib.compress, np.ascontiguousarray(piece, dtype=dataset.dtype), level,
                    )))
            write(4 * _NIDAQ_DEFLATE_THREADS)
        write(0)
