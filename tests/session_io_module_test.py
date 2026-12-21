"""The IO module's digital stream in the session recording, apart from the device ring.

``GPIO_READ`` arrives at the module's 10 Hz periodic read plus every digital input edge, up to
the board's 2,000/s cap, so it cannot share the 200,000-row device ring: it has a numeric ring of
its own, as the pellet board's FSR samples do. Commands, results and pulse status are rare and
stay in device.csv. These tests pin where each message goes and what io_digital.csv carries.
"""

import csv
import dataclasses
import hashlib
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from reachaq.core import (
    ObservableObject,
    ProjectInfo,
    SystemStatusMessageKind,
)
from reachaq.device.device_interface import (
    IoAnalogBlock,
    IoAnalogStopped,
    IoCommandResult,
    IoDigitalState,
    IoModuleState,
    IoPulseStatus,
)
from reachaq.device.io_module_control import BOARD_FAULT_DETAIL
from reachaq.device.io_module_monitors import AnalogStreamMonitor
from reachaq.device.io_module_protocol import NUCLEO_H1_CHANNEL_MAP
from reachaq.device.socketcan_jerrycan import JerryCANTimestampKind
from board_clock_chain_synthetic import (
    IO_BOOT, PELLET_BOOT, RATE, clock_rig, io_to_ni, linear_clock, pellet_to_io, synthetic_rig,
)
from reachaq.app.model import session_data_recorder as recorder_module
from reachaq.app.model.io_analog_spool import IoAnalogSnapshot, IoAnalogSpool
from reachaq.app.model.session_boundary import SessionBoundary
from reachaq.app.model.session_data_recorder import (
    SessionDataRecorder,
    _BOARD_TIMESTAMP_KINDS,
    _IO_DIGITAL_FIELDS,
    _PRESSURE_FIELDS,
    _PressureRing,
)
from reachaq.latency import clocks
from reachaq.session_validation import ValidationProfile, validate_session

DIGITAL = SystemStatusMessageKind.IO_DIGITAL_STATE
ANALOG = SystemStatusMessageKind.IO_ANALOG_BLOCK
ANALOG_STOPPED = SystemStatusMessageKind.IO_ANALOG_STOPPED
MODULE_STATE = SystemStatusMessageKind.IO_MODULE_STATE

#: The session starts at perf 10.0 and wall 100.0, so an event's wall time is 90.0 more than its perf.
START_PERF, START_WALL = 10.0, 100.0
#: How long after an event the host reads its frame, and the handler delivers it.
RECEIVE_LAG, DISPATCH_LAG = 0.002, 0.003

IO_DIGITAL_HEADER = [
    "perf_time", "offset_seconds", "wall_time", "board_address", "state", "changed",
    "board_timestamp_kind", "coalesced", "board_boot_id", "board_sequence", "board_time_us",
    "board_aligned_perf_time", "board_ni_seconds", "event_perf_time", "event_timestamp_method",
    "frame_id", "recorded_frame_index", "frame_relation", "frame_start_perf_time",
    "frame_start_offset_seconds", "frame_start_wall_time", "event_to_frame_start_seconds",
    "alignment_method", "alignment_confidence",
]

#: The columns a pellet-only session wrote before the IO module existed.
DEVICE_HEADER = [
    "perf_time", "offset_seconds", "wall_time", "direction", "kind", "target", "context",
    "device_timestamp", "device_index", "payload_json", "host_receive_perf_time",
    "host_receive_wall_time", "kernel_receive_wall_time_ns", "board_boot_id", "board_sequence",
    "board_time_us", "board_timestamp_kind", "board_aligned_perf_time", "board_aligned_wall_time",
    "board_recording_offset_seconds", "board_clock_model_id", "board_clock_uncertainty_seconds",
    "estimated_transport_delay_seconds", "board_sequence_status_json", "event_perf_time",
    "event_timestamp_method", "event_timing_confidence", "frame_id", "recorded_frame_index",
    "frame_relation", "frame_start_perf_time", "frame_start_offset_seconds",
    "frame_start_wall_time", "event_to_frame_start_seconds", "alignment_method",
    "alignment_confidence",
]
PRESSURE_HEADER = [
    "perf_time", "offset_seconds", "wall_time", "instance", "counts", "volts", "event_perf_time",
    "event_offset_seconds", "board_aligned_perf_time", "board_sequence", "board_time_us",
    "nidaq_sample_index",
]

#: Frames 100-105 at 10 ms, 10.00 s to 10.05 s on the session's perf clock.
FRAME_LEDGER = (
    "frame_id,frame_when,frame_present_primary,frame_present_secondary,utc_when\n"
    + "".join(f"{100 + n},{n},1,1,{100.0 + n * 0.01:.3f}\n" for n in range(6))
)


class _EventSource(ObservableObject):
    LAST_FEEDBACK_SAMPLE = "last_feedback_sample"

    def __init__(self, *event_names):
        super().__init__(event_names)


class _HardwareWithIo(_EventSource):
    """The part of the hardware model the recorder reads: the IO bank's channel map, if any."""

    def __init__(self, channel_map):
        super().__init__("device_event")
        self._channel_map = channel_map

    @property
    def io_channel_map(self):
        return self._channel_map


class _HardwareWithIoAttribute(_EventSource):
    """The same, as a plain attribute of the instance."""

    def __init__(self, channel_map):
        super().__init__("device_event")
        self.io_channel_map = channel_map


def _recorder(**kwargs):
    ring = SimpleNamespace(channel_names=(), capacity=1, sample_rate_hz=1000.0,
                           copy_since=lambda last, destination: None)
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    return SessionDataRecorder(SimpleNamespace(sample_ring=ring, timing_plan=None), laser, **kwargs)


def _project(tmp_path, session):
    return ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5),
                       session=session)


def _digital(state, perf, *, kind="sampled", boot=7, sequence=1, address=8, coalesced=False,
             board_clock=True, gap_total=None):
    """One GPIO_READ as the device layer hands it over, read RECEIVE_LAG after the event at `perf`."""
    source = IoDigitalState(board_address=address, state=state, coalesced=coalesced)
    source.index = round((perf + RECEIVE_LAG) * 1e9)
    source.timestamp_ns = round((perf + 90.0 + RECEIVE_LAG) * 1e9)
    source.board_boot_id = boot
    source.board_sequence = sequence
    source.board_time_us = sequence * 1_000
    source.board_timestamp_kind = kind
    if board_clock:
        source.event_perf_time = perf
        source.board_aligned_perf_time = perf
        source.timestamp_method = "board_clock_affine"
        source.timing_confidence = "board_timestamp"
    else:
        source.event_perf_time = source.index / 1e9
    if gap_total is not None:
        source.board_sequence_status = {"gap": 0, "gap_total": gap_total, "reboot": False}
    return source


def _post_digital(recorder, source, perf):
    recorder._on_device_message(DIGITAL, source, perf + DISPATCH_LAG, perf + 90.0 + DISPATCH_LAG)


def _analog_block(perf, *, boot=7, sequence=1, gap_total=None):
    block = IoAnalogBlock(board_address=8, instance=0, channel_count=8, scan_count=2,
                          scan_period_us=2_000, samples=(2048,) * 16)
    block.index = round((perf + RECEIVE_LAG) * 1e9)
    block.board_boot_id = boot
    block.board_sequence = sequence
    block.board_time_us = sequence * 1_000
    block.board_timestamp_kind = "sampled"
    if gap_total is not None:
        block.board_sequence_status = {"gap": 0, "gap_total": gap_total, "reboot": False}
    return block


def _post_analog(recorder, block, perf):
    recorder._on_device_message(ANALOG, block, perf + DISPATCH_LAG, perf + 90.0 + DISPATCH_LAG)


def _forbidden(cls, value):
    raise AssertionError("an IO stream message was JSON-encoded for the device ring")


def _record(tmp_path, session, post, *, before_start=None, recorder_kwargs=None, boundary=False,
            frames=None, source_manifest=(), end_perf=11.0):
    """Arm, start, post, stop with the real writer. Returns (stop's result, the session directory)."""
    project = _project(tmp_path, session)
    session_dir = Path(project.get_session_path().location)
    if frames is not None:
        session_dir.mkdir(parents=True, exist_ok=True)
        Path(project.get_frame_timing_path()).write_text(frames, encoding="utf-8")
    recorder = _recorder(**(recorder_kwargs or {}))
    try:
        recorder.arm(project, source_manifest=source_manifest)
        if before_start is not None:
            before_start(recorder)
        recorder.commit_start(START_PERF, START_WALL, boundary=(
            SessionBoundary(session_id=project.short_id, primary_camera="left", primary_frame_id=100,
                            start_perf_time=START_PERF, start_wall_time=START_WALL, camera_when=1.0)
            if boundary else None
        ))
        post(recorder)
        result = recorder.stop(end_perf)
    finally:
        recorder.close()
    return result, session_dir


def _csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def _alignment(session_dir):
    return json.loads((session_dir / "streams" / "alignment.json").read_text(encoding="utf-8"))


# --- Where each message goes -----------------------------------------------------------------

def test_digital_messages_never_touch_the_device_ring(monkeypatch):
    recorder = _recorder()
    try:
        recorder._on_device_message(
            SystemStatusMessageKind.TONE_STATUS, SimpleNamespace(event_perf_time=10.0), 10.0, 100.0)
        assert len(recorder._device_rows) == 1
        monkeypatch.setattr(SessionDataRecorder, "_payload_json", classmethod(_forbidden))

        for n in range(1_000):
            _post_digital(recorder, _digital(n & 0xFF, 10.0 + n * 1e-3, sequence=n), 10.0 + n * 1e-3)

        assert len(recorder._device_rows) == 1
        assert recorder._device_events_since_start == 0
        assert recorder._io_digital.written == 1_000
    finally:
        recorder.close()


def test_analog_messages_never_touch_the_device_ring(monkeypatch):
    recorder = _recorder()
    try:
        monkeypatch.setattr(SessionDataRecorder, "_payload_json", classmethod(_forbidden))

        for n in range(1_000):
            _post_analog(recorder, _analog_block(10.0 + n * 2e-3, sequence=n), 10.0 + n * 2e-3)

        assert len(recorder._device_rows) == 0
        assert recorder._device_event_overruns == 0
        assert recorder._io_digital.written == 0
    finally:
        recorder.close()


def test_io_commands_results_and_pulse_status_stay_in_device_csv(tmp_path):
    def post(recorder):
        recorder._on_device_message(
            SystemStatusMessageKind.IO_COMMAND_RESULT,
            IoCommandResult(board_address=8, command="set_power", channel="PWR1", uuid=4, outcome="ok"),
            10.1, 100.1)
        recorder._on_device_message(
            SystemStatusMessageKind.IO_PULSE_STATUS,
            IoPulseStatus(board_address=8, gpio_idx=14, channel="TTL1", uuid=5, duration_us=1_000,
                          phase="asserted"),
            10.2, 100.2)
        recorder._on_device_message(
            SystemStatusMessageKind.IO_ANALOG_STOPPED,
            IoAnalogStopped(board_address=8, reason_code=1, reason="adc_overrun", detected_by="flag"),
            10.3, 100.3)

    result, session_dir = _record(tmp_path, 1, post)

    _, rows = _csv_rows(session_dir / "streams" / "device.csv")
    assert [row["kind"] for row in rows] == ["IO_COMMAND_RESULT", "IO_PULSE_STATUS", "IO_ANALOG_STOPPED"]
    assert json.loads(rows[0]["payload_json"])["outcome"] == "ok"
    assert not (session_dir / "streams" / "io_digital.csv").exists()
    assert result["sessionComplete"] is True


# --- io_digital.csv --------------------------------------------------------------------------

def test_digital_csv_has_edges_and_restatements(tmp_path):
    def post(recorder):
        for source, perf in (
            (_digital(0b0000, 10.005, sequence=1), 10.005),
            (_digital(0b0010, 10.015, kind="observed", sequence=2, coalesced=True), 10.015),
            (_digital(0b0010, 10.025, sequence=3), 10.025),
            (_digital(0b0110, 10.035, sequence=4), 10.035),    # differs from the last state: an edge went missing
            (_digital(0b0001, 10.045, kind="observed", boot=8, sequence=1), 10.045),
        ):
            _post_digital(recorder, source, perf)

    _, session_dir = _record(tmp_path, 2, post, boundary=True, frames=FRAME_LEDGER)

    header, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert header == IO_DIGITAL_HEADER
    assert [row["state"] for row in rows] == ["0", "2", "2", "6", "1"]
    # changed is the xor with the previous state of that boot; a boot's first row has no previous one.
    assert [row["changed"] for row in rows] == ["", "2", "0", "4", ""]
    assert [row["board_timestamp_kind"] for row in rows] == ["sampled", "observed", "sampled", "sampled", "observed"]
    assert [row["coalesced"] for row in rows] == ["0", "1", "0", "0", "0"]
    assert [row["board_boot_id"] for row in rows] == ["7", "7", "7", "7", "8"]
    assert [row["board_address"] for row in rows] == ["8"] * 5
    assert float(rows[1]["offset_seconds"]) == pytest.approx(0.015)
    assert float(rows[1]["wall_time"]) == pytest.approx(100.015)
    # The frame is the first one at or after the event, found for edges only.
    assert [row["frame_id"] for row in rows] == ["", "102", "", "", "105"]
    assert rows[1]["frame_relation"] == "first_recorded_frame_at_or_after_event"
    assert float(rows[1]["event_to_frame_start_seconds"]) == pytest.approx(0.005)
    assert rows[1]["alignment_confidence"] == "board_timestamp"
    for sampled in (rows[0], rows[2], rows[3]):
        assert not any(sampled[name] for name in IO_DIGITAL_HEADER[15:]), sampled
    assert all(row["board_ni_seconds"] == "" for row in rows)  # this session has no clock chain


def test_digital_event_times_follow_the_receive_fallback(tmp_path):
    def post(recorder):
        _post_digital(recorder, _digital(1, 10.1, sequence=1), 10.1)
        _post_digital(recorder, _digital(1, 10.2, sequence=2, board_clock=False), 10.2)
        # No clock fields at all: the dispatch times stand in for the receive.
        recorder._on_device_message(DIGITAL, IoDigitalState(board_address=8, state=1), 10.3, 100.3)

    _, session_dir = _record(tmp_path, 3, post)

    _, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert float(rows[0]["event_perf_time"]) == pytest.approx(10.1)
    assert float(rows[0]["board_aligned_perf_time"]) == pytest.approx(10.1)
    assert rows[0]["event_timestamp_method"] == "board_clock_affine"
    # Without a board clock the event is when the host read it (the Source's index, in ns).
    assert float(rows[1]["event_perf_time"]) == pytest.approx(10.2 + RECEIVE_LAG)
    assert float(rows[1]["perf_time"]) == pytest.approx(10.2 + RECEIVE_LAG)
    assert rows[1]["board_aligned_perf_time"] == ""
    assert rows[1]["event_timestamp_method"] == "host_receive_perf_time"
    assert float(rows[2]["event_perf_time"]) == pytest.approx(10.3)
    assert float(rows[2]["wall_time"]) == pytest.approx(100.3)
    assert [row["board_boot_id"] for row in rows[2:]] == [""]
    assert rows[2]["board_time_us"] == ""


def test_the_state_before_the_start_gives_the_first_change_its_previous_state(tmp_path):
    def before_start(recorder):
        _post_digital(recorder, _digital(0b1000, 9.9, sequence=1), 9.9)

    def post(recorder):
        _post_digital(recorder, _digital(0b1001, 10.1, kind="observed", sequence=2), 10.1)

    _, session_dir = _record(tmp_path, 4, post, before_start=before_start)

    _, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert [(row["state"], row["changed"]) for row in rows] == [("9", "1")]


def test_digital_gap_total_reaches_board_sequence_gaps(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(SessionDataRecorder, "_write_session",
                        staticmethod(lambda **snapshot: captured.update(snapshot) or {}))
    recorder = _recorder()
    try:
        recorder.arm(_project(tmp_path, 5))
        _post_digital(recorder, _digital(0, 9.0, sequence=1, gap_total=5), 9.0)  # before the session
        recorder.commit_start(START_PERF, START_WALL)
        _post_digital(recorder, _digital(0, 10.1, sequence=20, gap_total=5), 10.1)
        _post_digital(recorder, _digital(1, 10.2, sequence=24, gap_total=8, kind="observed"), 10.2)  # 3 lost
        _post_digital(recorder, _digital(1, 10.3, sequence=2, boot=9, gap_total=0), 10.3)
        recorder.stop(11.0)
    finally:
        recorder.close()

    assert captured["board_sequence_gaps"] == [{"bootId": 7, "missing": 3}, {"bootId": 9, "missing": 0}]


def test_analog_frames_count_toward_board_sequence_gaps(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(SessionDataRecorder, "_write_session",
                        staticmethod(lambda **snapshot: captured.update(snapshot) or {}))
    recorder = _recorder()
    try:
        recorder.arm(_project(tmp_path, 6))
        recorder.commit_start(START_PERF, START_WALL)
        _post_digital(recorder, _digital(0, 10.1, sequence=20, gap_total=5), 10.1)
        _post_analog(recorder, _analog_block(10.2, sequence=24, gap_total=7), 10.2)  # 2 lost, shown on a block
        recorder.stop(11.0)
    finally:
        recorder.close()

    assert captured["board_sequence_gaps"] == [{"bootId": 7, "missing": 2}]
    assert captured["io_digital_columns"]["perf_time"].size == 1  # the block is not a digital row


# --- The ring --------------------------------------------------------------------------------

def test_digital_ring_rolling_is_reported_as_retention(tmp_path):
    def post(recorder):
        for n in range(15):
            _post_digital(recorder, _digital(n, 10.1 + n * 0.01, sequence=n + 1), 10.1 + n * 0.01)

    result, session_dir = _record(tmp_path, 7, post, recorder_kwargs=dict(io_digital_capacity=10))

    assert result["retentionLimited"] == [{
        "source": "io_digital",
        "stream": "io_digital.csv",
        "dropped": 5,
        "reason": "session outlived the IO module digital ring",
    }]
    assert result["sessionComplete"] is True
    assert result["incompleteReasons"] == ()
    alignment = _alignment(session_dir)
    assert alignment["retentionLimited"][0]["dropped"] == 5
    assert alignment["sessionComplete"] is True
    _, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert [row["state"] for row in rows] == [str(n) for n in range(5, 15)]  # the newest were kept


def test_reads_at_the_start_that_arrive_before_it_is_committed_are_counted_for_retention(tmp_path):
    # The session starts at perf 10.0; its first reads come in before commit_start is called.
    def before_start(recorder):
        _post_digital(recorder, _digital(1, 9.9, sequence=1), 9.9)  # before the start: not the session's
        for n in range(3):
            _post_digital(recorder, _digital(2 + n, 10.0 + n * 0.01, sequence=2 + n), 10.0 + n * 0.01)

    def post(recorder):
        assert recorder._io_digital_samples_since_start == 3
        for n in range(4):
            _post_digital(recorder, _digital(10 + n, 10.1 + n * 0.01, sequence=5 + n), 10.1 + n * 0.01)

    result, session_dir = _record(
        tmp_path, 9, post, before_start=before_start, recorder_kwargs=dict(io_digital_capacity=4),
    )

    # Seven reads inside the session, a ring of four: the three oldest are gone.
    assert [(item["stream"], item["dropped"]) for item in result["retentionLimited"]] == [("io_digital.csv", 3)]
    _, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert [row["state"] for row in rows] == ["10", "11", "12", "13"]


def test_the_first_retained_read_of_a_wrapped_ring_has_no_change(tmp_path):
    # Its predecessor is gone: it is not compared with a state the ring no longer holds.
    def post(recorder):
        for n in range(5):
            _post_digital(recorder, _digital((1 << (n + 1)) - 1, 10.1 + n * 0.01, sequence=n + 1), 10.1 + n * 0.01)

    _, session_dir = _record(tmp_path, 10, post, recorder_kwargs=dict(io_digital_capacity=3))

    _, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert [row["state"] for row in rows] == ["7", "15", "31"]
    assert [row["changed"] for row in rows] == ["", "8", "16"]


def test_io_digital_rows_are_converted_to_python_a_chunk_at_a_time():
    # Every column as a Python list at once is a Python object for each of about 33 million values at the
    # 3,000,000-row cap, which is about 1 GB on the Stop path.
    converted = []

    class _Counted(np.ndarray):
        def tolist(self):
            converted.append(len(self))
            return super().tolist()

    count = 70_000
    columns = {name: np.zeros(count, dtype=dtype) for name, dtype in _IO_DIGITAL_FIELDS}
    columns["perf_time"] = 10.0 + np.arange(count) * 1e-4
    columns["state"] = np.arange(count)
    columns["kind_code"] = np.full(count, _BOARD_TIMESTAMP_KINDS.index("sampled"), dtype=np.int8)
    columns["board_aligned_perf_time"] = np.full(count, -1.0)
    columns["board_boot_id"] = np.full(count, -1)
    columns["changed"] = np.full(count, -1)
    columns["board_ni_seconds"] = np.full(count, np.nan)
    columns = {name: column.view(_Counted) for name, column in columns.items()}

    rows = list(SessionDataRecorder._io_digital_rows(
        columns, start_perf=START_PERF, start_wall=START_WALL, frame_timeline={"status": "unavailable"},
        chain_frame_confidence="writer_timestamp",
    ))

    assert [row[4] for row in rows] == list(range(count))  # the state: every row once, in order
    assert 0 < max(converted) <= 65_536
    assert sum(converted) == count * (len(_IO_DIGITAL_FIELDS) + 2)


def test_the_device_ring_is_twice_as_long_only_for_a_session_with_an_io_module():
    recorder = _recorder()
    try:
        assert recorder._device_rows.maxlen == recorder._device_event_capacity == 100_000
        recorder._device_rows.append("kept")
        recorder._size_device_ring(io_session=True)
        assert recorder._device_rows.maxlen == recorder._device_event_capacity == 200_000
        recorder._size_device_ring(io_session=False)
        assert recorder._device_rows.maxlen == recorder._device_event_capacity == 100_000
        assert list(recorder._device_rows) == ["kept"]
        assert recorder._io_digital.capacity == 3_000_000
        assert recorder._pressure.capacity == 3_000_000
    finally:
        recorder.close()


def test_the_ring_is_cleared_when_a_session_is_armed(tmp_path):
    recorder = _recorder()
    try:
        _post_digital(recorder, _digital(1, 9.0), 9.0)
        assert recorder._io_digital.written == 1

        recorder.arm(_project(tmp_path, 8))

        assert recorder._io_digital.written == 0
        assert recorder._io_digital_samples_since_start == 0
    finally:
        recorder.close()


def test_the_ring_can_hold_any_field_set_and_the_pressure_one_is_the_default():
    pressure = _PressureRing(4)
    digital = _PressureRing(3, fields=_IO_DIGITAL_FIELDS)

    for n in range(5):
        digital.append((float(n), 0.0, 8, n, 5, 0, float(n), -1.0, 7, n, n))

    assert set(pressure.snapshot()) == {name for name, _ in _PRESSURE_FIELDS}
    assert pressure.snapshot()["counts"].size == 0
    columns = digital.snapshot()
    assert list(columns) == [name for name, _ in _IO_DIGITAL_FIELDS]
    assert list(columns["state"]) == [2, 3, 4]
    assert digital.written == 5 and digital.capacity == 3


def test_the_digital_fields_are_the_ones_the_plan_names():
    assert [name for name, _ in _IO_DIGITAL_FIELDS] == [
        "perf_time", "wall_time", "board_address", "state", "kind_code", "coalesced",
        "event_perf_time", "board_aligned_perf_time", "board_boot_id", "board_sequence",
        "board_time_us",
    ]


def test_kind_codes_are_the_wires_timestamp_kinds():
    assert _BOARD_TIMESTAMP_KINDS == tuple(kind.name.lower() for kind in JerryCANTimestampKind)
    assert [int(kind) for kind in JerryCANTimestampKind] == list(range(len(_BOARD_TIMESTAMP_KINDS)))


# --- A session with no IO module -------------------------------------------------------------

def test_pellet_only_session_writes_no_io_files(tmp_path):
    def post(recorder):
        recorder._on_device_message(
            SystemStatusMessageKind.TONE_STATUS, SimpleNamespace(event_perf_time=10.1), 10.1, 100.1)
        recorder._on_device_message(
            SystemStatusMessageKind.PRESSURE_READING,
            SimpleNamespace(instance=0, pressure=2048, event_perf_time=10.2, board_sequence=3,
                            board_time_us=5, board_aligned_perf_time=10.2),
            10.2, 100.2)

    result, session_dir = _record(tmp_path, 9, post)

    streams = session_dir / "streams"
    assert not (streams / "io_digital.csv").exists()
    assert not (streams / "io_analog.h5").exists()
    alignment = _alignment(session_dir)
    assert "ioModule" not in alignment
    assert "io_digital" not in alignment["streams"]
    assert alignment["retentionLimited"] == []
    assert not any("io_" in source.get("id", "") for source in result["enabledSources"])
    device_header, device_rows = _csv_rows(streams / "device.csv")
    pressure_header, pressure_rows = _csv_rows(streams / "pressure.csv")
    # The files are what they were before there were IO modules: no column of theirs, and schema 4.
    assert device_header == DEVICE_HEADER
    assert pressure_header == PRESSURE_HEADER
    assert alignment["schemaVersion"] == 4
    assert [row["kind"] for row in device_rows] == ["TONE_STATUS"]
    assert len(pressure_rows) == 1


# --- alignment.json --------------------------------------------------------------------------

def test_alignment_json_records_the_channel_map(tmp_path):
    project = _project(tmp_path, 10)

    SessionDataRecorder._write_session(
        project, START_PERF, START_WALL, 11.0, (), (), (), (),
        io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
    )

    session_dir = Path(project.get_session_path().location)
    alignment = _alignment(session_dir)
    channel_map = alignment["ioModule"]["channelMap"]
    assert channel_map["name"] == "nucleo-h1"
    assert channel_map["ttl"]["TTL1"] == 14
    assert channel_map["di"]["DI1"] == 2
    assert channel_map["power"]["PWR1"] == 0
    assert channel_map["analog"]["AI1"] == 0
    assert alignment["schemaVersion"] == 5
    # An IO session with nothing digital in it still has the file, so an empty stream is told from a missing one.
    header, rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert header == IO_DIGITAL_HEADER and rows == []
    assert alignment["streams"]["io_digital"]["sampleCount"] == 0


def test_the_stream_is_registered_in_the_alignment_when_there_are_rows(tmp_path):
    def post(recorder):
        _post_digital(recorder, _digital(1, 10.5, kind="observed"), 10.5)
        _post_digital(recorder, _digital(1, 10.7), 10.7)

    _, session_dir = _record(tmp_path, 11, post)

    entry = _alignment(session_dir)["streams"]["io_digital"]
    assert entry["path"] == "io_digital.csv"
    assert entry["sampleCount"] == 2
    assert entry["firstOffsetSeconds"] == pytest.approx(0.5)
    assert entry["lastOffsetSeconds"] == pytest.approx(0.7)


def test_rows_outside_the_window_are_clipped_and_the_rest_are_in_time_order(tmp_path):
    columns = {name: np.zeros(0, dtype=dtype) for name, dtype in _IO_DIGITAL_FIELDS}
    rows = (  # arrival order; module 9's clock puts its row a little before module 8's
        (9.9, 99.9, 8, 1, 5, 0, 9.9, 9.9, 7, 1, 1),
        (10.2, 100.2, 8, 3, 5, 0, 10.2, 10.2, 7, 2, 2),
        (10.19, 100.19, 9, 5, 1, 0, 10.19, 10.19, 3, 1, 1),
        (11.1, 101.1, 8, 7, 5, 0, 11.1, 11.1, 7, 3, 3),
    )
    for index, (name, dtype) in enumerate(_IO_DIGITAL_FIELDS):
        columns[name] = np.array([row[index] for row in rows], dtype=dtype)
    project = _project(tmp_path, 12)

    SessionDataRecorder._write_session(
        project, START_PERF, START_WALL, 11.0, (), (), (), (), io_digital_columns=columns,
    )

    _, written = _csv_rows(Path(project.get_session_path().location) / "streams" / "io_digital.csv")
    assert [(row["board_address"], row["state"]) for row in written] == [("9", "5"), ("8", "3")]
    # Each module's previous state is its own, however the rows interleave.
    assert [row["changed"] for row in written] == ["", "2"]


# --- The channel map, from the hardware model ------------------------------------------------

def _channel_map_given_to_the_writer(tmp_path, monkeypatch, hardware_model):
    captured = {}
    monkeypatch.setattr(SessionDataRecorder, "_write_session",
                        staticmethod(lambda **snapshot: captured.update(snapshot) or {}))
    recorder = _recorder(hardware_model=hardware_model)
    try:
        recorder.arm(_project(tmp_path, 13))
        recorder.commit_start(START_PERF, START_WALL)
        recorder.stop(11.0)
    finally:
        recorder.close()
    return captured["io_channel_map"]


@pytest.mark.parametrize("model_class", [_HardwareWithIo, _HardwareWithIoAttribute])
def test_the_recorder_takes_the_channel_map_from_the_hardware_model(tmp_path, monkeypatch, model_class):
    record = _channel_map_given_to_the_writer(tmp_path, monkeypatch, model_class(NUCLEO_H1_CHANNEL_MAP))

    assert record == NUCLEO_H1_CHANNEL_MAP.as_record()


@pytest.mark.parametrize("hardware_model", [
    None,
    _EventSource("device_event"),                      # an Events-based model with no such attribute
    _HardwareWithIo(None),                             # a model with no IO bank
    _HardwareWithIoAttribute(None),
])
def test_a_pellet_only_session_has_no_channel_map(tmp_path, monkeypatch, hardware_model):
    assert _channel_map_given_to_the_writer(tmp_path, monkeypatch, hardware_model) is None


def test_a_hardware_model_that_cannot_answer_costs_the_session_only_the_map(tmp_path, monkeypatch, caplog):
    class Broken(_HardwareWithIo):
        @property
        def io_channel_map(self):
            raise RuntimeError("the bank is gone")

    with caplog.at_level("ERROR"):
        record = _channel_map_given_to_the_writer(tmp_path, monkeypatch, Broken(None))

    assert record is None
    assert "channel map" in caplog.text


def test_a_channel_map_given_at_arm_survives_a_model_that_has_gone_by_the_stop(tmp_path, monkeypatch):
    hardware = _HardwareWithIo(NUCLEO_H1_CHANNEL_MAP)
    captured = {}
    monkeypatch.setattr(SessionDataRecorder, "_write_session",
                        staticmethod(lambda **snapshot: captured.update(snapshot) or {}))
    recorder = _recorder(hardware_model=hardware)
    try:
        recorder.arm(_project(tmp_path, 14))
        recorder.commit_start(START_PERF, START_WALL)
        hardware._channel_map = None  # the connection closed
        recorder.stop(11.0)
    finally:
        recorder.close()

    assert captured["io_channel_map"] == NUCLEO_H1_CHANNEL_MAP.as_record()


# --- io_analog.h5, the analog stream -----------------------------------------------------------

class _HardwareWithAnalog(_HardwareWithIo):
    """A model with an IO bank, and the analog settings its configuration gave it. ``analog_stops`` is
    what the modules' analog monitors hold, by address: ``{}`` once the bank is forgotten."""

    def __init__(self, channel_map=NUCLEO_H1_CHANNEL_MAP, *, divider_ratio=1.0, modes=(), analog_stops=None):
        super().__init__(channel_map)
        self.io_module_analog_divider_ratio = divider_ratio
        self.io_module_analog_modes = modes
        self.analog_stops = {} if analog_stops is None else analog_stops

    def io_analog_stops(self):
        return dict(self.analog_stops)


def _monitor_after(*frames):
    """A module's real analog monitor, told ``frames`` in order: ("block", boot, board_us),
    ("flag", boot, board_us, reason_code, reason) or ("other", boot, board_us)."""
    monitor = AnalogStreamMonitor()
    for kind, *args in frames:
        {"block": monitor.on_block, "flag": monitor.on_stopped_flag, "other": monitor.on_other_frame}[kind](*args)
    return monitor


def _io_hardware(**settings):
    return {"hardware_model": _HardwareWithAnalog(**settings)}


def _io_block(perf, *, address=8, instance=0, boot=7, sequence=0, channel_count=8, scan_count=2):
    """An ANALOG_BLOCK whose first scan was at `perf`, read RECEIVE_LAG later."""
    block = IoAnalogBlock(board_address=address, instance=instance, channel_count=channel_count,
                          scan_count=scan_count, scan_period_us=1_000,
                          samples=tuple(range(channel_count * scan_count)))
    block.index = round((perf + RECEIVE_LAG) * 1e9)
    block.event_perf_time = perf
    block.board_boot_id = boot
    block.board_sequence = sequence
    block.board_time_us = sequence * 2_000
    block.board_timestamp_kind = "sampled"
    return block


def _stopped(*, address=8, boot=7, board_us=4_000, reason="adc_overrun", reason_code=1, detected_by="flag"):
    source = IoAnalogStopped(board_address=address, reason_code=reason_code, reason=reason,
                             detected_by=detected_by)
    source.board_boot_id = boot
    source.board_time_us = board_us
    return source


def _post_stopped(recorder, source, perf):
    recorder._on_device_message(ANALOG_STOPPED, source, perf + DISPATCH_LAG, perf + 90.0 + DISPATCH_LAG)


def _analog_h5(session_dir):
    return h5py.File(session_dir / "streams" / "io_analog.h5", "r")


def _capture_path(recorder, project):
    return (Path(project.get_session_path().location) / ".staging" / recorder._metadata_generation_id
            / "streams" / "io_analog_capture.h5")


def _wait_for(path):
    deadline = time.monotonic() + 10
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists(), "the analog writer never created its capture"


def _spy_on_the_writer(monkeypatch):
    """What `_write_session` is called with, while it still does its work."""
    captured = {}
    real = SessionDataRecorder._write_session

    def spy(**snapshot):
        captured.update(snapshot)
        return real(**snapshot)

    monkeypatch.setattr(SessionDataRecorder, "_write_session", staticmethod(spy))
    return captured


def test_blocks_reach_the_file_in_the_session_window_and_leave_the_device_ring_alone(tmp_path):
    def before_start(recorder):
        _post_analog(recorder, _io_block(9.0, sequence=0), 9.0)    # before the start: cut

    def post(recorder):
        for sequence, perf in ((1, 10.5), (2, 10.502), (3, 10.504)):
            _post_analog(recorder, _io_block(perf, sequence=sequence), perf)
        _post_analog(recorder, _io_block(11.5, sequence=4), 11.5)  # after the end: cut

    result, session_dir = _record(
        tmp_path, 20, post, before_start=before_start, recorder_kwargs=_io_hardware())

    assert result["sessionComplete"] is True
    with _analog_h5(session_dir) as published:
        group = published["board_8/instance_0"]
        assert group["board_sequence"][:].tolist() == [1, 2, 3]
        assert group["event_perf_time"][:] == pytest.approx([10.5, 10.502, 10.504])
        assert group["samples"].shape == (3, 16)
        assert list(group.attrs["channel_names"]) == list(NUCLEO_H1_CHANNEL_MAP.analog_names)
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    assert not any(row["kind"] == "IO_ANALOG_BLOCK" for row in device_rows)
    # The capture is gone once the file is published.
    assert not (session_dir / ".staging").exists()


def test_two_io_modules_give_two_groups_in_one_file(tmp_path):
    def post(recorder):
        for sequence in range(3):
            perf = 10.5 + sequence * 0.002
            _post_analog(recorder, _io_block(perf, address=8, boot=7, sequence=sequence), perf)
            _post_analog(recorder, _io_block(perf, address=9, boot=3, sequence=sequence + 10), perf)

    _, session_dir = _record(tmp_path, 21, post, recorder_kwargs=_io_hardware())

    with _analog_h5(session_dir) as published:
        assert sorted(published) == ["board_8", "board_9"]
        assert published["board_8/instance_0/board_boot_id"][:].tolist() == [7, 7, 7]
        assert published["board_9/instance_0/board_boot_id"][:].tolist() == [3, 3, 3]
        assert published["board_9/instance_0/board_sequence"][:].tolist() == [10, 11, 12]


def test_a_pellet_only_session_starts_no_analog_writer_and_writes_no_file(tmp_path):
    seen = {}

    def post(recorder):
        _post_analog(recorder, _io_block(10.5), 10.5)   # no module on the bus: nothing keeps it
        seen["spool"] = recorder._io_analog_spool

    result, session_dir = _record(tmp_path, 22, post)

    assert seen["spool"] is None  # so no writer thread was started
    assert not (session_dir / "streams" / "io_analog.h5").exists()
    assert result["sessionComplete"] is True


def test_an_io_session_in_which_nothing_streamed_still_has_an_empty_analog_file(tmp_path):
    result, session_dir = _record(tmp_path, 23, lambda recorder: None, recorder_kwargs=_io_hardware())

    with _analog_h5(session_dir) as published:
        assert list(published) == []
    assert result["sessionComplete"] is True


def test_stopped_flag_frame_is_not_a_block(tmp_path):
    seen = {}

    def post(recorder):
        _post_analog(recorder, _io_block(10.5, sequence=1), 10.5)
        _post_stopped(recorder, _stopped(board_us=4_000), 10.6)
        seen["stops"] = [dict(stop) for stop in recorder._io_analog_stops]

    _, session_dir = _record(tmp_path, 24, post, recorder_kwargs=_io_hardware())

    # It goes to the stop list with what the board said, and keeps its row in device.csv.
    assert seen["stops"] == [{
        "board_address": 8, "board_boot_id": 7, "board_time_us": 4_000, "reason": "adc_overrun",
        "reason_code": 1, "detected_by": "flag", "perf_time": pytest.approx(10.6 + DISPATCH_LAG),
        "resumed_board_us": None,
    }]
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    assert [row["kind"] for row in device_rows] == ["IO_ANALOG_STOPPED"]
    assert json.loads(device_rows[0]["payload_json"])["reason"] == "adc_overrun"
    with _analog_h5(session_dir) as published:
        assert published["board_8/instance_0/samples"].shape == (1, 16)    # the block, not the stop


def test_the_monitor_says_which_stops_found_by_silence_were_gaps(tmp_path, monkeypatch):
    captured = _spy_on_the_writer(monkeypatch)
    # Module 8 boot 7: silence, then its blocks come again.
    eight = _monitor_after(("block", 7, 2_000), ("other", 7, 300_000), ("block", 7, 800_000))
    # Module 9 boot 3: the board said so, and a block after it does not undo that.
    nine = _monitor_after(("block", 3, 0), ("flag", 3, 500, 1, "adc_overrun"), ("block", 3, 1_000))
    # Module 10 boot 5: silence, but the next block is of the boot after.
    ten = _monitor_after(("other", 5, 0), ("other", 5, 250_000), ("block", 6, 2_000))
    hardware = _HardwareWithAnalog(analog_stops={8: eight.stops, 9: nine.stops, 10: ten.stops})

    def post(recorder):
        _post_stopped(recorder, _stopped(address=8, boot=7, board_us=300_000, reason="unknown",
                                         reason_code=0, detected_by="silence"), 10.5)
        _post_stopped(recorder, _stopped(address=9, boot=3, board_us=500, detected_by="flag"), 10.51)
        _post_stopped(recorder, _stopped(address=10, boot=5, board_us=250_000, reason="never_started",
                                         reason_code=0, detected_by="silence"), 10.52)
        _post_analog(recorder, _io_block(10.6, address=10, boot=6, sequence=1), 10.6)
        _post_analog(recorder, _io_block(10.7, address=9, boot=3, sequence=2), 10.7)
        _post_analog(recorder, _io_block(10.8, address=8, boot=7, sequence=400), 10.8)

    _record(tmp_path, 25, post, recorder_kwargs={"hardware_model": hardware})

    stops = {stop["board_address"]: stop for stop in captured["io_analog_stops"]}
    assert stops[8]["resumed_board_us"] == 800_000
    assert stops[9]["resumed_board_us"] is None
    assert stops[10]["resumed_board_us"] is None
    assert stops[8]["detected_by"] == "silence" and stops[8]["reason"] == "unknown"


@pytest.mark.parametrize("frames, messages", [
    pytest.param(
        # The blocks came back 500 ms after the silence, and the stop's message was behind the first of them.
        (("block", 7, 2_000), ("other", 7, 302_000), ("block", 7, 800_000)),
        (("block", 400), ("stop", 302_000), ("block", 401)),
        id="the_stop_message_is_delayed_past_the_first_resuming_block"),
    pytest.param(
        # The stop and the block that showed it a gap were within one supervisor tick: the message is last.
        (("block", 7, 2_000), ("other", 7, 302_000), ("block", 7, 304_000)),
        (("block", 152), ("stop", 302_000)),
        id="a_stop_then_a_resume_inside_one_tick"),
])
def test_a_resumed_stop_is_the_monitors_however_late_its_message_comes(tmp_path, monkeypatch, frames, messages):
    captured = _spy_on_the_writer(monkeypatch)
    monitor = _monitor_after(*frames)
    (held,) = monitor.stops
    assert held.resumed_board_us == frames[-1][2]

    def post(recorder):
        for index, (kind, value) in enumerate(messages):
            perf = 10.5 + index * 0.01
            if kind == "block":
                _post_analog(recorder, _io_block(perf, boot=7, sequence=value), perf)
            else:
                _post_stopped(recorder, _stopped(boot=7, board_us=value, reason="unknown", reason_code=0,
                                                 detected_by="silence"), perf)

    _record(tmp_path, 25, post, recorder_kwargs={"hardware_model": _HardwareWithAnalog(analog_stops={8: monitor.stops})})

    assert [stop["resumed_board_us"] for stop in captured["io_analog_stops"]] == [held.resumed_board_us]


def test_a_stop_is_matched_to_the_monitor_of_its_own_module(tmp_path, monkeypatch):
    captured = _spy_on_the_writer(monkeypatch)
    # Two modules whose stops have the same boot id and board time; only module 9's stream came back.
    eight = _monitor_after(("block", 7, 2_000), ("other", 7, 302_000))
    nine = _monitor_after(("block", 7, 2_000), ("other", 7, 302_000), ("block", 7, 400_000))

    def post(recorder):
        for address in (8, 9):
            _post_stopped(recorder, _stopped(address=address, boot=7, board_us=302_000, reason="unknown",
                                             reason_code=0, detected_by="silence"), 10.5)

    _record(tmp_path, 25, post,
            recorder_kwargs={"hardware_model": _HardwareWithAnalog(analog_stops={8: eight.stops, 9: nine.stops})})

    assert {stop["board_address"]: stop["resumed_board_us"] for stop in captured["io_analog_stops"]} == {
        8: None, 9: 400_000}


@pytest.mark.parametrize("hardware", [
    pytest.param(_HardwareWithAnalog(analog_stops={}), id="the_bank_is_forgotten"),
    pytest.param(_HardwareWithIo(NUCLEO_H1_CHANNEL_MAP), id="the_model_does_not_say"),
])
def test_a_stop_the_model_cannot_vouch_for_is_reported_as_a_stop(tmp_path, monkeypatch, hardware):
    # A stop reported wrongly as lasting is the safe error.
    captured = _spy_on_the_writer(monkeypatch)

    def post(recorder):
        _post_stopped(recorder, _stopped(boot=7, board_us=302_000, reason="unknown", reason_code=0,
                                         detected_by="silence"), 10.5)
        _post_analog(recorder, _io_block(10.8, boot=7, sequence=400), 10.8)

    _record(tmp_path, 25, post, recorder_kwargs={"hardware_model": hardware})

    assert [stop["resumed_board_us"] for stop in captured["io_analog_stops"]] == [None]


def test_a_model_that_cannot_list_the_stops_costs_the_session_only_their_resumption(tmp_path, monkeypatch, caplog):
    class Broken(_HardwareWithAnalog):
        def io_analog_stops(self):
            raise RuntimeError("the bank is gone")

    captured = _spy_on_the_writer(monkeypatch)

    def post(recorder):
        _post_stopped(recorder, _stopped(boot=7, board_us=302_000, detected_by="silence"), 10.5)

    with caplog.at_level("ERROR"):
        result, _ = _record(tmp_path, 25, post, recorder_kwargs={"hardware_model": Broken()})

    assert [stop["resumed_board_us"] for stop in captured["io_analog_stops"]] == [None]
    assert "analog stops" in caplog.text
    assert result is not None


def test_a_stop_without_a_boot_or_a_board_time_is_kept(tmp_path):
    seen = {}

    def post(recorder):
        _post_stopped(recorder, IoAnalogStopped(board_address=8, reason_code=0, reason="unknown",
                                                detected_by="silence"), 10.5)
        _post_analog(recorder, _io_block(10.6, sequence=1), 10.6)
        seen["stops"] = [dict(stop) for stop in recorder._io_analog_stops]

    _record(tmp_path, 26, post, recorder_kwargs=_io_hardware())

    assert len(seen["stops"]) == 1
    assert seen["stops"][0]["board_boot_id"] is None and seen["stops"][0]["board_time_us"] is None
    assert seen["stops"][0]["resumed_board_us"] is None


def test_the_stop_list_and_the_analog_settings_are_in_the_snapshot(tmp_path, monkeypatch):
    captured = _spy_on_the_writer(monkeypatch)

    def post(recorder):
        _post_analog(recorder, _io_block(10.5, sequence=1), 10.5)
        _post_stopped(recorder, _stopped(), 10.6)

    _, session_dir = _record(
        tmp_path, 27, post, recorder_kwargs=_io_hardware(divider_ratio=0.5952, modes=("volts", "fsr")))

    assert [(stop["board_address"], stop["reason"]) for stop in captured["io_analog_stops"]] == [
        (8, "adc_overrun")]
    assert captured["io_analog_divider_ratio"] == 0.5952
    assert captured["io_analog_modes"] == ("volts", "fsr")
    snapshot = captured["io_analog_snapshot"]
    assert isinstance(snapshot, IoAnalogSnapshot)
    assert snapshot.block_count == 1 and snapshot.error == ""
    assert snapshot.path == (session_dir / ".staging" / captured["metadata_generation_id"] / "streams"
                             / "io_analog_capture.h5")
    with _analog_h5(session_dir) as published:
        attrs = published["board_8/instance_0"].attrs
        assert attrs["divider_ratio"] == 0.5952
        assert list(attrs["modes"]) == ["volts", "fsr"] + ["volts"] * 6


def test_the_analog_settings_default_to_a_ratio_of_one_and_volts_throughout(tmp_path, monkeypatch):
    class Bare(_HardwareWithIo):
        """An IO bank, and a model that does not know the analog settings."""

    captured = _spy_on_the_writer(monkeypatch)

    def post(recorder):
        _post_analog(recorder, _io_block(10.5, sequence=1), 10.5)

    _, session_dir = _record(tmp_path, 28, post, recorder_kwargs={"hardware_model": Bare(NUCLEO_H1_CHANNEL_MAP)})

    assert captured["io_analog_divider_ratio"] == 1.0
    assert captured["io_analog_modes"] == ()
    with _analog_h5(session_dir) as published:
        attrs = published["board_8/instance_0"].attrs
        assert attrs["divider_ratio"] == 1.0
        assert list(attrs["modes"]) == ["volts"] * 8


def test_a_model_that_cannot_give_the_analog_settings_costs_the_session_only_the_settings(
        tmp_path, monkeypatch, caplog):
    class Broken(_HardwareWithAnalog):
        @property
        def io_module_analog_divider_ratio(self):
            raise RuntimeError("the configuration is gone")

        @io_module_analog_divider_ratio.setter
        def io_module_analog_divider_ratio(self, value):
            pass

    captured = _spy_on_the_writer(monkeypatch)

    def post(recorder):
        _post_analog(recorder, _io_block(10.5, sequence=1), 10.5)

    with caplog.at_level("ERROR"):
        result, _ = _record(tmp_path, 29, post, recorder_kwargs={"hardware_model": Broken()})

    assert captured["io_analog_divider_ratio"] == 1.0
    assert result["sessionComplete"] is True
    assert "analog" in caplog.text


def test_failed_spool_fails_the_source_not_the_session_write(tmp_path, monkeypatch, caplog):
    captured = _spy_on_the_writer(monkeypatch)

    def failing_write(self, batch):
        raise OSError("disk full")

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", failing_write)

    def post(recorder):
        for sequence in range(20):
            _post_analog(recorder, _io_block(10.5 + sequence * 0.002, sequence=sequence), 10.5)

    with caplog.at_level("ERROR"):
        result, session_dir = _record(tmp_path, 30, post, recorder_kwargs=_io_hardware())

    # The session is finalized: what failed is the analog file, and the snapshot says why.
    assert result is not None
    streams = session_dir / "streams"
    for name in ("device.csv", "pressure.csv", "alignment.json", "stream_manifest.json"):
        assert (streams / name).is_file(), name
    assert not (streams / "io_analog.h5").exists()
    assert "disk full" in captured["io_analog_snapshot"].error
    assert "disk full" in caplog.text and "io_analog" in caplog.text


def test_a_stalled_disk_holds_neither_the_recorders_lock_nor_the_reader(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = IoAnalogSpool._write_batch

    def stalled(self, batch):
        entered.set()
        release.wait(30)
        original(self, batch)

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", stalled)
    project = _project(tmp_path, 31)
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(project)
        recorder.commit_start(START_PERF, START_WALL)
        spool = recorder._io_analog_spool
        _post_analog(recorder, _io_block(10.5, sequence=0), 10.5)
        assert entered.wait(10), "the writer never reached the disk"

        # The writer is stuck in its write. The recorder's lock is free, and the reader is not slowed.
        assert recorder._lock.acquire(blocking=False)
        recorder._lock.release()
        blocks = [_io_block(10.5 + n * 0.0002, sequence=n) for n in range(1, 2_001)]
        # On a thread, so that a reader that waits for the writer fails the test instead of hanging it.
        reader = threading.Thread(
            target=lambda: [_post_analog(recorder, block, block.event_perf_time) for block in blocks],
            daemon=True)
        reader.start()
        reader.join(10)
        assert not reader.is_alive(), "the CAN reader waited for the stalled writer"
        release.set()
        result = recorder.stop(11.0)
    finally:
        release.set()
        recorder.close()
        spool._thread.join(10)  # released, and finished before the next test starts

    assert result["sessionComplete"] is True
    with _analog_h5(Path(project.get_session_path().location)) as published:
        assert published["board_8/instance_0/samples"].shape[0] == 1 + 2_000


def test_aborting_removes_the_capture_and_ends_the_writer(tmp_path):
    project = _project(tmp_path, 32)
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(project)
        recorder.commit_start(START_PERF, START_WALL)
        for sequence in range(10):
            _post_analog(recorder, _io_block(10.5 + sequence * 0.002, sequence=sequence), 10.5)
        capture = _capture_path(recorder, project)
        _wait_for(capture)
        spool = recorder._io_analog_spool

        recorder.abort()

        assert not capture.exists()
        assert recorder._io_analog_spool is None
        assert not spool._thread.is_alive()
    finally:
        recorder.close()


def test_a_session_stopped_before_it_started_discards_the_capture(tmp_path):
    project = _project(tmp_path, 33)
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(project)
        _post_analog(recorder, _io_block(9.0, sequence=0), 9.0)
        capture = _capture_path(recorder, project)
        _wait_for(capture)
        spool = recorder._io_analog_spool

        result = recorder.stop(11.0)

        assert result is None
        assert not capture.exists()
        assert recorder._io_analog_spool is None
        assert not spool._thread.is_alive()
    finally:
        recorder.close()


def test_each_session_gets_its_own_stop_list(tmp_path):
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(_project(tmp_path, 35))
        _post_stopped(recorder, _stopped(), 10.5)
        assert len(recorder._io_analog_stops) == 1
        recorder.abort()
        recorder.arm(_project(tmp_path, 36))
        assert recorder._io_analog_stops == []
    finally:
        recorder.close()


def _recorder_whose_finalization_fails(tmp_path, monkeypatch, session):
    """An IO session stopped while the writer fails: the snapshot is retained, with 3 blocks in its capture."""
    state = {"fail": True}
    real = SessionDataRecorder._write_session

    def flaky(**snapshot):
        if state["fail"]:
            raise OSError("disk full")
        return real(**snapshot)

    monkeypatch.setattr(SessionDataRecorder, "_write_session", staticmethod(flaky))
    project = _project(tmp_path, session)
    recorder = _recorder(**_io_hardware())
    recorder.arm(project)
    recorder.commit_start(START_PERF, START_WALL)
    for sequence in range(3):
        _post_analog(recorder, _io_block(10.5 + sequence * 0.002, sequence=sequence), 10.5)
    spool = recorder._io_analog_spool
    with pytest.raises(RuntimeError, match="finalization failed"):
        recorder.stop(11.0)
    return recorder, project, state, _capture_path(recorder, project), spool


def test_a_failed_finalization_keeps_the_analog_capture_and_the_retry_publishes_from_it(tmp_path, monkeypatch):
    recorder, project, state, capture, spool = _recorder_whose_finalization_fails(tmp_path, monkeypatch, 37)
    try:
        assert capture.is_file()
        assert not spool._thread.is_alive()

        state["fail"] = False
        result = recorder.retry_pending_finalization()

        assert result["sessionComplete"] is True
        assert not capture.exists()
        with _analog_h5(Path(project.get_session_path().location)) as published:
            assert published["board_8/instance_0/board_sequence"][:].tolist() == [0, 1, 2]
    finally:
        recorder.close()


def test_aborting_a_failed_finalization_keeps_its_analog_capture(tmp_path, monkeypatch):
    # As the NI spool is kept: an abort as the app closes must not delete the session's only copy.
    recorder, _, _, capture, _ = _recorder_whose_finalization_fails(tmp_path, monkeypatch, 38)
    try:
        assert capture.is_file()

        recorder.abort()

        assert capture.is_file()
    finally:
        recorder.close()


def test_a_stop_between_sessions_is_not_kept(tmp_path):
    recorder = _recorder(**_io_hardware())
    try:
        for _ in range(5):
            _post_stopped(recorder, _stopped(), 10.5)    # nothing is armed

        assert recorder._io_analog_stops == []
    finally:
        recorder.close()


def test_a_session_with_no_model_has_the_default_analog_settings(tmp_path, monkeypatch):
    captured = _spy_on_the_writer(monkeypatch)

    _record(tmp_path, 39, lambda recorder: None)

    assert captured["io_analog_divider_ratio"] == 1.0
    assert captured["io_analog_modes"] == ()
    assert captured["io_analog_snapshot"] is None
    assert captured["io_analog_stops"] == ()


def test_a_session_that_knows_its_channel_map_but_has_no_spool_still_has_an_empty_analog_file(tmp_path):
    project = _project(tmp_path, 40)

    SessionDataRecorder._write_session(
        project, START_PERF, START_WALL, 11.0, (), (), (), (),
        io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
    )

    with _analog_h5(Path(project.get_session_path().location)) as published:
        assert list(published) == []


# --- The streams in the manifest, and what makes a session incomplete --------------------------

#: The sources the app builds for a session with IO modules (_build_session_source_manifest).
IO_SOURCES = (
    {"id": "io_module.digital", "kind": "io_digital_events", "path": "streams/io_digital.csv"},
    {"id": "io_module.analog", "kind": "io_analog", "path": "streams/io_analog.h5"},
)


def _sources(result):
    return {source["id"]: source for source in result["enabledSources"]}


def _stopped_at(perf, **kwargs):
    """A stop whose event time is `perf`, so the test says what offset the session sees."""
    source = _stopped(**kwargs)
    source.event_perf_time = perf
    return source


def _stream(recorder, sequences, *, address=8, boot=7):
    for sequence in sequences:
        perf = 10.5 + sequence * 0.002
        _post_analog(recorder, _io_block(perf, address=address, boot=boot, sequence=sequence), perf)


def _post_state(recorder, perf, *, address=8, **fields):
    """An IO_MODULE_STATE as the supervisor posts it: not from a frame, so it has the handler's time."""
    recorder._on_device_message(MODULE_STATE, IoModuleState(board_address=address, **fields), perf, perf + 90.0)


def _with_streams(*states, before_start=()):
    """(post, before_start) for a session with data in both IO streams and these (perf, fields) states."""
    def post(recorder):
        _stream(recorder, range(1, 4))
        _post_digital(recorder, _digital(1, 10.2), 10.2)
        for perf, fields in states:
            _post_state(recorder, perf, **fields)

    def before(recorder):
        for perf, fields in before_start:
            _post_state(recorder, perf, **fields)

    return post, before


def _record_with_states(tmp_path, *states, before_start=(), source_manifest=IO_SOURCES, end_perf=11.0):
    post, before = _with_streams(*states, before_start=before_start)
    return _record(tmp_path, 90, post, before_start=before, recorder_kwargs=_io_hardware(),
                   source_manifest=source_manifest, end_perf=end_perf)


#: What a module's state says of what went wrong, from the supervisor, and the fault it is reported as.
MODULE_FAULTS = {
    "silent, with its lease stopped": (dict(silent=True, detail="module silent"), "module silent"),
    "silent, with no lease to stop": (dict(silent=True), "module silent"),
    "outputs may be off": (
        dict(detail="outputs may be off: 2.50 s between the board's heartbeat answers"),
        "outputs may be off: 2.50 s between the board's heartbeat answers",
    ),
    "board fault": (dict(board_fault=True, detail=BOARD_FAULT_DETAIL), BOARD_FAULT_DETAIL),
    "reset with outputs on": (dict(detail="board reset with outputs on"), "board reset with outputs on"),
    "reset storm": (dict(detail="module reset 3 times in 10 s"), "module reset 3 times in 10 s"),
}


@pytest.mark.parametrize("fault", MODULE_FAULTS)
def test_a_module_failing_in_the_session_makes_it_incomplete_and_names_the_board(tmp_path, fault):
    fields, detail = MODULE_FAULTS[fault]

    result, session_dir = _record_with_states(tmp_path, (10.5, dict(address=9, **fields)))

    digital = _sources(result)["io_module.digital"]
    assert digital["persistenceStatus"] == "failed"
    assert digital["failure"] == f"board 9 failed at +0.500 s: {detail}"
    assert digital["sampleCount"] == 1  # what was recorded stays, and is called incomplete
    assert result["sessionComplete"] is False
    assert result["incompleteReasons"] == (f"io_module.digital incomplete: {digital['failure']}",)
    assert _sources(result)["io_module.analog"]["persistenceStatus"] == "written"
    stream_manifest = json.loads((session_dir / "streams" / "stream_manifest.json").read_text())
    assert stream_manifest["sessionComplete"] is False
    assert _alignment(session_dir)["incompleteReasons"] == list(result["incompleteReasons"])
    report = validate_session(session_dir, profile=ValidationProfile.QUICK, selected_rules=("sources.contract",))
    contract = next(item for item in report.results if item.rule_id == "sources.contract")
    assert contract.status.value == "fail"
    assert f"io_module.digital: board 9 failed at +0.500 s: {detail}" in contract.message


def test_a_healthy_session_is_complete_whatever_its_states_say(tmp_path):
    result, _ = _record_with_states(
        tmp_path,
        (10.2, dict(duties=(2500, 0, 0, 0), heartbeat_active=True, commands_allowed=True)),
        (10.4, dict(duties=(0, 0, 0, 0), heartbeat_active=True, commands_allowed=True)),
        (10.6, dict(estop_latched=True, commands_allowed=True)),  # an operator's stop is not a failure
    )

    assert result["sessionComplete"] is True
    assert result["incompleteReasons"] == ()
    assert _sources(result)["io_module.digital"]["persistenceStatus"] == "written"


def test_a_reset_with_outputs_off_leaves_the_session_complete(tmp_path):
    # The state of such a reset has a new boot, and no detail.
    result, _ = _record_with_states(tmp_path, (10.2, dict(boot_id=1)), (10.5, dict(boot_id=2)))

    assert result["sessionComplete"] is True


def test_a_silence_that_recovers_still_counts(tmp_path):
    # Data was lost while it lasted.
    result, _ = _record_with_states(tmp_path, (10.2, dict(silent=True)), (10.4, dict(silent=False)))

    assert _sources(result)["io_module.digital"]["failure"] == "board 8 failed at +0.200 s: module silent"
    assert result["sessionComplete"] is False


def test_a_fault_cleared_before_the_start_does_not_count(tmp_path):
    result, _ = _record_with_states(
        tmp_path,
        (10.5, dict(duties=(2500, 0, 0, 0))),
        before_start=((9.0, dict(silent=True, detail="module silent")), (9.5, dict())),
    )

    assert result["sessionComplete"] is True
    assert _sources(result)["io_module.digital"]["failure"] is None


def test_a_module_silent_since_before_the_start_is_incomplete_with_no_state_in_the_session(tmp_path):
    # A state is posted on a change, so a silence that lasts has none to time it inside the session.
    result, session_dir = _record_with_states(tmp_path, before_start=((9.0, dict(silent=True, detail="module silent")),))

    digital = _sources(result)["io_module.digital"]
    assert digital["persistenceStatus"] == "failed"
    assert digital["failure"] == "board 8 failed at +0.000 s: module silent"
    assert result["sessionComplete"] is False
    assert result["incompleteReasons"] == (f"io_module.digital incomplete: {digital['failure']}",)
    assert _alignment(session_dir)["incompleteReasons"] == list(result["incompleteReasons"])


def test_a_fault_standing_at_the_start_that_recovers_in_the_session_counts_at_the_start(tmp_path):
    result, _ = _record_with_states(
        tmp_path, (10.4, dict()), before_start=((9.0, dict(detail="board reset with outputs on")),))

    assert _sources(result)["io_module.digital"]["failure"] == (
        "board 8 failed at +0.000 s: board reset with outputs on")
    assert result["sessionComplete"] is False


def test_a_fault_that_changed_its_detail_before_the_start_is_named_by_the_one_standing_at_the_start(tmp_path):
    result, _ = _record_with_states(tmp_path, before_start=(
        (9.0, dict(detail="module reset 2 times in 10 s")),
        (9.5, dict(detail="module reset 3 times in 10 s")),
    ))

    assert _sources(result)["io_module.digital"]["failure"] == (
        "board 8 failed at +0.000 s: module reset 3 times in 10 s")


def test_what_stands_at_the_start_is_named_first_and_each_board_has_its_own(tmp_path):
    result, _ = _record_with_states(
        tmp_path,
        (10.2, dict()),
        (10.3, dict(silent=True)),  # it comes back: named once, at the start
        (10.4, dict(address=9, detail="board reset with outputs on")),
        before_start=(
            (9.0, dict(silent=True)),
            (9.1, dict(address=9, silent=True)),
            (9.2, dict(address=9)),  # cleared, on this board only
        ),
    )

    assert _sources(result)["io_module.digital"]["failure"] == (
        "board 8 failed at +0.000 s: module silent; "
        "board 9 failed at +0.400 s: board reset with outputs on")


def test_a_fault_standing_past_the_start_with_only_other_changes_since_is_timed_at_the_start(tmp_path):
    # Not at the duty change: the fault was there all along.
    result, _ = _record_with_states(
        tmp_path,
        (10.6, dict(silent=True, duties=(2500, 0, 0, 0))),
        before_start=((9.0, dict(silent=True)),),
    )

    assert _sources(result)["io_module.digital"]["failure"] == "board 8 failed at +0.000 s: module silent"


def test_duty_changes_add_no_note(tmp_path):
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(_project(tmp_path, 97), source_manifest=IO_SOURCES)
        _post_state(recorder, 9.0, duties=(2500, 0, 0, 0), heartbeat_active=True)
        _post_state(recorder, 9.1, duties=(0, 0, 0, 0), heartbeat_active=True)
        assert recorder._io_module_faults == []

        _post_state(recorder, 9.2, silent=True)
        _post_state(recorder, 9.3, silent=True, duties=(2500, 0, 0, 0))
        _post_state(recorder, 9.4, silent=True, duties=(0, 0, 0, 0))
        assert recorder._io_module_faults == [(8, ("module silent",), 9.2)]

        _post_state(recorder, 9.5)
        _post_state(recorder, 9.6, duties=(2500, 0, 0, 0))
        assert recorder._io_module_faults == [(8, ("module silent",), 9.2), (8, (), 9.5)]
        recorder.abort()
    finally:
        recorder.close()


def test_a_new_session_notes_a_fault_the_last_one_ended_with(tmp_path):
    recorder = _recorder(**_io_hardware())
    try:
        for session in (98, 99):
            recorder.arm(_project(tmp_path, session), source_manifest=IO_SOURCES)
            recorder.commit_start(START_PERF, START_WALL)
            _stream(recorder, range(1, 4))
            _post_digital(recorder, _digital(1, 10.2), 10.2)
            _post_state(recorder, 10.5, silent=True)
            result = recorder.stop(11.0)
            assert _sources(result)["io_module.digital"]["failure"] == "board 8 failed at +0.500 s: module silent"
    finally:
        recorder.close()


class _HardwareWithStates(_HardwareWithAnalog):
    """A model that holds the IO modules' last states. ``on_read`` runs as they are read, then ``error`` is raised."""

    def __init__(self, *states, error=None, on_read=None):
        super().__init__()
        self.states = {state.board_address: state for state in states}
        self.error = error
        self.on_read = on_read

    @property
    def io_module_states(self):
        if self.on_read is not None:
            self.on_read()
        if self.error is not None:
            raise self.error
        return dict(self.states)


def _record_after_a_real_arm(tmp_path, session, hardware, *, before_start=None):
    """A session started after an arm on the real clock, since a seed goes in with arm's own time.
    Returns (stop's result, the notes as arm left them)."""
    recorder = _recorder(hardware_model=hardware)
    try:
        recorder.arm(_project(tmp_path, session), source_manifest=IO_SOURCES)
        notes = list(recorder._io_module_faults)
        start = time.perf_counter() + 1.0
        if before_start is not None:
            before_start(recorder)
        recorder.commit_start(start, start + 90.0)
        for sequence in (1, 2, 3):
            perf = start + 0.5 + sequence * 0.002
            _post_analog(recorder, _io_block(perf, sequence=sequence), perf)
        _post_digital(recorder, _digital(1, start + 0.2), start + 0.2)
        return recorder.stop(start + 1.0), notes
    finally:
        recorder.close()


def test_a_fault_the_model_holds_at_arm_with_no_later_state_is_incomplete_at_the_start(tmp_path):
    # Posted between the Record check and arm: the recorder dropped it, and no state comes again until something changes.
    hardware = _HardwareWithStates(
        IoModuleState(board_address=8, silent=True, detail="module silent"),
        IoModuleState(board_address=9),
        IoModuleState(board_address=10, detail="board reset with outputs on"),
    )

    result, _ = _record_after_a_real_arm(tmp_path, 100, hardware)

    digital = _sources(result)["io_module.digital"]
    assert digital["persistenceStatus"] == "failed"
    assert digital["failure"] == (
        "board 8 failed at +0.000 s: module silent; board 10 failed at +0.000 s: board reset with outputs on")
    assert result["sessionComplete"] is False


def test_a_healthy_model_seeds_nothing(tmp_path):
    hardware = _HardwareWithStates(IoModuleState(board_address=8, duties=(2500, 0, 0, 0), heartbeat_active=True))

    result, notes = _record_after_a_real_arm(tmp_path, 101, hardware)

    assert notes == []
    assert result["sessionComplete"] is True


def test_a_model_that_cannot_give_the_states_does_not_stop_arm(tmp_path, caplog):
    hardware = _HardwareWithStates(error=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        result, notes = _record_after_a_real_arm(tmp_path, 102, hardware)

    assert notes == []
    assert result["sessionComplete"] is True
    assert "states could not be read" in caplog.text


@pytest.mark.parametrize("arriving, failure", [
    (dict(), None),
    (dict(detail="board reset with outputs on"), "board reset with outputs on"),
], ids=("healthy", "another_fault"))
def test_a_state_that_arrives_after_arm_is_not_overwritten_by_the_seed(tmp_path, arriving, failure):
    # The model's answer was read before this state was, so it says nothing of what the state changed.
    arrived = []
    hardware = _HardwareWithStates(IoModuleState(board_address=8, silent=True))

    def a_state_arrives_as_the_model_is_read():
        arrived.append(time.perf_counter())
        _post_state(recorder, arrived[0], **arriving)

    hardware.on_read = a_state_arrives_as_the_model_is_read
    recorder = _recorder(hardware_model=hardware)
    try:
        recorder.arm(_project(tmp_path, 103), source_manifest=IO_SOURCES)
        assert recorder._io_module_faults == ([] if failure is None else [(8, (failure,), arrived[0])])
    finally:
        recorder.abort()
        recorder.close()


def test_a_seeded_fault_a_later_state_clears_before_the_start_does_not_count(tmp_path):
    hardware = _HardwareWithStates(IoModuleState(board_address=8, silent=True))

    result, notes = _record_after_a_real_arm(
        tmp_path, 104, hardware, before_start=lambda recorder: _post_state(recorder, time.perf_counter()))

    assert [note[:2] for note in notes] == [(8, ("module silent",))]
    assert result["sessionComplete"] is True


def test_the_model_is_asked_with_the_recorders_lock_free(tmp_path):
    taken = []

    def someone_else_takes_the_lock():
        def take():
            taken.append(recorder._lock.acquire(timeout=5))
            recorder._lock.release()
        thread = threading.Thread(target=take)
        thread.start()
        thread.join()

    recorder = _recorder(hardware_model=_HardwareWithStates(on_read=someone_else_takes_the_lock))
    try:
        recorder.arm(_project(tmp_path, 105), source_manifest=IO_SOURCES)
        recorder.abort()
    finally:
        recorder.close()

    assert taken == [True]


def test_a_fault_past_the_end_does_not_count(tmp_path):
    result, _ = _record_with_states(tmp_path, (11.5, dict(silent=True)))

    assert result["sessionComplete"] is True


def test_a_fault_on_the_start_and_on_the_end_counts(tmp_path):
    result, _ = _record_with_states(
        tmp_path, (START_PERF, dict(detail="board reset with outputs on")), (11.0, dict(silent=True)))

    assert _sources(result)["io_module.digital"]["failure"] == (
        "board 8 failed at +0.000 s: board reset with outputs on; board 8 failed at +1.000 s: module silent")


def test_a_fault_timed_in_the_session_that_arrives_before_the_start_is_committed_counts(tmp_path):
    # The start is committed after the first frames it is timed by.
    result, _ = _record_with_states(tmp_path, before_start=((10.1, dict(silent=True)),))

    assert _sources(result)["io_module.digital"]["failure"] == "board 8 failed at +0.100 s: module silent"


def test_a_fault_seen_before_the_start_is_not_what_keeps_one_in_the_session_from_counting(tmp_path):
    result, _ = _record_with_states(
        tmp_path, (10.3, dict(silent=True)), before_start=((9.0, dict(silent=True)), (9.5, dict())))

    assert _sources(result)["io_module.digital"]["failure"] == "board 8 failed at +0.300 s: module silent"


def test_each_fault_is_named_once_per_board_and_detail(tmp_path):
    result, _ = _record_with_states(
        tmp_path,
        (10.1, dict(silent=True)),
        (10.2, dict(silent=False)),
        (10.3, dict(silent=True)),
        (10.4, dict(address=9, silent=True)),
        (10.5, dict(detail="module reset 2 times in 10 s")),
        (10.6, dict(detail="module reset 3 times in 10 s")),
        (10.7, dict(detail="module reset 3 times in 10 s", boot_id=3)),
    )

    assert _sources(result)["io_module.digital"]["failure"] == (
        "board 8 failed at +0.100 s: module silent; "
        "board 9 failed at +0.400 s: module silent; "
        "board 8 failed at +0.500 s: module reset 2 times in 10 s; "
        "board 8 failed at +0.600 s: module reset 3 times in 10 s")


def test_a_detail_and_a_silence_are_two_faults_and_the_silences_own_detail_is_one(tmp_path):
    result, _ = _record_with_states(
        tmp_path,
        (10.1, dict(silent=True, detail="module silent")),
        (10.2, dict(address=9, silent=True, detail="the CAN reader thread is stale")),
    )

    assert _sources(result)["io_module.digital"]["failure"] == (
        "board 8 failed at +0.100 s: module silent; "
        "board 9 failed at +0.200 s: the CAN reader thread is stale; "
        "board 9 failed at +0.200 s: module silent")


def test_a_state_keeps_its_device_row_fault_or_not(tmp_path):
    result, session_dir = _record_with_states(
        tmp_path, (10.2, dict()), (10.5, dict(silent=True)), (10.7, dict(detail="board reset with outputs on")))

    _, rows = _csv_rows(session_dir / "streams" / "device.csv")
    states = [row for row in rows if row["kind"] == "IO_MODULE_STATE"]
    assert [float(row["perf_time"]) for row in states] == [10.2, 10.5, 10.7]
    assert [json.loads(row["payload_json"])["silent"] for row in states] == [False, True, False]


def test_a_fault_before_arming_or_between_sessions_is_not_kept(tmp_path):
    recorder = _recorder(**_io_hardware())
    try:
        _post_state(recorder, 10.5, silent=True)
        project = _project(tmp_path, 91)
        recorder.arm(project, source_manifest=IO_SOURCES)
        recorder.commit_start(START_PERF, START_WALL)
        _stream(recorder, range(1, 4))
        _post_digital(recorder, _digital(1, 10.2), 10.2)
        result = recorder.stop(11.0)
        assert result["sessionComplete"] is True
    finally:
        recorder.close()


def test_each_session_gets_its_own_faults(tmp_path):
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(_project(tmp_path, 92), source_manifest=IO_SOURCES)
        recorder.commit_start(START_PERF, START_WALL)
        _stream(recorder, range(1, 4))
        _post_digital(recorder, _digital(1, 10.2), 10.2)
        _post_state(recorder, 10.5, silent=True)
        assert recorder.stop(11.0)["sessionComplete"] is False

        recorder.arm(_project(tmp_path, 93), source_manifest=IO_SOURCES)
        recorder.commit_start(START_PERF, START_WALL)  # the same perf times: only a list kept would count
        _stream(recorder, range(1, 4))
        _post_digital(recorder, _digital(1, 10.2), 10.2)
        assert recorder.stop(11.0)["sessionComplete"] is True
    finally:
        recorder.close()


def test_a_failure_the_source_already_has_is_kept_beside_the_faults(tmp_path):
    project = _project(tmp_path, 94)
    recorder = _recorder(**_io_hardware())
    try:
        recorder.arm(project, source_manifest=IO_SOURCES)
        recorder.commit_start(START_PERF, START_WALL)
        recorder.set_source_result("io_module.digital", failure="its writer failed")
        _stream(recorder, range(1, 4))
        _post_digital(recorder, _digital(1, 10.2), 10.2)
        _post_state(recorder, 10.5, silent=True)
        result = recorder.stop(11.0)
    finally:
        recorder.close()

    assert _sources(result)["io_module.digital"]["failure"] == (
        "its writer failed; board 8 failed at +0.500 s: module silent")


def test_a_fault_with_no_digital_source_to_fail_still_makes_the_session_incomplete(tmp_path):
    # IO enabled after the session's manifest was made: the module is on the bus, and the session has no source for it.
    result, _ = _record_with_states(tmp_path, (10.5, dict(silent=True)), source_manifest=())

    assert result["sessionComplete"] is False
    assert result["incompleteReasons"] == ("board 8 failed at +0.500 s: module silent",)


def test_a_stopped_stream_makes_the_session_incomplete(tmp_path):
    def post(recorder):
        _stream(recorder, range(1, 4))
        _post_stopped(recorder, _stopped_at(130.0, board_us=120_000_000, reason="adc_overrun"), 130.0)

    result, session_dir = _record(
        tmp_path, 50, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES, end_perf=140.0)

    analog = _sources(result)["io_module.analog"]
    assert analog["persistenceStatus"] == "failed"
    assert analog["failure"] == "board 8 analog stream stopped at +120.000 s: adc_overrun (found by flag)"
    assert analog["diagnostics"]["stops"] == [{
        "boardAddress": 8, "bootId": 7, "boardTimeUs": 120_000_000, "reason": "adc_overrun",
        "detectedBy": "flag", "offsetSeconds": pytest.approx(120.0),
    }]
    assert analog["sampleCount"] == 3    # the data that was recorded stays, and is called incomplete
    assert result["sessionComplete"] is False
    assert result["incompleteReasons"] == (f"io_module.analog incomplete: {analog['failure']}",)
    # The other IO source, and the files, are not touched by it.
    assert _sources(result)["io_module.digital"]["persistenceStatus"] == "written"
    assert (session_dir / "streams" / "io_analog.h5").is_file()
    stream_manifest = json.loads((session_dir / "streams" / "stream_manifest.json").read_text())
    assert stream_manifest["sessionComplete"] is False
    assert _alignment(session_dir)["incompleteReasons"] == list(result["incompleteReasons"])


def test_each_stop_of_a_session_is_named(tmp_path):
    def post(recorder):
        _stream(recorder, range(1, 3))
        _post_stopped(recorder, _stopped_at(11.0, address=8, board_us=500_000, reason="dma_error",
                                            reason_code=2), 11.0)
        _post_stopped(recorder, _stopped_at(12.0, address=9, boot=3, board_us=250_000, reason="unknown",
                                            reason_code=0, detected_by="silence"), 12.0)

    result, _ = _record(
        tmp_path, 51, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES, end_perf=20.0)

    analog = _sources(result)["io_module.analog"]
    assert analog["failure"] == (
        "board 8 analog stream stopped at +1.000 s: dma_error (found by flag); "
        "board 9 analog stream stopped at +2.000 s: unknown (found by silence)")
    assert [stop["boardAddress"] for stop in analog["diagnostics"]["stops"]] == [8, 9]


def test_an_analog_stream_with_no_block_in_the_session_makes_it_incomplete(tmp_path):
    # The module's stream stopped before the session started, so the stop is not this session's
    # and no block came: nothing else says that the recording has no analog.
    def before_start(recorder):
        _post_analog(recorder, _io_block(9.0, sequence=1), 9.0)
        _post_stopped(recorder, _stopped_at(9.1, board_us=4_000), 9.1)

    result, session_dir = _record(
        tmp_path, 55, lambda recorder: None, before_start=before_start, recorder_kwargs=_io_hardware(),
        source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["failure"] == "enabled IO module analog stream saved zero blocks"
    assert analog["persistenceStatus"] == "failed"
    assert analog["sampleCount"] == 0
    assert analog["diagnostics"]["blocks"] == 0 and analog["diagnostics"]["stops"] == []
    assert result["sessionComplete"] is False
    assert len(result["incompleteReasons"]) == 1 and analog["failure"] in result["incompleteReasons"][0]
    assert _sources(result)["io_module.digital"]["persistenceStatus"] == "written"
    assert _alignment(session_dir)["sessionComplete"] is False


def _damaged_analog_file(path, kind):
    if kind == "not_hdf5":
        path.write_bytes(b"this is not an HDF5 file")
    elif kind == "no_such_file":
        pass
    else:  # a group without the datasets the recorder reads back
        with h5py.File(path, "w") as damaged:
            damaged.require_group("board_8/instance_0")
    return path


@pytest.mark.parametrize("kind", ("not_hdf5", "no_such_file", "no_datasets"))
def test_the_analog_file_read_back_says_when_it_is_damaged_rather_than_raising(tmp_path, kind):
    blocks, missing, error, _ = SessionDataRecorder._io_analog_file_stats(
        _damaged_analog_file(tmp_path / "io_analog.h5", kind))

    assert len(blocks) == 0 and missing == 0
    assert error.startswith(("OSError", "FileNotFoundError", "KeyError")), error


def test_the_analog_file_read_back_has_no_error_when_it_is_whole(tmp_path):
    def post(recorder):
        _stream(recorder, (1, 2, 4))

    _, session_dir = _record(tmp_path, 57, post, recorder_kwargs=_io_hardware())

    blocks, missing, error, longest = SessionDataRecorder._io_analog_file_stats(
        session_dir / "streams" / "io_analog.h5")

    assert (len(blocks), missing, error, longest) == (3, 1, "", 1)


def test_an_analog_file_that_cannot_be_read_back_fails_the_source_and_not_the_finalization(
        tmp_path, monkeypatch, caplog):
    # Published, and then not what the recorder wrote: the file passed its validation, so this is
    # damage between that and the read-back.
    def write_damaged(path, *_args, **_kwargs):
        _damaged_analog_file(path, "no_datasets")

    monkeypatch.setattr(SessionDataRecorder, "_write_io_analog", staticmethod(write_damaged))
    monkeypatch.setattr(SessionDataRecorder, "_validate_io_analog_h5", staticmethod(lambda path: None))

    with caplog.at_level("WARNING"):
        result, session_dir = _record(
            tmp_path, 58, lambda recorder: _stream(recorder, (1, 2)), recorder_kwargs=_io_hardware(),
            source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["failure"].startswith("io_analog.h5 could not be read back: KeyError")
    assert "saved zero blocks" not in analog["failure"]
    assert result["sessionComplete"] is False
    assert (session_dir / "streams" / "alignment.json").is_file()
    assert "io_analog.h5" in caplog.text


def test_an_analog_stream_with_a_block_in_the_session_is_not_empty(tmp_path):
    def post(recorder):
        _stream(recorder, (1,))

    result, _ = _record(
        tmp_path, 56, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    assert _sources(result)["io_module.analog"]["failure"] is None
    assert result["sessionComplete"] is True


@pytest.mark.parametrize("perf", (9.0, 12.0), ids=("before_the_start", "after_the_end"))
def test_a_stop_outside_the_recorded_window_is_not_this_sessions(tmp_path, perf):
    def post(recorder):
        _stream(recorder, range(1, 4))
        _post_stopped(recorder, _stopped_at(perf), perf)

    result, _ = _record(
        tmp_path, 52, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["failure"] is None
    assert analog["diagnostics"]["stops"] == []
    assert result["sessionComplete"] is True


def test_a_stop_found_by_silence_that_resumed_is_a_gap_whose_lost_blocks_make_it_incomplete(tmp_path):
    def post(recorder):
        _stream(recorder, (1, 2))
        # 250 ms of nothing, then the same boot's blocks come again: the stream never stopped.
        _post_stopped(recorder, _stopped_at(10.8, board_us=254_000, reason="unknown", reason_code=0,
                                            detected_by="silence"), 10.8)
        _stream(recorder, (150, 151))

    # The module's monitor, which saw the same frames, says the stop was a gap.
    monitor = _monitor_after(("block", 7, 4_000), ("other", 7, 254_000), ("block", 7, 300_000))
    result, _ = _record(
        tmp_path, 53, post, recorder_kwargs=_io_hardware(analog_stops={8: monitor.stops}),
        source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    # Not a stop: the stream came back. But the blocks that did not come are in the file as a step of
    # 296 ms, 147 blocks missing, and data lost mid-session makes the session incomplete.
    assert analog["diagnostics"]["stops"] == []
    assert analog["failure"] == "147 analog block(s) missing in board time, the longest run 0.294 s"
    assert analog["diagnostics"]["gapBlocks"] == 147
    assert analog["gapCount"] == 147
    assert any("came back at board time 300000 us" in warning and "+0.800 s" in warning
               for warning in analog["warnings"]), analog["warnings"]
    assert result["sessionComplete"] is False


def test_small_gaps_warn_but_do_not_make_it_incomplete(tmp_path):
    def post(recorder):
        _stream(recorder, (1, 2, 4, 5, 8))    # one pair skipped, then two

    result, _ = _record(
        tmp_path, 54, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["diagnostics"]["blocks"] == 5
    assert analog["diagnostics"]["gapBlocks"] == 3
    assert analog["gapCount"] == 3
    assert analog["warnings"] == ["3 analog block(s) missing in board time: gaps in the stream"]
    assert analog["failure"] is None
    assert result["sessionComplete"] is True
    assert result["incompleteReasons"] == ()


def test_gaps_and_extent_are_found_across_the_slabs_the_file_is_read_in(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder_module, "_IO_ANALOG_COPY_ROWS", 4)

    def post(recorder):
        # Slabs of 4: the first gap is on the edge between two, the others inside one.
        _stream(recorder, (1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15))

    result, _ = _record(
        tmp_path, 63, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["diagnostics"]["blocks"] == 12
    assert analog["diagnostics"]["gapBlocks"] == 3
    assert analog["firstOffsetSeconds"] == pytest.approx(0.502)
    assert analog["lastOffsetSeconds"] == pytest.approx(0.530)


def test_a_gap_is_counted_within_one_boot_only(tmp_path):
    def post(recorder):
        _post_analog(recorder, _io_block(10.5, boot=7, sequence=900), 10.5)
        _post_analog(recorder, _io_block(10.6, boot=7, sequence=901), 10.6)
        _post_analog(recorder, _io_block(10.7, boot=8, sequence=2), 10.7)    # the board reset: time starts again
        _post_analog(recorder, _io_block(10.8, boot=8, sequence=3), 10.8)

    result, _ = _record(
        tmp_path, 55, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["diagnostics"]["blocks"] == 4
    assert analog["diagnostics"]["gapBlocks"] == 0
    assert analog["warnings"] == []


def test_the_analog_source_counts_the_blocks_of_the_window_and_gives_their_extent(tmp_path):
    def post(recorder):
        _post_analog(recorder, _io_block(9.0, sequence=1), 9.0)      # before the start
        _stream(recorder, (1, 2, 3))                               # 10.502, 10.504, 10.506
        _post_analog(recorder, _io_block(10.9, address=9, boot=3, sequence=7), 10.9)
        _post_analog(recorder, _io_block(11.5, sequence=9), 11.5)    # after the end

    result, _ = _record(
        tmp_path, 56, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["sampleCount"] == analog["diagnostics"]["blocks"] == 4
    assert analog["firstOffsetSeconds"] == pytest.approx(0.502)
    assert analog["lastOffsetSeconds"] == pytest.approx(0.9)
    assert analog["path"] == "streams/io_analog.h5"
    assert analog["diagnostics"]["rejectedBlocks"] == 0 and analog["diagnostics"]["overrunBlocks"] == 0
    assert analog["failure"] is None


def test_the_digital_source_counts_its_reads(tmp_path):
    def post(recorder):
        _stream(recorder, (1,))  # an IO session with no analog block is incomplete
        _post_digital(recorder, _digital(1, 10.2, sequence=1), 10.2)
        _post_digital(recorder, _digital(3, 10.4, kind="observed", sequence=2), 10.4)

    result, session_dir = _record(
        tmp_path, 57, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    digital = _sources(result)["io_module.digital"]
    assert digital["persistenceStatus"] == "written"
    assert digital["path"] == "streams/io_digital.csv"
    assert digital["sampleCount"] == 2
    assert digital["firstOffsetSeconds"] == pytest.approx(0.2)
    assert digital["lastOffsetSeconds"] == pytest.approx(0.4)
    assert digital["failure"] is None
    assert (session_dir / "streams" / "io_digital.csv").is_file()
    assert result["sessionComplete"] is True


def test_a_rolled_digital_ring_is_retention_and_does_not_make_the_session_incomplete(tmp_path):
    def post(recorder):
        _stream(recorder, (1,))
        for n in range(15):
            _post_digital(recorder, _digital(n, 10.1 + n * 0.01, sequence=n + 1), 10.1 + n * 0.01)

    result, _ = _record(
        tmp_path, 58, post, recorder_kwargs={**_io_hardware(), "io_digital_capacity": 10},
        source_manifest=IO_SOURCES)

    digital = _sources(result)["io_module.digital"]
    assert digital["overrunCount"] == 5
    assert digital["sampleCount"] == 10
    assert result["retentionLimited"][0]["dropped"] == 5
    assert result["sessionComplete"] is True
    assert result["incompleteReasons"] == ()


def test_io_files_are_listed_and_hashed(tmp_path):
    def post(recorder):
        _post_digital(recorder, _digital(1, 10.2, sequence=1), 10.2)
        _stream(recorder, (1, 2, 3))

    _, session_dir = _record(
        tmp_path, 59, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    stream_manifest = json.loads((session_dir / "streams" / "stream_manifest.json").read_text())
    listed = {item["path"]: item for item in stream_manifest["files"]}
    for relative in ("streams/io_digital.csv", "streams/io_analog.h5"):
        data = (session_dir / relative).read_bytes()
        assert listed[relative]["sizeBytes"] == len(data), relative
        assert listed[relative]["sha256"] == hashlib.sha256(data).hexdigest(), relative
    assert [source["id"] for source in stream_manifest["enabledSources"]] == [
        "io_module.digital", "io_module.analog"]


def test_a_pellet_only_session_lists_no_io_files(tmp_path):
    def post(recorder):
        recorder._on_device_message(
            SystemStatusMessageKind.TONE_STATUS, SimpleNamespace(event_perf_time=10.1), 10.1, 100.1)

    _, session_dir = _record(tmp_path, 60, post)

    stream_manifest = json.loads((session_dir / "streams" / "stream_manifest.json").read_text())
    assert not any("io_" in item["path"] for item in stream_manifest["files"])


def test_a_failed_spool_fails_the_analog_source_and_names_why(tmp_path, monkeypatch):
    def failing_write(self, batch):
        raise OSError("disk full")

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", failing_write)

    def post(recorder):
        for sequence in range(20):
            _post_analog(recorder, _io_block(10.5 + sequence * 0.002, sequence=sequence), 10.5)

    result, session_dir = _record(
        tmp_path, 61, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["persistenceStatus"] == "failed"
    assert analog["failure"].startswith("the analog spool failed: OSError: disk full")
    assert analog["sampleCount"] == 0
    assert result["sessionComplete"] is False
    assert result["incompleteReasons"] == (f"io_module.analog persistence failed: {analog['failure']}",)
    assert not (session_dir / "streams" / "io_analog.h5").exists()
    # The digital stream, which has nothing to do with it, is whole.
    assert _sources(result)["io_module.digital"]["persistenceStatus"] == "written"


def _one_block_snapshot(tmp_path, **counts):
    """What a spool that kept one block says, with the counts a test is about."""
    spool = IoAnalogSpool(tmp_path / "capture" / "io_analog_capture.h5")
    spool.append(_io_block(10.5, sequence=1), 10.5)
    return dataclasses.replace(spool.close(), **counts)


def test_blocks_that_came_after_the_spool_closed_are_counted_and_do_not_warn(tmp_path):
    # Stop runs on another thread while the module streams every 2 ms, so a healthy session has some:
    # they are past the end of the session, and nothing recorded is lost with them.
    project = _project(tmp_path, 62)
    snapshot = _one_block_snapshot(tmp_path, late_blocks=4)

    result = SessionDataRecorder._write_session(
        project, START_PERF, START_WALL, 11.0, (), (), (), (),
        source_manifest=IO_SOURCES, io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
        io_analog_snapshot=snapshot)

    analog = _sources(result)["io_module.analog"]
    assert analog["diagnostics"]["lateBlocks"] == 4
    assert analog["failure"] is None
    assert not analog["warnings"], analog["warnings"]
    assert result["sessionComplete"] is True


def test_a_module_that_streams_while_stop_closes_the_spool_leaves_the_source_without_a_warning(
        tmp_path, monkeypatch):
    # Every healthy IO session is like this one: the blocks go on arriving, on the message handler's thread,
    # while Stop closes the spool on its own. Those are past the end of the session.
    entered, release = threading.Event(), threading.Event()
    original = IoAnalogSpool._write_batch

    def slow(self, batch):
        entered.set()
        release.wait(30)
        original(self, batch)

    monkeypatch.setattr(IoAnalogSpool, "_write_batch", slow)
    captured = _spy_on_the_writer(monkeypatch)
    project = _project(tmp_path, 63)
    recorder = _recorder(**_io_hardware())
    results, stopper = [], threading.Thread(target=lambda: results.append(recorder.stop(11.0)), daemon=True)
    try:
        recorder.arm(project, source_manifest=IO_SOURCES)
        recorder.commit_start(START_PERF, START_WALL)
        _stream(recorder, (1, 2, 3))
        spool = recorder._io_analog_spool
        stopper.start()
        deadline = time.monotonic() + 10
        while not spool._closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert spool._closed, "stop never closed the spool"
        assert entered.wait(10), "the writer never took the blocks"
        for sequence in range(6_000, 6_005):    # board time 12 s: past the end of the session at 11.0
            _post_analog(recorder, _io_block(12.0 + sequence * 1e-6, sequence=sequence), 12.0)
    finally:
        release.set()
        stopper.join(30)
        recorder.close()

    (result,) = results
    analog = _sources(result)["io_module.analog"]
    assert captured["io_analog_snapshot"].late_blocks == 5
    assert analog["diagnostics"]["lateBlocks"] == 5
    assert analog["sampleCount"] == 3
    assert analog["failure"] is None
    assert not analog["warnings"], analog["warnings"]
    assert result["sessionComplete"] is True


def test_blocks_the_spool_gave_up_fail_the_source_and_refused_ones_warn(tmp_path):
    project = _project(tmp_path, 62)
    snapshot = _one_block_snapshot(tmp_path, rejected_blocks=3, overrun_blocks=2)

    result = SessionDataRecorder._write_session(
        project, START_PERF, START_WALL, 11.0, (), (), (), (),
        source_manifest=IO_SOURCES, io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
        io_analog_snapshot=snapshot)

    analog = _sources(result)["io_module.analog"]
    assert analog["diagnostics"]["rejectedBlocks"] == 3
    assert analog["diagnostics"]["overrunBlocks"] == 2
    assert analog["overrunCount"] == 2
    # Blocks dropped because the disk fell behind are data lost mid-session.
    assert "2 analog block(s)" in analog["failure"] and "disk" in analog["failure"]
    assert len(analog["warnings"]) == 1
    assert "3 analog block(s)" in analog["warnings"][0] and "shape" in analog["warnings"][0]
    assert result["sessionComplete"] is False


# --- the clock chain as an event-time tier ---------------------------------------------------

#: The synthetic rigs' host clock reads NI seconds plus 1000, and these sessions run from NI second 0.
CHAIN_START, CHAIN_WALL, CHAIN_END = 1000.0, 2000.0, 1042.0
#: A second on the pellet's clock and on the timekeeper's that the synthetic rig's links both cover.
PELLET_SECOND, IO_SECOND = 20.0, 25.0


def _chain_chunks(channels, names=("barcode", "tone1"), block=100):
    """The capture as the recorder holds it, one stamped copy per `block` samples, so its NI-to-host fit is valid."""
    samples = len(channels[names[0]])
    indices = np.arange(samples, dtype=np.int64)
    values = np.vstack([channels[name] for name in names]).astype(np.float32)
    chunks = []
    for start in range(0, samples, block):
        stop = min(start + block, samples)
        stamp = CHAIN_START + (start - 1) / RATE + 0.0003
        chunks.append((
            indices[start:stop], CHAIN_START + indices[start:stop] / RATE, CHAIN_WALL + indices[start:stop] / RATE,
            values[:, start:stop], tuple(names), RATE, 1, 0, 0, stamp, CHAIN_START + stamp, float("nan"),
        ))
    return tuple(chunks)


def _timed_row(kind, boot, sequence, board_us, receive_perf, *, aligned=None):
    """A device row of `boot` received at `receive_perf`, placed by TIME_SYNC at `aligned` if it gives one."""
    event = receive_perf if aligned is None else aligned
    return (
        event, event + 1000.0, "inbound", kind, "", "", None, None, "{}",
        receive_perf, receive_perf + 1000.0, None, boot, sequence, board_us, "physical_start", aligned,
        None if aligned is None else "model-1", None if aligned is None else 0.001, "{}", event,
        "host_receive_perf_time" if aligned is None else "board_clock_affine",
        "host_timestamp" if aligned is None else "board_timestamp",
    )


def _frames_around(host_perf, *, spacing=0.001, each_side=50):
    """A frame ledger of frames 100 on, `spacing` apart, around `host_perf` on the session's perf clock."""
    first = host_perf - each_side * spacing
    return "frame_id,frame_when,frame_present_primary,frame_present_secondary,utc_when\n" + "".join(
        f"{100 + n},{n},1,1,{first + n * spacing + CHAIN_WALL - CHAIN_START:.6f}\n" for n in range(2 * each_side)
    )


def _chain_session(tmp_path, session, rows, channels, *, frames=None, end=CHAIN_END, block=100, **writer_kwargs):
    """The real writer over a capture the chain can fit, with an IO module unless told otherwise.
    Returns (its result, the session directory)."""
    writer_kwargs.setdefault("io_channel_map", NUCLEO_H1_CHANNEL_MAP.as_record())
    project = _project(tmp_path, session)
    session_dir = Path(project.get_session_path().location)
    if frames is not None:
        session_dir.mkdir(parents=True, exist_ok=True)
        Path(project.get_frame_timing_path()).write_text(frames, encoding="utf-8")
        writer_kwargs["boundary"] = SessionBoundary(
            session_id=project.short_id, primary_camera="left", primary_frame_id=100,
            start_perf_time=CHAIN_START, start_wall_time=CHAIN_WALL, camera_when=1.0)
    result = SessionDataRecorder._write_session(
        project, CHAIN_START, CHAIN_WALL, end, rows, (), (), _chain_chunks(channels, block=block), **writer_kwargs)
    return result, session_dir


def _chain_truth(session_dir, *, boot):
    """(toNi, niToHost) as the session recorded them, for mapping a board second by hand."""
    alignment = _alignment(session_dir)
    chain = alignment["boardClockChain"]
    links = {board["bootId"]: board["toNi"] for board in chain["boards"]}
    links[chain["timekeeper"]["bootId"]] = chain["timekeeper"]["toNi"]
    return (clocks.fit_from_record(links[boot]),
            clocks.fit_from_record(alignment["cameraNidaqAlignment"]["niToHost"]))


def _is_sorted(values):
    return all(earlier <= later for earlier, later in zip(values, values[1:]))


def test_device_row_moves_to_chain_tier_and_keeps_raw_columns(tmp_path):
    rows, channels, _ = synthetic_rig()
    true_ni = io_to_ni(pellet_to_io(PELLET_SECOND))
    # TIME_SYNC reads 3 ms late here, which on frames 1 ms apart is another frame.
    aligned, receive = 1000.0 + true_ni + 0.003, 1000.0 + true_ni + 0.005
    event = _timed_row("PELLET_SENT", PELLET_BOOT, 7000, int(PELLET_SECOND * 1e6), receive, aligned=aligned)

    result, session_dir = _chain_session(
        tmp_path, 70, (*rows, event), channels, frames=_frames_around(1000.0 + true_ni))

    assert result["boardClockChain"]["applied"]["applied"] is True, result["boardClockChain"]["applied"]
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row = next(item for item in device_rows if item["kind"] == "PELLET_SENT")
    to_ni, ni_to_host = _chain_truth(session_dir, boot=PELLET_BOOT)
    ni_seconds = float(to_ni.map(PELLET_SECOND))
    event_perf = float(ni_to_host.map(ni_seconds))
    assert ni_seconds == pytest.approx(true_ni, abs=150e-6)
    assert float(row["board_ni_seconds"]) == pytest.approx(ni_seconds, abs=1e-9)
    assert float(row["event_perf_time"]) == pytest.approx(event_perf, abs=1e-9)
    assert row["event_timestamp_method"] == "board_clock_chain"
    assert row["event_timing_confidence"] == "nidaq_chain"
    # What was captured stays in its own columns.
    assert float(row["perf_time"]) == aligned
    assert float(row["board_aligned_perf_time"]) == aligned
    assert float(row["host_receive_perf_time"]) == receive
    assert row["board_time_us"] == "20000000"
    assert row["board_boot_id"] == str(PELLET_BOOT)
    assert row["board_clock_model_id"] == "model-1"
    # The frame is the one the chain time falls before, not the one TIME_SYNC's did.
    ledger = _frames_around(1000.0 + true_ni).splitlines()[1:]
    frame_perf = {int(line.split(",")[0]): float(line.split(",")[4]) - CHAIN_WALL + CHAIN_START for line in ledger}
    expected = min(frame_id for frame_id, perf in frame_perf.items() if perf >= event_perf)
    assert int(row["frame_id"]) == expected
    assert expected != min(frame_id for frame_id, perf in frame_perf.items() if perf >= aligned)
    assert float(row["event_to_frame_start_seconds"]) == pytest.approx(frame_perf[expected] - event_perf, abs=1e-6)
    assert row["alignment_method"].startswith("board_clock_chain_via_")
    # The event is on the NI timeline, but the frames it is placed against are the writer's.
    assert row["alignment_confidence"] == "writer_timestamp"
    # The file is still in perf_time order.
    assert _is_sorted([float(item["perf_time"]) for item in device_rows])


def _as_ni_verified(monkeypatch):
    """The recorder's frame timeline and camera alignment as an NI-verified session has them: the
    method and the confidence the tone path reads, over the capture the test has."""
    loaded = SessionDataRecorder._load_recorded_frame_timeline
    matched = SessionDataRecorder._match_camera_nidaq_edge
    monkeypatch.setattr(
        SessionDataRecorder, "_load_recorded_frame_timeline",
        staticmethod(lambda *args, **kwargs: {
            **loaded(*args, **kwargs), "method": "nidaq_camera_exposure_timeline_verified_by_writer"}))
    monkeypatch.setattr(
        SessionDataRecorder, "_match_camera_nidaq_edge",
        staticmethod(lambda *args, **kwargs: {**matched(*args, **kwargs), "confidence": "hardware_edge"}))


def test_chain_rows_on_an_ni_verified_frame_timeline_carry_the_cameras_confidence(tmp_path, monkeypatch):
    _as_ni_verified(monkeypatch)
    rows, channels, _ = synthetic_rig()
    true_ni, io_ni = io_to_ni(pellet_to_io(PELLET_SECOND)), io_to_ni(IO_SECOND)
    aligned = 1000.0 + true_ni + 0.003
    event = _timed_row("PELLET_SENT", PELLET_BOOT, 7000, int(PELLET_SECOND * 1e6), aligned + 0.002, aligned=aligned)
    io_perf = 1000.0 + io_ni + 0.003
    digital = _PressureRing(4, fields=_IO_DIGITAL_FIELDS)
    digital.append((io_perf, io_perf + 1000.0, 8, 1, _BOARD_TIMESTAMP_KINDS.index("observed"), 0, io_perf, io_perf,
                    IO_BOOT, 1, int(IO_SECOND * 1e6)))
    digital.append((io_perf + 0.5, io_perf + 1000.5, 8, 1, _BOARD_TIMESTAMP_KINDS.index("observed"), 0, io_perf + 0.5,
                    io_perf + 0.5, 0xBAD, 1, 1_000))

    _, session_dir = _chain_session(
        tmp_path, 73, (*rows, event), channels, frames=_frames_around(1000.0 + true_ni, each_side=50),
        io_digital_columns=digital.snapshot(), io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record())

    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row = next(item for item in device_rows if item["kind"] == "PELLET_SENT")
    assert row["event_timing_confidence"] == "nidaq_chain"
    assert row["alignment_method"].startswith("board_clock_chain_via_nidaq_camera_exposure_timeline")
    assert row["alignment_confidence"] == "hardware_edge"
    # A row the chain does not cover is labeled as it always was.
    left = next(item for item in device_rows if item["event_timing_confidence"] != "nidaq_chain" and item["frame_id"])
    assert left["alignment_confidence"] == left["event_timing_confidence"]
    _, digital_rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert [row["event_timestamp_method"] for row in digital_rows] == ["board_clock_chain", "board_clock_affine"]
    assert digital_rows[0]["alignment_confidence"] == "hardware_edge"
    assert digital_rows[1]["alignment_confidence"] == "board_timestamp"


@pytest.mark.parametrize("timeline, alignment, expected", [
    ({"method": "nidaq_camera_exposure_timeline_verified_by_writer"}, {"confidence": "hardware_edge"}, "hardware_edge"),
    ({"method": "nidaq_camera_exposure_timeline_verified_by_writer"}, {"confidence": "ambiguous_hardware_edge"},
     "ambiguous_hardware_edge"),
    ({"method": "nidaq_camera_exposure_timeline_verified_by_writer"}, {}, "writer_timestamp"),
    ({"method": "finalized_recorded_camera_writer_timeline"}, {"confidence": "hardware_edge"}, "writer_timestamp"),
    ({}, None, "writer_timestamp"),
], ids=["verified", "verified_but_ambiguous", "verified_with_no_alignment", "writer_timeline", "no_timeline"])
def test_a_frame_association_is_as_confident_as_the_timeline_it_is_placed_on(timeline, alignment, expected):
    assert SessionDataRecorder._frame_association_confidence(timeline, alignment) == expected


def test_a_chain_row_moved_before_the_first_frame_or_after_the_last_names_that_frame_and_says_so(tmp_path):
    rows, channels, _ = synthetic_rig()
    center = 1000.0 + io_to_ni(pellet_to_io(PELLET_SECOND))

    def pellet_row(offset_seconds, sequence):
        board_s = PELLET_SECOND + offset_seconds
        host = 1000.0 + io_to_ni(pellet_to_io(board_s)) + 0.003
        return _timed_row("PELLET_SENT", PELLET_BOOT, sequence, int(board_s * 1e6), host + 0.002, aligned=host)

    # The ledger is 100 frames 1 ms apart around the event at PELLET_SECOND; these are 0.1 s on either side.
    early, inside, late = pellet_row(-0.1, 7000), pellet_row(0.0, 7001), pellet_row(0.1, 7002)

    _, session_dir = _chain_session(
        tmp_path, 84, (*rows, early, inside, late), channels, frames=_frames_around(center))

    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    first, middle, last = (
        next(item for item in device_rows if item["kind"] == "PELLET_SENT" and item["board_sequence"] == str(sequence))
        for sequence in (7000, 7001, 7002))
    for row in (first, middle, last):
        assert row["event_timestamp_method"] == "board_clock_chain"
    assert (first["frame_id"], first["frame_relation"]) == ("100", "first_recorded_frame_at_or_after_event")
    assert float(first["event_to_frame_start_seconds"]) > 0.04    # the first frame is well after the event
    assert middle["frame_relation"] == "first_recorded_frame_at_or_after_event"
    assert 100 < int(middle["frame_id"]) < 199
    assert (last["frame_id"], last["frame_relation"]) == ("199", "last_recorded_frame_before_event")
    assert float(last["event_to_frame_start_seconds"]) < -0.04    # the last frame is well before it


def test_a_rows_transport_delay_is_from_the_time_it_ends_up_with(tmp_path):
    rows, channels, _ = synthetic_rig()
    true_ni = io_to_ni(pellet_to_io(PELLET_SECOND))
    aligned, receive = 1000.0 + true_ni + 0.003, 1000.0 + true_ni + 0.005
    # On the chain, with TIME_SYNC's time and with none. Off it, with a boot it has no link for, and with no board time.
    on_chain = _timed_row("ON_CHAIN", PELLET_BOOT, 7000, int(PELLET_SECOND * 1e6), receive, aligned=aligned)
    on_chain_alone = _timed_row("ON_CHAIN_ALONE", PELLET_BOOT, 7001, int(PELLET_SECOND * 1e6) + 1000, receive + 0.001)
    off_chain = _timed_row("OFF_CHAIN", 99, 7002, 20_000_000, receive, aligned=aligned)
    no_board = SessionDataRecorder._normalize_device_row(
        (receive, receive + 1000.0, "inbound", "NO_BOARD_TIME", "", "", None, None, "{}"))

    result, session_dir = _chain_session(tmp_path, 95, (*rows, on_chain, on_chain_alone, off_chain, no_board), channels)

    assert result["boardClockChain"]["applied"]["applied"] is True
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row_of = {row["kind"]: row for row in device_rows}
    for kind in ("ON_CHAIN", "ON_CHAIN_ALONE"):
        row = row_of[kind]
        assert row["event_timestamp_method"] == "board_clock_chain"
        assert float(row["estimated_transport_delay_seconds"]) == pytest.approx(
            float(row["host_receive_perf_time"]) - float(row["event_perf_time"]), abs=1e-9)
    assert row_of["ON_CHAIN"]["board_aligned_perf_time"] != row_of["ON_CHAIN"]["event_perf_time"]
    # A row that stayed on its tier is as it was: from TIME_SYNC's time, and blank with none.
    assert row_of["OFF_CHAIN"]["event_timestamp_method"] == "board_clock_affine"
    assert float(row_of["OFF_CHAIN"]["estimated_transport_delay_seconds"]) == pytest.approx(0.002, abs=1e-9)
    assert row_of["NO_BOARD_TIME"]["estimated_transport_delay_seconds"] == ""


def test_a_chain_row_moved_a_little_past_its_receive_passes_the_board_time_rule(tmp_path):
    # The chain's own check bounds that, by 1 ms. TIME_SYNC's uncertainty says nothing of a time it did not give.
    rows, channels, _ = synthetic_rig(tone_pellet_times=(15.25,))
    true_ni = io_to_ni(pellet_to_io(PELLET_SECOND))
    receive = 1000.0 + true_ni - 0.0005
    late = _timed_row("PELLET_SENT", PELLET_BOOT, 7000, int(PELLET_SECOND * 1e6), receive, aligned=receive - 0.0005)
    late = (*late[:18], 0.0001, *late[19:])

    result, session_dir = _chain_session(tmp_path, 96, (*rows, late), channels)

    assert result["boardClockChain"]["applied"]["applied"] is True
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row = next(item for item in device_rows if item["kind"] == "PELLET_SENT")
    assert row["event_timestamp_method"] == "board_clock_chain"
    assert float(row["estimated_transport_delay_seconds"]) < -0.0001
    report = validate_session(session_dir, profile=ValidationProfile.FAST)
    rule = next(item for item in report.results if item.rule_id == "events.board_time")
    assert rule.status.value == "pass", rule.message


def test_the_alignment_says_what_the_tier_did(tmp_path):
    rows, channels, _ = synthetic_rig()

    result, session_dir = _chain_session(tmp_path, 71, rows, channels)

    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    applied = _alignment(session_dir)["boardClockChain"]["applied"]
    moved = [row for row in device_rows if row["event_timestamp_method"] == "board_clock_chain"]
    left = [row for row in device_rows if row["event_timestamp_method"] != "board_clock_chain"]
    assert all(row["board_ni_seconds"] for row in moved) and not any(row["board_ni_seconds"] for row in left)
    assert applied == {
        "applied": True, "reason": "", "rows": len(moved), "skippedNoLink": 0,
        # The rig's last clap, the timekeeper's and the pellet's, follows its last barcode.
        "skippedOutsideSpan": len(left), "crossChecked": True,
    }
    assert moved and left
    assert result["boardClockChain"]["applied"] == applied
    assert _alignment(session_dir)["schemaVersion"] == 5


def test_a_fitted_chain_moves_nothing_in_a_session_with_no_io_module(tmp_path):
    # A timekeeper can be on the bus with IO modules not enabled. Its chain is recorded, as it
    # was before there was a tier, and no row, column or schema number changes.
    rows, channels, _ = synthetic_rig()

    result, session_dir = _chain_session(tmp_path, 97, rows, channels, io_channel_map=None)

    assert result["boardClockChain"]["status"] == "fitted"
    assert "applied" not in result["boardClockChain"]
    assert _alignment(session_dir)["schemaVersion"] == 4
    header, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    assert header == DEVICE_HEADER
    assert device_rows and not any(row["event_timestamp_method"] == "board_clock_chain" for row in device_rows)


def test_row_of_the_other_timekeeper_boot_keeps_its_tier(tmp_path):
    io_clock, pellet_clock = linear_clock(20.0, 0.99998), linear_clock(500.0, 0.99999)
    rows, channels, _ = clock_rig(
        io_eras=[(0xA, io_clock, 1, 100, 10.0), (0xB, linear_clock(-110.0, 1.00003), 1, 30, 113.0)],
        pellet_eras=[(PELLET_BOOT, pellet_clock, -20.0, 400.0)],
        ni_seconds=150.0, tones=[(60.30043, 5000), (130.30071, 5000)],
    )
    other = _timed_row("IO_PULSE_STATUS", 0xB, 7000, 7_000_000, 1120.005, aligned=1120.003)

    result, session_dir = _chain_session(tmp_path, 72, (*rows, other), channels, end=1150.0, block=1000)

    chain = result["boardClockChain"]
    assert chain["timekeeper"]["bootId"] == 0xA
    assert [boot["bootId"] for boot in chain["ignoredTimekeeperBoots"]] == [0xB]
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row = next(item for item in device_rows if item["kind"] == "IO_PULSE_STATUS")
    assert row["event_timestamp_method"] == "board_clock_affine"
    assert row["event_timing_confidence"] == "board_timestamp"
    assert float(row["event_perf_time"]) == 1120.003
    assert row["board_ni_seconds"] == ""
    # Boot B's 30 barcodes and 30 of its own claps, and this row: none has a link, and each is counted.
    other_boot = [item for item in device_rows if item["board_boot_id"] == str(0xB)]
    assert len(other_boot) == 61
    assert not any(item["board_ni_seconds"] for item in other_boot)
    assert chain["applied"]["skippedNoLink"] == 61


def test_tone_confirmation_is_read_before_the_tier_applies(tmp_path, monkeypatch):
    rows, channels, _ = synthetic_rig()
    seen = []
    real = SessionDataRecorder._correlate_tone_confirmations

    def spy(device_rows, *args, **kwargs):
        seen.append(device_rows)
        return real(device_rows, *args, **kwargs)

    monkeypatch.setattr(SessionDataRecorder, "_correlate_tone_confirmations", staticmethod(spy))

    with_tier, _ = _chain_session(tmp_path, 73, rows, channels)

    assert with_tier["boardClockChain"]["applied"]["rows"] > 0
    assert seen[0] and all(row[21] == "host_receive_perf_time" for row in seen[0])
    monkeypatch.setattr(recorder_module.board_clock_chain, "event_mapper", lambda *_args: None)
    without_tier, _ = _chain_session(tmp_path, 74, rows, channels)
    assert without_tier["boardClockChain"]["applied"]["applied"] is False
    assert with_tier["toneConfirmation"] == without_tier["toneConfirmation"]


def test_pressure_and_io_streams_get_ni_seconds(tmp_path):
    rows, channels, _ = synthetic_rig()
    pellet_ni, io_ni = io_to_ni(pellet_to_io(PELLET_SECOND)), io_to_ni(IO_SECOND)
    pellet_perf, io_perf = 1000.0 + pellet_ni + 0.003, 1000.0 + io_ni + 0.003    # TIME_SYNC is 3 ms late
    pressure = _PressureRing(8)
    pressure.append((pellet_perf, pellet_perf + 1000.0, 0, 2048, pellet_perf, pellet_perf, 1,
                     int(PELLET_SECOND * 1e6), PELLET_BOOT))
    pressure.append((pellet_perf + 1.0, pellet_perf + 1001.0, 0, 2048, pellet_perf + 1.0, pellet_perf + 1.0, -1, -1, -1))
    observed, sampled = _BOARD_TIMESTAMP_KINDS.index("observed"), _BOARD_TIMESTAMP_KINDS.index("sampled")
    digital = _PressureRing(8, fields=_IO_DIGITAL_FIELDS)
    digital.append((io_perf, io_perf + 1000.0, 8, 1, observed, 0, io_perf, io_perf, IO_BOOT, 1, int(IO_SECOND * 1e6)))
    digital.append((io_perf + 0.5, io_perf + 1000.5, 8, 1, sampled, 0, io_perf + 0.5, io_perf + 0.5, 0xBAD, 1, 1_000))
    digital.append((io_perf + 0.6, io_perf + 1000.6, 8, 1, sampled, 0, io_perf + 0.6, -1.0, -1, -1, -1))
    spool = IoAnalogSpool(tmp_path / "capture.h5")
    block = _io_block(io_perf, boot=IO_BOOT, sequence=int(IO_SECOND * 1e6) // 2_000)
    spool.append(block, io_perf + RECEIVE_LAG)
    far = _io_block(io_perf + 0.5, boot=0xBAD, sequence=1)
    spool.append(far, io_perf + 0.5 + RECEIVE_LAG)

    _, session_dir = _chain_session(
        tmp_path, 75, rows, channels, frames=_frames_around(1000.0 + io_ni),
        pressure_columns=pressure.snapshot(), io_digital_columns=digital.snapshot(),
        io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(), io_analog_snapshot=spool.close())

    streams = session_dir / "streams"
    pellet_to_ni, ni_to_host = _chain_truth(session_dir, boot=PELLET_BOOT)
    io_to_ni_link, _ = _chain_truth(session_dir, boot=IO_BOOT)
    pellet_mapped = float(pellet_to_ni.map(PELLET_SECOND))
    io_mapped = float(io_to_ni_link.map(IO_SECOND))
    io_event = float(ni_to_host.map(io_mapped))

    _, pressure_rows = _csv_rows(streams / "pressure.csv")
    # The boot the board time is of, so the chain time can be worked out again from the file; blank where none.
    assert [row["board_boot_id"] for row in pressure_rows] == [str(PELLET_BOOT), ""]
    assert float(pressure_rows[0]["board_ni_seconds"]) == pytest.approx(pellet_mapped, abs=1e-9)
    assert float(pressure_rows[0]["event_perf_time"]) == pytest.approx(float(ni_to_host.map(pellet_mapped)), abs=1e-9)
    assert float(pressure_rows[0]["event_offset_seconds"]) == pytest.approx(
        float(ni_to_host.map(pellet_mapped)) - CHAIN_START, abs=1e-9)
    assert float(pressure_rows[0]["perf_time"]) == pellet_perf
    assert float(pressure_rows[0]["board_aligned_perf_time"]) == pellet_perf
    # No trailer, no board time: as it was.
    assert pressure_rows[1]["board_ni_seconds"] == ""
    assert float(pressure_rows[1]["event_perf_time"]) == pellet_perf + 1.0

    header, digital_rows = _csv_rows(streams / "io_digital.csv")
    assert header == IO_DIGITAL_HEADER
    edge, other, no_trailer = digital_rows
    assert float(edge["board_ni_seconds"]) == pytest.approx(io_mapped, abs=1e-9)
    assert float(edge["event_perf_time"]) == pytest.approx(io_event, abs=1e-9)
    assert edge["event_timestamp_method"] == "board_clock_chain"
    assert edge["alignment_confidence"] == "writer_timestamp"
    assert float(edge["perf_time"]) == io_perf
    assert float(edge["board_aligned_perf_time"]) == io_perf
    assert float(edge["event_to_frame_start_seconds"]) >= 0
    assert float(edge["frame_start_perf_time"]) - io_event < 0.001    # the frame after the chain time, not TIME_SYNC's
    assert other["board_ni_seconds"] == "" and other["event_timestamp_method"] == "board_clock_affine"
    assert no_trailer["board_ni_seconds"] == "" and no_trailer["event_timestamp_method"] == "host_receive_perf_time"

    with _analog_h5(session_dir) as published:
        group = published["board_8/instance_0"]
        assert group["board_ni_seconds"][0] == pytest.approx(io_mapped, abs=1e-9)
        assert group["event_perf_time"][0] == pytest.approx(io_event, abs=1e-9)
        assert group["host_perf_time"][0] == pytest.approx(io_perf + RECEIVE_LAG)
        assert np.isnan(group["board_ni_seconds"][1])
        assert group["event_perf_time"][1] == pytest.approx(io_perf + 0.5, abs=1e-9)
        # The time as captured, TIME_SYNC's, stays beside the moved one: it is not otherwise kept.
        assert group["captured_event_perf_time"][:].tolist() == [io_perf, io_perf + 0.5]
        assert group["captured_event_perf_time"].dtype == np.float64


def test_the_session_window_is_the_captured_times_not_the_chains(tmp_path):
    # Each of these was captured just inside the window and the chain puts it just before the start. They stay:
    # moving a time must not lose a row. The window is a statement about what was captured.
    rows, channels, _ = synthetic_rig()
    start = 1000.0 + io_to_ni(IO_SECOND) + 0.003
    event = _timed_row("IO_PULSE_STATUS", IO_BOOT, 7000, int(IO_SECOND * 1e6), start + 0.002, aligned=start)
    digital = _PressureRing(4, fields=_IO_DIGITAL_FIELDS)
    digital.append((start, start + 1000.0, 8, 1, 1, 0, start, start, IO_BOOT, 1, int(IO_SECOND * 1e6)))
    spool = IoAnalogSpool(tmp_path / "capture.h5")
    spool.append(_io_block(start, boot=IO_BOOT, sequence=int(IO_SECOND * 1e6) // 2_000), start + RECEIVE_LAG)
    project = _project(tmp_path, 76)

    result = SessionDataRecorder._write_session(
        project, start, start + 1000.0, CHAIN_END, (*rows, event), (), (), _chain_chunks(channels),
        io_digital_columns=digital.snapshot(), io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
        io_analog_snapshot=spool.close(), source_manifest=IO_SOURCES)

    session_dir = Path(project.get_session_path().location)
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row = next(item for item in device_rows if item["kind"] == "IO_PULSE_STATUS")
    assert float(row["perf_time"]) == start and float(row["event_perf_time"]) < start
    _, digital_rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert float(digital_rows[0]["event_perf_time"]) < start
    with _analog_h5(session_dir) as published:
        assert published["board_8/instance_0/event_perf_time"][0] < start
        assert published["board_8/instance_0/captured_event_perf_time"][0] == start
    # The source's extents are the captured times too: the block is at the start, not before it.
    analog = _sources(result)["io_module.analog"]
    assert analog["firstOffsetSeconds"] == pytest.approx(0.0, abs=1e-9)
    assert analog["lastOffsetSeconds"] == pytest.approx(0.0, abs=1e-9)


def test_v2_3_0_pellet_rows_with_no_trailer_are_untouched(tmp_path):
    rows, channels, _ = synthetic_rig()
    # The pellet sends no trailers, so it has no board time and reports no clap: only the timekeeper has rows that map.
    timekeeper_rows = tuple(row for row in rows if row[12] == IO_BOOT)
    pellet_row = SessionDataRecorder._normalize_device_row(
        (1020.0, 2020.0, "inbound", "PELLET_SENT", "", "", None, None, "{}"))
    pressure = _PressureRing(4)
    pressure.append((1020.0, 2020.0, 0, 2048, 1020.0, 1020.0, -1, -1, -1))

    result, session_dir = _chain_session(
        tmp_path, 77, (*timekeeper_rows, pellet_row), channels, pressure_columns=pressure.snapshot())

    applied = result["boardClockChain"]["applied"]
    assert result["boardClockChain"]["boards"] == []
    assert applied["applied"] is True and applied["crossChecked"] is False
    assert applied["rows"] > 0 and applied["skippedNoLink"] == 0
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    row = next(item for item in device_rows if item["kind"] == "PELLET_SENT")
    assert row["board_ni_seconds"] == ""
    assert float(row["event_perf_time"]) == 1020.0
    assert row["event_timestamp_method"] == "host_receive_perf_time"
    assert row["event_timing_confidence"] == "host_timestamp"
    _, pressure_rows = _csv_rows(session_dir / "streams" / "pressure.csv")
    assert pressure_rows[0]["board_ni_seconds"] == "" and float(pressure_rows[0]["event_perf_time"]) == 1020.0


def test_a_session_with_no_chain_writes_empty_ni_seconds_and_says_why(tmp_path):
    def post(recorder):
        _post_digital(recorder, _digital(1, 10.2), 10.2)
        _post_analog(recorder, _io_block(10.3, sequence=1), 10.3)
        recorder._on_device_message(
            SystemStatusMessageKind.PRESSURE_READING,
            SimpleNamespace(instance=0, pressure=2048, board_boot_id=7, board_sequence=2, board_time_us=2_000,
                            board_aligned_perf_time=10.4, event_perf_time=10.4),
            10.4, 100.4)
        recorder._on_device_message(
            SystemStatusMessageKind.IO_PULSE_STATUS,
            SimpleNamespace(board_boot_id=7, board_sequence=3, board_time_us=3_000, board_aligned_perf_time=10.5,
                            event_perf_time=10.5, timestamp_method="board_clock_affine",
                            timing_confidence="board_timestamp"),
            10.5, 100.5)

    result, session_dir = _record(tmp_path, 78, post, recorder_kwargs=_io_hardware())

    streams = session_dir / "streams"
    _, device_rows = _csv_rows(streams / "device.csv")
    assert device_rows[0]["board_ni_seconds"] == ""
    assert device_rows[0]["event_timestamp_method"] == "board_clock_affine"
    assert float(device_rows[0]["event_perf_time"]) == pytest.approx(10.5)
    assert _csv_rows(streams / "pressure.csv")[1][0]["board_ni_seconds"] == ""
    digital = _csv_rows(streams / "io_digital.csv")[1][0]
    assert digital["board_ni_seconds"] == "" and digital["event_timestamp_method"] == "board_clock_affine"
    with _analog_h5(session_dir) as published:
        assert np.isnan(published["board_8/instance_0/board_ni_seconds"][:]).all()
    applied = _alignment(session_dir)["boardClockChain"]["applied"]
    assert applied["applied"] is False and "no SYNC_BARCODE reports" in applied["reason"]
    assert (applied["rows"], applied["skippedNoLink"], applied["skippedOutsideSpan"], applied["crossChecked"]) == (
        0, 0, 0, False)
    assert result["boardClockChain"]["applied"] == applied


def test_failed_tones_leave_every_row_where_it_was_and_say_why(tmp_path):
    rows, channels, _ = synthetic_rig()
    channels["tone1"][:] = 0.0

    result, session_dir = _chain_session(tmp_path, 79, rows, channels)

    assert result["boardClockChain"]["status"] == "fitted"
    applied = result["boardClockChain"]["applied"]
    assert applied["applied"] is False and "tone cross-check failed" in applied["reason"]
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    assert not any(row["event_timestamp_method"] == "board_clock_chain" for row in device_rows)
    assert not any(row["board_ni_seconds"] for row in device_rows)


def test_a_mapper_that_raises_costs_the_session_only_the_tier(tmp_path, monkeypatch):
    def explode(*_args):
        raise ValueError("synthetic mapper failure")

    monkeypatch.setattr(recorder_module.board_clock_chain, "event_mapper", explode)
    rows, channels, _ = synthetic_rig()

    result, session_dir = _chain_session(tmp_path, 80, rows, channels)

    applied = _alignment(session_dir)["boardClockChain"]["applied"]
    assert applied["applied"] is False and "ValueError: synthetic mapper failure" in applied["reason"]
    assert result["boardClockChain"]["status"] == "fitted"
    _, device_rows = _csv_rows(session_dir / "streams" / "device.csv")
    assert not any(row["board_ni_seconds"] for row in device_rows)


@pytest.mark.parametrize("method", ("ni_seconds_array", "perf_times"))
def test_a_mapper_that_raises_when_it_maps_costs_the_session_only_the_tier(tmp_path, monkeypatch, caplog, method):
    # event_mapper built it; it is what it does to a row that fails. Nothing moves, in any stream.
    def explode(*_args):
        raise ArithmeticError(f"synthetic {method} failure")

    monkeypatch.setattr(recorder_module.board_clock_chain.BoardEventMapper, method, explode)
    rows, channels, _ = synthetic_rig()
    io_perf = 1000.0 + io_to_ni(IO_SECOND) + 0.003
    pressure = _PressureRing(4)
    pressure.append((1020.0, 2020.0, 0, 2048, 1020.0, 1020.0, 1, int(PELLET_SECOND * 1e6), PELLET_BOOT))
    digital = _PressureRing(4, fields=_IO_DIGITAL_FIELDS)
    digital.append((io_perf, io_perf + 1000.0, 8, 1, 1, 0, io_perf, io_perf, IO_BOOT, 1, int(IO_SECOND * 1e6)))
    spool = IoAnalogSpool(tmp_path / "capture.h5")
    spool.append(_io_block(io_perf, boot=IO_BOOT, sequence=int(IO_SECOND * 1e6) // 2_000), io_perf + RECEIVE_LAG)

    with caplog.at_level("ERROR"):
        result, session_dir = _chain_session(
            tmp_path, 82, rows, channels, frames=_frames_around(io_perf), pressure_columns=pressure.snapshot(),
            io_digital_columns=digital.snapshot(), io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
            io_analog_snapshot=spool.close())

    applied = _alignment(session_dir)["boardClockChain"]["applied"]
    assert applied["applied"] is False
    assert f"board clock chain not applied: ArithmeticError: synthetic {method} failure" in applied["reason"]
    assert (applied["rows"], applied["skippedNoLink"], applied["skippedOutsideSpan"]) == (0, 0, 0)
    assert result["boardClockChain"]["applied"] == applied
    assert "could not be applied" in caplog.text
    streams = session_dir / "streams"
    _, device_rows = _csv_rows(streams / "device.csv")
    assert device_rows and not any(row["board_ni_seconds"] for row in device_rows)
    assert not any(row["event_timestamp_method"] == "board_clock_chain" for row in device_rows)
    _, pressure_rows = _csv_rows(streams / "pressure.csv")
    assert pressure_rows[0]["board_ni_seconds"] == "" and float(pressure_rows[0]["event_perf_time"]) == 1020.0
    _, digital_rows = _csv_rows(streams / "io_digital.csv")
    assert digital_rows[0]["board_ni_seconds"] == ""
    assert float(digital_rows[0]["event_perf_time"]) == pytest.approx(io_perf)
    with _analog_h5(session_dir) as published:
        assert np.isnan(published["board_8/instance_0/board_ni_seconds"][:]).all()
        assert published["board_8/instance_0/event_perf_time"][0] == pytest.approx(io_perf)
    # Complete but for the digital stream: one read in 42 s is a span with none.
    reasons = _alignment(session_dir)["incompleteReasons"]
    assert reasons and all("no digital reads" in reason for reason in reasons), reasons


def test_a_mapper_that_raises_for_the_analog_file_only_leaves_the_analog_rows_at_their_tier(
        tmp_path, monkeypatch, caplog):
    # The device rows were moved; the analog slabs are mapped later, with the same mapper.
    real = SessionDataRecorder._with_chain_times

    def only_the_analog_slabs_fail(columns, mapper):
        if mapper is not None and "samples" in columns:
            raise ArithmeticError("synthetic analog failure")
        return real(columns, mapper)

    monkeypatch.setattr(SessionDataRecorder, "_with_chain_times", staticmethod(only_the_analog_slabs_fail))
    rows, channels, _ = synthetic_rig()
    io_perf = 1000.0 + io_to_ni(IO_SECOND) + 0.003
    spool = IoAnalogSpool(tmp_path / "capture.h5")
    spool.append(_io_block(io_perf, boot=IO_BOOT, sequence=int(IO_SECOND * 1e6) // 2_000), io_perf + RECEIVE_LAG)

    with caplog.at_level("ERROR"):
        result, session_dir = _chain_session(
            tmp_path, 83, rows, channels, io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record(),
            io_analog_snapshot=spool.close())

    assert result["boardClockChain"]["applied"]["applied"] is True
    with _analog_h5(session_dir) as published:
        assert published["board_8/instance_0/samples"].shape[0] == 1
        assert np.isnan(published["board_8/instance_0/board_ni_seconds"][:]).all()
        assert published["board_8/instance_0/event_perf_time"][0] == pytest.approx(io_perf)
    assert "synthetic analog failure" in caplog.text


def test_the_pressure_ring_keeps_the_board_boot():
    recorder = _recorder()
    try:
        for boot in (0xB007, None):
            recorder._on_device_message(
                SystemStatusMessageKind.PRESSURE_READING,
                SimpleNamespace(instance=0, pressure=1, board_boot_id=boot, event_perf_time=10.0), 10.0, 100.0)
        assert recorder._pressure.snapshot()["board_boot_id"].tolist() == [0xB007, -1]
    finally:
        recorder.close()


def test_with_no_mapper_the_device_rows_are_the_same_rows():
    row = _timed_row("PELLET_SENT", PELLET_BOOT, 1, 2_000_000, 1020.0, aligned=1019.9)

    rows, ni_seconds = SessionDataRecorder._apply_chain_tier((row,), None)

    assert rows == (row,) and ni_seconds == [None]


def test_the_chain_does_not_write_to_the_columns_it_is_given():
    # A finalization that failed is retried from the same snapshot, which must still be as captured.
    mapper = SimpleNamespace(ni_seconds_array=lambda boots, board_us: np.array([5.0]),
                             perf_times=lambda ni_seconds: ni_seconds + 1000.0)
    captured = {"event_perf_time": np.array([1.0]), "board_boot_id": np.array([7]), "board_time_us": np.array([9])}

    moved = SessionDataRecorder._with_chain_times(captured, mapper)

    assert moved["event_perf_time"].tolist() == [1005.0] and moved["board_ni_seconds"].tolist() == [5.0]
    assert captured["event_perf_time"].tolist() == [1.0] and "board_ni_seconds" not in captured


def test_recorded_chain_reads_pass_the_validators_chain_checks(tmp_path):
    # The recorder and the validator must agree on what a chain read of io_digital.csv is.
    rows, channels, _ = synthetic_rig(tone_pellet_times=(15.25,))
    io_perf = 1000.0 + io_to_ni(IO_SECOND) + 0.003
    digital = _PressureRing(4, fields=_IO_DIGITAL_FIELDS)
    digital.append((io_perf, io_perf + 1000.0, 8, 1, _BOARD_TIMESTAMP_KINDS.index("observed"), 0, io_perf, io_perf,
                    IO_BOOT, 1, int(IO_SECOND * 1e6)))

    _, session_dir = _chain_session(
        tmp_path, 86, rows, channels, io_digital_columns=digital.snapshot(),
        io_channel_map=NUCLEO_H1_CHANNEL_MAP.as_record())

    _, digital_rows = _csv_rows(session_dir / "streams" / "io_digital.csv")
    assert digital_rows[0]["event_timestamp_method"] == "board_clock_chain"
    report = validate_session(session_dir, profile=ValidationProfile.FAST, selected_rules=("io_module.streams",))
    rule = next(item for item in report.results if item.rule_id == "io_module.streams")
    assert rule.status.value == "pass", rule.message
    assert rule.observed["digital_chain_rows"] == 1


def test_a_recorded_chain_session_passes_the_board_time_rule(tmp_path):
    # The recorder and the validator must agree on what a chain row is.
    rows, channels, _ = synthetic_rig(tone_pellet_times=(15.25,))

    result, session_dir = _chain_session(tmp_path, 81, rows, channels)

    assert result["boardClockChain"]["applied"]["rows"] > 0
    report = validate_session(session_dir, profile=ValidationProfile.FAST)
    rule = next(item for item in report.results if item.rule_id == "events.board_time")
    assert rule.status.value == "pass", rule.message
    assert rule.observed["chain_rows"] == result["boardClockChain"]["applied"]["rows"]


# --- Data lost mid-session, and a file that cannot be written ---------------------------------

def test_a_long_run_of_missing_analog_blocks_makes_the_session_incomplete(tmp_path):
    # A CAN loss and its recovery: 0.1 s and more of the stream is not there.
    def post(recorder):
        _stream(recorder, (1, 2, 60, 61))

    result, _ = _record(tmp_path, 91, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES)

    analog = _sources(result)["io_module.analog"]
    assert analog["diagnostics"]["gapBlocks"] == 57
    assert "57 analog block(s) missing" in analog["failure"] and "0.114 s" in analog["failure"]
    assert result["sessionComplete"] is False


def test_a_span_with_no_digital_read_makes_the_session_incomplete(tmp_path):
    def post(recorder):
        _post_digital(recorder, _digital(0, 10.1, sequence=1), 10.1)
        _post_digital(recorder, _digital(0, 12.5, sequence=2), 12.5)
        _post_digital(recorder, _digital(0, 12.9, sequence=3), 12.9)

    result, _ = _record(tmp_path, 92, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES,
                        end_perf=13.0)

    digital = _sources(result)["io_module.digital"]
    assert digital["failure"] == "board 8 sent no digital reads from +0.100 s to +2.500 s"
    assert result["sessionComplete"] is False


def test_reads_the_ring_dropped_are_retention_and_not_a_span_with_no_reads(tmp_path):
    # B13-03: the older reads went from a full ring, so they were sent; the drop is reported once.
    def post(recorder):
        for tick in range(1, 30):
            _post_digital(recorder, _digital(0, 10.0 + tick * 0.1, sequence=tick), 10.0 + tick * 0.1)

    result, _ = _record(tmp_path, 95, post, recorder_kwargs={**_io_hardware(), "io_digital_capacity": 10},
                        source_manifest=IO_SOURCES, end_perf=13.0)

    assert _sources(result)["io_module.digital"]["failure"] is None
    assert [(item["stream"], item["dropped"]) for item in result["retentionLimited"]] == [("io_digital.csv", 19)]


def test_a_span_with_no_digital_read_after_the_ring_rolled_is_still_lost(tmp_path):
    # The ring keeps the last 10: 10.6 to 11.0, then 12.5 to 12.9. Only the span between them was not sent.
    def post(recorder):
        times = [10.0 + tick * 0.1 for tick in range(1, 11)] + [12.5 + tick * 0.1 for tick in range(5)]
        for sequence, perf in enumerate(times, start=1):
            _post_digital(recorder, _digital(0, perf, sequence=sequence), perf)

    result, _ = _record(tmp_path, 96, post, recorder_kwargs={**_io_hardware(), "io_digital_capacity": 10},
                        source_manifest=IO_SOURCES, end_perf=13.0)

    assert _sources(result)["io_module.digital"]["failure"] == "board 8 sent no digital reads from +1.000 s to +2.500 s"
    assert result["sessionComplete"] is False


def test_digital_reads_every_100_ms_lose_nothing(tmp_path):
    def post(recorder):
        for tick in range(1, 30):
            _post_digital(recorder, _digital(0, 10.0 + tick * 0.1, sequence=tick), 10.0 + tick * 0.1)

    result, _ = _record(tmp_path, 93, post, recorder_kwargs=_io_hardware(), source_manifest=IO_SOURCES,
                        end_perf=13.0)

    assert _sources(result)["io_module.digital"]["failure"] is None


@pytest.mark.parametrize("stream", ["io_analog.h5", "io_digital.csv"])
def test_an_io_file_that_cannot_be_written_fails_its_source_and_not_the_session(tmp_path, monkeypatch, stream):
    real = recorder_module.atomic_publish_file

    def failing(path, *args, **kwargs):
        if Path(path).name == stream:
            raise OSError(28, "No space left on device")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(recorder_module, "atomic_publish_file", failing)

    def post(recorder):
        _stream(recorder, (1, 2, 3))
        _post_digital(recorder, _digital(0, 10.5, sequence=1), 10.5)

    result, session_dir = _record(tmp_path, 94, post, recorder_kwargs=_io_hardware(),
                                  source_manifest=IO_SOURCES)

    source = _sources(result)["io_module.analog" if stream == "io_analog.h5" else "io_module.digital"]
    assert f"{stream} could not be written: OSError" in source["failure"]
    assert result["sessionComplete"] is False
    # The rest of the session is published, and the recorder is free for the next one.
    assert (session_dir / "streams" / "alignment.json").is_file()
    assert (session_dir / "streams" / "device.csv").is_file()


def test_the_analog_spool_is_not_inherited_by_child_processes(tmp_path):
    spool = IoAnalogSpool(tmp_path / "capture.h5")
    try:
        spool.append(_io_block(10.5, sequence=1), 10.5)
        deadline = time.monotonic() + 5.0
        while spool._file is None and time.monotonic() < deadline:
            time.sleep(0.01)
        handle = spool._file.id.get_vfd_handle()
        assert not os.get_inheritable(handle)
    finally:
        spool.close()
