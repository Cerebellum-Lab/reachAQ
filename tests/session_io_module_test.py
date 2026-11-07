"""The IO module's digital stream in the session recording, apart from the device ring.

``GPIO_READ`` arrives at the module's 10 Hz periodic read plus every digital input edge, up to
the board's 2,000/s cap, so it cannot share the 200,000-row device ring: it has a numeric ring of
its own, as the pellet board's FSR samples do. Commands, results and pulse status are rare and
stay in device.csv. These tests pin where each message goes and what io_digital.csv carries.
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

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
    IoPulseStatus,
)
from reachaq.device.io_module_protocol import NUCLEO_H1_CHANNEL_MAP
from reachaq.device.socketcan_jerrycan import JerryCANTimestampKind
from reachaq.app.model.session_boundary import SessionBoundary
from reachaq.app.model.session_data_recorder import (
    SessionDataRecorder,
    _BOARD_TIMESTAMP_KINDS,
    _IO_DIGITAL_FIELDS,
    _PRESSURE_FIELDS,
    _PressureRing,
)

DIGITAL = SystemStatusMessageKind.IO_DIGITAL_STATE
ANALOG = SystemStatusMessageKind.IO_ANALOG_BLOCK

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
            frames=None):
    """Arm, start, post, stop with the real writer. Returns (stop's result, the session directory)."""
    project = _project(tmp_path, session)
    session_dir = Path(project.get_session_path().location)
    if frames is not None:
        session_dir.mkdir(parents=True, exist_ok=True)
        Path(project.get_frame_timing_path()).write_text(frames, encoding="utf-8")
    recorder = _recorder(**(recorder_kwargs or {}))
    try:
        recorder.arm(project)
        if before_start is not None:
            before_start(recorder)
        recorder.commit_start(START_PERF, START_WALL, boundary=(
            SessionBoundary(session_id=project.short_id, primary_camera="left", primary_frame_id=100,
                            start_perf_time=START_PERF, start_wall_time=START_WALL, camera_when=1.0)
            if boundary else None
        ))
        post(recorder)
        result = recorder.stop(11.0)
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
    assert all(row["board_ni_seconds"] == "" for row in rows)  # the chain fills it, in a later task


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


def test_ring_holds_two_hundred_thousand_rows_by_default():
    recorder = _recorder()
    try:
        assert recorder._device_rows.maxlen == 200_000
        assert recorder._device_event_capacity == 200_000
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
    assert device_header == DEVICE_HEADER
    assert pressure_header == PRESSURE_HEADER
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
    assert alignment["schemaVersion"] == 3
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
