import csv
import hashlib
import json
import logging
import os
import subprocess
import time as stdlib_time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from reachaq.core import (
    ObservableObject,
    ProjectInfo,
    SystemCommandKind,
    SystemStatusMessageKind,
)
from reachaq.app.model import session_data_recorder
from reachaq.app.model.session_boundary import SessionBoundary
from reachaq.app.model.session_data_recorder import SessionDataRecorder
from reachaq.session_validation import ValidationProfile, validate_session


class _EventSource(ObservableObject):
    LAST_FEEDBACK_SAMPLE = "last_feedback_sample"

    def __init__(self, *event_names):
        super().__init__(event_names)


def test_inactive_session_log_handler_does_not_consume_the_runtime_clock(
    monkeypatch,
):
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    monkeypatch.setattr(
        session_data_recorder,
        "time",
        SimpleNamespace(
            perf_counter=lambda: (_ for _ in ()).throw(
                AssertionError("clock must not be read")
            ),
            time=stdlib_time.time,
        ),
    )
    try:
        recorder.add_current_log(100.0, "outside a recording")
    finally:
        recorder.close()


def test_session_log_handler_filters_raw_can_frames_but_keeps_can_warnings():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    recorder._armed = True
    try:
        for level, message in (
            (9, "raw frame"),
            (logging.WARNING, "CAN warning"),
        ):
            recorder._log_handler.emit(
                logging.LogRecord(
                    "can.bus",
                    level,
                    __file__,
                    1,
                    message,
                    (),
                    None,
                )
            )

        messages = [row[2] for row in recorder._log_rows]

        assert all("raw frame" not in message for message in messages)
        assert any("CAN warning" in message for message in messages)
    finally:
        recorder.close()


def test_device_event_does_not_serialize_container_index_method():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    try:
        recorder._append_device_event(
            10.0,
            100.0,
            "inbound",
            SystemStatusMessageKind.STIMULUS_INPUTS,
            [False, False, False, False],
            None,
            None,
        )

        assert recorder._device_rows[0][7] is None
    finally:
        recorder.close()


def test_board_timed_device_event_preserves_receive_and_event_clocks():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    source = SimpleNamespace(
        index=10_200_000_000,
        timestamp_ns=100_200_000_000,
        event_perf_time=10.1,
        timestamp_method="board_clock_affine",
        timing_confidence="board_timestamp",
        board_boot_id=7,
        board_sequence=12,
        board_time_us=4_000_000,
        board_timestamp_kind="physical_start",
        board_aligned_perf_time=10.1,
        board_clock_model_id="board-7-g2",
        board_clock_uncertainty_seconds=0.0002,
        board_sequence_status={"gap": 0},
    )
    try:
        recorder._on_device_message(
            SystemStatusMessageKind.TONE_STATUS,
            source,
            10.25,
            100.25,
        )

        row = recorder._device_rows[0]
        assert row[0] == pytest.approx(10.1)
        assert row[9] == pytest.approx(10.2)
        assert row[10] == pytest.approx(100.2)
        assert row[12:16] == (7, 12, 4_000_000, "physical_start")
        assert row[20:] == (
            pytest.approx(10.1),
            "board_clock_affine",
            "board_timestamp",
        )
    finally:
        recorder.close()


def test_external_process_event_retains_acquisition_timestamp_and_frame_id():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    recorder._armed = True
    recorder._start_perf = 10.0
    recorder._start_wall = 100.0
    recorder._event_capture_enabled = True
    try:
        assert recorder.capture_external_event(
            "stimCameraFirstReach",
            {"stim_frame_id": 42},
            perf_time=10.25,
            event_index=42,
            timestamp_method="stim_camera_acquired_frame_perf_time",
        )
        row = recorder._event_queue.get_nowait()
        assert row[:5] == (10.25, 100.25, "stimCameraFirstReach", None, 42)
        assert json.loads(row[5]) == {"stim_frame_id": 42}
        assert row[6] == "stim_camera_acquired_frame_perf_time"
    finally:
        recorder.close()


def test_pellet_stimulus_lines_are_labeled_for_tone_confirmation():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    try:
        recorder._on_device_message(
            SystemStatusMessageKind.STIMULUS_INPUTS,
            [True, False, True, False],
            10.0,
            100.0,
        )

        payload = json.loads(recorder._device_rows[0][8])
        assert payload == {
            "tone1": True,
            "tone2": False,
            "stim2": True,
            "stim3": False,
        }
    finally:
        recorder.close()


def test_structured_device_ledger_captures_decoded_input_and_output():
    handler = _EventSource("decoded_message_received")
    hardware = _EventSource("device_event")
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(
        object(),
        laser,
        system_message_handler=handler,
        hardware_model=hardware,
    )
    recorder._armed = True
    try:
        handler.decoded_message_received(
            SystemStatusMessageKind.STIMULUS_INPUTS,
            {"tone1": True},
            10.0,
            100.0,
        )
        hardware.device_event(
            "outbound",
            SystemCommandKind.PLAY_TONE,
            (7000, 100),
            "token-1",
            "PELLET_DEVICE",
            10.1,
            100.1,
        )
        handler.decoded_message_received(
            SystemStatusMessageKind.ACKNOWLEDGE,
            ("token-1", 10.15),
            10.2,
            100.2,
        )

        rows = tuple(recorder._device_rows)

        assert len(rows) == 3
        assert rows[0][2:5] == ("inbound", "STIMULUS_INPUTS", "")
        assert json.loads(rows[0][8]) == {"tone1": True}
        assert rows[1][2:6] == (
            "outbound",
            "PLAY_TONE",
            "PELLET_DEVICE",
            "token-1",
        )
        assert json.loads(rows[1][8]) == [7000, 100]
        assert rows[2][2:6] == (
            "inbound",
            "ACKNOWLEDGE",
            "",
            "token-1",
        )
    finally:
        recorder.close()


def test_a_refused_command_row_carries_its_token_and_the_boards_code():
    from reachaq.core import Motor
    from reachaq.device import CommandRefusal, RefusedCommandClass

    handler = _EventSource("decoded_message_received")
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser, system_message_handler=handler)
    recorder._armed = True
    refusal = CommandRefusal(
        token="token-1", error=-16, command=SystemCommandKind.SEND_PELLET,
        step="{'predefined': 'send'}", command_class=RefusedCommandClass.FIXED_XYZ,
        motors=(Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR),
    )
    try:
        handler.decoded_message_received(
            SystemStatusMessageKind.COMMAND_REFUSED,
            ("token-1", 10.15, refusal),
            10.2,
            100.2,
        )

        (row,) = tuple(recorder._device_rows)
        assert row[2:6] == ("inbound", "COMMAND_REFUSED", "", "token-1")
        payload = json.loads(row[8])
        assert payload[0] == "token-1"
        assert payload[2]["error"] == -16
        assert payload[2]["command"] == int(SystemCommandKind.SEND_PELLET)  # IntEnum: by value
    finally:
        recorder.close()


def test_device_events_are_buffered_before_record_is_armed():
    handler = _EventSource("decoded_message_received")
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(
        object(),
        laser,
        system_message_handler=handler,
    )
    try:
        handler.decoded_message_received(
            SystemStatusMessageKind.STIMULUS_INPUTS,
            {"tone1": True},
            10.0,
            100.0,
        )

        assert len(recorder._device_rows) == 1
        assert recorder._device_rows[0][3] == "STIMULUS_INPUTS"
    finally:
        recorder.close()


def test_laser_output_state_is_preserved_as_a_structured_event():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    recorder._armed = True
    try:
        laser.trace_received(SimpleNamespace(
            x_values=(0.0,),
            command_volts=(),
            diode_volts=(),
            command_copy_volts=(),
            channel_id=SimpleNamespace(value=1),
            source="output state",
            output_name="shutter_open",
            output_value=1.0,
        ))

        assert recorder._laser_rows[0][8:10] == ("shutter_open", 1.0)
        assert recorder._laser_rows[0][10:] == (
            "", "{}", "laser_event_perf_counter", "host_timestamp",
        )
    finally:
        recorder.close()


def test_device_rows_are_written_in_receive_time_order(tmp_path):
    # Rows reach the recorder in callback order, which is not receive order: on
    # christielab10 a servo status received after three motor statuses was
    # recorded before them, and every session failed events.alignment.
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=1,
    )
    nidaq_chunk = (
        np.arange(4, dtype=np.int64),
        np.array([9.9, 10.0, 11.0, 12.1]),
        np.array([99.9, 100.0, 101.0, 102.1]),
        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
        ("force",),
        1000.0,
        1,
        0,
        0,
    )

    SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        12.0,
        (
            (10.3, 100.3, 0, 1, 2, 3),
            (10.1, 100.1, 1, 4, 5, 6),
            (10.2, 100.2, 0, 7, 8, 9),
        ),
        (),
        (),
        (nidaq_chunk,),
    )

    session_dir = tmp_path / "20260102" / "test" / "session001"
    with (session_dir / "streams" / "device.csv").open(newline="") as stream:
        perf = [float(row["perf_time"]) for row in csv.DictReader(stream)]
    assert perf == [10.1, 10.2, 10.3]


def _manual_laser_row(perf, event, source, operation_id="manual-a"):
    method, confidence = (
        ("manual_pulse_call_perf_counter", "before_output_start")
        if source == "manual pulse"
        else ("laser_event_perf_counter", "host_timestamp")
    )
    return (
        perf, 90.0 + perf, event, 1, source, 1.0, float("nan"), float("nan"),
        "", None, operation_id if source == "manual pulse" else "", "{}",
        method, confidence,
    )


def _write_laser_rows(tmp_path, laser_rows, nidaq_chunk):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 9, 30, 12, 0, 0),
        session=1,
    )
    SessionDataRecorder._write_session(
        project, 10.0, 100.0, 12.0, (), laser_rows, (), (nidaq_chunk,),
    )
    session_dir = tmp_path / "20260930" / "test" / "session001"
    with (session_dir / "streams" / "laser.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def _nidaq_chunk(indices, perf):
    return (
        np.array(indices, dtype=np.int64),
        np.array(perf),
        np.array(perf) + 90.0,
        np.zeros((1, len(perf)), dtype=np.float32),
        ("force",),
        1000.0,
        1,
        0,
        0,
    )


def test_laser_rows_are_written_in_time_order(tmp_path):
    # A manual Run Pulse's waveform is told once the train has ended, stamped
    # with the time the pulse was asked for (LaserModel.run_pulse_train):
    # after any laser row told while it ran. laser.csv is a time series on
    # perf_time, as device.csv is, and rows at the same time keep the order
    # they were told.
    rows = _write_laser_rows(tmp_path, (
        (10.5, 100.5, "feedback", 1, "", 1.0, 2.0, 3.0),
        _manual_laser_row(10.2, "requested", "manual pulse"),
        _manual_laser_row(10.2, "trace", "internal pulse"),
        _manual_laser_row(10.3, "trace", "internal pulse"),
        _manual_laser_row(10.25, "completed", "manual pulse"),
    ), _nidaq_chunk([0, 1, 2, 3], [9.9, 10.0, 11.0, 12.1]))

    assert [(float(row["perf_time"]), row["event"]) for row in rows] == [
        (10.2, "requested"), (10.2, "trace"), (10.25, "completed"),
        (10.3, "trace"), (10.5, "feedback"),
    ]


def test_laser_csv_names_the_nidaq_sample_each_row_landed_within(tmp_path):
    # As pressure.csv does: both clocks are time.perf_counter, so this is a
    # lookup in the NI-DAQ timeline. A row before the first NI sample has
    # none, and says so with an empty cell.
    rows = _write_laser_rows(tmp_path, (
        _manual_laser_row(10.05, "requested", "manual pulse"),
        _manual_laser_row(10.5, "completed", "manual pulse"),
        _manual_laser_row(11.2, "trace", "internal pulse"),
    ), _nidaq_chunk([5, 6, 7], [10.1, 11.0, 12.1]))

    assert [row["nidaq_sample_index"] for row in rows] == ["", "5", "6"]


def test_a_laser_row_after_the_last_nidaq_sample_has_no_index(tmp_path):
    # It named the last NI sample, however long after it: the tail of every
    # session, and every row after an NI stream that stopped mid-recording.
    # The last sample covers one sample period, here 1 ms at 1 kHz.
    rows = _write_laser_rows(tmp_path, (
        _manual_laser_row(10.5, "requested", "manual pulse"),
        _manual_laser_row(11.0005, "completed", "manual pulse"),
        _manual_laser_row(11.5, "trace", "internal pulse"),
    ), _nidaq_chunk([0, 1, 2], [9.9, 10.0, 11.0]))

    assert [row["nidaq_sample_index"] for row in rows] == ["1", "2", ""]


def test_session_outputs_are_clipped_to_camera_boundaries(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=1,
    )
    start_perf = 10.0
    end_perf = 12.0
    nidaq_chunk = (
        np.arange(4, dtype=np.int64),
        np.array([9.9, 10.0, 11.0, 12.1]),
        np.array([99.9, 100.0, 101.0, 102.1]),
        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
        ("force",),
        1000.0,
        1,
        0,
        0,
    )

    SessionDataRecorder._write_session(
        project,
        start_perf,
        100.0,
        end_perf,
        (
            (9.9, 99.9, 0, 1, 2, 3),
            (10.0, 100.0, 1, 4, 5, 6),
            (12.1, 102.1, 0, 7, 8, 9),
        ),
        (
            (11.0, 101.0, "feedback", 0, "", 1.0, 2.0, 3.0),
        ),
        (
            (9.9, 99.9, "before"),
            (10.5, 100.5, "inside"),
            (12.1, 102.1, "after"),
        ),
        (nidaq_chunk,),
    )

    session_dir = tmp_path / "20260102" / "test" / "session001"
    with (session_dir / "streams" / "device.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]["offset_seconds"]) == 0.0
    assert rows[0]["direction"] == "inbound"
    assert rows[0]["kind"] == "MEASUREMENT_SAMPLE"
    assert json.loads(rows[0]["payload_json"])["switch"] == 1

    with (session_dir / "streams" / "laser.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]["offset_seconds"]) == 1.0

    with h5py.File(session_dir / "streams" / "nidaq.h5") as stream:
        assert stream.attrs["alignment"] == "first sample at or after primary camera first frame"
        assert stream["sample_index"][:].tolist() == [1, 2]
        assert stream["offset_seconds"][:].tolist() == [0.0, 1.0]
        assert stream["values"][:].tolist() == [[2.0, 3.0]]

    text = (session_dir / "logs" / "session.log").read_text()
    assert "inside" in text
    assert "before" not in text
    assert "after" not in text

    alignment = json.loads(
        (session_dir / "streams" / "alignment.json").read_text()
    )
    assert alignment["canonicalBoundary"]["startPerfTime"] == start_perf
    assert alignment["canonicalBoundary"]["endPerfTime"] == end_perf
    assert alignment["streams"]["nidaq"]["sampleCount"] == 2
    assert alignment["streams"]["nidaq"]["firstOffsetSeconds"] == 0.0
    assert alignment["streams"]["device"]["sampleCount"] == 1
    assert alignment["streams"]["laser"]["lastOffsetSeconds"] == 1.0
    assert alignment["streams"]["logs"]["sampleCount"] == 1


def test_empty_session_streams_still_have_alignment_metadata(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=2,
    )
    SessionDataRecorder._write_session(
        project,
        20.0,
        200.0,
        21.0,
        (),
        (),
        (),
        (),
    )

    streams = tmp_path / "20260102" / "test" / "session002" / "streams"
    alignment = json.loads((streams / "alignment.json").read_text())
    for stream in alignment["streams"].values():
        assert stream["sampleCount"] == 0
        assert stream["firstPerfTime"] is None
        assert stream["lastPerfTime"] is None
    with h5py.File(streams / "nidaq.h5") as output:
        assert output["sample_index"].size == 0
        assert output.attrs["recording_start_perf"] == 20.0
        assert output.attrs["recording_end_perf"] == 21.0


def test_camera_and_tone_edges_are_correlated_on_nidaq_timeline(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=3,
    )
    sample_rate = 1000.0
    indices = np.arange(100, 108, dtype=np.int64)
    perf = 9.999 + np.arange(8, dtype=np.float64) / sample_rate
    chunk = (
        indices,
        perf,
        100.0 + (perf - 10.0),
        np.array(
            (
                (0, 1, 0, 0, 1, 0, 0, 0),
                (0, 0, 0, 0, 1, 1, 0, 0),
            ),
            dtype=np.float32,
        ),
        ("cam_frames", "tone1"),
        sample_rate,
        1,
        0,
        0,
    )
    boundary = SessionBoundary(
        session_id=project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    )
    device_rows = (
        (
            10.0025,
            100.0025,
            "inbound",
            "STIMULUS_INPUTS",
            "PELLET_DEVICE",
            "status-1",
            None,
            None,
            json.dumps({"tone1": True}),
        ),
    )

    result = SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        10.006,
        device_rows,
        (),
        (),
        (chunk,),
        boundary=boundary,
    )

    camera = result["cameraNidaqAlignment"]
    assert camera["status"] == "matched"
    # Chunks without block stamps give no fit, so the epoch method runs, flagged as such.
    assert camera["confidence"] == "ambiguous_hardware_edge"
    assert camera["anchorMethod"] == "epoch_nearest_edge"
    assert camera["matchedSampleIndex"] == 101
    assert camera["signedOffsetSeconds"] == 0.0
    assert camera["edgePolarity"] == "rising"
    tone = result["toneConfirmation"]
    assert tone["status"] == "complete"
    assert tone["matched"][0]["channel"] == "tone1"
    assert tone["matched"][0]["sampleIndex"] == 104
    assert tone["matched"][0]["latencySeconds"] == pytest.approx(0.0005)
    assert tone["matched"][0]["physicalEventPerfTime"] == pytest.approx(10.003)
    assert tone["matched"][0]["recordingOffsetSeconds"] == pytest.approx(0.003)
    assert tone["matched"][0]["wallTimeUnixSeconds"] == pytest.approx(100.003)
    assert tone["matched"][0]["wallTimeUtc"] == "1970-01-01T00:01:40.003000Z"
    observation = tone["matched"][0]["observations"][0]
    assert observation["eventRecordingOffsetSeconds"] == pytest.approx(0.0025)
    assert observation["eventWallTimeUnixSeconds"] == pytest.approx(100.0025)
    frame = tone["matched"][0]["frameAssociation"]
    assert frame["status"] == "matched"
    assert frame["frameId"] == 44
    assert frame["recordedFrameIndex"] == 2
    assert frame["relation"] == "first_recorded_frame_at_or_after_event"
    assert frame["frameStartPerfTime"] == pytest.approx(10.003)
    assert frame["frameStartRecordingOffsetSeconds"] == pytest.approx(0.003)
    assert frame["frameStartWallTimeUnixSeconds"] == pytest.approx(100.003)
    assert frame["eventToFrameStartSeconds"] == pytest.approx(0.0)
    assert frame["nearestFrameId"] == 44
    assert frame["nearestFrameSignedOffsetSeconds"] == pytest.approx(0.0)
    assert frame["method"].startswith("nidaq_same_task_tone_edge")

    alignment = json.loads(
        (
            tmp_path
            / "20260102"
            / "test"
            / "session003"
            / "streams"
            / "alignment.json"
        ).read_text()
    )
    assert alignment["canonicalBoundary"]["primaryFrameId"] == 42
    assert alignment["canonicalBoundary"]["nidaqSampleIndex"] == 101
    assert alignment["schemaVersion"] == 4


def test_all_structured_events_receive_recorded_frame_alignment(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=8,
    )
    session_dir = Path(project.get_session_path().location)
    session_dir.mkdir(parents=True, exist_ok=True)
    timing_path = Path(project.get_frame_timing_path())
    timing_path.write_text(
        "frame_id,frame_when,frame_present_primary,"
        "frame_present_secondary,utc_when\n"
        "100,1,1,1,100.000\n"
        # The writer timestamp deliberately precedes the hardware exposure.
        # Generic events must use the NI exposure timeline when it is present.
        "101,2,1,1,100.004\n"
        "102,3,1,1,100.020\n",
        encoding="utf-8",
    )
    tracking_dir = session_dir / "streams" / "tracking"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    tracking_path = tracking_dir / "trial_000001_attempt_001.json"
    tracking_path.write_text(
        json.dumps({
            "schemaVersion": 1,
            "metadataGenerationId": project.short_id,
            "identity": {},
            "window": {"startPerf": 10.005, "endPerf": 10.015},
            "pelletState": {},
        }),
        encoding="utf-8",
    )
    boundary = SessionBoundary(
        session_id=project.short_id,
        primary_camera="left",
        primary_frame_id=100,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1.0,
    )
    device_rows = ((
        10.005,
        100.005,
        "inbound",
        "PELLET_LOAD",
        "PELLET_DEVICE",
        "device-1",
        None,
        None,
        json.dumps(104.0),
    ),)
    laser_rows = ((
        10.015,
        100.015,
        "state",
        "laser_1",
        "device",
        None,
        None,
        None,
        "enabled",
        1.0,
    ),)
    trial_records = ({
        "send_perf_time": 10.005,
        "send_wall_time": 100.005,
        "send_ack_perf_time": 10.015,
        "send_ack_wall_time": 100.015,
    },)
    event_rows = ((
        10.005,
        100.005,
        "pelletSendBegin",
        1205,
        10_005_000_000,
        json.dumps({"trial": 1}),
        "event_info_perf_counter_ns",
    ),)
    sample_rate = 1000.0
    perf = 9.999 + np.arange(25, dtype=np.float64) / sample_rate
    indices = np.arange(25, dtype=np.int64)
    cam_frames = np.zeros(25, dtype=np.float32)
    cam_frames[1:7] = 1.0
    cam_frames[14:21] = 1.0
    nidaq_chunks = ((
        indices,
        perf,
        100.0 + (perf - 10.0),
        cam_frames[np.newaxis, :],
        ("cam_frames",),
        sample_rate,
        1,
        0,
        0,
    ),)

    SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        10.02,
        device_rows,
        laser_rows,
        (),
        nidaq_chunks,
        boundary=boundary,
        trial_records=trial_records,
        event_rows=event_rows,
    )

    with (session_dir / "streams" / "device.csv").open(newline="") as stream:
        device = next(csv.DictReader(stream))
    assert device["frame_id"] == "101"
    assert device["recorded_frame_index"] == "1"
    assert float(device["event_to_frame_start_seconds"]) == pytest.approx(0.001)
    assert device["alignment_confidence"] == "host_timestamp"
    assert "nidaq_camera_exposure_timeline" in device["alignment_method"]

    with (session_dir / "streams" / "events.csv").open(newline="") as stream:
        event = next(csv.DictReader(stream))
    assert event["event_name"] == "pelletSendBegin"
    assert event["frame_id"] == "101"
    assert event["recorded_frame_index"] == "1"
    assert event["timestamp_method"] == "event_info_perf_counter_ns"

    with (session_dir / "streams" / "laser.csv").open(newline="") as stream:
        laser = next(csv.DictReader(stream))
    assert laser["frame_id"] == "102"
    assert laser["recorded_frame_index"] == "2"

    trial = json.loads(
        (session_dir / "streams" / "trials.jsonl").read_text().strip()
    )
    assert trial["event_alignment"]["send"]["frameAssociation"]["frameId"] == 101
    assert (
        trial["event_alignment"]["sendAcknowledged"]["frameAssociation"]["frameId"]
        == 102
    )

    tracking = json.loads(tracking_path.read_text())
    assert tracking["eventAlignment"]["windowStart"]["frameAssociation"]["frameId"] == 101
    assert tracking["eventAlignment"]["windowEnd"]["frameAssociation"]["frameId"] == 102

    alignment = json.loads(
        (session_dir / "streams" / "alignment.json").read_text()
    )
    assert "all discrete structured" in alignment["eventAlignmentContract"]["scope"]


def test_tone_correlation_uses_session_pulses_and_groups_can_observations():
    sample_rate = 1000.0
    perf = 9.998 + np.arange(155, dtype=np.float64) / sample_rate
    indices = np.arange(perf.size, dtype=np.int64)
    tone1 = np.zeros(perf.size, dtype=np.float32)
    tone1[1] = 1.0  # Short artifact before Record.
    tone1[5:8] = 1.0  # Valid 3 ms pulse beginning at 10.003.
    tone1[10] = 1.0  # Short artifact within the saved session.
    tone1[153] = 1.0  # Short artifact after Stop.
    chunks = ((
        indices,
        perf,
        100.0 + (perf - 10.0),
        tone1[np.newaxis, :],
        ("tone1",),
        sample_rate,
        1,
        0,
        0,
    ),)
    rows = (
        (
            10.0025, 100.0025, "outbound", "PLAY_TONE",
            "PELLET_DEVICE", "sequence-1", None, None,
            json.dumps([5000, 300]),
        ),
        (
            10.004, 100.004, "inbound", "TONE_STATUS",
            "PELLET_DEVICE", "tone-1", None, None,
            json.dumps({"frequency_hz": 5000, "time_remaining_ms": 300}),
        ),
        (
            10.108, 100.108, "inbound", "STIMULUS_INPUTS",
            "PELLET_DEVICE", "gpio-1", None, None,
            json.dumps({"tone1": True}),
        ),
    )

    result = SessionDataRecorder._correlate_tone_confirmations(
        rows,
        chunks,
        start_perf=10.0,
        end_perf=10.15,
    )

    assert result["status"] == "complete"
    assert result["signalQuality"] == "artifacts_detected"
    assert result["artifactCount"] == 1
    assert result["artifacts"][0]["perfTime"] == pytest.approx(10.008)
    assert result["unmatchedEdges"] == []
    assert result["unmatchedEvents"] == []
    assert len(result["matched"]) == 1
    match = result["matched"][0]
    assert match["kind"] == "TONE_STATUS"
    assert match["edgePerfTime"] == pytest.approx(10.003)
    assert match["alignedEventPerfTime"] == pytest.approx(10.003)
    assert match["pulseDurationSeconds"] == pytest.approx(0.003)
    assert {item["kind"] for item in match["observations"]} == {
        "PLAY_TONE",
        "TONE_STATUS",
        "STIMULUS_INPUTS",
    }


def test_idle_tone_status_rearms_same_frequency_correlation():
    sample_rate = 1000.0
    perf = 10.0 + np.arange(20, dtype=np.float64) / sample_rate
    tone2 = np.zeros(perf.size, dtype=np.float32)
    tone2[2:5] = 1.0
    tone2[12:15] = 1.0
    chunks = ((
        np.arange(perf.size, dtype=np.int64),
        perf,
        100.0 + (perf - 10.0),
        tone2[np.newaxis, :],
        ("tone2",),
        sample_rate,
        1,
        0,
        0,
    ),)
    tone_status = lambda when, frequency, remaining: (
        when,
        100.0 + (when - 10.0),
        "inbound",
        "TONE_STATUS",
        "PELLET_DEVICE",
        "tone",
        None,
        None,
        json.dumps({
            "frequency_hz": frequency,
            "time_remaining_ms": remaining,
        }),
    )
    rows = (
        tone_status(10.003, 6000, 300),
        tone_status(10.006, 0, 0),
        tone_status(10.013, 6000, 300),
    )

    result = SessionDataRecorder._correlate_tone_confirmations(
        rows,
        chunks,
        start_perf=10.0,
        end_perf=10.019,
    )

    assert result["status"] == "complete"
    assert len(result["matched"]) == 2
    assert all(match["kind"] == "TONE_STATUS" for match in result["matched"])


def test_camera_alignment_matches_falling_square_wave_transition():
    sample_rate = 1000.0
    indices = np.arange(200, 207, dtype=np.int64)
    perf = 19.998 + np.arange(7, dtype=np.float64) / sample_rate
    chunk = (
        indices,
        perf,
        200.0 + (perf - 20.0),
        np.array(((1, 1, 0, 0, 1, 1, 0),), dtype=np.float32),
        ("cam_frames",),
        sample_rate,
        2,
        0,
        0,
    )
    boundary = SessionBoundary(
        session_id="trial-square-wave",
        primary_camera="left",
        primary_frame_id=44,
        start_perf_time=20.0,
        start_wall_time=200.0,
        camera_when=2_000_000.0,
    )

    alignment = SessionDataRecorder._match_camera_nidaq_edge(
        boundary,
        20.0,
        (chunk,),
    )

    assert alignment["status"] == "matched"
    assert alignment["confidence"] == "ambiguous_hardware_edge"
    assert alignment["anchorMethod"] == "epoch_nearest_edge"
    assert alignment["matchedSampleIndex"] == 202
    assert alignment["signedOffsetSeconds"] == 0.0
    assert alignment["edgePolarity"] == "falling"


def test_missing_cam_frames_is_explicitly_host_estimated():
    chunk = (
        np.arange(3, dtype=np.int64),
        np.array((9.999, 10.0, 10.001)),
        np.array((99.999, 100.0, 100.001)),
        np.zeros((1, 3), dtype=np.float32),
        ("barcode",),
        1000.0,
        1,
        0,
        0,
    )

    alignment = SessionDataRecorder._match_camera_nidaq_edge(
        None,
        10.0,
        (chunk,),
    )

    assert alignment["status"] == "host_estimated"
    assert alignment["confidence"] == "host_estimated"
    assert alignment["matchedSampleIndex"] == 1


def test_device_event_overrun_is_retention_not_an_incomplete_session(
    tmp_path,
):
    """The ring is a retention window, so rolling it is not a fault.

    It rolls because the session outlived the buffer, which says nothing
    about whether the cameras, the pose path or the writers did their
    job. The loss is still reported, under retentionLimited.
    """
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=4,
    )

    result = SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        11.0,
        (),
        (),
        (),
        (),
        device_event_overruns=3,
    )

    assert result["sessionComplete"] is True
    assert result["incompleteReasons"] == ()
    assert result["retentionLimited"] == [{
        "source": "device_events",
        "stream": "device.csv",
        "dropped": 3,
        "reason": "session outlived the decoded device event ring",
    }]
    alignment = json.loads(
        (
            tmp_path
            / "20260102"
            / "test"
            / "session004"
            / "streams"
            / "alignment.json"
        ).read_text()
    )
    assert alignment["sessionComplete"] is True
    assert alignment["deviceEventOverruns"] == 3
    assert alignment["retentionLimited"][0]["dropped"] == 3


def test_enabled_source_manifest_contains_final_paths_counts_and_health(
    tmp_path,
):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=5,
    )
    session_dir = Path(project.get_session_path().location)
    session_dir.mkdir(parents=True, exist_ok=True)
    camera_path = session_dir / "session005_left.mp4"
    camera_path.touch()
    chunk = (
        np.arange(3, dtype=np.int64),
        np.array((10.0, 10.001, 10.002)),
        np.array((100.0, 100.001, 100.002)),
        np.zeros((1, 3), dtype=np.float32),
        ("barcode",),
        1000.0,
        1,
        2,
        4,
    )
    sources = (
        {
            "id": "camera.left",
            "kind": "camera",
            "path": "placeholder",
            "runtimeState": "ready",
        },
        {
            "id": "nidaq.barcode",
            "kind": "nidaq_digital",
            "path": "streams/nidaq.h5",
            "runtimeState": "ready",
        },
        {
            "id": "device",
            "kind": "decoded_can_and_device_events",
            "path": "streams/device.csv",
            "runtimeState": "ready",
        },
    )

    result = SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        10.002,
        (),
        (),
        (),
        (chunk,),
        source_manifest=sources,
        source_results={
            "camera.left": {
                "sampleCount": 3,
                "path": camera_path.relative_to(session_dir).as_posix(),
                "failure": "",
            },
        },
    )

    manifest = {
        source["id"]: source
        for source in result["enabledSources"]
    }
    assert manifest["camera.left"]["path"] == "session005_left.mp4"
    assert manifest["camera.left"]["sampleCount"] == 3
    assert manifest["camera.left"]["firstOffsetSeconds"] == 0.0
    assert manifest["camera.left"]["lastOffsetSeconds"] == pytest.approx(0.002)
    assert (
        manifest["camera.left"]["timingSource"]
        == "canonical_camera_boundary"
    )
    assert manifest["camera.left"]["persistenceStatus"] == "written"
    assert manifest["nidaq.barcode"]["sampleCount"] == 3
    assert manifest["nidaq.barcode"]["firstOffsetSeconds"] == 0.0
    assert manifest["nidaq.barcode"]["gapCount"] == 2
    assert manifest["nidaq.barcode"]["overrunCount"] == 4
    assert len(manifest["nidaq.barcode"]["warnings"]) == 2
    assert result["sessionComplete"] is True
    assert manifest["device"]["sampleCount"] == 0
    assert manifest["device"]["persistenceStatus"] == "written"


def test_trial_ledger_is_written_on_the_canonical_session_timeline(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=6,
    )
    records = (
        {
            "session_id": project.short_id,
            "operation_id": "send-1",
            "trial_id": 10,
            "attempt_id": 1,
            "attempt_label": "10.1",
            "send_perf_time": 10.25,
            "send_wall_time": 100.25,
            "send_ack_perf_time": 10.5,
            "outcome": "success",
        },
        {
            "session_id": project.short_id,
            "operation_id": "outside",
            "trial_id": 11,
            "attempt_id": 1,
            "attempt_label": "11.1",
            "send_perf_time": 12.1,
            "send_wall_time": 102.1,
            "outcome": "incomplete",
        },
    )
    summary = {
        "physical_attempts": 1,
        "trials_completed": 1,
    }

    result = SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        12.0,
        (),
        (),
        (),
        (),
        source_manifest=({
            "id": "trials",
            "kind": "pellet_trial_ledger",
            "path": "streams/trials.jsonl",
            "runtimeState": "ready",
        },),
        trial_records=records,
        trial_summary=summary,
    )

    streams = tmp_path / "20260102" / "test" / "session006" / "streams"
    written = tuple(
        json.loads(line)
        for line in (streams / "trials.jsonl").read_text().splitlines()
    )
    assert len(written) == 1
    assert written[0]["attempt_label"] == "10.1"
    assert written[0]["send_offset_seconds"] == 0.25
    written_summary = json.loads((streams / "trial_summary.json").read_text())
    assert written_summary == {
        **summary,
        "metadata_generation_id": f"{project.short_id}-legacy",
    }

    alignment = json.loads((streams / "alignment.json").read_text())
    assert alignment["streams"]["trials"]["sampleCount"] == 1
    assert alignment["streams"]["trials"]["firstOffsetSeconds"] == 0.25
    trial_source = result["enabledSources"][0]
    assert trial_source["id"] == "trials"
    assert trial_source["sampleCount"] == 1
    assert trial_source["persistenceStatus"] == "written"


def test_post_analysis_trial_ledger_replaces_pending_records_atomically(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=7,
    )
    SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        12.0,
        (), (), (), (),
        trial_records=({
            "session_id": project.short_id,
            "operation_id": "send-1",
            "trial_id": 1,
            "attempt_id": 1,
            "attempt_label": "1.1",
            "send_perf_time": 10.25,
            "outcome": "pending_analysis",
        },),
        trial_summary={"pending_analysis_attempts": 1},
    )

    SessionDataRecorder.update_persisted_trial_ledger(
        project,
        ({
            "session_id": project.short_id,
            "operation_id": "send-1",
            "trial_id": 1,
            "attempt_id": 1,
            "attempt_label": "1.1",
            "send_perf_time": 10.25,
            "outcome": "success",
            "reach_count": 1,
        },),
        {"pending_analysis_attempts": 0, "scored_trials": 1},
    )

    streams = tmp_path / "20260102" / "test" / "session007" / "streams"
    record = json.loads((streams / "trials.jsonl").read_text().strip())
    assert record["outcome"] == "success"
    assert record["reach_count"] == 1
    assert record["send_offset_seconds"] == 0.25
    assert json.loads((streams / "trial_summary.json").read_text()) == {
        "metadata_generation_id": f"{project.short_id}-legacy",
        "pending_analysis_attempts": 0,
        "scored_trials": 1,
    }
    assert not tuple(streams.glob("*.tmp"))


def _publish_with_a_pending_trial(tmp_path):
    """Publish a session whose one trial still awaits analysis, as Stop leaves it."""
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=7,
    )
    session_dir = Path(project.get_session_path().location)
    streams = session_dir / "streams"
    (streams / "tracking").mkdir(parents=True)
    # Written by camera finalization and tracking before the recorder publishes.
    (streams / "camera_alignment.json").write_text('{"status": "ok"}\n')
    Path(project.get_frame_timing_path()).write_text("frame_id,utc_when\n1,100.0\n")
    tracking = streams / "tracking" / "trial_000001_attempt_001.json"
    tracking.write_text(json.dumps({"window": {"startPerf": 10.3, "endPerf": 11.0}}))
    pending = {
        "session_id": project.short_id,
        "operation_id": "send-1",
        "trial_id": 1,
        "attempt_id": 1,
        "attempt_label": "1.1",
        "send_perf_time": 10.25,
        "outcome": "pending_analysis",
    }
    SessionDataRecorder._write_session(
        project, 10.0, 100.0, 12.0, (), (), (), (),
        trial_records=(pending,),
        trial_summary={"pending_analysis_attempts": 1},
    )
    return project, session_dir, tracking, pending


def _manifest_entries(session_dir):
    manifest = json.loads(
        (session_dir / "streams" / "stream_manifest.json").read_text()
    )
    return {item["path"]: item for item in manifest["files"]}


def test_trial_ledger_update_keeps_every_finalized_manifest_entry(tmp_path):
    project, session_dir, tracking, pending = _publish_with_a_pending_trial(tmp_path)
    before = _manifest_entries(session_dir)
    for relative in (
        "streams/pressure.csv",
        "streams/camera_alignment.json",
        Path(project.get_frame_timing_path()).name,
        "streams/nidaq.h5",
    ):
        assert relative in before, relative
    # persist_trial_tracking rewrites the tracking file before every ledger update.
    record = json.loads(tracking.read_text())
    tracking.write_text(json.dumps({**record, "result": {"outcome": "success"}}))

    SessionDataRecorder.update_persisted_trial_ledger(
        project,
        ({**pending, "outcome": "success"},),
        {"pending_analysis_attempts": 0, "scored_trials": 1},
    )

    after = _manifest_entries(session_dir)
    assert set(before) <= set(after), sorted(set(before) - set(after))
    # Every listed entry still describes the bytes on disk, as session.manifest checks.
    for relative, item in after.items():
        data = (session_dir / relative).read_bytes()
        assert item["sizeBytes"] == len(data), relative
        assert item["sha256"] == hashlib.sha256(data).hexdigest(), relative
    # What the ledger update did not touch keeps what finalization recorded.
    for relative in ("streams/nidaq.h5", "streams/pressure.csv", "streams/device.csv"):
        assert after[relative] == before[relative]
    # Order is part of what finalization wrote.
    assert [path for path in after if path in before] == list(before)


def test_trial_ledger_update_keeps_the_publication_hash_of_a_file_it_did_not_rewrite(
    tmp_path,
):
    # A file edited after publication has to stay detectable: the entry keeps the
    # hash it was published with, so session.manifest reports the edit.
    project, session_dir, _, pending = _publish_with_a_pending_trial(tmp_path)
    before = _manifest_entries(session_dir)["streams/device.csv"]
    device_csv = session_dir / "streams" / "device.csv"
    # The same size, so only the hash can tell.
    data = device_csv.read_bytes()
    device_csv.write_bytes(b"X" + data[1:])
    assert hashlib.sha256(device_csv.read_bytes()).hexdigest() != before["sha256"]

    SessionDataRecorder.update_persisted_trial_ledger(
        project,
        ({**pending, "outcome": "success"},),
        {"pending_analysis_attempts": 0, "scored_trials": 1},
    )

    assert _manifest_entries(session_dir)["streams/device.csv"] == before
    # The metadata publish that follows analysis hashes the stream manifest it left.
    metadata = session_dir / "metadata.json"
    metadata.write_text(json.dumps({"metadataGenerationId": "g"}))
    (session_dir / "manifest.json").write_text(json.dumps({
        "schemaVersion": 1,
        "files": [
            {
                "path": path.relative_to(session_dir).as_posix(),
                "sizeBytes": len(path.read_bytes()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in (metadata, session_dir / "streams" / "stream_manifest.json")
        ],
    }))
    report = validate_session(
        session_dir, profile=ValidationProfile.FULL, selected_rules=("session.manifest",))
    result = next(item for item in report.results if item.rule_id == "session.manifest")
    assert result.status.value == "fail"
    assert result.message == "hash mismatch streams/device.csv"


def test_trial_ledger_update_lists_a_tracking_file_finalization_did_not_see(tmp_path):
    project, session_dir, tracking, pending = _publish_with_a_pending_trial(tmp_path)
    late = tracking.with_name("trial_000002_attempt_001.json")
    late.write_text(json.dumps({"window": {"startPerf": 11.0, "endPerf": 11.5}}))
    assert "streams/tracking/trial_000002_attempt_001.json" not in _manifest_entries(
        session_dir
    )

    SessionDataRecorder.update_persisted_trial_ledger(
        project,
        ({**pending, "outcome": "success"},),
        {"pending_analysis_attempts": 0, "scored_trials": 1},
    )

    entry = _manifest_entries(session_dir)["streams/tracking/trial_000002_attempt_001.json"]
    assert entry["sha256"] == hashlib.sha256(late.read_bytes()).hexdigest()


def test_auxiliary_generation_is_shared_by_alignment_trials_and_manifest(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=8,
    )
    generation_id = f"{project.short_id}-g4"

    result = SessionDataRecorder._write_session(
        project,
        10.0,
        100.0,
        11.0,
        (), (), (), (),
        trial_records=({
            "session_id": project.short_id,
            "operation_id": "send-1",
            "trial_id": 1,
            "attempt_id": 1,
            "attempt_label": "1.1",
            "send_perf_time": 10.25,
            "outcome": "success",
        },),
        trial_summary={"scored_trials": 1},
        metadata_generation_id=generation_id,
    )

    streams = Path(project.get_session_path().location) / "streams"
    alignment = json.loads((streams / "alignment.json").read_text())
    trial = json.loads((streams / "trials.jsonl").read_text())
    summary = json.loads((streams / "trial_summary.json").read_text())
    manifest = json.loads((streams / "stream_manifest.json").read_text())

    assert result["metadataGenerationId"] == generation_id
    assert alignment["metadataGenerationId"] == generation_id
    assert trial["metadata_generation_id"] == generation_id
    assert summary["metadata_generation_id"] == generation_id
    assert manifest["metadataGenerationId"] == generation_id


def test_failed_auxiliary_finalization_retains_snapshot_for_retry(
    monkeypatch,
    tmp_path,
):
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=9,
    )
    generation_id = f"{project.short_id}-g1"
    staging = (
        Path(project.get_session_path().location)
        / ".staging"
        / generation_id
        / "streams"
    )
    staging.mkdir(parents=True)
    snapshot = {
        "project": project,
        "metadata_generation_id": generation_id,
    }
    recorder._pending_finalization = snapshot
    attempts = []

    def fail_then_succeed(**received):
        attempts.append(received)
        if len(attempts) == 1:
            raise OSError("temporary write failure")
        return {"sessionComplete": True}

    monkeypatch.setattr(recorder, "_write_session", fail_then_succeed)
    try:
        with pytest.raises(RuntimeError, match="retained for retry"):
            recorder._publish_pending_finalization(max_attempts=1)
        assert recorder._pending_finalization is snapshot

        assert recorder.retry_pending_finalization() == {"sessionComplete": True}
        assert recorder._pending_finalization is None
        assert not staging.parent.parent.exists()
    finally:
        recorder.close()


def test_nidaq_stop_timeout_remains_retryable(monkeypatch, tmp_path):
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    recorder = SessionDataRecorder(
        SimpleNamespace(timing_plan=None),
        laser,
    )
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=10,
    )
    recorder._armed = True
    recorder._project = project
    recorder._start_perf = 10.0
    recorder._start_wall = 100.0
    recorder._metadata_generation_id = f"{project.short_id}-g1"
    stop_calls = 0

    def stop_nidaq():
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            raise RuntimeError("NI-DAQ recorder thread did not stop")

    monkeypatch.setattr(recorder, "_stop_nidaq_thread", stop_nidaq)
    monkeypatch.setattr(
        recorder,
        "_write_session",
        lambda **_snapshot: {"sessionComplete": True},
    )
    try:
        with pytest.raises(RuntimeError, match="did not stop"):
            recorder.stop(12.0)

        assert recorder.has_pending_finalization
        assert recorder.pending_finalization_session_id == project.short_id
        assert recorder.retry_pending_finalization() == {"sessionComplete": True}
        assert not recorder.has_pending_finalization
        assert stop_calls == 2
    finally:
        recorder.close()


def test_a_retried_stop_keeps_the_structured_events_its_first_attempt_drained(
    monkeypatch, tmp_path,
):
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    recorder = SessionDataRecorder(SimpleNamespace(timing_plan=None), laser)
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=11,
    )
    recorder._armed = True
    recorder._project = project
    recorder._start_perf = 10.0
    recorder._start_wall = 100.0
    recorder._metadata_generation_id = f"{project.short_id}-g1"
    for index in range(3):
        recorder._event_queue.put_nowait(("event", index))
    stop_calls = 0

    def stop_nidaq():
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            raise OSError(28, "No space left on device")

    written = []
    monkeypatch.setattr(recorder, "_stop_nidaq_thread", stop_nidaq)
    monkeypatch.setattr(
        recorder,
        "_write_session",
        lambda **snapshot: written.append(snapshot) or {"sessionComplete": True},
    )
    try:
        with pytest.raises(OSError):
            recorder.stop(12.0)

        assert recorder.retry_pending_finalization() == {"sessionComplete": True}
        assert written[0]["event_rows"] == (("event", 0), ("event", 1), ("event", 2))

        # The rows belong to that session only: the next one starts empty.
        recorder._armed = True
        recorder._project = project
        recorder._start_perf = 20.0
        recorder._start_wall = 200.0
        recorder.stop(22.0)
        assert written[1]["event_rows"] == ()
    finally:
        recorder.close()


class _ProducingRing:
    """An NI ring with ten new 1 kHz samples, from perf 10 s, at every copy."""
    channel_names = ("barcode",)
    capacity = 16
    sample_rate_hz = 1000.0

    def __init__(self):
        self.next_index = 0

    def copy_since(self, _last, destination):
        start = self.next_index
        self.next_index += 10
        destination[0, :10] = 0.0
        return SimpleNamespace(
            sample_count=10, start_sample_index=start, end_sample_index=start + 10,
            overrun_samples=0, gap_count=0, epoch=1,
            source_perf_time=10.0 + (start + 10) / 1000.0,
            source_wall_time=100.0 + (start + 10) / 1000.0,
            source_raw_time=7.0 + (start + 10) / 1000.0,
            perf_times=lambda indices: 10.0 + indices / 1000.0,
            wall_times=lambda indices: 100.0 + indices / 1000.0,
        )


def test_the_nidaq_copies_end_a_second_past_the_last_frame(tmp_path, monkeypatch):
    # The copies used to run until Stop's finalization closed the spool: 60.75 s past
    # the last frame of a 45-minute session on christielab10, late and starved by the
    # finalization the whole way.
    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=15)
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    recorder = SessionDataRecorder(
        SimpleNamespace(sample_ring=_ProducingRing(), timing_plan=None), laser)
    snapshots = []
    monkeypatch.setattr(recorder, "_write_session",
                        lambda **snapshot: snapshots.append(snapshot) or {})
    try:
        recorder.arm(project)
        recorder.commit_start(10.0, 100.0)
        recorder.end_nidaq_capture_after(10.5)
        thread = recorder._nidaq_thread
        thread.join(30.0)

        assert not thread.is_alive()
        with recorder._lock:
            last = recorder._nidaq_stats["last_perf_time"]
        assert 11.5 <= last < 11.52

        recorder.stop(10.5)
        assert snapshots[0]["nidaq_chunks"].last_perf_time == last
        assert recorder._nidaq_copy_until is None  # the next session copies until its own end
    finally:
        recorder.abort()


def test_nidaq_poll_reuses_preallocated_ring_scratch():
    destinations = []

    class Ring:
        channel_names = ("barcode",)
        capacity = 16

        @staticmethod
        def copy_since(_last, destination):
            destinations.append(destination)
            return None

    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(SimpleNamespace(sample_ring=Ring()), laser)
    try:
        recorder._copy_nidaq_once()
        recorder._copy_nidaq_once()
        assert destinations[0] is destinations[1]
    finally:
        recorder.close()


def test_live_tone_edge_rejects_one_sample_glitch_and_keeps_exact_onset():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    recorder._start_perf = 10.0
    sample_rate = 10_000.0
    try:
        glitch = np.zeros((2, 30), dtype=np.float32)
        glitch[1, 5] = 1.0
        assert recorder._validated_live_tone_edges(
            np.arange(30),
            10.0 + np.arange(30) / sample_rate,
            100.0 + np.arange(30) / sample_rate,
            glitch,
            ("tone1", "tone2"),
            sample_rate,
        ) == ()

        pulse = np.zeros((2, 40), dtype=np.float32)
        pulse[1, 4:30] = 1.0
        edges = recorder._validated_live_tone_edges(
            np.arange(30, 70),
            10.003 + np.arange(40) / sample_rate,
            100.003 + np.arange(40) / sample_rate,
            pulse,
            ("tone1", "tone2"),
            sample_rate,
        )

        assert edges == ({
            "channel": "tone2",
            "perf_time": pytest.approx(10.0034),
            "wall_time": pytest.approx(100.0034),
            "sample_index": 34,
        },)
    finally:
        recorder.close()


def test_live_tone_edge_confirmation_can_span_nidaq_chunks():
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(object(), laser)
    recorder._start_perf = 10.0
    sample_rate = 10_000.0
    try:
        first = np.ones((1, 12), dtype=np.float32)
        assert recorder._validated_live_tone_edges(
            np.arange(100, 112),
            10.0 + np.arange(12) / sample_rate,
            100.0 + np.arange(12) / sample_rate,
            first,
            ("tone2",),
            sample_rate,
        ) == ()

        second = np.ones((1, 12), dtype=np.float32)
        edges = recorder._validated_live_tone_edges(
            np.arange(112, 124),
            10.0012 + np.arange(12) / sample_rate,
            100.0012 + np.arange(12) / sample_rate,
            second,
            ("tone2",),
            sample_rate,
        )

        assert edges[0]["sample_index"] == 100
        assert edges[0]["perf_time"] == pytest.approx(10.0)
        assert recorder._validated_live_tone_edges(
            np.arange(124, 130),
            10.0024 + np.arange(6) / sample_rate,
            100.0024 + np.arange(6) / sample_rate,
            np.ones((1, 6), dtype=np.float32),
            ("tone2",),
            sample_rate,
        ) == ()
    finally:
        recorder.close()


def test_nidaq_spool_is_incremental_and_final_output_is_boundary_clipped(tmp_path):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=9,
    )
    ring = SimpleNamespace(
        channel_names=("barcode",),
        capacity=16,
        sample_rate_hz=1000.0,
    )
    laser = _EventSource("trace_received")
    recorder = SessionDataRecorder(SimpleNamespace(sample_ring=ring), laser)
    try:
        with recorder._lock:
            recorder._project = project
            recorder._metadata_generation_id = f"{project.short_id}-g1"
            recorder._open_nidaq_spool_locked()
            recorder._append_nidaq_spool_locked(
                np.arange(4, dtype=np.int64),
                np.array((9.999, 10.0, 10.001, 10.002)),
                np.array((99.999, 100.0, 100.001, 100.002)),
                np.array(((0.0, 1.0, 0.0, 1.0),), dtype=np.float32),
                ring.channel_names,
                SimpleNamespace(
                    epoch=1,
                    source_perf_time=10.002,
                    source_wall_time=100.002,
                    gap_count=0,
                    overrun_samples=0,
                ),
            )
            recorder._close_nidaq_spool_locked()
            snapshot = recorder._snapshot_nidaq_locked()

        result = SessionDataRecorder._write_session(
            project,
            10.0,
            100.0,
            10.001,
            (), (), (), snapshot,
            source_manifest=({
                "id": "nidaq.barcode",
                "kind": "nidaq_digital",
                "path": "streams/nidaq.h5",
                "runtimeState": "ready",
            },),
            metadata_generation_id=f"{project.short_id}-g1",
        )

        with h5py.File(
            Path(project.get_session_path().location) / "streams" / "nidaq.h5",
            "r",
        ) as output:
            assert output["sample_index"][:].tolist() == [1, 2]
            assert output["values"][:].tolist() == [[1.0, 0.0]]
            assert output.attrs["collection_error_count"] == 0
        assert result["sessionComplete"] is True
        assert recorder._nidaq_chunks == []
    finally:
        recorder.abort()


@pytest.mark.parametrize(
    ("perf", "end_perf", "expected_complete", "warning_fragment"),
    (
        (np.array((10.1, 10.9)), 11.0, True, "coverage missing"),
        (np.array((16.0, 16.1)), 17.0, False, "start boundary coverage"),
        (np.empty(0), 11.0, False, "zero samples"),
    ),
)
def test_nidaq_coverage_classifies_warning_and_critical_boundaries(
    tmp_path, perf, end_perf, expected_complete, warning_fragment,
):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=10,
    )
    count = len(perf)
    chunk = (
        np.arange(count, dtype=np.int64),
        perf,
        100.0 + perf - 10.0,
        np.zeros((1, count), dtype=np.float32),
        ("barcode",),
        1000.0,
        1,
        0,
        0,
    )
    result = SessionDataRecorder._write_session(
        project, 10.0, 100.0, end_perf, (), (), (), (chunk,),
        source_manifest=({
            "id": "nidaq.barcode",
            "kind": "nidaq_digital",
            "path": "streams/nidaq.h5",
            "runtimeState": "ready",
        },),
    )
    source = result["enabledSources"][0]
    messages = " ".join((*source["warnings"], source["failure"] or ""))
    assert result["sessionComplete"] is expected_complete
    assert warning_fragment in messages


@pytest.mark.parametrize(("first_offset", "warns"), (
    # christielab10, 2026-09-24: where the sample clock fell, nothing lost.
    (0.000088, False),
    # The sample at +50 us is missing.
    (0.000150, True),
))
def test_nidaq_coverage_allows_less_than_one_sample_period_at_a_boundary(
    tmp_path, first_offset, warns,
):
    project = ProjectInfo(
        root=str(tmp_path),
        device_id="test",
        when=datetime(2026, 1, 2, 3, 4, 5),
        session=10,
    )
    rate = 10_000.0
    count = 1000
    perf = 10.0 + first_offset + np.arange(count) / rate
    end_perf = float(perf[-1]) + 0.5 / rate
    chunk = (
        np.arange(count, dtype=np.int64),
        perf,
        100.0 + perf - 10.0,
        np.zeros((1, count), dtype=np.float32),
        ("cam_frames",),
        rate,
        1,
        0,
        0,
    )
    result = SessionDataRecorder._write_session(
        project, 10.0, 100.0, end_perf, (), (), (), (chunk,),
        source_manifest=({
            "id": "nidaq.cam_frames",
            "kind": "nidaq_digital",
            "path": "streams/nidaq.h5",
            "runtimeState": "ready",
        },),
    )
    messages = " ".join(result["enabledSources"][0]["warnings"])
    assert ("start boundary coverage" in messages) is warns
    assert "end boundary coverage" not in messages


def _nidaq_spool(tmp_path, channel_names, values, perf_offset=0.0):
    """A spooled NI-DAQ capture, as the stream writer leaves it on disk.

    Sample i is stamped perf_offset + i / 10 kHz, so a host clock that reads NI seconds plus perf_offset.
    """
    path = tmp_path / "nidaq.h5"
    samples = len(values[0])
    with h5py.File(path, "w") as handle:
        handle.create_dataset("sample_index", data=np.arange(samples, dtype=np.int64))
        handle.create_dataset("perf_time",
                              data=perf_offset + np.arange(samples, dtype=np.float64) / 10_000.0)
        handle.create_dataset("values", data=np.asarray(values, dtype=np.float32))
    return session_data_recorder._NidaqSpoolSnapshot(
        path=path,
        channel_names=tuple(channel_names),
        sample_rate_hz=10_000.0,
        sample_count=samples,
        first_sample_index=0,
        last_sample_index=samples - 1,
        first_perf_time=perf_offset,
        last_perf_time=perf_offset + (samples - 1) / 10_000.0,
        gap_count=0,
        overrun_samples=0,
        first_error=None,
        last_error=None,
        error_count=0,
        worker_failed=False,
    )


def test_spooled_channels_are_read_when_stored_out_of_requested_order(tmp_path):
    """The stored order is the rig's, the requested order is the caller's.

    On the bench rig cam_frames is stored first and tone1 third, while the tone
    correlation asks for the tones first - so the row index came out as
    [2, 3, 0]. h5py only accepts a strictly increasing fancy index, so this
    raised "Indexing elements must be in increasing order", failed session
    finalization, and left every recording without its metadata.
    """
    snapshot = _nidaq_spool(
        tmp_path,
        ("cam_frames", "barcode", "tone1", "tone2"),
        [[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]],
    )

    names, _indices, _perf, values, rate = SessionDataRecorder._nidaq_arrays(
        snapshot,
        requested_names=("tone1", "tone2", "tone3_r", "tone3_l", "cam_frames"),
    )

    # Absent channels are dropped, the rest keep the order that was asked for.
    assert names == ("tone1", "tone2", "cam_frames")
    assert values.tolist() == [[3, 3, 3], [4, 4, 4], [1, 1, 1]]
    assert rate == 10_000.0


def test_a_repeated_channel_request_is_served_rather_than_rejected(tmp_path):
    """np.unique collapses the duplicate; the inverse has to restore it.

    A repeated index is not strictly increasing either, so this would fail the
    same way rather than simply returning the row twice.
    """
    snapshot = _nidaq_spool(tmp_path, ("cam_frames", "tone1"),
                            [[1, 1], [2, 2]])

    names, _indices, _perf, values, _rate = SessionDataRecorder._nidaq_arrays(
        snapshot, requested_names=("tone1", "cam_frames", "tone1"),
    )

    assert names == ("tone1", "cam_frames", "tone1")
    assert values.tolist() == [[2, 2], [1, 1], [2, 2]]


def test_every_channel_in_stored_order_still_reads(tmp_path):
    """The path that already worked: no requested_names, so nothing reorders."""
    snapshot = _nidaq_spool(tmp_path, ("cam_frames", "tone1"),
                            [[1, 1], [2, 2]])

    names, _indices, _perf, values, _rate = SessionDataRecorder._nidaq_arrays(
        snapshot)

    assert names == ("cam_frames", "tone1")
    assert values.tolist() == [[1, 1], [2, 2]]


def test_no_matching_channel_returns_an_empty_block(tmp_path):
    snapshot = _nidaq_spool(tmp_path, ("cam_frames",), [[1, 1, 1]])

    names, indices, _perf, values, _rate = SessionDataRecorder._nidaq_arrays(
        snapshot, requested_names=("tone1",))

    assert names == ()
    assert values.shape == (0, len(indices))


def _spool_recorder(tmp_path, session):
    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=session)
    ring = SimpleNamespace(channel_names=("barcode",), capacity=16, sample_rate_hz=1000.0)
    recorder = SessionDataRecorder(SimpleNamespace(sample_ring=ring), _EventSource("trace_received"))
    return project, ring, recorder


def _spool_with_two_reads(recorder, project, ring, *, raw):
    """Two recorder copies into the spool, as _copy_nidaq_once makes them. The caller
    keeps the recorder until its finally: abort() (and close()) remove the spool file,
    as test_nidaq_spool_is_incremental_and_final_output_is_boundary_clipped shows."""
    with recorder._lock:
        recorder._project = project
        recorder._metadata_generation_id = f"{project.short_id}-g1"
        recorder._open_nidaq_spool_locked()
        for first, stamp, raw_stamp in ((0, 10.002, 7.002), (4, 10.006, 7.006)):
            read = {"epoch": 1, "source_perf_time": stamp, "source_wall_time": stamp + 90.0,
                    "gap_count": 0, "overrun_samples": 0}
            if raw:
                read["source_raw_time"] = raw_stamp
            recorder._append_nidaq_spool_locked(
                np.arange(first, first + 4, dtype=np.int64),
                9.999 + np.arange(first, first + 4) / 1000.0,
                99.999 + np.arange(first, first + 4) / 1000.0,
                np.array(((0.0, 1.0, 0.0, 1.0),), dtype=np.float32),
                ring.channel_names,
                SimpleNamespace(**read),
            )
        recorder._close_nidaq_spool_locked()
        return recorder._snapshot_nidaq_locked()


@pytest.mark.skipif(os.name != "posix", reason="flock and exec inheritance are POSIX")
def test_a_process_started_while_the_spool_is_open_leaves_it_readable_at_stop(tmp_path, monkeypatch):
    # v3.0.1 on christielab10, 2026-11-13: NI-DAQmx's CEIP client forks and execs ni-wine from
    # the app's process at its first task create and its first task close. The helpers, alive
    # about 4 s, inherited the open spool and its HDF5 flock, so Stop's read of the closed
    # spool was refused (BlockingIOError, errno 11) and the session got no nidaq.h5. A child
    # started with close_fds=False is the same fork and exec.
    monkeypatch.delenv("HDF5_USE_FILE_LOCKING", raising=False)
    project, ring, recorder = _spool_recorder(tmp_path, 13)
    child = None
    try:
        with recorder._lock:
            recorder._project = project
            recorder._metadata_generation_id = f"{project.short_id}-g1"
            recorder._open_nidaq_spool_locked()
            child = subprocess.Popen(["sleep", "60"], close_fds=False)
            recorder._append_nidaq_spool_locked(
                np.arange(4, dtype=np.int64),
                9.999 + np.arange(4) / 1000.0,
                99.999 + np.arange(4) / 1000.0,
                np.array(((0.0, 1.0, 0.0, 1.0),), dtype=np.float32),
                ring.channel_names,
                SimpleNamespace(epoch=1, source_perf_time=10.002, source_wall_time=100.002,
                                gap_count=0, overrun_samples=0),
            )
            recorder._close_nidaq_spool_locked()
            snapshot = recorder._snapshot_nidaq_locked()

        assert SessionDataRecorder._nidaq_perf_values(snapshot, 0.0, 20.0).count == 4
    finally:
        if child is not None:
            child.kill()
            child.wait()
        recorder.abort()


def _stopped_recorder_with_a_failing_finalization(tmp_path, monkeypatch, session):
    """A recorder whose spool is written and whose Stop failed, retaining it for retry."""
    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=session)
    ring = SimpleNamespace(channel_names=("barcode",), capacity=16, sample_rate_hz=1000.0)
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    recorder = SessionDataRecorder(SimpleNamespace(sample_ring=ring, timing_plan=None), laser)
    snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
    recorder._armed = True
    recorder._start_perf = 10.0
    recorder._start_wall = 100.0

    def fail(**_snapshot):
        raise OSError("temporary write failure")

    monkeypatch.setattr(recorder, "_write_session", fail)
    with pytest.raises(RuntimeError, match="retained for retry"):
        recorder.stop(10.01)
    assert recorder.has_pending_finalization
    return recorder, snapshot


def test_closing_keeps_the_spool_of_a_finalization_retained_for_retry(tmp_path, monkeypatch, caplog):
    # v3.0.1 deleted it as the app closed, after Stop had retained it for retry, and the
    # session's NI data was lost for good (christielab10, 2026-11-12).
    recorder, snapshot = _stopped_recorder_with_a_failing_finalization(tmp_path, monkeypatch, 14)
    with caplog.at_level(logging.WARNING, logger=session_data_recorder.__name__):
        recorder.close()

    assert snapshot.path.is_file()
    assert not recorder.has_pending_finalization
    assert str(snapshot.path) in caplog.text


def test_aborting_a_recording_that_never_stopped_still_removes_its_spool(tmp_path):
    project, ring, recorder = _spool_recorder(tmp_path, 15)
    snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
    recorder.abort()

    assert not snapshot.path.exists()


def test_closing_over_a_session_not_saved_in_time_keeps_its_spool(tmp_path):
    # Closing gives up on a session that is not saved within its bound; the
    # session's files stay on disk, and its spool must stay with them.
    project, ring, recorder = _spool_recorder(tmp_path, 16)
    snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
    recorder.close(keep_spool=True)

    assert snapshot.path.is_file()


def test_the_spool_and_the_published_nidaq_are_marked_close_on_exec(tmp_path, monkeypatch):
    # Both are written in the app's process, where NI-DAQmx's CEIP client starts processes.
    real_mark = session_data_recorder.mark_close_on_exec
    marked = []

    def mark(store):
        marked.append((Path(store.filename).name, real_mark(store)))
        return marked[-1][1]

    monkeypatch.setattr(session_data_recorder, "mark_close_on_exec", mark)
    manifest = ({"id": "nidaq.barcode", "kind": "nidaq_digital", "path": "streams/nidaq.h5",
                 "runtimeState": "ready"},)
    project, ring, recorder = _spool_recorder(tmp_path, 16)
    try:
        snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
        SessionDataRecorder._write_session(
            project, 10.0, 100.0, 10.005, (), (), (), snapshot, source_manifest=manifest,
            metadata_generation_id=f"{project.short_id}-g1")
    finally:
        recorder.abort()
    chunk = (np.arange(4, dtype=np.int64), 10.0 + np.arange(4) / 1000.0,
             100.0 + np.arange(4) / 1000.0, np.zeros((1, 4), dtype=np.float32), ("barcode",),
             1000.0, 1, 0, 0)
    chunk_project = ProjectInfo(root=str(tmp_path / "chunks"), device_id="test",
                                when=datetime(2026, 1, 2, 3, 4, 5), session=17)
    SessionDataRecorder._write_session(chunk_project, 10.0, 100.0, 10.003, (), (), (), (chunk,),
                                       source_manifest=manifest)

    nidaq = [name for name, _ in marked if name.startswith(".nidaq.h5.")]
    assert [name for name, _ in marked if name == "nidaq_capture.h5"] == ["nidaq_capture.h5"]
    assert len(nidaq) == 2
    assert all(result is True for _, result in marked)


def test_the_spool_and_the_published_nidaq_carry_the_raw_stamp_of_each_read(tmp_path):
    project, ring, recorder = _spool_recorder(tmp_path, 11)
    try:
        snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
        with h5py.File(snapshot.path, "r") as spool:
            assert spool["block_observation_raw_time"][:].tolist() == [7.002] * 4 + [7.006] * 4
        stamps = SessionDataRecorder._nidaq_block_stamps(snapshot)
        assert stamps.end_index.tolist() == [3]
        assert stamps.perf.tolist() == [10.006] and stamps.raw.tolist() == [7.006]

        SessionDataRecorder._write_session(project, 10.0, 100.0, 10.006, (), (), (), snapshot)

        streams = tmp_path / "20260102" / "test" / "session011" / "streams"
        with h5py.File(streams / "nidaq.h5", "r") as published:
            raw = published["block_observation_raw_time"][:]
            assert raw.shape == published["block_observation_perf_time"].shape
            # Sample 0 (perf 9.999) lies before the boundary and is not published.
            assert raw.tolist() == [7.002] * 3 + [7.006] * 4
    finally:
        recorder.abort()


def test_a_read_without_a_raw_stamp_spools_nan(tmp_path):
    project, ring, recorder = _spool_recorder(tmp_path, 12)
    try:
        snapshot = _spool_with_two_reads(recorder, project, ring, raw=False)
        with h5py.File(snapshot.path, "r") as spool:
            assert np.isnan(spool["block_observation_raw_time"][:]).all()
        stamps = SessionDataRecorder._nidaq_block_stamps(snapshot)
        assert stamps.perf.tolist() == [10.006] and np.isnan(stamps.raw).all()
    finally:
        recorder.abort()


def test_chunk_tuples_carry_raw_at_position_eleven(tmp_path):
    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=12)
    chunks = tuple(
        (np.arange(first, first + 4, dtype=np.int64),
         9.999 + np.arange(first, first + 4) / 1000.0,
         99.999 + np.arange(first, first + 4) / 1000.0,
         np.zeros((1, 4), dtype=np.float32), ("barcode",), 1000.0, 1, 0, 0,
         stamp, stamp + 90.0, raw_stamp)
        for first, stamp, raw_stamp in ((0, 10.002, 7.002), (4, 10.006, 7.006))
    )
    stamps = SessionDataRecorder._nidaq_block_stamps(chunks)
    assert stamps.end_index.tolist() == [3] and stamps.raw.tolist() == [7.006]
    old_style = tuple(chunk[:9] for chunk in chunks)
    # Nine-element chunks carry no stamps at all, so there is no pair to keep.
    assert SessionDataRecorder._nidaq_block_stamps(old_style).perf.size == 0

    SessionDataRecorder._write_session(project, 10.0, 100.0, 10.006, (), (), (), chunks)

    streams = tmp_path / "20260102" / "test" / "session012" / "streams"
    with h5py.File(streams / "nidaq.h5", "r") as published:
        # _write_nidaq keeps perf in [10.0, 10.006]: sample 0 at 9.999 is dropped.
        assert published["block_observation_raw_time"][:].tolist() == [7.002] * 3 + [7.006] * 4


def test_a_spool_from_before_the_raw_stamp_publishes_the_column_as_nan(tmp_path):
    project, ring, recorder = _spool_recorder(tmp_path, 13)
    try:
        snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
        with h5py.File(snapshot.path, "r+") as spool:
            del spool["block_observation_raw_time"]
        stamps = SessionDataRecorder._nidaq_block_stamps(snapshot)
        assert stamps.perf.tolist() == [10.006] and np.isnan(stamps.raw).all()

        SessionDataRecorder._write_session(project, 10.0, 100.0, 10.006, (), (), (), snapshot)

        streams = tmp_path / "20260102" / "test" / "session013" / "streams"
        with h5py.File(streams / "nidaq.h5", "r") as published:
            raw = published["block_observation_raw_time"]
            assert raw.dtype == np.float64
            assert raw.shape == published["block_observation_perf_time"].shape == (7,)
            assert np.isnan(raw[:]).all()
    finally:
        recorder.abort()


@pytest.mark.parametrize("missing", ["sample_index", "epoch", "block_observation_perf_time",
                                     "block_observation_wall_time"])
def test_a_damaged_spool_fails_loudly_where_only_the_raw_column_may_be_absent(tmp_path, missing):
    project, ring, recorder = _spool_recorder(tmp_path, 14)
    try:
        snapshot = _spool_with_two_reads(recorder, project, ring, raw=True)
        with h5py.File(snapshot.path, "r+") as spool:
            del spool[missing]

        # Publishing NaN for a lost sample_index would look like a recording.
        with pytest.raises(KeyError):
            SessionDataRecorder._write_nidaq_spool_selection(
                tmp_path / "selection.h5", 10.0, 100.0, 10.006, snapshot)
    finally:
        recorder.abort()


def test_block_stamps_from_a_spool_hold_one_column_at_a_time(tmp_path):
    import tracemalloc

    samples, block = 2_000_000, 167
    stamps = np.repeat(10.0 + np.arange(samples // block + 1) * 0.0167, block)[:samples]
    path = tmp_path / "nidaq.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("sample_index", data=np.arange(samples, dtype=np.int64))
        handle.create_dataset("block_observation_perf_time", data=stamps)
        handle.create_dataset("block_observation_raw_time", data=stamps - 3.0)
    snapshot = session_data_recorder._NidaqSpoolSnapshot(
        path=path, channel_names=("cam_frames",), sample_rate_hz=10_000.0, sample_count=samples,
        first_sample_index=0, last_sample_index=samples - 1, first_perf_time=10.0,
        last_perf_time=10.0 + samples / 10_000.0, gap_count=0, overrun_samples=0,
        first_error=None, last_error=None, error_count=0, worker_failed=False)
    runs = samples // block + 1
    del stamps

    tracemalloc.start()
    try:
        result = SessionDataRecorder._nidaq_block_stamps(snapshot)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert result.end_index.size == runs - 1
    assert np.allclose(result.raw, result.perf - 3.0)
    # The perf column is dropped before the RAW column is read: one float64 column
    # (16 MB here) plus the run bookkeeping, not two.
    assert peak < 1.5 * samples * 8, f"peak {peak / 1e6:.1f} MB"


def _session_spool(tmp_path, samples, channels=10):
    """A spool with every column the recorder writes, at 10 kHz from perf 100 s."""
    path = tmp_path / "nidaq_capture.h5"
    perf = 100.0 + np.arange(samples) / 10_000.0
    stamps = np.repeat(100.0 + np.arange(samples // 167 + 1) * 0.0167, 167)[:samples]
    values = np.empty((channels, samples), dtype=np.float32)
    values[0] = (np.arange(samples) // 33) % 2  # a camera line at about 150 Hz
    values[1:] = np.random.default_rng(3).normal(0.0, 0.01, (channels - 1, samples))
    with h5py.File(path, "w") as handle:
        handle.create_dataset("sample_index", data=np.arange(samples, dtype=np.int64))
        handle.create_dataset("perf_time", data=perf)
        handle.create_dataset("wall_time", data=perf + 1_700_000_000.0)
        handle.create_dataset("epoch", data=np.ones(samples, dtype=np.uint64))
        handle.create_dataset("block_observation_perf_time", data=stamps)
        handle.create_dataset("block_observation_wall_time", data=stamps + 1_700_000_000.0)
        handle.create_dataset("block_observation_raw_time", data=stamps - 3.0)
        # The recorder's own chunks: every channel of 65,536 samples together.
        handle.create_dataset("values", data=values, chunks=(channels, min(samples, 65_536)))
    return session_data_recorder._NidaqSpoolSnapshot(
        path=path, channel_names=tuple(f"ai{index}" for index in range(channels)),
        sample_rate_hz=10_000.0, sample_count=samples, first_sample_index=0,
        last_sample_index=samples - 1, first_perf_time=100.0, last_perf_time=float(perf[-1]),
        gap_count=0, overrun_samples=0, first_error=None, last_error=None, error_count=0,
        worker_failed=False)


def test_the_published_nidaq_is_a_plain_gzip_selection_of_the_spool(tmp_path):
    """Every dataset holds the selected samples, in the chunks and filter h5py's own
    gzip write gives them, so any HDF5 reader opens the file as before."""
    snapshot = _session_spool(tmp_path, 200_003, channels=3)
    start_perf = 100.0 + 1_233.5 / 10_000.0
    end_perf = 100.0 + 197_000.5 / 10_000.0
    first, last = 1_234, 197_001

    SessionDataRecorder._write_nidaq_spool_selection(
        tmp_path / "nidaq.h5", start_perf, 50.0, end_perf, snapshot)

    with h5py.File(snapshot.path, "r") as spool, \
            h5py.File(tmp_path / "nidaq.h5", "r") as published, \
            h5py.File(tmp_path / "plain.h5", "w") as plain:
        perf = spool["perf_time"][first:last]
        expected = {name: spool[name][first:last] for name in (
            "sample_index", "perf_time", "epoch", "block_observation_perf_time",
            "block_observation_wall_time", "block_observation_raw_time")}
        # A spool from before the newest-read index publishes it unknown throughout.
        expected["block_newest_read_start_index"] = (
            spool["block_newest_read_start_index"][first:last]
            if "block_newest_read_start_index" in spool
            else np.full(last - first, -1, dtype=np.int64))
        expected["offset_seconds"] = perf - start_perf
        expected["wall_time"] = 50.0 + perf - start_perf
        expected["values"] = spool["values"][:, first:last]
        assert sorted(published) == sorted(expected)
        for name, data in expected.items():
            reference = plain.create_dataset(name, data=data, compression="gzip")
            dataset = published[name]
            assert np.array_equal(dataset[()], data), name
            assert (dataset.dtype, dataset.chunks, dataset.compression,
                    dataset.compression_opts, dataset.shuffle) == (
                reference.dtype, reference.chunks, "gzip", 4, False), name
        assert published.attrs["first_perf_time"] == perf[0]
        assert published.attrs["last_perf_time"] == perf[-1]
        assert published.attrs["epoch"] == 1


def test_deflated_chunks_read_back_with_edges_in_both_dimensions(tmp_path):
    data = np.arange(3 * 2_500, dtype=np.float32).reshape(3, 2_500)

    with h5py.File(tmp_path / "out.h5", "w") as output, ThreadPoolExecutor(2) as pool:
        dataset = output.create_dataset("values", shape=data.shape, dtype=np.float32,
                                        chunks=(2, 1_000), compression="gzip")
        SessionDataRecorder._write_deflated(dataset, lambda start, stop: data[:, start:stop], pool)

    with h5py.File(tmp_path / "out.h5", "r") as stored:
        assert np.array_equal(stored["values"][()], data)


def test_requested_channels_cost_about_as_much_as_the_timeline_they_come_with(tmp_path):
    # Three channels of a 45-minute spool took 2.5 s of Stop on christielab10 read through
    # one scattered selection across the (channels, 65536) chunks; the sample index and
    # perf time they come with took about 0.3 s.
    snapshot = _session_spool(tmp_path, 3_000_000)
    started = stdlib_time.perf_counter()
    SessionDataRecorder._nidaq_arrays(snapshot, requested_names=())
    timeline = stdlib_time.perf_counter() - started

    started = stdlib_time.perf_counter()
    names, _, _, values, _ = SessionDataRecorder._nidaq_arrays(
        snapshot, requested_names=("ai2", "ai0", "missing", "ai2"))
    channels = stdlib_time.perf_counter() - started

    with h5py.File(snapshot.path, "r") as spool:
        stored = spool["values"][()]
    assert names == ("ai2", "ai0", "ai2")
    assert values.dtype == np.float32
    assert np.array_equal(values, stored[[2, 0, 2]])
    assert channels < 3 * timeline + 0.05, (
        f"{channels:.2f} s for the channels, {timeline:.2f} s without")


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="a parallel deflate needs the cores to show")
@pytest.mark.skipif(bool(os.environ.get("GITHUB_ACTIONS")),
                    reason="shared runners time the speed-up too noisily; it failed CI at 0.74x")
def test_publishing_nidaq_deflates_in_parallel(tmp_path):
    # 3,000,000 samples, five minutes at 10 kHz. Deflated a chunk at a time, as h5py's
    # own gzip write does, a 45-minute session's took 17 s of Stop on christielab10.
    snapshot = _session_spool(tmp_path, 3_000_000)
    with h5py.File(snapshot.path, "r") as spool:
        columns = {name: spool[name][()] for name in spool}
    started = stdlib_time.perf_counter()
    with h5py.File(tmp_path / "plain.h5", "w") as plain:
        for name, data in columns.items():
            plain.create_dataset(name, data=data, compression="gzip")
    plain_seconds = stdlib_time.perf_counter() - started
    del columns

    started = stdlib_time.perf_counter()
    SessionDataRecorder._write_nidaq_spool_selection(
        tmp_path / "nidaq.h5", 100.0, 50.0, 1_000.0, snapshot)
    elapsed = stdlib_time.perf_counter() - started

    assert elapsed < 0.7 * plain_seconds, (
        f"{elapsed:.2f} s against {plain_seconds:.2f} s for h5py's gzip write")


def test_camera_exposures_given_at_arm_reach_finalization(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(SessionDataRecorder, "_write_session",
                        staticmethod(lambda **snapshot: captured.update(snapshot) or {}))
    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=13)
    ring = SimpleNamespace(channel_names=(), capacity=1, sample_rate_hz=1000.0,
                           copy_since=lambda last, destination: None)
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    recorder = SessionDataRecorder(SimpleNamespace(sample_ring=ring, timing_plan=None), laser)
    try:
        recorder.arm(project, camera_exposure_seconds={"left": 1.75e-4, "right": 1.75e-4})
        recorder.commit_start(10.0, 100.0)
        recorder.stop(11.0)
    finally:
        recorder.close()

    assert captured["camera_exposure_seconds"] == {"left": 1.75e-4, "right": 1.75e-4}


def test_alignment_records_the_board_clock_chain(tmp_path):
    from board_clock_chain_synthetic import RATE, synthetic_rig

    rows, channels, indices = synthetic_rig()
    perf = 1000.0 + indices / RATE
    names = ("barcode", "tone1")
    chunk = (
        indices, perf, 2000.0 + (perf - 1000.0),
        np.vstack([channels["barcode"], channels["tone1"]]).astype(np.float32),
        names, RATE, 1, 0, 0,
    )
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=4)

    result = SessionDataRecorder._write_session(
        project, 1000.0, 2000.0, float(perf[-1]), rows, (), (), (chunk,),
    )

    assert result["boardClockChain"]["status"] == "fitted"
    assert result["boardClockChain"]["pairing"] == "host_endpoints"  # one chunk gives no NI-to-host fit
    session_dir = next(Path(tmp_path).rglob("alignment.json")).parent
    alignment = json.loads((session_dir / "alignment.json").read_text(encoding="utf-8"))
    assert alignment["boardClockChain"]["boards"][0]["toneCrossCheck"]["matched"] == 2
    assert alignment["schemaVersion"] == 4


def test_alignment_without_a_timekeeper_says_so_and_still_finalizes(tmp_path):
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=5)

    result = SessionDataRecorder._write_session(project, 10.0, 100.0, 11.0, (), (), (), ())

    assert result["boardClockChain"]["status"] == "unavailable"
    assert "no SYNC_BARCODE reports" in result["boardClockChain"]["reason"]


def test_board_clock_chain_uses_rows_outside_the_session_window(tmp_path):
    from board_clock_chain_synthetic import RATE, synthetic_rig

    rows, channels, indices = synthetic_rig()
    perf = 1000.0 + indices / RATE
    chunk = (
        indices, perf, 2000.0 + (perf - 1000.0),
        np.vstack([channels["barcode"], channels["tone1"]]).astype(np.float32),
        ("barcode", "tone1"), RATE, 1, 0, 0,
    )
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=6)

    # Only the rows of ticks 8 and 9 fall inside the window: too few barcode
    # edges to fit on their own, so a fit proves the pre-roll and post-roll
    # rows were used.
    result = SessionDataRecorder._write_session(
        project, 1020.0, 2020.0, 1022.0, rows, (), (), (chunk,),
    )

    assert result["boardClockChain"]["status"] == "fitted"
    assert result["boardClockChain"]["timekeeper"]["barcodeFramesMatched"] > 20


def test_board_clock_chain_failure_never_fails_finalization(tmp_path, monkeypatch):
    from reachaq.app.model import board_clock_chain

    def explode(*_args, **_kwargs):
        raise ValueError("synthetic chain failure")

    monkeypatch.setattr(board_clock_chain, "board_clock_chain", explode)
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=7)

    result = SessionDataRecorder._write_session(project, 10.0, 100.0, 11.0, (), (), (), ())

    chain = result["boardClockChain"]
    assert chain["status"] == "unavailable"
    assert chain["reason"] == "board clock chain failed: ValueError: synthetic chain failure"
    assert chain["boards"] == [] and chain["timekeeper"] is None
    session_dir = next(Path(tmp_path).rglob("alignment.json")).parent
    alignment = json.loads((session_dir / "alignment.json").read_text(encoding="utf-8"))
    assert alignment["boardClockChain"] == chain


def test_board_clock_chain_record_that_cannot_be_written_is_replaced(tmp_path, monkeypatch):
    from reachaq.app.model import board_clock_chain

    # alignment.json is written with allow_nan=False: a NaN would fail the whole write.
    monkeypatch.setattr(
        board_clock_chain, "board_clock_chain",
        lambda *_args, **_kwargs: {"status": "fitted", "boards": [], "residual": float("nan")},
    )
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=8)

    result = SessionDataRecorder._write_session(project, 10.0, 100.0, 11.0, (), (), (), ())

    assert result["boardClockChain"]["status"] == "unavailable"
    assert (next(Path(tmp_path).rglob("alignment.json"))).is_file()


def test_board_clock_chain_reads_a_spooled_capture_in_the_rig_channel_order(tmp_path):
    from board_clock_chain_synthetic import synthetic_rig

    rows, channels, indices = synthetic_rig()
    silent = np.zeros(indices.size, dtype=np.float32)
    # cam_frames is stored before the barcode and the tones on the bench rig.
    snapshot = _nidaq_spool(
        tmp_path,
        ("cam_frames", "barcode", "tone1", "tone2"),
        [silent, channels["barcode"], channels["tone1"], silent],
        perf_offset=1000.0,
    )

    record = SessionDataRecorder._board_clock_chain(rows, snapshot)

    assert record["status"] == "fitted"
    assert record["boards"][0]["toneCrossCheck"]["matched"] == 2


def test_board_clock_chain_does_not_read_the_spool_without_a_barcode_report(tmp_path, monkeypatch):
    from board_clock_chain_synthetic import device_row

    reads = []
    monkeypatch.setattr(
        SessionDataRecorder, "_nidaq_arrays",
        staticmethod(lambda *args, **kwargs: reads.append(args) or pytest.fail("the spool was read")),
    )
    # Most sessions have no timekeeper: tone and clap rows, no barcode report.
    rows = (
        device_row(1.0, "TONE_STATUS", {"frequency_hz": 5000}, 1, 1, 1_000_000, "physical_start"),
        device_row(2.0, "SYNC_CLAP_OBSERVATION", {"board_address": 0, "tick": 1, "clapper_node": 8},
                   1, 2, 2_000_000, "observed"),
    )

    record = SessionDataRecorder._board_clock_chain(rows, ("a spool that must not be opened",))

    assert reads == []
    assert record["status"] == "unavailable"
    assert "no SYNC_BARCODE reports" in record["reason"]


def test_board_clock_chain_record_with_keys_json_cannot_sort_is_replaced(tmp_path, monkeypatch):
    from reachaq.app.model import board_clock_chain

    # The writer sorts keys; a record that dumps without sorting must not slip past the backstop.
    monkeypatch.setattr(
        board_clock_chain, "board_clock_chain",
        lambda *_args, **_kwargs: {"status": "fitted", "boards": [], 1: "a", "b": 2},
    )
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=9)

    result = SessionDataRecorder._write_session(project, 10.0, 100.0, 11.0, (), (), (), ())

    assert result["boardClockChain"]["status"] == "unavailable"
    assert "TypeError" in result["boardClockChain"]["reason"]
    assert next(Path(tmp_path).rglob("alignment.json")).is_file()


def test_a_malformed_row_outside_the_window_leaves_finalization_and_device_csv_unchanged(tmp_path):
    from board_clock_chain_synthetic import device_row

    in_window = device_row(10.5, "TONE_STATUS", {"frequency_hz": 5000}, 1, 1, 1_000_000, "physical_start")
    # Five fields: not a row shape _normalize_device_row knows. It is outside the
    # window, so the trim has always dropped it before it could matter.
    malformed = (500.0, 1.0, "inbound", "TONE_STATUS", "")
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=10)

    result = SessionDataRecorder._write_session(
        project, 10.0, 100.0, 11.0, (in_window, malformed), (), (), (),
    )

    assert result["boardClockChain"]["status"] == "unavailable"
    assert "ValueError" in result["boardClockChain"]["reason"]
    streams_dir = next(Path(tmp_path).rglob("alignment.json")).parent
    with (streams_dir / "device.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert [row["kind"] for row in csv_rows] == ["TONE_STATUS"]  # only the row inside the window


def _blocked_nidaq_chunks(channels, names, rate=10_000.0, block=100):
    """A capture as the recorder holds it: a chunk per 10 ms copy, each stamped with the host time of its read.

    The host clock reads NI seconds plus 1000, and a copy is stamped 0.3 ms after the last sample before it,
    so the NI-to-host fit the recorder makes of these is valid and close to that.
    """
    samples = len(channels[names[0]])
    indices = np.arange(samples, dtype=np.int64)
    values = np.vstack([channels[name] for name in names]).astype(np.float32)
    chunks = []
    for start in range(0, samples, block):
        stop = min(start + block, samples)
        stamp = 1000.0 + (start - 1) / rate + 0.0003
        chunks.append((
            indices[start:stop], 1000.0 + indices[start:stop] / rate, 2000.0 + indices[start:stop] / rate,
            values[:, start:stop], tuple(names), rate, 1, 0, 0, stamp, 1000.0 + stamp, float("nan"),
        ))
    return tuple(chunks)


def test_alignment_pairs_the_board_clock_chain_by_host_time_through_the_sessions_ni_fit(tmp_path):
    from board_clock_chain_synthetic import synthetic_rig

    rows, channels, _ = synthetic_rig()
    chunks = _blocked_nidaq_chunks(channels, ("barcode", "tone1"))
    assert SessionDataRecorder._fit_nidaq_to_host(chunks, end_perf=1042.0).valid  # the fit _write_session will hand the chain
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=11)

    result = SessionDataRecorder._write_session(project, 1000.0, 2000.0, 1042.0, rows, (), (), chunks)

    chain = result["boardClockChain"]
    assert chain["status"] == "fitted", chain["reason"]
    assert chain["pairing"] == "host_time"
    assert chain["boards"][0]["toneCrossCheck"]["matched"] == 2


def test_alignment_pairs_post_roll_barcode_frames_past_the_ni_fits_end_by_host_time(tmp_path):
    from board_clock_chain_synthetic import io_to_ni, synthetic_rig

    rows, channels, _ = synthetic_rig()
    chunks = _blocked_nidaq_chunks(channels, ("barcode", "tone1"))
    # The NI fit ends at the last stamp at or before end_perf; the chain reads the whole spool. The barcode plays
    # once a second, at NI 13 to 41 s (host 1013 to 1041 s). 1030.5 cuts the fit at NI 30.49 s, half a second
    # from the frames either side, so 18 frames lie inside it and 11 past it, placed by its last segment carried on.
    end_perf = 1030.5
    fit = SessionDataRecorder._fit_nidaq_to_host(chunks, end_perf=end_perf)
    assert fit.valid
    frame_ni_seconds = [io_to_ni(10.0 + tick) for tick in range(1, 30)]
    inside = sum(seconds <= fit.x_max for seconds in frame_ni_seconds)
    assert 0 < inside < len(frame_ni_seconds)  # frames lie on both sides of x_max

    def chain_of(session, end):
        project = ProjectInfo(
            root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=session,
        )
        return SessionDataRecorder._write_session(project, 1000.0, 2000.0, end, rows, (), (), chunks)["boardClockChain"]

    whole_spool = chain_of(12, 1042.0)  # every frame inside the fit, as in the test above
    cut = chain_of(13, end_perf)

    assert whole_spool["status"] == "fitted", whole_spool["reason"]
    assert cut["status"] == "fitted", cut["reason"]
    assert cut["pairing"] == "host_time"
    matched = cut["timekeeper"]["barcodeFramesMatched"]
    assert matched > inside  # more frames matched than lie inside the fit, so some past x_max did
    assert matched == whole_spool["timekeeper"]["barcodeFramesMatched"]


def test_board_clock_chain_is_given_the_ni_fit(monkeypatch):
    from reachaq.app.model import board_clock_chain

    seen = {}
    monkeypatch.setattr(
        board_clock_chain, "board_clock_chain",
        lambda *_args, **kwargs: seen.update(kwargs) or board_clock_chain.unavailable("spy"),
    )
    fit = object()

    SessionDataRecorder._board_clock_chain((), (), ni_fit=fit)

    assert seen["ni_to_host"] is fit


def test_board_clock_chain_reads_a_spooled_capture_and_pairs_by_the_fit_or_by_the_endpoints(tmp_path):
    from board_clock_chain_synthetic import rig_ni_to_host, synthetic_rig

    rows, channels, indices = synthetic_rig()
    silent = np.zeros(indices.size, dtype=np.float32)
    snapshot = _nidaq_spool(
        tmp_path, ("cam_frames", "barcode", "tone1", "tone2"), [silent, channels["barcode"], channels["tone1"], silent],
        perf_offset=1000.0,
    )

    by_endpoints = SessionDataRecorder._board_clock_chain(rows, snapshot)
    by_fit = SessionDataRecorder._board_clock_chain(rows, snapshot, ni_fit=rig_ni_to_host())

    assert (by_endpoints["status"], by_endpoints["pairing"]) == ("fitted", "host_endpoints")
    assert (by_fit["status"], by_fit["pairing"]) == ("fitted", "host_time")


def _spooled_arrays(rows_indices, perf_of, channels):
    """A stand-in for _nidaq_arrays that makes its per-sample stamps fresh on each call and lets the test watch them."""
    import weakref

    made = []

    def arrays(_chunks, requested_names=None):
        perf = perf_of(rows_indices)
        made.append(weakref.ref(perf))
        return ("barcode",), rows_indices, perf, channels["barcode"][None, :], 10_000.0

    return arrays, made


def test_board_clock_chain_is_given_the_ni_endpoints_and_never_the_stamps(monkeypatch):
    from board_clock_chain_synthetic import synthetic_rig
    from reachaq.app.model import board_clock_chain

    rows, channels, indices = synthetic_rig()
    arrays, made = _spooled_arrays(indices, lambda index: 1000.0 + index / 10_000.0, channels)
    seen = {}

    def spy(*_args, **kwargs):
        seen.update(kwargs)
        seen["stamps_alive"] = made[0]() is not None
        return board_clock_chain.unavailable("spy")

    monkeypatch.setattr(SessionDataRecorder, "_nidaq_arrays", staticmethod(arrays))
    monkeypatch.setattr(board_clock_chain, "board_clock_chain", spy)

    SessionDataRecorder._board_clock_chain(rows, ("chunks",))

    last = float(indices[-1]) / 10_000.0
    assert seen["ni_host_endpoints"] == ((0.0, 1000.0), (last, 1000.0 + last))
    assert all(type(value) is float for pair in seen["ni_host_endpoints"] for value in pair)
    assert seen["stamps_alive"] is False  # `del perf` ran before the chain did, and only four floats were kept
    assert seen["ni_to_host"] is None


def test_board_clock_chain_endpoints_skip_samples_without_a_finite_stamp(monkeypatch):
    from board_clock_chain_synthetic import synthetic_rig

    rows, channels, indices = synthetic_rig()

    def stamps(index):
        perf = 1000.0 + index / 10_000.0
        perf[:50] = np.nan
        perf[-70:] = np.inf
        return perf

    arrays, _ = _spooled_arrays(indices, stamps, channels)
    monkeypatch.setattr(SessionDataRecorder, "_nidaq_arrays", staticmethod(arrays))

    record = SessionDataRecorder._board_clock_chain(rows, ("chunks",))

    assert record["status"] == "fitted" and record["pairing"] == "host_endpoints"


def test_board_clock_chain_without_a_fit_or_a_finite_stamp_is_unavailable(monkeypatch):
    from board_clock_chain_synthetic import synthetic_rig

    rows, channels, indices = synthetic_rig()
    arrays, _ = _spooled_arrays(indices, lambda index: np.full(index.size, np.nan), channels)
    monkeypatch.setattr(SessionDataRecorder, "_nidaq_arrays", staticmethod(arrays))

    record = SessionDataRecorder._board_clock_chain(rows, ("chunks",))

    assert record["status"] == "unavailable" and "without host time" in record["reason"]
    assert record["pairing"] is None


def _gap_frame(boot, sequence, gap, gap_total):
    return SimpleNamespace(
        index=10_200_000_000, timestamp_ns=100_200_000_000, event_perf_time=10.2,
        board_boot_id=boot, board_sequence=sequence, board_time_us=sequence * 1000,
        board_timestamp_kind="tx_queue", instance=0, pressure=1,
        board_sequence_status={"gap": gap, "gap_total": gap_total, "reboot": False},
    )


def test_board_gap_totals_come_from_every_frame_the_tracker_saw(tmp_path, monkeypatch):
    # A lost message surfaces on whichever frame arrives next. When that is a
    # pressure reading it is never a device.csv row, so no row shows the loss.
    captured = {}
    monkeypatch.setattr(SessionDataRecorder, "_write_session",
                        staticmethod(lambda **snapshot: captured.update(snapshot) or {}))
    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=14)
    ring = SimpleNamespace(channel_names=(), capacity=1, sample_rate_hz=1000.0,
                           copy_since=lambda last, destination: None)
    laser = _EventSource("trace_received")
    laser.configuration = SimpleNamespace(backend="disabled")
    recorder = SessionDataRecorder(SimpleNamespace(sample_ring=ring, timing_plan=None), laser)
    tone, pressure = SystemStatusMessageKind.TONE_STATUS, SystemStatusMessageKind.PRESSURE_READING
    try:
        recorder.arm(project)
        recorder._on_device_message(tone, _gap_frame(7, 1, 0, 5), 9.0, 99.0)  # before the session: 5 lost already
        recorder.commit_start(10.0, 100.0)
        recorder._on_device_message(tone, _gap_frame(7, 20, 0, 5), 10.1, 100.1)
        recorder._on_device_message(pressure, _gap_frame(7, 24, 3, 8), 10.2, 100.2)  # 3 lost, shown on a pressure frame
        recorder._on_device_message(tone, _gap_frame(7, 25, 0, 8), 10.3, 100.3)
        recorder._on_device_message(tone, _gap_frame(9, 3, 0, 0), 10.4, 100.4)
        recorder._on_device_message(tone, _gap_frame(9, 5, 1, 1), 10.5, 100.5)
        recorder._on_device_message(tone, SimpleNamespace(index=1, timestamp_ns=1), 10.6, 100.6)  # no timing trailer
        recorder.stop(11.0)
    finally:
        recorder.close()

    assert captured["board_sequence_gaps"] == [
        {"bootId": 7, "missing": 3}, {"bootId": 9, "missing": 1},
    ]


def test_alignment_records_the_board_sequence_gap_totals(tmp_path):
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=6)

    SessionDataRecorder._write_session(
        project, 10.0, 100.0, 11.0, (), (), (), (),
        board_sequence_gaps=[{"bootId": 7, "missing": 4}],
    )

    session_dir = next(Path(tmp_path).rglob("alignment.json")).parent
    alignment = json.loads((session_dir / "alignment.json").read_text(encoding="utf-8"))
    assert alignment["boardSequenceGaps"] == [{"bootId": 7, "missing": 4}]
    assert alignment["schemaVersion"] == 4


def test_alignment_gap_totals_are_empty_when_none_were_given(tmp_path):
    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=7)

    SessionDataRecorder._write_session(project, 10.0, 100.0, 11.0, (), (), (), ())

    session_dir = next(Path(tmp_path).rglob("alignment.json")).parent
    alignment = json.loads((session_dir / "alignment.json").read_text(encoding="utf-8"))
    assert alignment["boardSequenceGaps"] == []


def test_the_validator_reads_the_gap_totals_the_recorder_wrote(tmp_path):
    from board_clock_chain_synthetic import device_row

    project = ProjectInfo(root=str(tmp_path), device_id="test", when=datetime(2026, 1, 2, 3, 4, 5), session=8)
    rows = (device_row(10.5, "TONE_STATUS", {}, 7, 1, 1_000_000, "tx_queue"),)

    SessionDataRecorder._write_session(
        project, 10.0, 100.0, 11.0, rows, (), (), (),
        board_sequence_gaps=[{"bootId": 7, "missing": 4}],
    )

    session_dir = next(Path(tmp_path).rglob("alignment.json")).parent.parent
    report = validate_session(session_dir, profile=ValidationProfile.FAST)
    result = next(item for item in report.results if item.rule_id == "events.board_time")
    assert result.status.value == "warning", result.message
    assert "board boot 7: the live tracker counted 4 missing message(s)" in result.message


def test_a_clap_and_a_barcode_report_reach_the_chain_as_the_recorder_wrote_them():
    """CAN frame -> Source -> recorder row -> what the chain reads.

    The translators, the recorder and the chain were each tested against rows
    their own author wrote. This runs one clap and one barcode report through
    all three and checks the columns and names the chain reads.
    """
    from reachaq.device import CanTransportConfiguration, Target
    from reachaq.device.can_interface import CanInterface
    from reachaq.device.socketcan_jerrycan import (
        JerryCANCmdType, JerryCANMsg, JerryCANTimestampKind, JerryCANTiming, SyncBarcode, SyncClapObserved,
    )
    from reachaq.app.model import board_clock_chain as chain

    io_module, boot = 0x08, 0xB007
    interface = CanInterface(
        required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration(kind="socketcan", fd=True),
    )
    interface._get_index = lambda item: item.index
    interface._get_timestamp_ns = lambda item: item.timestamp_ns

    def frame(message_type, stamp, sequence, board_us, index):
        message = JerryCANMsg()
        message.type = message_type
        message.dst_id = io_module
        message.index = index
        message.board_timing_valid = True
        message.timing = JerryCANTiming(
            version=1, kind=stamp, boot_id=boot, sequence=sequence, board_time_us=board_us,
        )
        return message

    clap_frame = frame(JerryCANCmdType.SYNC_CLAP_OBSERVED, JerryCANTimestampKind.OBSERVED, 5, 7_200_000, 101_200_000_000)
    clap_frame.sync_clap_observed = SyncClapObserved(tick=41, clapper_node=io_module)
    barcode_frame = frame(
        JerryCANCmdType.SYNC_BARCODE, JerryCANTimestampKind.PHYSICAL_START, 6, 7_000_000, 101_500_000_000,
    )
    barcode_frame.sync_barcode = SyncBarcode(tick=41)
    clap, barcode = interface._translate(clap_frame), interface._translate(barcode_frame)
    # What a time-synced board's row carries: an event time apart from the receive time.
    clap.event_perf_time = 99.0

    recorder = SessionDataRecorder(object(), _EventSource("trace_received"))
    try:
        recorder._on_device_message(SystemStatusMessageKind.SYNC_CLAP_OBSERVATION, clap, 101.2, 1.0)
        recorder._on_device_message(SystemStatusMessageKind.SYNC_BARCODE_REPORT, barcode, 101.5, 1.0)
        rows = tuple(SessionDataRecorder._normalize_device_row(row) for row in recorder._device_rows)
    finally:
        recorder.close()

    assert rows[0][0] == pytest.approx(99.0) and rows[0][9] == pytest.approx(101.2)
    assert chain.has_barcode_reports(rows)
    (clap_seen,) = chain._envelopes(rows, SystemStatusMessageKind.SYNC_CLAP_OBSERVATION.name)
    assert (clap_seen.address, clap_seen.boot_id, clap_seen.board_us) == (io_module, boot, 7_200_000)
    assert clap_seen.payload["tick"] == 41
    assert clap_seen.payload["clapper_node"] == io_module
    assert clap_seen.stamp_kind == chain._STAMP_OBSERVED == "observed"
    assert clap_seen.host_perf == pytest.approx(101.2)  # the receive time, not the event time
    (barcode_seen,) = chain._envelopes(rows, SystemStatusMessageKind.SYNC_BARCODE_REPORT.name)
    assert (barcode_seen.address, barcode_seen.boot_id, barcode_seen.board_us) == (io_module, boot, 7_000_000)
    assert barcode_seen.payload["tick"] == 41
    assert barcode_seen.stamp_kind == chain._STAMP_START_EDGE == "physical_start"
    assert barcode_seen.host_perf == pytest.approx(101.5)


# --- The nearest recorded frame to an event -------------------------------------------------------

def _frame_timeline(perf_times):
    perf = np.asarray(perf_times, dtype=np.float64)
    return {
        "status": "ready",
        "primaryCamera": "left",
        "frameIds": np.arange(len(perf), dtype=np.int64) + 100,
        "perfTimes": perf,
        "wallTimes": perf + 1000.0,
        "recordedFrameIndices": np.arange(len(perf), dtype=np.int64),
        "resolutionSeconds": 0.1,
        "method": "test_timeline",
    }


def _frame_association(timeline, perf_time):
    return SessionDataRecorder._event_alignment_record(
        perf_time, None, start_perf=0.0, start_wall=1000.0, frame_timeline=timeline,
        method="test", confidence="test",
    )["frameAssociation"]


def test_event_alignment_names_the_nearest_frame_at_both_ends_of_the_timeline():
    timeline = _frame_timeline([10.0, 10.1, 10.25, 10.4])

    before_first = _frame_association(timeline, 9.0)
    assert before_first["nearestFrameId"] == 100
    assert before_first["nearestFrameSignedOffsetSeconds"] == pytest.approx(-1.0)
    assert before_first["frameId"] == 100
    assert before_first["relation"] == "first_recorded_frame_at_or_after_event"

    after_last = _frame_association(timeline, 11.0)
    assert after_last["nearestFrameId"] == 103
    assert after_last["nearestFrameSignedOffsetSeconds"] == pytest.approx(0.6)
    assert after_last["frameId"] == 103
    assert after_last["relation"] == "last_recorded_frame_before_event"

    on_first = _frame_association(timeline, 10.0)
    assert (on_first["nearestFrameId"], on_first["frameId"]) == (100, 100)
    assert on_first["nearestFrameSignedOffsetSeconds"] == 0.0
    on_last = _frame_association(timeline, 10.4)
    assert (on_last["nearestFrameId"], on_last["frameId"]) == (103, 103)

    between = _frame_association(timeline, 10.2)
    assert between["nearestFrameId"] == 102  # 10.25 is 0.05 away, 10.1 is 0.1
    assert between["frameId"] == 102  # the first frame at or after the event
    just_after = _frame_association(timeline, 10.12)
    assert just_after["nearestFrameId"] == 101
    assert just_after["frameId"] == 102


def test_event_alignment_with_one_frame_names_that_frame():
    timeline = _frame_timeline([10.0])

    for perf_time in (9.0, 10.0, 11.0):
        association = _frame_association(timeline, perf_time)
        assert association["nearestFrameId"] == 100
        assert association["frameId"] == 100


def test_event_alignment_on_a_tie_names_the_earlier_frame():
    # Exactly halfway: the distances are equal in floating point, and argmin took the first.
    timeline = _frame_timeline([0.0, 1.0, 2.0, 3.0])

    for halfway, earlier in ((0.5, 100), (1.5, 101), (2.5, 102)):
        association = _frame_association(timeline, halfway)
        assert association["nearestFrameId"] == earlier
        assert association["nearestFrameSignedOffsetSeconds"] == 0.5
        assert association["frameId"] == earlier + 1  # the first frame at or after the event


def test_event_alignment_does_not_read_the_whole_timeline_for_each_event():
    # Every observed IO row is looked up on the Stop path: a scan of every frame made that
    # 22 s for 17,000 edges. Whole-array arithmetic on the timeline raises here.
    class _OnlyElementsAndSearch(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            raise AssertionError(f"{ufunc.__name__} over the whole frame timeline")

    perf = (10.0 + 0.01 * np.arange(1000)).view(_OnlyElementsAndSearch)
    timeline = _frame_timeline(perf)
    timeline["perfTimes"] = perf

    association = _frame_association(timeline, 15.003)

    assert association["nearestFrameId"] == 100 + 500
    assert association["frameId"] == 100 + 501


def test_event_alignment_names_the_frame_np_argmin_names_on_random_times():
    rng = np.random.default_rng(20261106)
    for frame_count in (1, 2, 3, 10, 500):
        perf = np.sort(rng.choice(np.arange(1_000_000), size=frame_count, replace=False)) / 1000.0 + 100.0
        timeline = _frame_timeline(perf)
        middles = (perf[:-1] + perf[1:]) / 2  # ties, or as near as floating point makes them
        times = np.concatenate([
            rng.uniform(perf[0] - 5.0, perf[-1] + 5.0, 400),  # in the timeline and past both ends
            perf,  # on a frame
            middles,
            [perf[0] - 1e-9, perf[0] + 1e-9, perf[-1] - 1e-9, perf[-1] + 1e-9],
            [-np.inf, np.inf, np.nan],
        ])
        for perf_time in times:
            expected = int(np.argmin(np.abs(perf - perf_time)))
            association = _frame_association(timeline, perf_time)
            assert association["nearestFrameId"] == 100 + expected, (frame_count, float(perf_time))
            expected_offset = float(perf_time) - float(perf[expected])
            actual_offset = association["nearestFrameSignedOffsetSeconds"]
            assert actual_offset == expected_offset or (np.isnan(actual_offset) and np.isnan(expected_offset))
