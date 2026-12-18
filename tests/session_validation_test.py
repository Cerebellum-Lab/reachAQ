import hashlib
import json
from pathlib import Path

import pytest
import yaml

from reachaq.session_validation import ValidationProfile, validate_session
from reachaq.session_validation.cli import main


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _session(tmp_path, metadata_schema=2):
    root = tmp_path / "session001"
    generation = "session001-g1"
    metadata = {
        "metadataSchemaVersion": metadata_schema,
        "metadataGenerationId": generation,
        "sessionId": "session001",
    }
    metadata_json = root / "session001_metadata.json"
    _write(metadata_json, json.dumps(metadata))
    _write(root / "session001_metadata.yaml", yaml.safe_dump(metadata))
    _write(root / "streams/alignment.json", json.dumps({
        "schemaVersion": 2, "metadataGenerationId": generation,
    }))
    stream_manifest = {
        "schemaVersion": 2,
        "metadataGenerationId": generation,
        "sessionId": "session001",
        "sessionComplete": True,
        "enabledSources": [],
        # As _write_session publishes it: alignment.json is always listed.
        "files": [_manifest_entry(root, "streams/alignment.json")],
    }
    _write(root / "streams/stream_manifest.json", json.dumps(stream_manifest))
    files = []
    for path in (
        metadata_json,
        root / "session001_metadata.yaml",
        root / "streams/stream_manifest.json",
    ):
        data = path.read_bytes()
        files.append({
            "path": path.relative_to(root).as_posix(),
            "sizeBytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    _write(root / "manifest.json", json.dumps({
        "schemaVersion": 1,
        "metadataGenerationId": generation,
        "authoritativeMetadata": metadata_json.name,
        "files": files,
    }))
    return root


def test_quick_validator_is_read_only(tmp_path):
    root = _session(tmp_path)
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*") if path.is_file()
    }
    report = validate_session(root, profile=ValidationProfile.QUICK)
    after = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*") if path.is_file()
    }
    assert report.exit_code == 0
    assert before == after


@pytest.mark.parametrize("schema, status", [(2, "pass"), (3, "pass"), (4, "pass"), (5, "fail")])
def test_metadata_schemas_2_to_4_are_read(tmp_path, schema, status):
    # Schema 3 (the calibration's cameras, identity by serial) only adds fields to 2. Schema 4
    # (camera1..N with nicknames, since v4.2.0) is what the app writes: the validator refused it until 2026-12-17.
    report = validate_session(_session(tmp_path, metadata_schema=schema), profile=ValidationProfile.QUICK)
    rule = next(item for item in report.results if item.rule_id == "session.schema")
    assert rule.status.value == status


def test_full_validator_detects_manifest_hash_failure(tmp_path):
    root = _session(tmp_path)
    (root / "session001_metadata.yaml").write_text("changed", encoding="utf-8")
    report = validate_session(root, profile=ValidationProfile.FULL)
    assert report.exit_code in {1, 2}
    manifest = next(item for item in report.results if item.rule_id == "session.manifest")
    assert manifest.status.value == "fail"


def test_cli_writes_only_explicit_output(tmp_path):
    root = _session(tmp_path)
    output = tmp_path / "report.json"
    assert main([str(root), "--quick", "--json", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["profile"] == "quick"


def test_fast_validator_checks_board_clock_and_sequence_evidence(tmp_path):
    root = _session(tmp_path)
    columns = (
        "perf_time", "host_receive_perf_time", "board_boot_id",
        "board_sequence", "board_time_us", "board_timestamp_kind",
        "board_aligned_perf_time", "board_clock_model_id",
        "board_clock_uncertainty_seconds", "estimated_transport_delay_seconds",
        "event_perf_time", "event_timestamp_method", "event_timing_confidence",
    )
    rows = (
        (10.0, 10.01, 7, 1, 1000, "physical_start", 10.0, "m1", 0.001,
         0.01, 10.0, "board_clock_affine", "board_timestamp"),
        (10.1, 10.11, 7, 2, 101000, "completed", 10.1, "m1", 0.001,
         0.01, 10.1, "board_clock_affine", "board_timestamp"),
    )
    path = root / "streams/device.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        import csv
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)

    report = validate_session(root, profile=ValidationProfile.FAST)

    result = next(item for item in report.results if item.rule_id == "events.board_time")
    assert result.status.value == "pass"
    assert result.observed["timestamped_rows"] == 2


def test_validator_checks_merged_frame_ids_and_event_association(tmp_path):
    root = _session(tmp_path)
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream["enabledSources"] = [{
        "id": "camera.left",
        "kind": "camera",
        "path": "left.mp4",
        "sampleCount": 2,
        "persistenceStatus": "written",
        "diagnostics": {
            "writer_frame_count": 2,
            "timestamp_row_count": 2,
            "decoded_frame_count": 2,
        },
    }]
    _write(stream_path, json.dumps(stream))
    _write(root / "left.mp4", "fixture")
    _write(
        root / "session001_frame_timing.csv",
        "frame_id,utc_when,frame_present_left\n10,1000.0,1\n11,1000.01,1\n",
    )
    event_columns = (
        "perf_time,offset_seconds,wall_time,event_name,event_id,event_index,"
        "context_json,timestamp_method,frame_id,recorded_frame_index,"
        "frame_relation,frame_start_perf_time,frame_start_offset_seconds,"
        "frame_start_wall_time,event_to_frame_start_seconds,alignment_method,"
        "alignment_confidence\n"
    )
    _write(
        root / "streams/events.csv",
        event_columns
        + "20.0,1.0,1000.005,event,id,1,{},host,11,1,following,20.005,"
        "1.005,1000.01,0.005,writer_timeline,writer_timestamp\n",
    )

    report = validate_session(
        root,
        profile=ValidationProfile.FAST,
        selected_rules=("camera.ledger", "events.frames"),
    )

    assert next(
        item for item in report.results if item.rule_id == "camera.ledger"
    ).status.value == "pass"
    assert next(
        item for item in report.results if item.rule_id == "events.frames"
    ).status.value == "pass"


def test_ledger_reads_a_mixed_case_camera_by_the_column_the_merge_writes(tmp_path):
    # The merge lowercases camera names for its columns
    # (AppModel._camera_timing_field_name): stimCam's is frame_present_stimcam.
    root = _session(tmp_path)
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream["enabledSources"] = [{
        "id": "camera.stimCam",
        "kind": "camera",
        "path": "stimCam.mp4",
        "sampleCount": 2,
        "persistenceStatus": "written",
    }]
    _write(stream_path, json.dumps(stream))
    _write(
        root / "session001_frame_timing.csv",
        "frame_id,utc_when,frame_present_stimcam\n10,1000.0,1\n11,1000.01,1\n",
    )

    report = validate_session(
        root, profile=ValidationProfile.FAST, selected_rules=("camera.ledger",))

    result = next(item for item in report.results if item.rule_id == "camera.ledger")
    assert result.status.value == "pass", result.message
    assert result.observed["camera_counts"] == {"stimCam": 2}


def test_ledger_accepts_a_real_dropped_frame_and_warns(tmp_path):
    # A dropped frame: the capture writes a blank in its place (video_capture.py),
    # so the writer, timestamp rows and sampleCount count it, but it has no arrival
    # time and the merge marks it frame_present_left=0. camera_alignment.json
    # records presentFrames, the frames the camera actually delivered.
    root = _session(tmp_path)
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream["enabledSources"] = [{
        "id": "camera.left",
        "kind": "camera",
        "path": "left.mp4",
        "sampleCount": 3,
        "persistenceStatus": "written",
        "diagnostics": {
            "writer_frame_count": 3,
            "timestamp_row_count": 3,
            "decoded_frame_count": 3,
        },
    }]
    _write(stream_path, json.dumps(stream))
    _write(root / "streams/camera_alignment.json", json.dumps({
        "primaryCamera": "left",
        "primaryFrameCount": 3,
        "synchronizationComplete": True,
        "cameras": {"left": {
            "firstFrameId": 10, "lastFrameId": 12, "timestampRows": 3,
            "presentFrames": 2, "frameIdGapCount": 0,
            "missingPrimaryFrameIds": [], "extraFrameIds": [],
            "earlyFrameIds": [], "lateFrameIds": [],
        }},
    }))
    _write(
        root / "session001_frame_timing.csv",
        "frame_id,utc_when,frame_when_left,frame_present_left\n"
        "10,1000.0,5.0,1\n11,1000.01,,0\n12,1000.02,5.02,1\n",
    )

    report = validate_session(
        root, profile=ValidationProfile.FAST, selected_rules=("camera.ledger",))

    result = next(item for item in report.results if item.rule_id == "camera.ledger")
    assert result.status.value == "warning", result.message
    assert "camera left: 1 dropped frame(s)" in result.message
    assert result.observed["camera_counts"] == {"left": 2}


def test_ledger_fails_when_presence_disagrees_with_the_alignment(tmp_path):
    root = _session(tmp_path)
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream["enabledSources"] = [{
        "id": "camera.left", "kind": "camera", "path": "left.mp4",
        "sampleCount": 3, "persistenceStatus": "written",
    }]
    _write(stream_path, json.dumps(stream))
    _write(root / "streams/camera_alignment.json", json.dumps({
        "cameras": {"left": {"timestampRows": 3, "presentFrames": 3}},
    }))
    _write(
        root / "session001_frame_timing.csv",
        "frame_id,utc_when,frame_present_left\n10,1000.0,1\n11,1000.01,0\n12,1000.02,1\n",
    )

    report = validate_session(
        root, profile=ValidationProfile.FAST, selected_rules=("camera.ledger",))

    result = next(item for item in report.results if item.rule_id == "camera.ledger")
    assert result.status.value == "fail"
    assert "camera left: ledger=2 expected=3" in result.message


def test_validator_reconciles_trial_and_protocol_operation(tmp_path):
    root = _session(tmp_path)
    recipe = {
        "operation_id": "prepared-op",
        "protocol_id": "p",
        "logical_trial_id": 1,
        "attempt_id": 1,
        "requested_row": {"trial_id": 1},
        "resolved_dcs_target": [1, 2, 3],
        "resolved_motor_target": [4, 5, 6],
        "position_evidence": {"mode": "base"},
        "stimulus_selected": False,
        "stimulus_seed": 1,
        "stimulus_draw": 0.5,
    }
    record = {
        "session_id": "session001",
        "operation_id": "can-send-context",
        "trial_id": 1,
        "attempt_id": 1,
        "attempt_label": "1.1",
        "send_perf_time": 10.0,
        "send_ack_perf_time": 10.1,
        "finalized_perf_time": 11.0,
        "outcome": "success",
        "reach_count": 1,
        "success_count": 1,
        "consumption_count": 1,
        "protocol_context": {
            "protocol_id": "p",
            "compiled_recipe": recipe,
        },
        "protocol_operation": {
            "recipe": recipe,
            "state": "completed",
            "observations": [
                {"state": "preparing", "perf_time": 9.0},
                {"state": "completed", "perf_time": 11.0},
            ],
        },
    }
    _write(root / "streams/trials.jsonl", json.dumps(record) + "\n")
    _write(root / "streams/trial_summary.json", json.dumps({
        "physical_attempts": 1,
        "hardware_errors": 0,
        "incomplete_attempts": 0,
        "pending_analysis_attempts": 0,
        "pellets_presented": 1,
        "reaches": 1,
        "successful_reaches": 1,
        "pellets_consumed": 1,
    }))

    report = validate_session(
        root,
        profile=ValidationProfile.FAST,
        selected_rules=("trials.lifecycle", "trials.protocol"),
    )

    assert next(
        item for item in report.results if item.rule_id == "trials.lifecycle"
    ).status.value == "pass"
    assert next(
        item for item in report.results if item.rule_id == "trials.protocol"
    ).status.value == "pass"


def _attempt(attempt_id, outcome, error=""):
    return {
        "operation_id": f"can-send-{attempt_id}",
        "trial_id": 1,
        "attempt_id": attempt_id,
        "attempt_label": f"1.{attempt_id}",
        "send_perf_time": 10.0 * attempt_id,
        "send_ack_perf_time": 10.0 * attempt_id + 0.1,
        "finalized_perf_time": 10.0 * attempt_id + 1.0,
        "outcome": outcome,
        "error": error,
        "reach_count": 0,
        "success_count": 0,
        "consumption_count": 0,
    }


def _write_attempts(root, attempts, **summary_changes):
    _write(root / "streams/trials.jsonl", "".join(json.dumps(item) + "\n" for item in attempts))
    summary = {
        "physical_attempts": len(attempts),
        "hardware_errors": 0,
        "incomplete_attempts": sum(
            item["outcome"] in {"incomplete", "aborted"} for item in attempts
        ),
        "pending_analysis_attempts": 0,
        # The ledger counts a logical trial once, whatever its attempts.
        "pellets_presented": len({item["trial_id"] for item in attempts}),
        "reaches": 0,
        "successful_reaches": 0,
        "pellets_consumed": 0,
    }
    summary.update(summary_changes)
    _write(root / "streams/trial_summary.json", json.dumps(summary))


def test_unscored_attempts_warn_with_their_labels_and_reasons(tmp_path):
    root = _session(tmp_path)
    _write_attempts(root, [
        _attempt(1, "incomplete", "intertrial analysis ended without a result"),
        _attempt(2, "failure"),
        _attempt(3, "incomplete", "intertrial analysis ended without a result"),
        _attempt(4, "aborted", "recording aborted by operator"),
    ])

    result = _rule(root, "trials.lifecycle")

    assert result.status.value == "warning"
    assert result.message == (
        "incomplete attempts 1.1, 1.3: intertrial analysis ended without a result; "
        "aborted attempt 1.4: recording aborted by operator"
    )


def _write_ledger(root, build):
    # trials.jsonl and trial_summary.json as the recorder writes them: the
    # ledger's records one per line and its summary unchanged.
    from reachaq.behavior.pellet_trial import PelletTrialLedger

    ledger = PelletTrialLedger("session001")
    build(ledger)
    _write(root / "streams/trials.jsonl", "".join(
        json.dumps(record) + "\n" for record in ledger.to_records()))
    summary = ledger.summary()
    _write(root / "streams/trial_summary.json", json.dumps(summary))
    return summary


def _retried_after_missing_pellet(ledger):
    from reachaq.behavior.pellet_trial import TrialOutcome

    ledger.begin_send(1.0, 1.0)
    ledger.acknowledge_presentation(1.1, 1.1)
    ledger.finalize(TrialOutcome.PELLET_MISSING, 6.0, 6.0, retry=True)
    ledger.begin_send(7.0, 7.0)
    ledger.acknowledge_presentation(7.1, 7.1)
    ledger.finalize(TrialOutcome.SUCCESS, 12.0, 12.0)


def _hardware_error_after_ack(ledger):
    from reachaq.behavior.pellet_trial import HardwareErrorKind, TrialOutcome

    ledger.begin_send(1.0, 1.0)
    ledger.acknowledge_presentation(1.1, 1.1)
    ledger.finalize_hardware_error(
        list(HardwareErrorKind)[0], 3.0, 3.0, error="stage fault")
    ledger.begin_send(4.0, 4.0)
    ledger.acknowledge_presentation(4.1, 4.1)
    ledger.finalize(TrialOutcome.SUCCESS, 9.0, 9.0)


@pytest.mark.parametrize(
    "build", [_retried_after_missing_pellet, _hardware_error_after_ack])
def test_pellets_presented_counts_logical_trials_like_the_ledger(tmp_path, build):
    # B10-01: the summary counts a trial once however many attempts it took,
    # and never counts a hardware-error attempt; a retried trial is not a
    # summary mismatch.
    root = _session(tmp_path)
    summary = _write_ledger(root, build)

    result = _rule(root, "trials.lifecycle")

    assert summary["pellets_presented"] == 1
    assert summary["physical_attempts"] == 2
    assert "pellets_presented" not in result.message
    assert result.status.value != "fail"


def test_a_pellets_presented_count_per_attempt_still_fails(tmp_path):
    root = _session(tmp_path)
    summary = _write_ledger(root, _retried_after_missing_pellet)
    summary["pellets_presented"] = summary["physical_attempts"]
    _write(root / "streams/trial_summary.json", json.dumps(summary))

    result = _rule(root, "trials.lifecycle")

    assert result.status.value == "fail"
    assert "trial summary pellets_presented=2; recomputed=1" in result.message


def test_an_incomplete_count_that_disagrees_with_the_attempts_fails(tmp_path):
    root = _session(tmp_path)
    _write_attempts(
        root,
        [_attempt(1, "incomplete", "intertrial analysis ended without a result")],
        incomplete_attempts=0,
    )

    result = _rule(root, "trials.lifecycle")

    assert result.status.value == "fail"
    assert "trial summary incomplete_attempts=0; recomputed=1" in result.message


def test_validator_reconciles_automatic_shift_policy_and_recommendation(tmp_path):
    root = _session(tmp_path)
    policy = {
        "policy_id": "rolling-failures",
        "revision": 2,
        "eligible_outcomes": ["failure"],
        "reduction_method": "median",
        "target_reach_offset_dcs": [1.5, -3.0, 1.0],
        "deadbands_mm": [0.5, 1.0, 0.5],
        "maximum_update_mm": [2.0, 2.0, 2.0],
        "maximum_absolute_mm": [5.0, 5.0, 5.0],
        "apply_automatically": False,
    }
    recommendation = {
        "generation": 3,
        "resolved_target_dcs": [4.0, 5.0, 6.0],
        "apply_automatically": False,
    }
    recipe = {
        "operation_id": "prepared-op",
        "protocol_id": "p",
        "logical_trial_id": 1,
        "attempt_id": 1,
        "requested_row": {
            "trial_id": 1,
            "position_mode": "reach_derived_automatic",
            "automatic_shift_policy_id": "rolling-failures",
        },
        "resolved_dcs_target": [1.0, 2.0, 3.0],
        "resolved_motor_target": [1.0, 2.0, 3.0],
        "position_evidence": {
            "mode": "reach_derived_automatic",
            "automatic_status": "recommendation_only",
            "automatic_policy": policy,
            "automatic_recommendation": recommendation,
        },
        "stimulus_selected": False,
        "stimulus_seed": 1,
        "stimulus_draw": 0.5,
    }
    record = {
        "trial_id": 1,
        "attempt_id": 1,
        "protocol_context": {"protocol_id": "p", "compiled_recipe": recipe},
        "protocol_operation": {
            "recipe": recipe,
            "state": "completed",
            "observations": [{"state": "completed", "perf_time": 1.0}],
        },
    }
    _write(root / "streams/trials.jsonl", json.dumps(record) + "\n")

    report = validate_session(
        root,
        profile=ValidationProfile.FAST,
        selected_rules=("trials.protocol",),
    )

    assert next(
        item for item in report.results if item.rule_id == "trials.protocol"
    ).status.value == "pass"


def _pose_source_contract(tmp_path, listed, present):
    # As the recorder writes it: "path" names the source, "paths" are its files.
    root = _session(tmp_path)
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream["enabledSources"] = [{
        "id": "pose",
        "kind": "pose",
        "path": "pose",
        "paths": listed,
        "sampleCount": 10,
        "persistenceStatus": "written",
    }]
    _write(stream_path, json.dumps(stream))
    for name in present:
        _write(root / name, "h5")
    report = validate_session(
        root, profile=ValidationProfile.QUICK, selected_rules=("sources.contract",))
    return next(item for item in report.results if item.rule_id == "sources.contract")


def test_a_source_written_as_several_files_is_checked_by_its_paths(tmp_path):
    files = ["s_left_raw2D_live.h5", "s_right_raw2D_live.h5"]
    assert _pose_source_contract(tmp_path, files, files).status.value == "pass"


def test_a_missing_file_among_a_sources_paths_is_named(tmp_path):
    files = ["s_left_raw2D_live.h5", "s_right_raw2D_live.h5"]
    result = _pose_source_contract(tmp_path, files, files[:1])
    assert result.status.value == "fail"
    assert "pose: artifact missing: s_right_raw2D_live.h5" in result.message


def test_a_source_with_an_empty_paths_list_is_missing(tmp_path):
    result = _pose_source_contract(tmp_path, [], [])
    assert result.status.value == "fail"
    assert "pose: artifact missing" in result.message


def test_event_sources_may_be_empty_without_failing_continuous_coverage(tmp_path):
    root = _session(tmp_path)
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream["enabledSources"] = [{
        "id": "laser_outputs",
        "kind": "laser_commands_and_states",
        "path": "streams/laser.csv",
        "sampleCount": 0,
        "persistenceStatus": "written",
    }]
    _write(stream_path, json.dumps(stream))
    _write(root / "streams/laser.csv", "perf_time,event\n")

    report = validate_session(
        root,
        profile=ValidationProfile.FAST,
        selected_rules=("sources.contract", "events.frames"),
    )

    assert next(
        item for item in report.results if item.rule_id == "sources.contract"
    ).status.value == "pass"
    assert next(
        item for item in report.results if item.rule_id == "events.frames"
    ).status.value == "not_applicable"


def test_tone_confirmation_rejects_unmatched_in_session_evidence(tmp_path):
    root = _session(tmp_path)
    alignment_path = root / "streams/alignment.json"
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    alignment.update({
        "canonicalBoundary": {"startPerfTime": 10.0, "endPerfTime": 20.0},
        "toneConfirmation": {
            "matched": [],
            "unmatchedEvents": [{"eventPerfTime": 12.0}],
            "unmatchedEdges": [{"perfTime": 13.0}],
            "artifacts": [],
        },
    })
    _write(alignment_path, json.dumps(alignment))

    report = validate_session(
        root,
        profile=ValidationProfile.FAST,
        selected_rules=("events.tones",),
    )

    result = next(item for item in report.results if item.rule_id == "events.tones")
    assert result.status.value == "fail"
    assert result.observed["unmatched_events"] == 1
    assert result.observed["unmatched_edges"] == 1


# ------------------------------------- manual Run Pulse events in laser.csv (D-D)

_LASER_HEADER = "perf_time,event,channel,source,operation_id,context_json,frame_id\n"


def _laser_row(perf, event, source, operation_id, frame_id=11):
    context = '"{""manual"": true}"' if operation_id.startswith("manual-") else "{}"
    return f"{perf},{event},1,{source},{operation_id},{context},{frame_id}\n"


def _rule(root, rule_id):
    report = validate_session(
        root, profile=ValidationProfile.FAST, selected_rules=(rule_id,))
    return next(item for item in report.results if item.rule_id == rule_id)


def test_events_laser_counts_the_manual_run_pulse_events(tmp_path):
    # A manual Run Pulse fired while recording is kept as a requested row and
    # an outcome row sharing its manual- id; the rule says how many it found,
    # and how each ended, so a reviewer sees them and never takes a refused
    # one for one that fired (Ben, 2026-09-30).
    root = _session(tmp_path)
    _write(root / "streams/laser.csv", _LASER_HEADER + "".join((
        _laser_row(10.0, "requested", "manual pulse", "manual-a"),
        _laser_row(10.0, "trace", "internal pulse", ""),
        _laser_row(10.2, "completed", "manual pulse", "manual-a"),
        _laser_row(11.0, "requested", "manual pulse", "manual-b"),
        _laser_row(11.1, "refused", "manual pulse", "manual-b"),
        _laser_row(12.0, "requested", "manual pulse", "manual-c"),
        _laser_row(12.5, "cancelled", "manual pulse", "manual-c"),
        # Its request fell before Record: a legitimate single row, no warning.
        _laser_row(13.0, "failed", "manual pulse", "manual-d"),
        # Its outcome fell after Stop.
        _laser_row(14.0, "requested", "manual pulse", "manual-e"),
    )))

    result = _rule(root, "events.laser")

    assert result.status.value == "pass"
    assert result.message == (
        "Laser events have recorded-frame evidence; 5 manual Run Pulse event(s) "
        "(1 completed, 1 failed, 1 cancelled, 1 refused, 1 with no outcome)")

    # With none, the message is what it was.
    _write(root / "streams/laser.csv", _LASER_HEADER + _laser_row(
        10.0, "trace", "internal pulse", ""))
    assert _rule(root, "events.laser").message == (
        "Laser events have recorded-frame evidence")


def _write_protocol_trial_with_a_laser(root, laser_operation_id):
    recipe = {
        "operation_id": "prepared-op",
        "protocol_id": "p",
        "logical_trial_id": 1,
        "attempt_id": 1,
        "requested_row": {"trial_id": 1},
        "resolved_dcs_target": [1, 2, 3],
        "resolved_motor_target": [4, 5, 6],
        "position_evidence": {"mode": "base"},
        "stimulus_selected": False,
        "stimulus_seed": 1,
        "stimulus_draw": 0.5,
        "laser_profile": {"profile_id": "burst", "revision": 1},
    }
    record = {
        "trial_id": 1,
        "attempt_id": 1,
        "protocol_context": {"protocol_id": "p", "compiled_recipe": recipe},
        "protocol_operation": {
            "recipe": recipe,
            "state": "completed",
            "observations": [{"state": "completed", "perf_time": 11.0}],
            "actions": {"laser": {
                "state": "completed", "operation_id": laser_operation_id}},
        },
    }
    _write(root / "streams/trials.jsonl", json.dumps(record) + "\n")


def test_manual_run_pulse_events_are_never_a_protocol_lasers_evidence(tmp_path):
    root = _session(tmp_path)
    manual = (
        _laser_row(10.5, "requested", "manual pulse", "manual-a"),
        _laser_row(10.6, "completed", "manual pulse", "manual-a"),
    )
    _write(root / "streams/laser.csv", _LASER_HEADER + "".join((
        _laser_row(10.0, "prepared", "protocol operation", "protocol-op"),
        *manual,
        _laser_row(11.0, "completed", "protocol operation", "protocol-op"),
    )))
    _write_protocol_trial_with_a_laser(root, "protocol-op")

    # Manual events beside a trial's own leave it passing.
    assert _rule(root, "trials.protocol").status.value == "pass"

    # A trial naming a manual- id is not satisfied by rows under it, even
    # rows that read as a protocol operation's.
    _write(root / "streams/laser.csv", _LASER_HEADER + "".join((
        _laser_row(10.0, "prepared", "manual pulse", "manual-a"),
        *manual,
    )))
    _write_protocol_trial_with_a_laser(root, "manual-a")

    result = _rule(root, "trials.protocol")
    assert result.status.value == "fail"
    assert "laser prepared event is absent" in result.message


def _manifest_entry(root, relative):
    data = (root / relative).read_bytes()
    return {
        "path": relative,
        "sizeBytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _publish_stream_manifest(root, **changes):
    """Rewrite the stream manifest, then the top-level entries that hash it."""
    stream_path = root / "streams/stream_manifest.json"
    stream = json.loads(stream_path.read_text(encoding="utf-8"))
    stream.update(changes)
    _write(stream_path, json.dumps(stream))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = [
        _manifest_entry(root, item["path"]) for item in manifest["files"]
    ]
    _write(manifest_path, json.dumps(manifest))


def _manifest_result(root, profile=ValidationProfile.QUICK):
    report = validate_session(
        root, profile=profile, selected_rules=("session.manifest",))
    return next(item for item in report.results if item.rule_id == "session.manifest")


def _source(source_id, kind, path):
    return {
        "id": source_id, "kind": kind, "path": path,
        "sampleCount": 1, "persistenceStatus": "written",
    }


def _session_with_sources(tmp_path, *, present, listed, sources=None):
    root = _session(tmp_path)
    for relative in present:
        _write(root / relative, f"{relative}\n")
    _publish_stream_manifest(
        root,
        enabledSources=sources if sources is not None else [
            _source("device", "decoded_can_and_device_events", "streams/device.csv"),
            # Every NI channel names the one file they share.
            _source("nidaq.force", "nidaq_analog", "streams/nidaq.h5"),
            _source("nidaq.cam_frames", "nidaq_digital", "streams/nidaq.h5"),
            _source("laser_outputs", "laser_commands_and_states", "streams/laser.csv"),
        ],
        files=[
            _manifest_entry(root, relative)
            for relative in ("streams/alignment.json", *listed)
        ],
    )
    return root


_SOURCE_FILES = ("streams/device.csv", "streams/nidaq.h5", "streams/laser.csv")


def test_session_manifest_fails_a_source_file_on_disk_that_is_not_listed(tmp_path):
    # Listing is what puts a file under the size and hash checks; a file left off the
    # list is checked by nothing, and every other check still passes.
    root = _session_with_sources(
        tmp_path, present=_SOURCE_FILES,
        listed=("streams/device.csv", "streams/laser.csv"))

    for profile in (ValidationProfile.QUICK, ValidationProfile.FULL):
        result = _manifest_result(root, profile)
        assert result.status.value == "fail", profile
        assert "streams/nidaq.h5" in result.message
        assert "nidaq_analog" in result.message
        assert "streams/device.csv" not in result.message
        assert "streams/laser.csv" not in result.message
        # Two sources share that file; it is named once.
        assert result.message.count("streams/nidaq.h5") == 1


def test_session_manifest_passes_when_every_source_file_is_listed(tmp_path):
    root = _session_with_sources(
        tmp_path, present=_SOURCE_FILES, listed=_SOURCE_FILES)

    for profile in (ValidationProfile.QUICK, ValidationProfile.FULL):
        assert _manifest_result(root, profile).status.value == "pass", profile


def test_session_manifest_leaves_a_source_file_that_is_absent_to_the_source_rule(
    tmp_path,
):
    root = _session_with_sources(
        tmp_path, present=("streams/device.csv",), listed=("streams/device.csv",))

    assert _manifest_result(root).status.value == "pass"
    report = validate_session(
        root, profile=ValidationProfile.QUICK,
        selected_rules=("session.manifest", "sources.contract"))
    contract = next(item for item in report.results if item.rule_id == "sources.contract")
    assert contract.status.value == "fail"
    assert "nidaq.force: artifact missing" in contract.message


def test_session_manifest_does_not_expect_video_or_pose_files_to_be_listed(tmp_path):
    # The recorder lists none of these; camera.frames and stim.evidence check the video
    # and the evidence by content, and pose gets only an existence and sampleCount check.
    root = _session_with_sources(
        tmp_path,
        present=("s_left.mp4", "s_left_raw2D_live.h5", "streams/stim_camera_evidence.h5"),
        listed=(),
        sources=[
            _source("camera.left", "camera", "s_left.mp4"),
            {**_source("pose", "pose", "pose"), "paths": ["s_left_raw2D_live.h5"]},
            _source("stim_camera_evidence", "stim_camera_detection_evidence",
                    "streams/stim_camera_evidence.h5"),
        ],
    )

    assert _manifest_result(root, ValidationProfile.FULL).status.value == "pass"


def test_session_manifest_names_every_unlisted_file_of_a_source_with_several(tmp_path):
    # "paths" is read the way sources.contract reads it, for a kind that is listed.
    root = _session_with_sources(
        tmp_path,
        present=("streams/a.csv", "streams/b.csv"),
        listed=("streams/a.csv",),
        sources=[{**_source("device", "decoded_can_and_device_events", "streams"),
                  "paths": ["streams/a.csv", "streams/b.csv"]}],
    )

    result = _manifest_result(root)
    assert result.status.value == "fail"
    assert "streams/b.csv" in result.message
    assert "streams/a.csv" not in result.message


def test_session_manifest_reports_a_source_path_that_leaves_the_session(tmp_path):
    root = _session_with_sources(
        tmp_path, present=(), listed=(),
        sources=[_source("device", "decoded_can_and_device_events", "../outside.csv")],
    )

    result = _manifest_result(root)
    assert result.status.value == "fail"
    assert "escapes session" in result.message


def test_session_manifest_skips_an_empty_entry_among_a_sources_paths(tmp_path):
    root = _session_with_sources(
        tmp_path, present=(), listed=(),
        sources=[{**_source("device", "decoded_can_and_device_events", "streams"),
                  "paths": [None, ""]}],
    )

    assert _manifest_result(root).status.value == "pass"


# What _write_session lists whenever it exists, bar alignment.json (every session has
# that one) and the raw latency streams (left out when their writer is still closing).
_FINALIZED_FILES = (
    "streams/device.csv",
    "streams/events.csv",
    "streams/trials.jsonl",
    "streams/trial_summary.json",
    "streams/laser.csv",
    "streams/pressure.csv",
    "logs/session.log",
    "streams/camera_alignment.json",
    "streams/nidaq.h5",
    "streams/latency.h5",
    "20260102_test_session001_frame_timing.csv",
    "streams/tracking/trial_000001_attempt_001.json",
)


def _session_with_finalized_files(tmp_path, *, unlisted=()):
    root = _session(tmp_path)
    for relative in _FINALIZED_FILES:
        _write(root / relative, f"{relative}\n")
    _publish_stream_manifest(
        root,
        files=[
            _manifest_entry(root, relative)
            for relative in ("streams/alignment.json", *_FINALIZED_FILES)
            if relative not in unlisted
        ],
    )
    return root


@pytest.mark.parametrize("relative", ("streams/alignment.json", *_FINALIZED_FILES))
def test_session_manifest_fails_a_finalized_file_on_disk_that_is_not_listed(
    tmp_path, relative,
):
    # No enabled source names pressure.csv, camera_alignment.json, the frame timing or a
    # tracking file, so the source check cannot see them go missing from the list.
    root = _session_with_finalized_files(tmp_path, unlisted=(relative,))

    for profile in (ValidationProfile.QUICK, ValidationProfile.FULL):
        result = _manifest_result(root, profile)
        assert result.status.value == "fail", profile
        assert f"unlisted {relative}" in result.message


def test_session_manifest_passes_when_every_finalized_file_is_listed(tmp_path):
    root = _session_with_finalized_files(tmp_path)

    for profile in (ValidationProfile.QUICK, ValidationProfile.FULL):
        assert _manifest_result(root, profile).status.value == "pass", profile


def test_session_manifest_does_not_require_a_raw_latency_stream(tmp_path):
    # Finalization leaves one out of the list when its writer was still closing it, and
    # a later rewrite cannot say that it is final.
    root = _session_with_finalized_files(tmp_path)
    _write(root / "streams/latency/camera_right.h5", "raw")

    assert _manifest_result(root, ValidationProfile.FULL).status.value == "pass"


def test_session_manifest_matches_a_listed_file_whatever_its_spelling(tmp_path):
    spellings = (
        "./streams/device.csv",
        "streams/../streams/nidaq.h5",
        (tmp_path / "session001" / "streams/laser.csv").as_posix(),
    )
    root = _session_with_sources(tmp_path, present=_SOURCE_FILES, listed=spellings)

    assert _manifest_result(root, ValidationProfile.FULL).status.value == "pass"


def test_validation_passes_after_the_post_stop_trial_ledger_update(tmp_path):
    from datetime import datetime

    from reachaq.core import ProjectInfo
    from reachaq.app.model.session_data_recorder import SessionDataRecorder

    project = ProjectInfo(root=str(tmp_path), device_id="test",
                          when=datetime(2026, 1, 2, 3, 4, 5), session=7)
    root = Path(project.get_session_path().location)
    (root / "streams/tracking").mkdir(parents=True)
    tracking = root / "streams/tracking/trial_000001_attempt_001.json"
    tracking.write_text(json.dumps({"window": {"startPerf": 10.3, "endPerf": 11.0}}))
    pending = {
        "session_id": project.short_id, "operation_id": "send-1", "trial_id": 1,
        "attempt_id": 1, "attempt_label": "1.1", "send_perf_time": 10.25,
        "outcome": "pending_analysis",
    }
    # The files other processes write: video, pose and stim evidence.
    unlisted_files = (
        "session007_left.mp4",
        "session007_left_raw2D_live.h5",
        "streams/stim_camera_evidence.h5",
    )
    for relative in unlisted_files:
        (root / relative).write_bytes(b"written elsewhere")
    SessionDataRecorder._write_session(
        project, 10.0, 100.0, 12.0, (), (), (), (),
        trial_records=(pending,),
        trial_summary={"pending_analysis_attempts": 1},
        # The sources the app builds (_build_session_source_manifest).
        source_manifest=(
            _source("camera.left", "camera", "video/left"),
            _source("pose", "pose", "pose"),
            _source("nidaq.force", "nidaq_analog", "streams/nidaq.h5"),
            _source("device", "decoded_can_and_device_events", "streams/device.csv"),
            _source("stim_camera_evidence", "stim_camera_detection_evidence",
                    "streams/stim_camera_evidence.h5"),
            _source("laser_outputs", "laser_commands_and_states", "streams/laser.csv"),
            _source("session_logs", "logs", "logs/session.log"),
            _source("trials", "pellet_trial_ledger", "streams/trials.jsonl"),
        ),
        source_results={
            "camera.left": {"sampleCount": 3, "path": "session007_left.mp4", "failure": ""},
        },
    )
    # What persist_trial_tracking and then the ledger update do once analysis ends.
    record = json.loads(tracking.read_text())
    tracking.write_text(json.dumps({**record, "result": {"outcome": "success"}}))
    SessionDataRecorder.update_persisted_trial_ledger(
        project, ({**pending, "outcome": "success"},),
        {"pending_analysis_attempts": 0, "scored_trials": 1},
    )
    # The metadata publish that follows analysis hashes the stream manifest it left.
    _write(root / "metadata.json", json.dumps({"metadataGenerationId": "g"}))
    _write(root / "manifest.json", json.dumps({
        "schemaVersion": 1,
        "files": [_manifest_entry(root, "metadata.json"),
                  _manifest_entry(root, "streams/stream_manifest.json")],
    }))

    stream = json.loads((root / "streams/stream_manifest.json").read_text())
    listed = {item["path"] for item in stream["files"]}
    on_disk = {
        relative
        for source in stream["enabledSources"]
        for relative in (source.get("paths") or [source["path"]])
        if (root / relative).is_file()
    }
    # Every source's file is there, so the pass is not for want of anything to check;
    # and the recorder lists the exempt ones no more than the rule expects it to.
    assert {"streams/nidaq.h5", *unlisted_files} <= on_disk
    assert not set(unlisted_files) & listed
    assert {"streams/pressure.csv", "streams/alignment.json"} <= listed
    result = _manifest_result(root, ValidationProfile.FULL)
    assert result.status.value == "pass", result.message


# ------------------------------------- the camera/NI frame anchor (alignment.frames)

_FIT = {"valid": True, "method": "raw_bridged", "reason": "", "knotCount": 7}


def _camera_alignment(**changes):
    """cameraNidaqAlignment as the recorder writes a clean schema-3 latch anchor."""
    return {
        "status": "matched",
        "confidence": "hardware_edge",
        "anchorMethod": "camera_latch",
        "niToHost": dict(_FIT),
        "exposureSeconds": 0.000175,
        "expectedLagSeconds": 0.001275,
        "impliedLagSeconds": 0.001156,
        "lagGateSeconds": [0.000275, 0.002275],
        "latch": {"status": "paired", "shift": 0},
        "anchorsAgree": True,
        "reason": "Camera-clock latch pairing on the fitted NI timeline (shift 0)",
        **changes,
    }


def _epoch_alignment(**changes):
    """cameraNidaqAlignment from the epoch fallback, which leaves the fit-only fields unset."""
    return _camera_alignment(**{
        "confidence": "ambiguous_hardware_edge", "anchorMethod": "epoch_nearest_edge",
        "expectedLagSeconds": None, "impliedLagSeconds": None, "lagGateSeconds": None,
        "latch": None, "anchorsAgree": None,
        **changes,
    })


def _schema_four_alignment(**changes):
    """cameraNidaqAlignment as the recorder writes a clean schema-4 latch anchor: the
    schema-3 record without the expected-lag keys, plus the arrival match."""
    removed = ("expectedLagSeconds", "lagGateSeconds", "expectedLagSampleIndex")
    return {
        **{key: value for key, value in _camera_alignment().items()
           if key not in removed},
        "arrival": {"status": "paired", "shift": 0, "medianLagSeconds": 0.00438,
                    "agreement": 1.0, "reason": ""},
        "arrivalSampleIndex": 40,
        **changes,
    }


def _alignment_session(tmp_path, camera=None, *, schema=3, nidaq=True, tone=None):
    root = _session(tmp_path)
    alignment_path = root / "streams/alignment.json"
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    alignment["schemaVersion"] = schema
    alignment["cameraNidaqAlignment"] = (
        _camera_alignment() if camera is None else camera
    )
    if tone is not None:
        alignment["toneConfirmation"] = tone
    _write(alignment_path, json.dumps(alignment))
    if nidaq:
        manifest_path = root / "streams/stream_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["enabledSources"] = [
            _source("nidaq.cam_frames", "nidaq_digital", "streams/nidaq.h5")]
        _write(manifest_path, json.dumps(manifest))
    return root


def _alignment_result(root, profile=ValidationProfile.QUICK):
    report = validate_session(
        root, profile=profile, selected_rules=("alignment.frames",))
    return next(item for item in report.results if item.rule_id == "alignment.frames")


def test_frame_alignment_passes_a_clean_anchor_in_the_automatic_quick_check(tmp_path):
    result = _alignment_result(_alignment_session(tmp_path))
    assert result.status.value == "pass", result.message
    assert "camera_latch" in result.message
    assert result.observed["anchorMethod"] == "camera_latch"
    assert result.observed["niToHostMethod"] == "raw_bridged"
    # A schema-3 record has no arrival match: nothing to report and no lag to add.
    assert "exposure-to-arrival" not in result.message
    for key in ("arrivalStatus", "arrivalReason", "arrivalMedianLagSeconds",
                "arrivalSampleIndex"):
        assert result.observed[key] is None, key


def test_frame_alignment_passes_a_clean_schema_four_anchor(tmp_path):
    result = _alignment_result(
        _alignment_session(tmp_path, _schema_four_alignment(), schema=4))
    assert result.status.value == "pass", result.message
    assert "exposure-to-arrival 4.380 ms" in result.message
    assert result.observed["arrivalStatus"] == "paired"
    assert result.observed["arrivalReason"] == ""
    assert result.observed["arrivalMedianLagSeconds"] == pytest.approx(0.00438)
    assert result.observed["arrivalSampleIndex"] == 40


def test_frame_alignment_still_passes_a_clean_schema_three_expected_lag_anchor(
        tmp_path):
    # Sessions recorded before schema 4 are revalidated offline, and read as they were.
    camera = _camera_alignment(
        anchorMethod="expected_lag", anchorsAgree=None,
        latch={"status": "unavailable"})
    result = _alignment_result(_alignment_session(tmp_path, camera, schema=3))
    assert result.status.value == "pass", result.message


@pytest.mark.parametrize("camera, key, value", (
    # A perf-only fit: RAW was left out, and the fit says why without failing.
    (_camera_alignment(niToHost={**_FIT, "method": "piecewise_envelope",
                                 "reason": "RAW on 40 stamps, need 100"}),
     "niToHostReason", "RAW on 40 stamps, need 100"),
    # No exposure: the anchor took the bare allowance, and the gate still held.
    (_camera_alignment(anchorMethod="expected_lag", exposureSeconds=None,
                       anchorsAgree=None, latch={"status": "unavailable",
                                                 "reason": "no latency stream"},
                       reason="cam_frames transition nearest the expected exposure "
                              "edge on the fitted NI timeline; exposure unknown, "
                              "assumed 0"),
     "reason", "cam_frames transition nearest the expected exposure edge on the "
               "fitted NI timeline; exposure unknown, assumed 0"),
    # A latch pairing that was tried and not used, with the gate passing.
    (_camera_alignment(anchorMethod="expected_lag", anchorsAgree=None,
                       latch={"status": "ambiguous", "reason": "two shifts tie"}),
     "latchReason", "two shifts tie"),
), ids=("perf-only-fit", "exposure-unknown", "latch-not-used"))
def test_frame_alignment_records_what_does_not_degrade_the_anchor(
        tmp_path, camera, key, value):
    result = _alignment_result(_alignment_session(tmp_path, camera))
    assert result.status.value == "pass", result.message
    assert result.observed[key] == value


@pytest.mark.parametrize("camera, expected", (
    (_epoch_alignment(
        niToHost={**_FIT, "valid": False, "reason": "fewer than 100 stamps"},
        reason="NI-to-host fit unavailable (fewer than 100 stamps); nearest "
               "cam_frames transition on the NI-DAQ epoch timeline"),
     "fewer than 100 stamps"),
    # The fit is valid and still maps the frames; only the edge was picked on the epoch.
    (_epoch_alignment(
        reason="fitted anchor failed (ValueError: empty spool); nearest "
               "cam_frames transition on the NI-DAQ epoch timeline"),
     "fitted anchor failed"),
    (_epoch_alignment(
        status="unmatched", confidence="none",
        niToHost=None,
        reason="NI-to-host fit unavailable (no NI-to-host fit); Nearest cam_frames "
               "edge was outside half of the observed frame period"),
     "no NI-to-host fit"),
    (_camera_alignment(anchorMethod=None, reason="matched without a method"),
     "unrecognised anchor method"),
    (_camera_alignment(
        confidence="ambiguous_hardware_edge", anchorMethod="expected_lag",
        anchorsAgree=None, latch={"status": "unavailable"},
        reason="cam_frames transition nearest the expected exposure edge on the "
               "fitted NI timeline; implied lag 2.900 ms is outside the gate "
               "0.275..2.275 ms"),
     "outside the gate"),
    (_camera_alignment(
        confidence="ambiguous_hardware_edge", anchorsAgree=False,
        reason="Camera-clock latch pairing on the fitted NI timeline (shift 1); "
               "the camera-latch anchor (sample 40) and the expected-lag anchor "
               "(sample 107) disagree"),
     "disagree"),
    (_camera_alignment(
        status="unmatched", confidence="none", anchorMethod=None,
        impliedLagSeconds=None, latch=None, anchorsAgree=None,
        reason="Nearest cam_frames transition to the expected exposure edge was "
               "outside half of the observed frame period"),
     "outside half of the observed frame period"),
    (_camera_alignment(
        status="host_estimated", confidence="host_estimated",
        anchorMethod="host_estimated", impliedLagSeconds=None, latch=None,
        anchorsAgree=None,
        reason="cam_frames was not configured; alignment uses the single NI-DAQ "
               "epoch anchor"),
     "cam_frames was not configured"),
), ids=("epoch-fallback", "fitted-anchor-failed", "epoch-unmatched",
        "unknown-method", "outside-gate", "anchors-disagree", "unmatched",
        "host-estimated"))
def test_frame_alignment_warns_on_a_degraded_anchor_with_the_recorders_reason(
        tmp_path, camera, expected):
    result = _alignment_result(_alignment_session(tmp_path, camera))
    assert result.status.value == "warning", result.message
    assert expected in result.message
    assert "cameraNidaqAlignment.reason" in result.remediation


@pytest.mark.parametrize("camera, expected", (
    # The camera clock gave no match, so the arrival pairing alone placed the anchor.
    (_schema_four_alignment(
        confidence="ambiguous_hardware_edge", anchorMethod="host_arrival",
        anchorsAgree=None, latch={"status": "unavailable",
                                  "reason": "no latency stream"},
        reason="Host-arrival pairing on the fitted NI timeline (shift 0); "
               "camera-clock match not available (unavailable: no latency stream)"),
     "camera-clock match not available"),
    # Neither match was available, so the anchor is the first frame's host stamp.
    (_schema_four_alignment(
        confidence="ambiguous_hardware_edge", anchorMethod="first_frame_stamp",
        anchorsAgree=None, latch={"status": "unavailable",
                                  "reason": "no latency stream"},
        arrival={"status": "unavailable", "shift": None, "medianLagSeconds": None,
                 "agreement": None, "reason": "no latency stream"},
        arrivalSampleIndex=None,
        reason="cam_frames transition at or before the first frame's host stamp "
               "on the fitted NI timeline; camera-clock match not available "
               "(unavailable: no latency stream); arrival match not available "
               "(unavailable: no latency stream)"),
     "camera-clock match not available"),
    (_schema_four_alignment(
        confidence="ambiguous_hardware_edge", anchorsAgree=False, arrivalSampleIndex=107,
        reason="Camera-clock latch pairing on the fitted NI timeline (shift 1); "
               "the camera-clock anchor (sample 40) and the arrival anchor "
               "(sample 107) disagree"),
     "disagree"),
), ids=("host-arrival", "first-frame-stamp", "anchors-disagree"))
def test_frame_alignment_warns_on_a_degraded_schema_four_anchor(
        tmp_path, camera, expected):
    result = _alignment_result(_alignment_session(tmp_path, camera, schema=4))
    assert result.status.value == "warning", result.message
    assert expected in result.message
    assert "unrecognised anchor method" not in result.message
    assert "cameraNidaqAlignment.reason" in result.remediation


def test_frame_alignment_does_not_call_a_valid_fit_invalid_when_the_anchor_failed(
        tmp_path):
    # The fit still maps the frames; only the first frame's edge came off the epoch.
    camera = _epoch_alignment(
        reason="fitted anchor failed (ValueError: empty spool); nearest "
               "cam_frames transition on the NI-DAQ epoch timeline")
    result = _alignment_result(_alignment_session(tmp_path, camera))
    assert result.status.value == "warning", result.message
    assert result.message.startswith("the first frame was anchored on the NI epoch timeline")
    assert "fit is invalid" not in result.message
    assert result.observed["niToHostValid"] is True


def test_frame_alignment_warns_when_no_anchor_was_recorded(tmp_path):
    root = _alignment_session(tmp_path)
    alignment_path = root / "streams/alignment.json"
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    del alignment["cameraNidaqAlignment"]
    _write(alignment_path, json.dumps(alignment))
    result = _alignment_result(root)
    assert result.status.value == "warning", result.message
    assert "cameraNidaqAlignment is missing" in result.message
    assert "cameraNidaqAlignment.reason" not in result.remediation


def test_frame_alignment_warns_when_the_tones_fell_back_to_the_epoch(tmp_path):
    tone = {"matched": [], "hostTimeFallbackReason": "ValueError: bad device row"}
    result = _alignment_result(_alignment_session(tmp_path, tone=tone))
    assert result.status.value == "warning", result.message
    assert "ValueError: bad device row" in result.message
    # The frame anchor itself is clean, so only the tones are pointed at.
    assert "toneConfirmation.hostTimeFallbackReason" in result.remediation
    assert "cameraNidaqAlignment" not in result.remediation


def test_frame_alignment_warns_on_a_session_recorded_before_the_drift_correction(
        tmp_path):
    root = _alignment_session(tmp_path, schema=2)
    result = _alignment_result(root)
    assert result.status.value == "warning", result.message
    assert "predates" in result.message and "15 of 36" in result.message
    assert result.observed["schemaVersion"] == 2


def _alignment_session_without_stream_manifest(tmp_path):
    # Sessions from before the stream manifest (August 2026) have alignment.json alone.
    root = _alignment_session(tmp_path, schema=1)
    (root / "streams/stream_manifest.json").unlink()
    return root


@pytest.mark.parametrize("build", (
    _alignment_session_without_stream_manifest,
    lambda tmp_path: _alignment_session(tmp_path, nidaq=False),
    lambda tmp_path: _alignment_session(tmp_path, schema=2, nidaq=False),
    lambda tmp_path: _alignment_session(tmp_path, _camera_alignment(
        status="unavailable", confidence="none", anchorMethod=None,
        reason="No NI-DAQ samples were saved for the session")),
    # An old session that saved no samples has no frame anchor to doubt.
    lambda tmp_path: _alignment_session(tmp_path, _camera_alignment(
        status="unavailable", confidence="none", anchorMethod=None,
        reason="No NI-DAQ samples were saved for the session"), schema=2),
), ids=("no-stream-manifest", "no-nidaq", "old-session-without-nidaq",
        "no-samples-saved", "old-session-no-samples-saved"))
def test_frame_alignment_is_not_applicable_without_ni_samples(tmp_path, build):
    result = _alignment_result(build(tmp_path))
    assert result.status.value == "not_applicable", result.message


_BOARD_COLUMNS = (
    "perf_time", "host_receive_perf_time", "board_boot_id",
    "board_sequence", "board_time_us", "board_timestamp_kind",
    "board_aligned_perf_time", "board_clock_model_id",
    "board_clock_uncertainty_seconds", "estimated_transport_delay_seconds",
    "event_perf_time", "event_timestamp_method", "event_timing_confidence",
)


_STATUS_COLUMNS = (*_BOARD_COLUMNS, "board_sequence_status_json")


def _board_time_result(tmp_path, rows, *, columns=_BOARD_COLUMNS, alignment=None):
    import csv
    root = _session(tmp_path)
    path = root / "streams/device.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    if alignment is not None:
        _write(root / "streams/alignment.json", json.dumps({"schemaVersion": 3, **alignment}))
    report = validate_session(root, profile=ValidationProfile.FAST)
    return next(item for item in report.results if item.rule_id == "events.board_time")


def _host_row(perf, boot, sequence, board_us, kind):
    return (perf, perf + 0.01, boot, sequence, board_us, kind, "", "", "", "", perf,
            "host_receive_perf_time", "host_timestamp")


def test_board_rows_out_of_sequence_order_by_event_time_are_valid(tmp_path):
    # A clap heard (sequence 2) is stamped before the queued frame (sequence 1) it follows.
    rows = (
        _host_row(10.000, 7, 2, 900, "observed"),
        _host_row(10.001, 7, 1, 1000, "tx_queue"),
        _host_row(10.002, 7, 3, 2000, "tx_queue"),
    )
    assert _board_time_result(tmp_path, rows).status.value == "pass"


def test_duplicate_board_sequence_still_fails(tmp_path):
    rows = (_host_row(10.0, 7, 1, 1000, "tx_queue"), _host_row(10.1, 7, 1, 2000, "tx_queue"))
    assert _board_time_result(tmp_path, rows).status.value == "fail"


def test_queue_clock_moving_backward_in_sequence_order_fails(tmp_path):
    rows = (_host_row(10.0, 7, 1, 50_000, "tx_queue"), _host_row(10.1, 7, 2, 10_000, "tx_queue"))
    assert _board_time_result(tmp_path, rows).status.value == "fail"


def _status_row(perf, boot, sequence, board_us, kind, gap=0):
    """A row as the recorder writes it, with the live tracker's verdict on the frame."""
    status = {"backward": False, "duplicate": False, "gap": gap, "reboot": False}
    return (*_host_row(perf, boot, sequence, board_us, kind), json.dumps(status))


def test_board_sequence_gap_the_tracker_saw_is_a_warning(tmp_path):
    rows = (
        _status_row(10.0, 7, 1, 1000, "tx_queue"),
        _status_row(10.1, 7, 4, 2000, "tx_queue", gap=2),
    )
    result = _board_time_result(tmp_path, rows, columns=_STATUS_COLUMNS)
    assert result.status.value == "warning"
    assert "row 3: 2 board message(s) missing" in result.message


def test_sequence_numbers_of_frames_that_are_never_rows_are_not_loss(tmp_path):
    # A timekeeper's tick: its own SYNC_CLAP is a no-op frame, so it uses a
    # sequence number and is never a device.csv row. The tracker saw every frame.
    rows, sequence = [], 0
    for tick in range(60):
        sequence += 1
        for kind, offset in (("observed", 0.0), ("physical_start", 0.5)):
            sequence += 1
            perf = 100.0 + tick + offset
            rows.append(_status_row(perf, 0xB007, sequence, int(perf * 1e6), kind))
    result = _board_time_result(tmp_path, rows, columns=_STATUS_COLUMNS)
    assert result.status.value == "pass", result.message


def test_pressure_frames_between_queue_rows_are_not_loss(tmp_path):
    # The pellet board's FSR readings (about 166 Hz) go to pressure.csv, so
    # its device rows skip dozens of sequence numbers.
    rows = tuple(
        _status_row(10.0 + 0.1 * index, 7, 1 + 30 * index, 1000 * index, "tx_queue")
        for index in range(20)
    )
    result = _board_time_result(tmp_path, rows, columns=_STATUS_COLUMNS)
    assert result.status.value == "pass", result.message


@pytest.mark.parametrize("status", ("", "not json", "[]", '{"gap": "x"}', '{"gap": -3}', '{"gap": true}', "{}"))
def test_an_unreadable_tracker_status_counts_nothing(tmp_path, status):
    rows = (
        (*_host_row(10.0, 7, 1, 1000, "tx_queue"), status),
        (*_host_row(10.1, 7, 4, 2000, "tx_queue"), status),
    )
    result = _board_time_result(tmp_path, rows, columns=_STATUS_COLUMNS)
    assert result.status.value == "pass", result.message


def test_a_device_file_without_the_status_column_still_validates(tmp_path):
    # No tracker evidence: the sequence skips are not read as loss.
    rows = (_host_row(10.0, 7, 1, 1000, "tx_queue"), _host_row(10.1, 7, 4, 2000, "tx_queue"))
    result = _board_time_result(tmp_path, rows)
    assert result.status.value == "pass", result.message


def test_a_duplicate_sequence_is_still_an_error_beside_status_columns(tmp_path):
    rows = (_status_row(10.0, 7, 5, 1000, "tx_queue"), _status_row(10.1, 7, 5, 2000, "tx_queue"))
    result = _board_time_result(tmp_path, rows, columns=_STATUS_COLUMNS)
    assert result.status.value == "fail"
    assert "duplicate board sequence 5" in result.message


def test_clock_check_covers_only_queue_stamps(tmp_path):
    # An observed event is stamped before the queued frame that reports it, so
    # its board time sits below the queue stamp that came before in sequence.
    # The rows are 4 ms apart, so an "all kinds" check would fail on the second.
    rows = (
        _host_row(10.000, 7, 1, 5000, "tx_queue"),
        _host_row(10.001, 7, 2, 1000, "observed"),
        _host_row(10.002, 7, 3, 6000, "tx_queue"),
    )
    assert _board_time_result(tmp_path, rows).status.value == "pass"


def test_tracker_gaps_on_frames_outside_device_csv_are_a_warning(tmp_path):
    # Lost messages the tracker saw on a pressure or no-op frame leave no
    # gap on any row; the session total is where they show.
    rows = (_status_row(10.0, 7, 1, 1000, "tx_queue"), _status_row(10.1, 7, 2, 2000, "tx_queue"))
    alignment = {"boardSequenceGaps": [{"bootId": 7, "missing": 3}, {"bootId": 9, "missing": 0}]}
    result = _board_time_result(tmp_path, rows, columns=_STATUS_COLUMNS, alignment=alignment)
    assert result.status.value == "warning"
    assert "board boot 7: the live tracker counted 3 missing message(s)" in result.message
    assert "board boot 9" not in result.message
    assert result.observed["session_missing_messages"] == 3


@pytest.mark.parametrize("gaps", (
    [], [{"bootId": 7, "missing": 0}], None, "none", [None], [{"bootId": 7}], [{"missing": 2}],
    [{"bootId": 7, "missing": "x"}], [{"bootId": 7, "missing": -1}],
), ids=("empty", "zero", "null", "string", "null-item", "no-missing", "no-boot", "bad-missing", "negative"))
def test_no_or_unreadable_session_gap_total_adds_no_warning(tmp_path, gaps):
    rows = (_status_row(10.0, 7, 1, 1000, "tx_queue"), _status_row(10.1, 7, 2, 2000, "tx_queue"))
    result = _board_time_result(
        tmp_path, rows, columns=_STATUS_COLUMNS, alignment={"boardSequenceGaps": gaps},
    )
    assert result.status.value == "pass", result.message


# --------------------------------------- rows on the clock chain tier (events.board_time)

_CHAIN_COLUMNS = (*_BOARD_COLUMNS, "board_ni_seconds")
#: Host seconds read NI seconds plus 1000.
_CHAIN_ALIGNMENT = {"cameraNidaqAlignment": {"niToHost": {
    "valid": True, "method": "piecewise_envelope", "residual_rms": 0.0, "points": 1000, "knotCount": 2,
    "knots": [0.0, 1e6], "knotHost": [1000.0, 1000.0 + 1e6],
}}}


def _chain_row(ni_seconds=20.0, *, event_perf=None, aligned=1020.003, confidence="nidaq_chain", envelope=(7, 1, 1000)):
    """A row the chain moved: its event time is niToHost(ni_seconds), and TIME_SYNC read 3 ms later."""
    event_perf = 1000.0 + float(ni_seconds) if event_perf is None else event_perf
    timed = aligned != ""
    return (
        1020.003, 1020.005, *envelope, "physical_start", aligned, "m1" if timed else "", 0.001 if timed else "",
        0.002 if timed else "", event_perf, "board_clock_chain", confidence, ni_seconds,
    )


def test_validator_checks_chain_rows_against_ni_to_host(tmp_path):
    result = _board_time_result(tmp_path, (_chain_row(),), columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "pass", result.message
    assert result.observed["chain_rows"] == 1


def test_a_chain_row_within_a_microsecond_of_ni_to_host_passes(tmp_path):
    rows = (_chain_row(event_perf=1020.0000009),)

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "pass", result.message


def test_a_chain_row_off_ni_to_host_fails_and_names_the_row(tmp_path):
    rows = (_chain_row(), _chain_row(event_perf=1020.000002, envelope=(7, 2, 2000)))

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "fail"
    assert "row 3: chain event time" in result.message
    assert "row 2" not in result.message


def test_a_chain_row_after_the_host_received_the_frame_fails(tmp_path):
    # Received at 1020.005: an event cannot be after that, which no tone has to be present to show.
    rows = (_chain_row(20.0), _chain_row(20.007, envelope=(7, 2, 2000)))

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "fail"
    assert "row 3: chain event time is 2.000 ms after the host received the frame" in result.message
    assert "row 2" not in result.message


def test_a_chain_row_a_little_after_the_host_received_the_frame_is_within_the_links_error(tmp_path):
    # The NI-to-host fit reads up to a few tenths of a millisecond late, and the board's link has its own error.
    rows = (_chain_row(20.0055),)

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "pass", result.message


def test_a_chain_rows_transport_delay_is_not_held_to_the_time_sync_models_uncertainty(tmp_path):
    # It is from the chain's time, 0.5 ms past the receive here, with a model that claims 1 us: the chain's own check judges it.
    row = list(_chain_row(20.0055))
    row[_CHAIN_COLUMNS.index("board_clock_uncertainty_seconds")] = 1e-6
    row[_CHAIN_COLUMNS.index("estimated_transport_delay_seconds")] = -0.0005

    result = _board_time_result(tmp_path, (tuple(row),), columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "pass", result.message


def test_a_chain_row_after_the_receive_is_found_with_no_time_sync_model_and_no_ni_to_host_record(tmp_path):
    rows = (_chain_row(20.007, aligned=""),)

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment={})

    assert result.status.value == "fail"
    assert "row 2: chain event time is 2.000 ms after the host received the frame" in result.message


def test_a_chain_row_with_no_time_sync_model_is_still_checked(tmp_path):
    # With no aligned time the rest of the row's clock checks are skipped; this one is not.
    good = _board_time_result(
        tmp_path / "good", (_chain_row(aligned=""),), columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)
    bad = _board_time_result(
        tmp_path / "bad", (_chain_row(aligned="", event_perf=1021.0),), columns=_CHAIN_COLUMNS,
        alignment=_CHAIN_ALIGNMENT)

    assert good.status.value == "pass", good.message
    assert bad.status.value == "fail" and "row 2: chain event time" in bad.message


@pytest.mark.parametrize("ni_seconds", ("", "nan", "inf"), ids=("blank", "nan", "inf"))
def test_a_chain_row_needs_finite_ni_seconds(tmp_path, ni_seconds):
    rows = (_chain_row(ni_seconds, event_perf=1020.0),)

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "fail"
    assert "row 2" in result.message and "board_ni_seconds" in result.message


def test_a_chain_row_needs_the_ni_seconds_column(tmp_path):
    result = _board_time_result(
        tmp_path, (_chain_row()[:-1],), columns=_BOARD_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "fail" and "board_ni_seconds" in result.message


def test_a_chain_row_needs_its_confidence(tmp_path):
    rows = (_chain_row(confidence="board_timestamp"),)

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "fail" and "row 2: chain event has incorrect confidence" in result.message


def test_a_chain_row_needs_a_board_time(tmp_path):
    rows = (_chain_row(aligned="", envelope=("", "", "")),)

    result = _board_time_result(tmp_path, rows, columns=_CHAIN_COLUMNS, alignment=_CHAIN_ALIGNMENT)

    assert result.status.value == "fail" and "row 2: chain event has no board time" in result.message


@pytest.mark.parametrize("alignment", (
    {},
    {"cameraNidaqAlignment": {}},
    {"cameraNidaqAlignment": {"niToHost": None}},
    {"cameraNidaqAlignment": {"niToHost": {"valid": False, "reason": "no fit"}}},
), ids=("no-anchor", "no-record", "null-record", "invalid-record"))
def test_chain_rows_fail_without_a_usable_ni_to_host_record(tmp_path, alignment):
    result = _board_time_result(tmp_path, (_chain_row(),), columns=_CHAIN_COLUMNS, alignment=alignment)

    assert result.status.value == "fail" and "niToHost" in result.message


def test_rows_of_the_other_tiers_do_not_need_the_ni_to_host_record(tmp_path):
    rows = (_host_row(10.0, 7, 1, 1000, "tx_queue"),)

    assert _board_time_result(tmp_path, rows, alignment={}).status.value == "pass"


# ------------------------------------------------ the IO module's streams (io_module.streams)

_IO_START = 10.0
#: 100 blocks 2 ms apart, 10.000 to 10.198 s, and the session ends at 10.2 s.
_IO_CLEAN_BLOCKS = tuple((1_000 + 2_000 * n, 7, _IO_START + 0.002 * n) for n in range(100))
#: (board_timestamp_kind, changed): a sampled read that agrees with the last state, an edge, and so on.
_IO_CLEAN_READS = (("sampled", ""), ("observed", "2"), ("sampled", "0"), ("sampled", "0"))
#: The NUCLEO channel map as alignment.json records it: DI1-DI12 are GPIO indexes 2-13, TTL1-TTL8 14-21.
_IO_CHANNEL_MAP = {
    "name": "nucleo-h1",
    "di": {f"DI{n}": n + 1 for n in range(1, 13)},
    "ttl": {f"TTL{n}": n + 13 for n in range(1, 9)},
}
#: The state bit of TTL1, which a host pulse drives.
_TTL1 = 1 << 14


def _io_session(tmp_path, *, blocks=_IO_CLEAN_BLOCKS, reads=_IO_CLEAN_READS, end=10.2,
                stops=(), device_stops=(), digital=True, analog=True, sample_counts=None,
                boundary=True, channel_map=_IO_CHANNEL_MAP, chain_reads=None, ni_to_host=True):
    """A session with IO files as the recorder writes them.

    `stops` are in the analog source's diagnostics; `device_stops` are (offset, board address) rows of
    device.csv. `sample_counts` overrides what the manifest says each source holds. `chain_reads` makes
    io_digital.csv carry the chain's columns, as the recorder writes them: {read index: (board_ni_seconds,
    event_perf_time)} are the reads on the chain; the others are on the board's affine tier.
    """
    import csv
    import h5py
    import numpy as np

    root = _session(tmp_path)
    sources = []
    if digital:
        with (root / "streams/io_digital.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            chain_columns = (
                ("event_perf_time", "event_timestamp_method", "board_ni_seconds") if chain_reads is not None else ())
            writer.writerow(("perf_time", "board_address", "state", "changed", "board_timestamp_kind", *chain_columns))
            for n, (kind, changed) in enumerate(reads):
                extra = ()
                if chain_reads is not None:
                    ni_seconds, event_perf = chain_reads.get(n, ("", _IO_START + 0.01 * n))
                    extra = (event_perf, "board_clock_chain" if n in chain_reads else "board_clock_affine", ni_seconds)
                writer.writerow((_IO_START + 0.01 * n, 8, n, changed, kind, *extra))
        sources.append({
            "id": "io_module.digital", "kind": "io_digital_events", "path": "streams/io_digital.csv",
            "sampleCount": len(reads), "persistenceStatus": "written",
        })
    if analog:
        with h5py.File(root / "streams/io_analog.h5", "w") as store:
            group = store.require_group("board_8/instance_0")
            columns = {
                "board_time_us": np.array([b[0] for b in blocks], dtype=np.int64),
                "board_boot_id": np.array([b[1] for b in blocks], dtype=np.int64),
                "board_sequence": np.arange(len(blocks), dtype=np.int64),
                "host_perf_time": np.array([b[2] for b in blocks], dtype=np.float64),
                "event_perf_time": np.array([b[2] for b in blocks], dtype=np.float64),
                "captured_event_perf_time": np.array([b[2] for b in blocks], dtype=np.float64),
                "board_ni_seconds": np.full(len(blocks), np.nan),
            }
            group.create_dataset("samples", data=np.zeros((len(blocks), 16), dtype=np.uint16))
            for name, values in columns.items():
                group.create_dataset(name, data=values)
        sources.append({
            "id": "io_module.analog", "kind": "io_analog", "path": "streams/io_analog.h5",
            "sampleCount": len(blocks), "persistenceStatus": "written",
            "diagnostics": {"blocks": len(blocks), "stops": list(stops)},
        })
    for source in sources:
        if sample_counts and source["id"] in sample_counts:
            source["sampleCount"] = sample_counts[source["id"]]
    if device_stops:
        with (root / "streams/device.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("perf_time", "offset_seconds", "kind", "payload_json"))
            for offset, address in device_stops:
                writer.writerow((
                    _IO_START + offset, offset, "IO_ANALOG_STOPPED",
                    json.dumps({"board_address": address, "reason": "adc_overrun", "detected_by": "flag"}),
                ))
    _write(root / "streams/alignment.json", json.dumps({
        "schemaVersion": 3,
        **({"canonicalBoundary": {"startPerfTime": _IO_START, "endPerfTime": end}} if boundary else {}),
        **({"ioModule": {"channelMap": channel_map}} if channel_map is not None else {}),
        **(_CHAIN_ALIGNMENT if ni_to_host else {}),
    }))
    _publish_stream_manifest(
        root, enabledSources=sources, files=[_manifest_entry(root, "streams/alignment.json")])
    return root


def _io_stop(offset, *, address=8):
    return {"boardAddress": address, "bootId": 7, "boardTimeUs": 1_000, "reason": "adc_overrun",
            "detectedBy": "flag", "offsetSeconds": offset}


def test_validator_passes_a_clean_session(tmp_path):
    result = _rule(_io_session(tmp_path), "io_module.streams")

    assert result.status.value == "pass", result.message
    assert result.observed["analog_blocks"] == 100
    assert result.observed["digital_reads"] == 4
    assert result.observed["gap_blocks"] == 0


def test_validator_not_applicable_without_io_files(tmp_path):
    result = _rule(_session(tmp_path), "io_module.streams")

    assert result.status.value == "not_applicable"


def test_validator_looks_at_whichever_io_file_there_is(tmp_path):
    only_digital = _rule(_io_session(tmp_path / "digital", analog=False), "io_module.streams")
    only_analog = _rule(_io_session(tmp_path / "analog", digital=False), "io_module.streams")

    assert only_digital.status.value == "pass", only_digital.message
    assert only_analog.status.value == "pass", only_analog.message


def test_validator_fails_analog_that_ends_early_with_no_stop_recorded(tmp_path):
    # The last block is 10 s before the end of the session and nothing says why.
    result = _rule(_io_session(tmp_path, end=20.2), "io_module.streams")

    assert result.status.value == "fail"
    assert "board_8/instance_0" in result.message
    assert "ended 10.0" in result.message and "no stop" in result.message


def test_validator_does_not_call_a_stream_that_ends_within_a_second_early(tmp_path):
    result = _rule(_io_session(tmp_path, end=11.0), "io_module.streams")

    assert result.status.value == "pass", result.message


def test_without_a_recorded_boundary_an_early_end_cannot_be_judged(tmp_path):
    result = _rule(_io_session(tmp_path, end=20.2, boundary=False), "io_module.streams")

    assert result.status.value == "pass", result.message


@pytest.mark.parametrize("where", ("manifest", "device_csv"))
def test_validator_warns_on_a_recorded_stop(tmp_path, where):
    # The stream ended early, but the stop that ended it is recorded: a warning, since the
    # source's own failure is what fails the session.
    root = _io_session(
        tmp_path, end=20.2,
        stops=[_io_stop(0.2)] if where == "manifest" else (),
        device_stops=[(0.2, 8)] if where == "device_csv" else ())

    result = _rule(root, "io_module.streams")

    assert result.status.value == "warning", result.message
    assert "stop" in result.message
    assert result.observed["stops"] == 1


def test_a_stop_recorded_in_both_places_is_one_stop(tmp_path):
    root = _io_session(tmp_path, end=20.2, stops=[_io_stop(0.2)], device_stops=[(0.2, 8)])

    result = _rule(root, "io_module.streams")

    assert result.status.value == "warning", result.message
    assert result.observed["stops"] == 1


def test_validator_warns_on_a_stop_even_when_the_stream_reached_the_end(tmp_path):
    result = _rule(_io_session(tmp_path, stops=[_io_stop(0.2)]), "io_module.streams")

    assert result.status.value == "warning", result.message


def test_a_stop_of_another_board_or_before_the_last_block_does_not_explain_an_early_end(tmp_path):
    other_board = _rule(_io_session(tmp_path / "a", end=20.2, stops=[_io_stop(0.2, address=9)]),
                        "io_module.streams")
    long_before = _rule(_io_session(tmp_path / "b", end=20.2, device_stops=[(0.05, 8)]),
                        "io_module.streams")

    assert other_board.status.value == "fail", other_board.message
    # A stop at +0.05 s is a stop of the first moments, and the blocks went on for 0.15 s after it.
    assert long_before.status.value == "fail", long_before.message


def test_validator_warns_on_a_restated_edge(tmp_path):
    # A sampled read that differs from the last state of its boot: the message that said so was lost.
    reads = (("sampled", ""), ("observed", "2"), ("sampled", "4"), ("sampled", "0"))

    result = _rule(_io_session(tmp_path, reads=reads), "io_module.streams")

    assert result.status.value == "warning", result.message
    assert "1 sampled read(s)" in result.message and "row 4" in result.message
    assert result.observed["restated_edges"] == 1


def test_chain_reads_of_the_digital_file_are_checked_against_ni_to_host(tmp_path):
    # Host seconds read NI seconds plus 1000: a read on the chain at NI second 9.0 is at 1009.0.
    chain_reads = {1: (9.0, 1009.0), 3: (9.5, 1009.5)}

    result = _rule(_io_session(tmp_path, chain_reads=chain_reads), "io_module.streams")

    assert result.status.value == "pass", result.message
    assert result.observed["digital_chain_rows"] == 2


def test_a_chain_read_off_ni_to_host_fails_and_names_the_file_and_row(tmp_path):
    chain_reads = {1: (9.0, 1009.0), 3: (9.5, 1009.6)}

    result = _rule(_io_session(tmp_path, chain_reads=chain_reads), "io_module.streams")

    assert result.status.value == "fail"
    assert "io_digital.csv row 5: chain event time is" in result.message and "io_digital.csv row 3" not in result.message


@pytest.mark.parametrize("ni_seconds", ("", "nan"), ids=("blank", "nan"))
def test_a_chain_read_needs_finite_ni_seconds(tmp_path, ni_seconds):
    result = _rule(_io_session(tmp_path, chain_reads={1: (ni_seconds, 1009.0)}), "io_module.streams")

    assert result.status.value == "fail"
    assert "io_digital.csv row 3" in result.message and "board_ni_seconds" in result.message


def test_a_chain_read_with_no_usable_ni_to_host_record_fails(tmp_path):
    result = _rule(_io_session(tmp_path, chain_reads={1: (9.0, 1009.0)}, ni_to_host=False), "io_module.streams")

    assert result.status.value == "fail" and "niToHost" in result.message


def test_a_digital_file_without_the_chain_columns_is_not_checked_for_the_chain(tmp_path):
    # As every session recorded before the chain tier is.
    result = _rule(_io_session(tmp_path, ni_to_host=False), "io_module.streams")

    assert result.status.value == "pass", result.message
    assert "digital_chain_rows" not in result.observed or result.observed["digital_chain_rows"] == 0


def test_a_host_pulse_is_not_a_lost_edge(tmp_path):
    # The firmware reads the pins after the host asserts a TTL output and again after it returns low,
    # and both reads are SAMPLED: the only bit that changes is the output's own.
    reads = (("sampled", ""), ("sampled", str(_TTL1)), ("sampled", str(_TTL1)), ("sampled", "0"))

    result = _rule(_io_session(tmp_path, reads=reads), "io_module.streams")

    assert result.status.value == "pass", result.message
    assert result.observed["restated_edges"] == 0


def test_a_ttl_write_restated_by_the_next_periodic_read_is_not_a_lost_edge(tmp_path):
    reads = (("sampled", ""), ("sampled", str(_TTL1 | (1 << 15))), ("sampled", "0"))

    result = _rule(_io_session(tmp_path, reads=reads), "io_module.streams")

    assert result.status.value == "pass", result.message


def test_an_input_that_changed_with_a_ttl_output_is_still_a_lost_edge(tmp_path):
    reads = (("sampled", ""), ("sampled", str(_TTL1 | 4)), ("sampled", str(_TTL1)))

    result = _rule(_io_session(tmp_path, reads=reads), "io_module.streams")

    assert result.status.value == "warning", result.message
    assert "1 sampled read(s)" in result.message and "row 3" in result.message
    assert result.observed["restated_edges"] == 1


def test_a_lost_edge_on_every_input_is_found_and_none_on_a_bit_that_is_not_one(tmp_path):
    inputs = [1 << index for index in _IO_CHANNEL_MAP["di"].values()]
    others = [1 << index for index in (0, 1, 14, 21, 22)]

    lost = _rule(_io_session(tmp_path / "a", reads=(("sampled", ""), *[("sampled", str(bit)) for bit in inputs])),
                 "io_module.streams")
    not_lost = _rule(_io_session(tmp_path / "b", reads=(("sampled", ""), *[("sampled", str(bit)) for bit in others])),
                     "io_module.streams")

    assert lost.status.value == "warning" and lost.observed["restated_edges"] == len(inputs)
    assert not_lost.status.value == "pass" and not_lost.observed["restated_edges"] == 0


def test_without_a_channel_map_the_restated_edge_check_is_skipped(tmp_path):
    # Which bits are inputs is the map's to say: with none, a changed bit may be a TTL output's.
    reads = (("sampled", ""), ("sampled", "4"), ("sampled", str(_TTL1)))

    result = _rule(_io_session(tmp_path, reads=reads, channel_map=None), "io_module.streams")

    assert result.status.value == "pass", result.message
    assert "restated_edges" not in result.observed
    assert "channel map" in result.observed["restated_edge_check"]
    assert result.observed["digital_reads"] == 3


def test_a_channel_map_that_does_not_say_which_bits_are_inputs_is_no_map(tmp_path):
    root = _io_session(tmp_path, reads=(("sampled", ""), ("sampled", "4")), channel_map={"di": "not a mapping"})

    result = _rule(root, "io_module.streams")

    assert "restated_edges" not in result.observed and "restated_edge_check" in result.observed


@pytest.mark.parametrize("damage", ("missing", "not_json", "not_an_object"))
def test_a_stream_manifest_that_cannot_be_read_costs_the_rule_its_stops_and_not_its_result(tmp_path, damage):
    # The stops the analog source holds are read from the manifest; the rest of the rule is not.
    root = _io_session(tmp_path)
    manifest = root / "streams/stream_manifest.json"
    if damage == "missing":
        manifest.unlink()
    else:
        _write(manifest, "{ this is not json" if damage == "not_json" else "[1, 2]")

    result = _rule(root, "io_module.streams")

    assert result.status.value == "warning", result.message
    assert "stream_manifest.json" in result.message and "stops" in result.message
    assert result.observed["analog_blocks"] == 100


def _with_analog_source(root, change):
    """The stream manifest of `root` with its io_analog source (or the whole list, when `change` gives one) changed."""
    path = root / "streams/stream_manifest.json"
    sources = json.loads(path.read_text(encoding="utf-8"))["enabledSources"]
    replaced = change(sources)
    _publish_stream_manifest(root, enabledSources=replaced)


def _in_the_analog_source(**fields):
    def change(sources):
        return [{**source, **fields} if source["kind"] == "io_analog" else source for source in sources]
    return change


@pytest.mark.parametrize("change", [
    pytest.param(lambda sources: None, id="enabledSources_null"),
    pytest.param(lambda sources: 3, id="enabledSources_a_number"),
    pytest.param(lambda sources: "io_analog", id="enabledSources_a_string"),
    pytest.param(lambda sources: {"io_analog": {}}, id="enabledSources_an_object"),
    pytest.param(_in_the_analog_source(diagnostics=["not", "an", "object"]), id="diagnostics_a_list"),
    pytest.param(_in_the_analog_source(diagnostics="stops"), id="diagnostics_a_string"),
    pytest.param(_in_the_analog_source(diagnostics={"stops": 3}), id="stops_a_number"),
    pytest.param(_in_the_analog_source(diagnostics={"stops": "adc_overrun"}), id="stops_a_string"),
    pytest.param(_in_the_analog_source(diagnostics={"stops": {"boardAddress": 8}}), id="stops_an_object"),
])
def test_a_stream_manifest_of_the_wrong_shape_costs_the_rule_its_stops_and_not_its_result(tmp_path, change):
    # Readable JSON that is not what the recorder writes: the rule says so, and is still a result.
    root = _io_session(tmp_path)
    _with_analog_source(root, change)

    result = _rule(root, "io_module.streams")

    assert result.status.value == "warning", result.message
    assert "stream_manifest.json" in result.message and "stops" in result.message
    assert result.observed["analog_blocks"] == 100


def test_stops_that_are_not_objects_are_skipped_and_the_others_are_kept(tmp_path):
    stops = [3, "x", None, ["boardAddress"], _io_stop(0.2)]
    root = _io_session(tmp_path)
    _with_analog_source(root, _in_the_analog_source(diagnostics={"blocks": 100, "stops": stops}))

    result = _rule(root, "io_module.streams")

    assert result.status.value == "warning", result.message
    assert result.observed["stops"] == 1


def test_a_manifest_with_no_stops_or_no_diagnostics_says_nothing(tmp_path):
    # Absent, or null, is "none recorded": it is what the recorder writes for a session without stops.
    for name, diagnostics in (("none", None), ("empty", {}), ("null_stops", {"stops": None})):
        root = _io_session(tmp_path / name)
        _with_analog_source(root, _in_the_analog_source(diagnostics=diagnostics))

        result = _rule(root, "io_module.streams")

        assert result.status.value == "pass", (name, result.message)


def test_a_stream_manifest_that_cannot_be_read_still_has_the_stops_of_the_device_ledger(tmp_path):
    root = _io_session(tmp_path, end=20.2, device_stops=[(0.2, 8)])
    _write(root / "streams/stream_manifest.json", "{ this is not json")

    result = _rule(root, "io_module.streams")

    assert result.status.value == "warning", result.message
    assert result.observed["stops"] == 1


def test_an_observed_edge_is_not_a_restated_one(tmp_path):
    reads = (("sampled", ""), ("observed", "2"), ("observed", "1"))

    result = _rule(_io_session(tmp_path, reads=reads), "io_module.streams")

    assert result.status.value == "pass", result.message


@pytest.mark.parametrize("step", (1_000, 3_000, 2_500), ids=("half", "one_and_a_half", "two_and_a_half"))
def test_validator_rejects_board_time_not_on_the_2000_us_grid(tmp_path, step):
    blocks = _IO_CLEAN_BLOCKS[:50] + tuple(
        (time + step - 2_000, boot, perf) for time, boot, perf in _IO_CLEAN_BLOCKS[50:])

    result = _rule(_io_session(tmp_path, blocks=blocks), "io_module.streams")

    assert result.status.value == "fail", result.message
    assert "2000 us grid" in result.message and "board_8/instance_0" in result.message


@pytest.mark.parametrize("step", (0, -2_000), ids=("repeated", "backward"))
def test_validator_rejects_board_time_that_does_not_advance(tmp_path, step):
    blocks = _IO_CLEAN_BLOCKS[:50] + tuple(
        (time + step - 2_000, boot, perf) for time, boot, perf in _IO_CLEAN_BLOCKS[50:])

    result = _rule(_io_session(tmp_path, blocks=blocks), "io_module.streams")

    assert result.status.value == "fail", result.message
    assert "advance" in result.message


def test_validator_warns_on_a_gap_that_is_a_whole_number_of_blocks(tmp_path):
    blocks = _IO_CLEAN_BLOCKS[:50] + tuple(
        (time + 4_000, boot, perf + 0.004) for time, boot, perf in _IO_CLEAN_BLOCKS[50:])

    result = _rule(_io_session(tmp_path, blocks=blocks, end=10.204), "io_module.streams")

    assert result.status.value == "warning", result.message
    assert "2 missing block(s)" in result.message
    assert result.observed["gap_blocks"] == 2


def test_board_time_may_start_again_in_a_new_boot(tmp_path):
    blocks = _IO_CLEAN_BLOCKS[:50] + tuple(
        (time - 99_000, 8, perf) for time, _, perf in _IO_CLEAN_BLOCKS[50:])

    result = _rule(_io_session(tmp_path, blocks=blocks), "io_module.streams")

    assert result.status.value == "pass", result.message


def test_blocks_without_a_board_time_are_not_compared(tmp_path):
    blocks = _IO_CLEAN_BLOCKS[:50] + ((-1, -1, 10.1),) + _IO_CLEAN_BLOCKS[50:]

    result = _rule(_io_session(tmp_path, blocks=blocks), "io_module.streams")

    assert result.status.value == "pass", result.message


def test_a_long_stream_is_checked_across_its_slabs(tmp_path):
    # 200,000 blocks are read 65,536 at a time; a step on a slab edge is still found.
    edge = 65_536
    blocks = tuple((1_000 + 2_000 * n + (6_000 if n >= edge else 0), 7, _IO_START + 0.002 * n)
                   for n in range(200_000))

    result = _rule(_io_session(tmp_path, blocks=blocks, end=410.0), "io_module.streams")

    assert result.status.value == "warning", result.message
    assert result.observed["gap_blocks"] == 3
    assert result.observed["analog_blocks"] == 200_000


def test_validator_fails_an_analog_file_whose_datasets_disagree(tmp_path):
    import h5py
    root = _io_session(tmp_path)
    with h5py.File(root / "streams/io_analog.h5", "a") as store:
        group = store["board_8/instance_0"]
        del group["board_boot_id"]
        group.create_dataset("board_boot_id", data=[7] * 99)

    result = _rule(root, "io_module.streams")

    assert result.status.value == "fail", result.message
    assert "board_boot_id" in result.message


def test_validator_fails_an_analog_file_without_the_captured_event_time(tmp_path):
    # Without it the moved time is the only one the file has, and the raw evidence is gone.
    import h5py
    root = _io_session(tmp_path)
    with h5py.File(root / "streams/io_analog.h5", "a") as store:
        del store["board_8/instance_0/captured_event_perf_time"]

    result = _rule(root, "io_module.streams")

    assert result.status.value == "fail", result.message
    assert "captured_event_perf_time" in result.message


def test_validator_fails_a_digital_file_without_the_columns_it_reads(tmp_path):
    root = _io_session(tmp_path)
    _write(root / "streams/io_digital.csv", "perf_time,state\n10.0,1\n")

    result = _rule(root, "io_module.streams")

    assert result.status.value == "fail", result.message
    assert "board_timestamp_kind" in result.message and "changed" in result.message


def test_source_contract_treats_empty_io_sources_as_errors(tmp_path):
    root = _io_session(tmp_path, sample_counts={"io_module.digital": 0, "io_module.analog": 0})

    result = _rule(root, "sources.contract")

    assert result.status.value == "fail"
    assert "io_module.analog: empty" in result.message
    assert "io_module.digital: empty" in result.message


def test_source_contract_passes_io_sources_that_have_samples(tmp_path):
    result = _rule(_io_session(tmp_path), "sources.contract")

    assert result.status.value == "pass", result.message


def test_session_manifest_fails_an_io_file_that_is_not_listed(tmp_path):
    root = _io_session(tmp_path)

    result = _manifest_result(root)

    assert result.status.value == "fail"
    assert "unlisted streams/io_analog.h5 (io_analog source io_module.analog)" in result.message
    assert "unlisted streams/io_digital.csv (io_digital_events source io_module.digital)" in result.message
