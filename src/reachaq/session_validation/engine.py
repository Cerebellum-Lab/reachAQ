"""Deterministic rule engine over persisted session artifacts only."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from .model import (
    ValidationProfile,
    ValidationReport,
    ValidationResult,
    ValidationStatus,
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class _Context:
    def __init__(self, root, profile):
        self.root = Path(root).resolve()
        self.profile = ValidationProfile(profile)
        self.cache = {}

    def path(self, relative):
        candidate = (self.root / relative).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError(f"Artifact path escapes session: {relative}")
        return candidate

    def json(self, relative):
        path = self.path(relative)
        if path not in self.cache:
            with path.open("r", encoding="utf-8") as stream:
                self.cache[path] = json.load(stream)
        return self.cache[path]


def _result(rule_id, status, message, **kwargs):
    return ValidationResult(rule_id, ValidationStatus(status), message, **kwargs)


def validate_session(
    session_path,
    *,
    profile=ValidationProfile.FAST,
    selected_rules: Iterable[str] = (),
    skipped_rules: Iterable[str] = (),
) -> ValidationReport:
    started_perf = time.perf_counter()
    started_utc = _utc_now()
    context = _Context(session_path, profile)
    selected, skipped = set(selected_rules), set(skipped_rules)
    rules = (
        _layout_rule,
        _schema_rule,
        _generation_rule,
        _manifest_rule,
        _metadata_mirror_rule,
        _provenance_rule,
        _source_contract_rule,
        _camera_rule,
        _camera_ledger_rule,
        _nidaq_rule,
        _nidaq_timing_graph_rule,
        _frame_alignment_rule,
        _event_rule,
        _event_frame_rule,
        _tone_confirmation_rule,
        _laser_confirmation_rule,
        _stim_evidence_rule,
        _board_time_rule,
        _io_streams_rule,
        _trial_rule,
        _protocol_action_rule,
    )
    results = []
    for rule in rules:
        rule_id = rule.RULE_ID
        if (selected and rule_id not in selected) or rule_id in skipped:
            results.append(_result(
                rule_id,
                ValidationStatus.NOT_APPLICABLE,
                "Rule skipped by command selection",
            ))
            continue
        minimum = getattr(rule, "MINIMUM", ValidationProfile.QUICK)
        order = {
            ValidationProfile.QUICK: 0,
            ValidationProfile.FAST: 1,
            ValidationProfile.FULL: 2,
        }
        if order[context.profile] < order[minimum]:
            results.append(_result(
                rule_id,
                ValidationStatus.NOT_APPLICABLE,
                f"Rule requires {minimum.value} validation",
            ))
            continue
        try:
            produced = rule(context)
            results.extend(
                produced if isinstance(produced, (tuple, list)) else (produced,)
            )
        except Exception as error:
            results.append(_result(
                rule_id,
                ValidationStatus.TOOL_ERROR,
                f"{type(error).__name__}: {error}",
                remediation="Inspect this artifact manually and rerun the targeted rule.",
            ))
    ended_utc = _utc_now()
    return ValidationReport(
        session_path=context.root.as_posix(),
        profile=context.profile,
        started_utc=started_utc,
        ended_utc=ended_utc,
        duration_seconds=time.perf_counter() - started_perf,
        results=tuple(results),
    )


def _layout_rule(context):
    if not context.root.is_dir():
        return _result("session.layout", "fail", "Session directory does not exist")
    manifest = context.path("manifest.json")
    if not manifest.is_file():
        return _result(
            "session.layout", "fail", "Published manifest.json is missing",
            paths=(manifest.as_posix(),),
        )
    data = context.json("manifest.json")
    metadata = context.path(data.get("authoritativeMetadata", ""))
    if not metadata.is_file():
        return _result(
            "session.layout", "fail", "Authoritative metadata is missing",
            paths=(metadata.as_posix(),),
        )
    return _result("session.layout", "pass", "Published session layout is present")
_layout_rule.RULE_ID = "session.layout"


def _schema_rule(context):
    manifest = context.json("manifest.json")
    metadata = context.json(manifest["authoritativeMetadata"])
    observed = {
        "manifest": manifest.get("schemaVersion"),
        "metadata": metadata.get("metadataSchemaVersion"),
    }
    # Metadata schema 3 (2026-11-20) only adds fields to schema 2. Schema 4 (v4.2.0, 2026-12-02)
    # names cameras camera1..N with nicknames; no rule here reads the camera names.
    if observed["manifest"] != 1 or observed["metadata"] not in (2, 3, 4):
        return _result(
            "session.schema", "fail", "Unsupported pre-release session schema",
            expected={"manifest": 1, "metadata": [2, 3, 4]}, observed=observed,
            remediation="Record a new session with the current first-release schema.",
        )
    return _result("session.schema", "pass", "Current session schema is supported")
_schema_rule.RULE_ID = "session.schema"


def _generation_rule(context):
    manifest = context.json("manifest.json")
    metadata = context.json(manifest["authoritativeMetadata"])
    generation = manifest.get("metadataGenerationId")
    values = {"manifest": generation, "metadata": metadata.get("metadataGenerationId")}
    for relative in ("streams/stream_manifest.json", "streams/alignment.json"):
        if context.path(relative).is_file():
            values[relative] = context.json(relative).get("metadataGenerationId")
    trial_summary = context.path("streams/trial_summary.json")
    if trial_summary.is_file():
        values["trial_summary"] = context.json(
            "streams/trial_summary.json"
        ).get("metadata_generation_id")
    mismatched = {key: value for key, value in values.items() if value != generation}
    if not generation or mismatched:
        return _result(
            "session.generation", "fail", "Metadata generation identities differ",
            expected=generation, observed=values,
        )
    return _result("session.generation", "pass", "Generation identity is consistent")
_generation_rule.RULE_ID = "session.generation"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Sources whose files _write_session does not list in the stream manifest: recorded
# video, the per-camera pose files and the stim camera's evidence. camera.frames checks
# the video by content and stim.evidence the evidence; pose gets only the persistenceStatus,
# existence and sampleCount checks of sources.contract, and nothing reads a raw2D_live.h5.
# A pose writer that has not closed within its 10 s wait does not stop publication; it is
# recorded as a source failure. A kind not named here has to be listed, so a new source
# whose file the recorder forgets to list fails here and is not left unchecked.
_SOURCE_KINDS_NOT_LISTED = frozenset({
    "camera",
    "pose",
    "stim_camera_detection_evidence",
})

# The stream files _write_session lists whenever they exist (its critical_paths), beside
# the session's *_frame_timing.csv and streams/tracking/*.json. Not streams/latency/*.h5:
# a raw latency stream is left out when its writer was still closing it. No enabled source
# names several of these, so the source check alone cannot see them go missing from the
# list. tests/session_latency_finalize_test.py holds this against the recorder.
_STREAM_FILES_LISTED = (
    "streams/device.csv",
    "streams/events.csv",
    "streams/trials.jsonl",
    "streams/trial_summary.json",
    "streams/laser.csv",
    "streams/pressure.csv",
    "logs/session.log",
    "streams/alignment.json",
    "streams/camera_alignment.json",
    "streams/nidaq.h5",
    "streams/latency.h5",
)


def _source_files(source):
    """The files an enabled source wrote: its "paths" when it has any, else its "path".

    A source written as several files lists them under "paths", and its "path" is then a
    name rather than a file - pose writes one raw2D_live.h5 per camera.
    """
    if "paths" in source:
        return tuple(source.get("paths") or ())
    return (source["path"],) if source.get("path") else ()


def _listed_stream_files(context):
    """Session-relative paths of the stream files _write_session lists, as found on disk."""
    found = [*_STREAM_FILES_LISTED]
    found.extend(
        path.relative_to(context.root).as_posix()
        for path in (
            *sorted(context.root.glob("*_frame_timing.csv")),
            *sorted(context.path("streams/tracking").glob("*.json")),
        )
    )
    return found


def _manifest_rule(context):
    manifests = (
        ("manifest.json", context.json("manifest.json")),
        (
            "streams/stream_manifest.json",
            context.json("streams/stream_manifest.json"),
        ),
    )
    seen = set()
    errors = []
    for manifest_name, manifest in manifests:
        local_seen = set()
        for item in manifest.get("files", ()):
            relative = item.get("path", "")
            try:
                path = context.path(relative)
            except ValueError as error:
                errors.append(str(error))
                continue
            if relative in local_seen:
                errors.append(f"{manifest_name}: duplicate path {relative}")
            local_seen.add(relative)
            seen.add(relative)
            if not path.is_file():
                errors.append(f"missing {relative}")
                continue
            if path.stat().st_size != item.get("sizeBytes"):
                errors.append(f"size mismatch {relative}")
            if (
                context.profile is ValidationProfile.FULL
                and _sha256(path) != item.get("sha256")
            ):
                errors.append(f"hash mismatch {relative}")
    # Size and hash are checked for listed files only, so a file that is left off the
    # list is checked by nothing. An enabled source's file, and each stream file
    # _write_session lists, has to be listed when it is on disk; one that is absent is
    # named by sources.contract, not twice. A source is named first: it says what wrote it.
    stream_manifest = manifests[1][1]
    expected = [
        (relative, f" ({source.get('kind', '')} source {source.get('id', 'unknown')})")
        for source in stream_manifest.get("enabledSources", ())
        if str(source.get("kind", "")) not in _SOURCE_KINDS_NOT_LISTED
        for relative in _source_files(source)
        if relative
    ]
    expected.extend((relative, "") for relative in _listed_stream_files(context))
    # Resolved paths that are listed, then ones already looked at, so that no spelling of
    # a listed file reads as unlisted. Several sources can share a file (every NI channel
    # names nidaq.h5), and it is named once.
    settled = set()
    for item in stream_manifest.get("files", ()):
        try:
            settled.add(context.path(item.get("path", "")))
        except ValueError:
            pass  # Reported above.
    for relative, owner in expected:
        try:
            path = context.path(relative)
        except ValueError as error:
            if str(error) not in errors:
                errors.append(str(error))
            continue
        if path in settled:
            continue
        settled.add(path)
        if path.is_file():
            errors.append(f"unlisted {relative}{owner}")
    return _result(
        "session.manifest",
        "fail" if errors else "pass",
        "; ".join(errors) if errors else "Manifest paths and declared values are valid",
        observed=errors or len(seen),
    )
_manifest_rule.RULE_ID = "session.manifest"


def _metadata_mirror_rule(context):
    manifest = context.json("manifest.json")
    json_path = context.path(manifest["authoritativeMetadata"])
    yaml_path = json_path.with_suffix(".yaml")
    if not yaml_path.is_file():
        return _result("metadata.mirror", "fail", "YAML metadata mirror is missing")
    import yaml
    with yaml_path.open("r", encoding="utf-8") as stream:
        yaml_record = yaml.safe_load(stream)
    json_record = context.json(json_path.relative_to(context.root).as_posix())
    status = "pass" if yaml_record == json_record else "fail"
    return _result("metadata.mirror", status, f"JSON/YAML metadata semantic match: {status}")
_metadata_mirror_rule.RULE_ID = "metadata.mirror"
_metadata_mirror_rule.MINIMUM = ValidationProfile.FAST


def _provenance_rule(context):
    manifest = context.json("manifest.json")
    metadata = context.json(manifest["authoritativeMetadata"])
    simulation = metadata.get("simulation")
    if isinstance(simulation, dict) and simulation.get("enabled") is True:
        return _result(
            "session.provenance", "warning",
            "simulated session: no hardware was recorded",
            observed=simulation,
        )
    return _result("session.provenance", "pass", "recorded on hardware backends")
_provenance_rule.RULE_ID = "session.provenance"


def _source_contract_rule(context):
    path = context.path("streams/stream_manifest.json")
    if not path.is_file():
        return _result("sources.contract", "fail", "Stream manifest is missing")
    stream = context.json("streams/stream_manifest.json")
    errors, warnings = [], []
    for source in stream.get("enabledSources", ()):
        source_id = source.get("id", "unknown")
        source_kind = str(source.get("kind", ""))
        files = _source_files(source)
        if "paths" in source:
            # A source written as several files lists them here, and its
            # "path" is then a name rather than a file - pose writes one
            # raw2D_live.h5 per camera. Checking "path" failed every session
            # that recorded pose, with the data sitting beside it.
            if not files:
                errors.append(f"{source_id}: artifact missing")
            errors.extend(
                f"{source_id}: artifact missing: {item}"
                for item in files
                if not context.path(item).is_file()
            )
        elif files and not context.path(files[0]).is_file():
            errors.append(f"{source_id}: artifact missing")
        if source.get("persistenceStatus") != "written":
            errors.append(f"{source_id}: not written")
        if source.get("failure"):
            errors.append(f"{source_id}: {source['failure']}")
        requires_continuous_coverage = (
            source_kind in {
                "camera", "pose", "logs", "stim_camera_detection_evidence",
                "io_digital_events", "io_analog",
            }
            or source_kind.startswith("nidaq")
        )
        if requires_continuous_coverage and source.get("sampleCount", 0) <= 0:
            errors.append(f"{source_id}: empty")
        warnings.extend(f"{source_id}: {item}" for item in source.get("warnings", ()))
    if not stream.get("sessionComplete", False):
        errors.append("stream manifest marks session incomplete")
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "sources.contract", status,
        "; ".join(errors or warnings) if (errors or warnings) else "Enabled sources are complete",
    )
_source_contract_rule.RULE_ID = "sources.contract"


def _camera_rule(context):
    stream = context.json("streams/stream_manifest.json")
    errors = []
    for source in stream.get("enabledSources", ()):
        if source.get("kind") != "camera":
            continue
        diagnostics = source.get("diagnostics", {})
        counts = {
            int(value) for value in (
                source.get("sampleCount", 0),
                diagnostics.get("writer_frame_count", 0),
                diagnostics.get("timestamp_row_count", 0),
                diagnostics.get("decoded_frame_count", 0),
            ) if value is not None
        }
        if len(counts) != 1 or not counts or next(iter(counts)) <= 0:
            errors.append(f"{source.get('id')}: stored frame counts differ {sorted(counts)}")
        if context.profile is ValidationProfile.FULL:
            from reachaq.app.model.camera_recording_validation import (
                _ffprobe_frame_count,
                closed_video_timeout_seconds,
            )
            timeout = max(120.0, closed_video_timeout_seconds(int(source.get("sampleCount") or 0)))
            decoded = _ffprobe_frame_count(context.path(source["path"]), timeout)
            if decoded != source.get("sampleCount"):
                errors.append(
                    f"{source.get('id')}: decoded {decoded}, stored {source.get('sampleCount')}"
                )
    return _result(
        "camera.frames", "fail" if errors else "pass",
        "; ".join(errors) if errors else "Camera frame counts are consistent",
    )
_camera_rule.RULE_ID = "camera.frames"
_camera_rule.MINIMUM = ValidationProfile.FAST


def _frame_ledger_path(context):
    candidates = sorted(context.root.glob("*_frame_timing.csv"))
    if len(candidates) != 1:
        return None, candidates
    return candidates[0], candidates


def _ledger_field_name(camera_name):
    """The ledger's column suffix for a camera, as AppModel._camera_timing_field_name writes it.

    The merge has two fallbacks this does not copy: `camera_{index}` when the
    normalised name is empty, and a `_2` suffix when two names collide.
    """
    return re.sub(r"[^0-9A-Za-z]+", "_", camera_name).strip("_").lower()


def _camera_ledger_rule(context):
    stream_manifest = context.json("streams/stream_manifest.json")
    cameras = {
        item["id"].split(".", 1)[-1]: item
        for item in stream_manifest.get("enabledSources", ())
        if item.get("kind") == "camera"
    }
    if not cameras:
        return _result("camera.ledger", "not_applicable", "No camera source was enabled")
    path, candidates = _frame_ledger_path(context)
    if path is None:
        return _result(
            "camera.ledger", "fail",
            f"Expected one merged frame ledger, found {len(candidates)}",
            paths=tuple(item.as_posix() for item in candidates),
        )
    errors, warnings = [], []
    row_count = 0
    previous_id = None
    previous_wall = -math.inf
    present_counts = {name: 0 for name in cameras}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"frame_id", "utc_when"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            errors.append("missing columns: " + ", ".join(sorted(missing)))
        for line_number, row in enumerate(reader, 2):
            row_count += 1
            try:
                frame_id = int(row["frame_id"])
                wall = float(row["utc_when"])
                if previous_id is not None:
                    if frame_id <= previous_id:
                        errors.append(f"row {line_number}: non-increasing frame ID")
                    elif frame_id != previous_id + 1:
                        warnings.append(
                            f"row {line_number}: {frame_id - previous_id - 1} "
                            "frame ID(s) explicitly missing"
                        )
                if not math.isfinite(wall) or wall <= previous_wall:
                    errors.append(f"row {line_number}: non-increasing wall time")
                previous_id, previous_wall = frame_id, wall
                for name in cameras:
                    value = row.get(f"frame_present_{_ledger_field_name(name)}")
                    if value is None:
                        errors.append(f"row {line_number}: camera {name} has no presence column")
                    elif int(value):
                        present_counts[name] += 1
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"row {line_number}: {error}")
    # sampleCount counts the blank the capture writes for each dropped frame
    # (video_capture.py), which the merge marks absent. camera_alignment.json's
    # presentFrames is the frames the camera delivered; a session written before
    # it existed falls back to sampleCount.
    try:
        aligned = context.json("streams/camera_alignment.json").get("cameras", {})
    except (OSError, ValueError):
        aligned = {}
    for name, source in cameras.items():
        sample_count = int(source.get("sampleCount", -1))
        present = (aligned.get(name) or {}).get("presentFrames")
        expected = sample_count if present is None else int(present)
        if present_counts[name] != expected:
            errors.append(
                f"camera {name}: ledger={present_counts[name]} expected={expected}"
            )
        elif sample_count > expected:
            warnings.append(
                f"camera {name}: {sample_count - expected} dropped frame(s) "
                "recorded as blanks"
            )
    if cameras and row_count != max(present_counts.values(), default=0):
        warnings.append(
            f"merged rows={row_count}; largest camera coverage={max(present_counts.values(), default=0)}"
        )
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "camera.ledger", status,
        "; ".join((errors or warnings)[:20])
        if errors or warnings else "Merged frame IDs and camera coverage are consistent",
        observed={"rows": row_count, "camera_counts": present_counts},
        paths=(path.as_posix(),),
    )
_camera_ledger_rule.RULE_ID = "camera.ledger"
_camera_ledger_rule.MINIMUM = ValidationProfile.FAST


def _nidaq_rule(context):
    stream = context.json("streams/stream_manifest.json")
    sources = [item for item in stream.get("enabledSources", ()) if str(item.get("kind", "")).startswith("nidaq")]
    if not sources:
        return _result("nidaq.continuity", "not_applicable", "NI-DAQ was not enabled")
    import h5py
    import numpy
    path = context.path(sources[0]["path"])
    errors, warnings = [], []
    with h5py.File(path, "r") as store:
        required = {
            "sample_index", "perf_time", "offset_seconds", "wall_time",
            "values", "epoch",
        }
        missing = required - set(store)
        if missing:
            errors.append("missing datasets: " + ", ".join(sorted(missing)))
        else:
            count = int(store["sample_index"].shape[0])
            timelines = ("perf_time", "offset_seconds", "wall_time", "epoch")
            for name in timelines:
                if store[name].shape != (count,):
                    errors.append(f"{name} length differs from sample_index")
            if len(store["values"].shape) != 2 or store["values"].shape[1] != count:
                errors.append("values/sample timeline lengths differ")
            channel_names = tuple(
                item.decode() if isinstance(item, bytes) else str(item)
                for item in store.attrs.get("channel_names", ())
            )
            if store["values"].shape[0] != len(channel_names):
                errors.append("values channel axis differs from channel_names")
            if len(channel_names) != len(set(channel_names)):
                errors.append("channel_names contains duplicates")
            expected_channels = {
                item["id"].split(".", 1)[-1]
                for item in sources
            }
            if set(channel_names) != expected_channels:
                errors.append(
                    f"HDF5 channels={sorted(channel_names)}; manifest={sorted(expected_channels)}"
                )
            if count <= 0:
                errors.append("NI stream contains no samples")
            sample_rate = float(store.attrs.get("sample_rate_hz", 0))
            if not math.isfinite(sample_rate) or sample_rate <= 0:
                errors.append("sample_rate_hz is invalid")
            if count and sample_rate > 0:
                first_index = int(store["sample_index"][0])
                last_index = int(store["sample_index"][-1])
                if last_index - first_index != count - 1:
                    errors.append("sample-index endpoints do not match sample count")
                first_offset = float(store["offset_seconds"][0])
                last_offset = float(store["offset_seconds"][-1])
                expected_duration = (count - 1) / sample_rate
                observed_duration = last_offset - first_offset
                if abs(observed_duration - expected_duration) > 1.5 / sample_rate:
                    errors.append(
                        "NI timeline duration differs from sample-index duration"
                    )
                start = float(store.attrs.get("recording_start_perf", math.nan))
                end = float(store.attrs.get("recording_end_perf", math.nan))
                first_perf = float(store["perf_time"][0])
                last_perf = float(store["perf_time"][-1])
                if not all(map(math.isfinite, (start, end, first_perf, last_perf))):
                    errors.append("canonical NI boundary attributes are not finite")
                elif first_perf < start - 1.5 / sample_rate or last_perf > end + 1.5 / sample_rate:
                    errors.append("NI samples extend outside the saved boundary")
                else:
                    missing_start = max(0.0, first_perf - start)
                    missing_end = max(0.0, end - last_perf)
                    if max(missing_start, missing_end) > 2.0 / sample_rate:
                        warnings.append(
                            f"boundary coverage start={missing_start:.6g}s end={missing_end:.6g}s"
                        )
            if context.profile is ValidationProfile.FULL and count:
                indices = store["sample_index"][:]
                perf = store["perf_time"][:]
                offsets = store["offset_seconds"][:]
                if not numpy.all(numpy.diff(indices) == 1):
                    errors.append("sample_index is not strictly contiguous")
                if not numpy.all(numpy.diff(perf) > 0):
                    errors.append("perf_time is not strictly increasing")
                if not numpy.all(numpy.diff(offsets) > 0):
                    errors.append("offset_seconds is not strictly increasing")
            if bool(store.attrs.get("collection_worker_failed", False)):
                errors.append(
                    "NI collection worker failed: "
                    + str(store.attrs.get("collection_first_error", "unknown error"))
                )
            for key in ("collection_error_count", "gap_count", "overrun_samples"):
                if int(store.attrs.get(key, 0)):
                    warnings.append(f"{key}={int(store.attrs[key])}")
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "nidaq.continuity", status,
        "; ".join(errors or warnings) if (errors or warnings) else "NI sample timeline is continuous",
    )
_nidaq_rule.RULE_ID = "nidaq.continuity"
_nidaq_rule.MINIMUM = ValidationProfile.FAST


def _nidaq_timing_graph_rule(context):
    sources = [
        item for item in context.json("streams/stream_manifest.json").get("enabledSources", ())
        if str(item.get("kind", "")).startswith("nidaq")
    ]
    if not sources:
        return _result("nidaq.timing_graph", "not_applicable", "NI-DAQ was not enabled")
    import h5py
    path = context.path(sources[0]["path"])
    errors, warnings = [], []
    with h5py.File(path, "r") as store:
        raw = store.attrs.get("timing_plan_json", "")
        if isinstance(raw, bytes):
            raw = raw.decode()
        if not raw:
            errors.append("timing_plan_json is missing")
            plan = {}
        else:
            plan = json.loads(raw)
        if plan and not plan.get("is_valid", False):
            errors.append("persisted NI timing plan is invalid")
        devices = plan.get("resolved_devices", ())
        if len(devices) > 2:
            errors.append("first-release timing graph contains more than two devices")
        if len(devices) > 1 and plan.get("synchronization_quality") in {
            "independent", "software_only", "unresolved", None,
        }:
            errors.append("multiple NI devices lack a deterministic synchronization claim")
        graph = plan.get("task_graph")
        if not graph:
            errors.append("exact NI task graph is missing")
        else:
            task_ids = [item.get("task_id") for item in graph.get("tasks", ())]
            if not task_ids or len(task_ids) != len(set(task_ids)):
                errors.append("NI task graph identifiers are missing or duplicated")
            if set(graph.get("create_order", ())) != set(task_ids):
                errors.append("NI task graph create order does not cover every task")
        status = plan.get("multidevice_probe_status", "not_requested")
        strategy = (graph or {}).get("strategy", "per_device")
        if strategy == "forced_multidevice" and status != "verified":
            errors.append("forced multidevice strategy was not verified")
        elif strategy == "auto_multidevice" and status not in {
            "verified", "fallback_per_device", "not_applicable_single_device",
        }:
            warnings.append(f"multidevice probe status is {status}")
    outcome = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "nidaq.timing_graph", outcome,
        "; ".join(errors or warnings) if errors or warnings
        else "Persisted NI task graph and synchronization claim are valid",
        observed={
            "devices": len(plan.get("resolved_devices", ())),
            "quality": plan.get("synchronization_quality"),
            "multidevice_probe_status": plan.get("multidevice_probe_status"),
        },
        paths=(path.as_posix(),),
    )
_nidaq_timing_graph_rule.RULE_ID = "nidaq.timing_graph"
_nidaq_timing_graph_rule.MINIMUM = ValidationProfile.FAST


def _frame_alignment_rule(context):
    """Every event's frame ID hangs from the camera/NI anchor in
    alignment.json's cameraNidaqAlignment. A degraded anchor still records,
    but the frame IDs it gives can be one frame off, so this warns and never
    fails, and it repeats the recorder's own reason. JSON only, so it runs in
    the automatic quick check after every session."""
    rule_id = "alignment.frames"
    for relative in ("streams/alignment.json", "streams/stream_manifest.json"):
        if not context.path(relative).is_file():
            return _result(rule_id, "not_applicable", f"{relative} is missing")
    path = context.path("streams/alignment.json")
    paths = (path.as_posix(),)
    if not any(
        str(item.get("kind", "")).startswith("nidaq")
        for item in context.json("streams/stream_manifest.json").get("enabledSources", ())
    ):
        return _result(rule_id, "not_applicable", "NI-DAQ was not enabled", paths=paths)
    alignment = context.json("streams/alignment.json")
    schema = alignment.get("schemaVersion")
    camera = alignment.get("cameraNidaqAlignment") or {}
    fit = camera.get("niToHost") or {}
    latch = camera.get("latch") or {}
    arrival = camera.get("arrival") or {}
    status = camera.get("status")
    # The reasons go in too: a pass can still carry one worth reading, such as
    # a perf-only fit's or, in a schema-3 file only, an exposure the recorder set
    # aside as implausible.
    # The schema-3 lag keys stay (None in schema 4); the arrival keys are None in schema 3.
    observed = {
        "schemaVersion": schema,
        "status": status,
        "confidence": camera.get("confidence"),
        "anchorMethod": camera.get("anchorMethod"),
        "impliedLagSeconds": camera.get("impliedLagSeconds"),
        "lagGateSeconds": camera.get("lagGateSeconds"),
        "anchorsAgree": camera.get("anchorsAgree"),
        "exposureSeconds": camera.get("exposureSeconds"),
        "latchStatus": latch.get("status"),
        "latchReason": latch.get("reason"),
        "arrivalStatus": arrival.get("status"),
        "arrivalReason": arrival.get("reason"),
        "arrivalMedianLagSeconds": arrival.get("medianLagSeconds"),
        "arrivalSampleIndex": camera.get("arrivalSampleIndex"),
        "niToHostValid": fit.get("valid"),
        "niToHostMethod": fit.get("method"),
        "niToHostReason": fit.get("reason"),
        "reason": camera.get("reason"),
    }
    if status == "unavailable":
        return _result(
            rule_id, "not_applicable",
            "No NI-DAQ samples were saved; nidaq.continuity reports that",
            observed=observed, paths=paths,
        )
    frame_remediation = (
        "Treat this session's event frame IDs as uncertain by one frame"
        + ("; cameraNidaqAlignment.reason in alignment.json says why."
           if camera.get("reason") else ".")
    )
    if not isinstance(schema, int) or schema < 3:
        return _result(
            rule_id, "warning",
            f"alignment.json schema {schema} predates the drift-corrected frame "
            "alignment, whose single NI epoch anchor put 15 of 36 checked sessions "
            "a frame off",
            observed=observed, paths=paths, remediation=frame_remediation,
        )
    reason = camera.get("reason") or "no reason recorded"
    method = camera.get("anchorMethod")
    warnings, remediations = [], []
    if not camera:
        warnings.append("cameraNidaqAlignment is missing, so no frame anchor was recorded")
    elif status == "host_estimated":
        warnings.append(f"frames are host-estimated, with no hardware anchor: {reason}")
    elif status != "matched":
        warnings.append(f"the first frame has no NI anchor ({status}): {reason}")
    elif method == "epoch_nearest_edge":
        warnings.append(f"the first frame was anchored on the NI epoch timeline: {reason}")
    elif not fit.get("valid", False):
        warnings.append(f"the NI-to-host fit is invalid: {reason}")
    elif method not in (
        "camera_latch", "host_arrival", "first_frame_stamp",
        "expected_lag",  # schema 3, still revalidated offline
    ):
        warnings.append(f"unrecognised anchor method {method!r}: {reason}")
    elif camera.get("confidence") != "hardware_edge" or camera.get("anchorsAgree") is False:
        warnings.append(
            f"the frame anchor is ambiguous ({camera.get('confidence')}): {reason}"
        )
    if warnings:
        remediations.append(frame_remediation)
    fallback = (alignment.get("toneConfirmation") or {}).get("hostTimeFallbackReason")
    if fallback:
        warnings.append(f"tone times fell back to the NI epoch timeline: {fallback}")
        remediations.append(
            "Treat the tone frame associations as uncertain by one frame; "
            "toneConfirmation.hostTimeFallbackReason says why."
        )
    if warnings:
        return _result(
            rule_id, "warning", "; ".join(warnings),
            observed=observed, paths=paths, remediation=" ".join(remediations),
        )
    lag = camera.get("impliedLagSeconds")
    arrival_lag = arrival.get("medianLagSeconds")
    return _result(
        rule_id, "pass",
        f"First frame anchored by {method} at hardware_edge"
        + ("" if lag is None else f", implied lag {lag * 1e3:.3f} ms")
        + ("" if not isinstance(arrival_lag, (int, float))
           else f", exposure-to-arrival {arrival_lag * 1e3:.3f} ms"),
        observed=observed, paths=paths,
    )
_frame_alignment_rule.RULE_ID = "alignment.frames"


def _event_rule(context):
    path = context.path("streams/device.csv")
    if not path.is_file():
        return _result("events.alignment", "not_applicable", "Device stream is absent")
    errors = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        previous = -math.inf
        for index, row in enumerate(rows, 2):
            value = row.get("perf_time") or row.get("host_perf_time") or row.get("timestamp")
            if value in (None, ""):
                continue
            try:
                current = float(value)
            except ValueError:
                errors.append(f"row {index}: invalid performance timestamp")
                continue
            if not math.isfinite(current) or current < previous:
                errors.append(f"row {index}: nonmonotonic performance timestamp")
            previous = current
    return _result(
        "events.alignment", "fail" if errors else "pass",
        "; ".join(errors[:10]) if errors else "Device event ordering is valid",
    )
_event_rule.RULE_ID = "events.alignment"
_event_rule.MINIMUM = ValidationProfile.FAST


def _event_frame_rule(context):
    cameras = tuple(
        source for source in context.json("streams/stream_manifest.json").get(
            "enabledSources", ()
        ) if source.get("kind") == "camera"
    )
    if not cameras:
        return _result(
            "events.frames", "not_applicable",
            "No recorded camera source exists for frame association",
        )
    event_paths = []
    for path in (
            context.path("streams/device.csv"),
            context.path("streams/events.csv"),
            context.path("streams/laser.csv"),
    ):
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", newline="") as stream:
            if next(csv.DictReader(stream), None) is not None:
                event_paths.append(path)
    event_paths = tuple(event_paths)
    if not event_paths:
        return _result("events.frames", "not_applicable", "No event stream is present")
    frame_path, _ = _frame_ledger_path(context)
    if frame_path is None:
        return _result("events.frames", "fail", "Recorded frame ledger is unavailable")
    frame_ids = set()
    with frame_path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            frame_ids.add(int(row["frame_id"]))
    paths = event_paths
    errors, warnings, associated = [], [], 0
    required = {
        "perf_time", "offset_seconds", "wall_time", "frame_id",
        "recorded_frame_index", "frame_relation", "frame_start_perf_time",
        "event_to_frame_start_seconds", "alignment_method",
        "alignment_confidence",
    }
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = required - set(reader.fieldnames or ())
            if missing:
                errors.append(f"{path.name}: missing {', '.join(sorted(missing))}")
                continue
            previous = -math.inf
            for line_number, row in enumerate(reader, 2):
                try:
                    perf = float(row["perf_time"])
                    if not math.isfinite(perf) or perf < previous:
                        errors.append(f"{path.name}:{line_number}: nonmonotonic event")
                    previous = perf
                    frame_value = row.get("frame_id")
                    if frame_value in (None, ""):
                        warnings.append(f"{path.name}:{line_number}: no frame association")
                        continue
                    frame_id = int(frame_value)
                    if frame_id not in frame_ids:
                        errors.append(f"{path.name}:{line_number}: unknown frame {frame_id}")
                    delta = float(row["event_to_frame_start_seconds"])
                    if not math.isfinite(delta):
                        errors.append(f"{path.name}:{line_number}: nonfinite frame delta")
                    if not row["alignment_method"] or not row["alignment_confidence"]:
                        errors.append(f"{path.name}:{line_number}: missing alignment evidence")
                    associated += 1
                except (TypeError, ValueError) as error:
                    errors.append(f"{path.name}:{line_number}: {error}")
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "events.frames", status,
        "; ".join((errors or warnings)[:20])
        if errors or warnings else "All persisted events map to recorded frames",
        observed={"associated": associated, "warnings": len(warnings)},
        paths=tuple(path.as_posix() for path in paths),
    )
_event_frame_rule.RULE_ID = "events.frames"
_event_frame_rule.MINIMUM = ValidationProfile.FAST


def _tone_confirmation_rule(context):
    path = context.path("streams/alignment.json")
    if not path.is_file():
        return _result("events.tones", "fail", "Alignment metadata is missing")
    tone = context.json("streams/alignment.json").get("toneConfirmation")
    if not tone:
        return _result("events.tones", "not_applicable", "No tone confirmation data")
    errors, warnings = [], []
    confirmations = tone.get("matched", ())
    for index, item in enumerate(confirmations, 1):
        if not item.get("valid", True):
            continue
        for field in ("physicalEventPerfTime", "recordingOffsetSeconds"):
            if item.get(field) is None:
                errors.append(f"confirmation {index}: missing {field}")
        frame = item.get("frameAssociation") or {}
        if frame.get("frameId") is None:
            errors.append(f"confirmation {index}: missing recorded frame ID")
        if not frame.get("method") or not frame.get("confidence"):
            errors.append(f"confirmation {index}: missing alignment method/confidence")
    unmatched_events = tone.get("unmatchedEvents", ())
    if unmatched_events:
        errors.append(
            f"{len(unmatched_events)} decoded tone event(s) lack NI confirmation"
        )
    unmatched = tone.get("unmatchedEdges", ())
    boundary = context.json("streams/alignment.json").get("canonicalBoundary", {})
    start = boundary.get("startPerfTime")
    end = boundary.get("endPerfTime")
    for index, edge in enumerate(unmatched, 1):
        perf = edge.get("perfTime")
        if perf is not None and start is not None and end is not None:
            if not float(start) <= float(perf) <= float(end):
                errors.append(f"unmatched edge {index} lies outside saved boundary")
    in_boundary_unmatched = sum(
        1
        for edge in unmatched
        if (
            edge.get("perfTime") is not None
            and start is not None
            and end is not None
            and float(start) <= float(edge["perfTime"]) <= float(end)
        )
    )
    if in_boundary_unmatched:
        errors.append(
            f"{in_boundary_unmatched} valid in-session NI tone edge(s) lack a decoded event"
        )
    artifact_count = int(tone.get("artifactCount", len(tone.get("artifacts", ()))))
    if artifact_count:
        warnings.append(f"{artifact_count} short-pulse artifact(s) retained")
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "events.tones", status,
        "; ".join(errors or warnings) if errors or warnings
        else "Tone commands, NI confirmations, and recorded frames agree",
        observed={
            "confirmations": len(confirmations),
            "unmatched_events": len(unmatched_events),
            "unmatched_edges": len(unmatched),
            "artifacts": artifact_count,
        },
        paths=(path.as_posix(),),
    )
_tone_confirmation_rule.RULE_ID = "events.tones"
_tone_confirmation_rule.MINIMUM = ValidationProfile.FAST


#: A manual Run Pulse's event id starts so (the laser model's
#: MANUAL_PULSE_OPERATION_PREFIX); a protocol operation's never does.
_MANUAL_PULSE_OPERATION_PREFIX = "manual-"


#: How a manual Run Pulse can end, in the order its count names them.
_MANUAL_PULSE_OUTCOMES = ("completed", "failed", "cancelled", "refused")


def _is_manual_pulse(operation_id):
    return str(operation_id or "").startswith(_MANUAL_PULSE_OPERATION_PREFIX)


def _manual_pulse_summary(rows):
    """How many manual Run Pulse events, and how each ended; or empty.

    One with only its request has no outcome: its outcome fell after Stop.
    That is legitimate, as one with only its outcome is, whose request fell
    before Record, so neither is warned of.
    """
    events = {}
    for row in rows:
        if _is_manual_pulse(row.get("operation_id")):
            events.setdefault(row["operation_id"], set()).add(row.get("event"))
    if not events:
        return ""
    counts = {}
    for seen in events.values():
        outcome = next(
            (name for name in _MANUAL_PULSE_OUTCOMES if name in seen), "with no outcome")
        counts[outcome] = counts.get(outcome, 0) + 1
    breakdown = ", ".join(
        f"{counts[name]} {name}"
        for name in (*_MANUAL_PULSE_OUTCOMES, "with no outcome") if name in counts)
    return f"{len(events)} manual Run Pulse event(s) ({breakdown})"


def _laser_confirmation_rule(context):
    path = context.path("streams/laser.csv")
    if not path.is_file():
        return _result("events.laser", "not_applicable", "Laser stream is absent")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows:
        return _result("events.laser", "not_applicable", "No laser events were recorded")
    errors, warnings = [], []
    for line_number, row in enumerate(rows, 2):
        event = row.get("event", "")
        if not event:
            errors.append(f"row {line_number}: event is missing")
        if row.get("frame_id") in (None, ""):
            warnings.append(f"row {line_number}: no recorded-frame association")
    message = (
        "; ".join((errors or warnings)[:20]) if errors or warnings
        else "Laser events have recorded-frame evidence"
    )
    # Each is a request and an outcome under one id. Said, by outcome, so a
    # reviewer sees them and never takes a refused one for one that fired
    # (Ben, 2026-09-30).
    manual = _manual_pulse_summary(rows)
    if manual:
        message += f"; {manual}"
    return _result(
        "events.laser", "fail" if errors else ("warning" if warnings else "pass"),
        message, observed=len(rows), paths=(path.as_posix(),),
    )
_laser_confirmation_rule.RULE_ID = "events.laser"
_laser_confirmation_rule.MINIMUM = ValidationProfile.FAST


def _stim_evidence_rule(context):
    sources = context.json("streams/stream_manifest.json").get("enabledSources", ())
    source = next((item for item in sources if item.get("id") == "stim_camera_evidence"), None)
    if source is None:
        return _result("stim.evidence", "not_applicable", "Stim-camera evidence mode was not enabled")
    import h5py
    path = context.path(source["path"])
    errors, warnings = [], []
    with h5py.File(path, "r") as store:
        if "evidence" not in store:
            errors.append("evidence dataset is missing")
            count = 0
        else:
            evidence = store["evidence"]
            count = int(evidence.shape[0])
            names = set(evidence.dtype.names or ())
            required = {
                "frame_id", "camera_timestamp_ns", "frame_perf_time",
                "decision_perf_time", "session_generation", "logical_trial_id",
                "attempt_id", "armed", "triggered", "gap",
            }
            missing = required - names
            if missing:
                errors.append("missing evidence fields: " + ", ".join(sorted(missing)))
            if context.profile is ValidationProfile.FULL and count and "frame_id" in names:
                import numpy
                ids = evidence["frame_id"][:]
                if not numpy.all(numpy.diff(ids) == 1):
                    errors.append("stim evidence frame IDs are not contiguous")
            if count and not missing:
                import numpy
                gaps = int(numpy.count_nonzero(evidence["gap"][:]))
                if gaps:
                    errors.append(f"stim evidence reports {gaps} acquired-frame gap(s)")
                triggered = numpy.flatnonzero(evidence["triggered"][:])
                ownership = set()
                for position in triggered:
                    key = (
                        int(evidence["session_generation"][position]),
                        int(evidence["logical_trial_id"][position]),
                        int(evidence["attempt_id"][position]),
                    )
                    if key in ownership:
                        errors.append(f"attempt {key} emitted more than one trigger")
                    ownership.add(key)
                    if not bool(evidence["armed"][position]):
                        errors.append(f"attempt {key} triggered while unarmed")
                clip_group = store.get("clips")
                clip_count = 0 if clip_group is None else len(clip_group)
                if clip_count != len(triggered):
                    errors.append(
                        f"triggered rows={len(triggered)}; bounded clips={clip_count}"
                    )
                if clip_group is not None:
                    for clip_id, clip in clip_group.items():
                        if not bool(clip.attrs.get("complete", False)):
                            warnings.append(f"clip {clip_id} is truncated")
        dropped = int(store.attrs.get("dropped_batches", 0))
        clip_drops = int(store.attrs.get("dropped_clips", 0))
        if dropped:
            errors.append(f"dropped evidence batches={dropped}")
        if clip_drops:
            warnings.append(f"dropped clips={clip_drops}")
    if count != int(source.get("sampleCount", count)):
        errors.append(f"evidence count={count}; manifest={source.get('sampleCount')}")
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "stim.evidence", status,
        "; ".join(errors or warnings) if errors or warnings
        else "Stim-camera evidence is continuous and complete",
        observed=count, paths=(path.as_posix(),),
    )
_stim_evidence_rule.RULE_ID = "stim.evidence"
_stim_evidence_rule.MINIMUM = ValidationProfile.FAST


def _optional_float(row, name):
    value = row.get(name)
    if value in (None, ""):
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite")
    return value


def _optional_int(row, name):
    value = row.get(name)
    if value in (None, ""):
        return None
    return int(value)


# Queue stamps are taken before the queue insert, so an interrupt that queues
# between them can put a later stamp first; anything beyond this is a real reset.
_QUEUE_CLOCK_TOLERANCE_US = 1000


def _tracker_gap(row):
    """Messages the live tracker found missing just before this row's frame.

    The host's sequence tracker saw every trailer-bearing frame a board sent,
    including the ones device.csv does not hold, so its count is the evidence
    of loss. A row that has no readable count (a file written before the column
    existed, a blank or damaged cell) contributes none: nothing says it lost
    anything, and the rows alone cannot tell, because most of a board's frames
    are never rows.
    """
    text = row.get("board_sequence_status_json")
    if not isinstance(text, str) or not text:
        return 0
    try:
        status = json.loads(text)
    except ValueError:
        return 0
    gap = status.get("gap") if isinstance(status, dict) else None
    if isinstance(gap, int) and not isinstance(gap, bool) and gap > 0:
        return gap
    return 0


def _session_gap_totals(context):
    """(boot id, missing) for each board boot the live tracker counted loss on.

    alignment.json's boardSequenceGaps totals the tracker's gaps over every frame
    of the session, including the ones that are not device.csv rows (pressure
    readings, no-op frames), where no row can show the loss. Sessions written
    before the field existed have none; whatever cannot be read is skipped.
    """
    try:
        records = context.json("streams/alignment.json").get("boardSequenceGaps")
    except (OSError, ValueError, AttributeError):
        return []
    if not isinstance(records, list):
        return []
    totals = []
    for item in records:
        if not isinstance(item, dict):
            continue
        boot, missing = item.get("bootId"), item.get("missing")
        if (
            all(isinstance(value, int) and not isinstance(value, bool) for value in (boot, missing))
            and missing > 0
        ):
            totals.append((boot, missing))
    return totals


# The tier of a row the clock chain moved. The recorder states them again
# (board_clock_chain.EVENT_TIMESTAMP_METHOD and EVENT_TIMING_CONFIDENCE).
_CHAIN_EVENT_METHOD = "board_clock_chain"
_CHAIN_EVENT_CONFIDENCE = "nidaq_chain"
# How far a chain row's event time may be from niToHost(board_ni_seconds).
_CHAIN_EVENT_TOLERANCE_SECONDS = 1e-6
# How far after the host received its frame a chain row's event time may be. An event is not
# after its own report, whatever the chain says, but the NI-to-host fit reads up to a few tenths
# of a millisecond late and a board has a link error of its own (the tone target is 100 us).
# A wrong tick or boot is a second out, so this is far from judging a good link.
_CHAIN_EVENT_AFTER_RECEIVE_SECONDS = 1e-3


def _chain_row_checks(context, chain_rows, errors, *, label=""):
    """A chain row needs finite NI seconds, its event time is them through the recorded niToHost,
    and it is not after the host received the frame that reported it.

    chain_rows holds (line number, board_ni_seconds, event_perf_time, confidence,
    host_receive_perf_time). A confidence or a receive time of None is one the file does not
    have, and is not checked. `label` names the file in a message when it is not device.csv.
    The fit is read from alignment.json as every other reader of it does, and only when a
    row needs it, so a session with no chain row never imports it.
    """
    usable = []
    for line_number, ni_seconds, event_perf, confidence, host_receive in chain_rows:
        if confidence is not None and confidence != _CHAIN_EVENT_CONFIDENCE:
            errors.append(f"{label}row {line_number}: chain event has incorrect confidence")
        if ni_seconds is None:
            errors.append(f"{label}row {line_number}: chain event lacks board_ni_seconds")
        elif event_perf is None:
            errors.append(f"{label}row {line_number}: chain event lacks event_perf_time")
        else:
            usable.append((line_number, ni_seconds, event_perf))
        # The affine tier fails a transport delay below its uncertainty bound, and this is the same
        # statement for the chain, which needs no TIME_SYNC model and no tone to be made.
        if (
            event_perf is not None and host_receive is not None
            and event_perf > host_receive + _CHAIN_EVENT_AFTER_RECEIVE_SECONDS
        ):
            errors.append(
                f"{label}row {line_number}: chain event time is {(event_perf - host_receive) * 1e3:.3f} ms "
                "after the host received the frame"
            )
    if not usable:
        return
    import numpy

    from reachaq.latency import clocks

    try:
        camera = context.json("streams/alignment.json").get("cameraNidaqAlignment") or {}
        ni_to_host = clocks.fit_from_record(camera.get("niToHost"))
    except (OSError, ValueError, AttributeError):
        ni_to_host = None
    if ni_to_host is None:
        errors.append(
            f"{len(usable)} {label}chain event row(s), and alignment.json has no usable "
            "cameraNidaqAlignment.niToHost to check them against"
        )
        return
    lines, ni_seconds, event_perf = zip(*usable)
    off = numpy.asarray(event_perf) - ni_to_host.map(numpy.asarray(ni_seconds))
    for position in numpy.flatnonzero(numpy.abs(off) > _CHAIN_EVENT_TOLERANCE_SECONDS).tolist():
        errors.append(
            f"{label}row {lines[position]}: chain event time is {off[position] * 1e6:.1f} us "
            "from niToHost(board_ni_seconds)"
        )


def _board_time_rule(context):
    path = context.path("streams/device.csv")
    if not path.is_file():
        return _result("events.board_time", "not_applicable", "Device stream is absent")
    errors, warnings = [], []
    timestamped = 0
    envelopes = {}
    model_ids = set()
    chain_count = 0
    chain_rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "host_receive_perf_time", "board_boot_id", "board_sequence",
            "board_time_us", "board_timestamp_kind", "board_aligned_perf_time",
            "board_clock_model_id", "board_clock_uncertainty_seconds",
            "estimated_transport_delay_seconds", "event_perf_time",
            "event_timestamp_method", "event_timing_confidence",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            return _result(
                "events.board_time", "fail",
                "Current device timing schema is incomplete: " + ", ".join(sorted(missing)),
                paths=(path.as_posix(),),
            )
        for line_number, row in enumerate(reader, 2):
            try:
                # Before anything that leaves the row: a chain row is checked with or without a TIME_SYNC model.
                chain_row = row.get("event_timestamp_method") == _CHAIN_EVENT_METHOD
                if chain_row:
                    chain_count += 1
                    chain_rows.append((
                        line_number, _optional_float(row, "board_ni_seconds"),
                        _optional_float(row, "event_perf_time"), row.get("event_timing_confidence"),
                        _optional_float(row, "host_receive_perf_time"),
                    ))
                boot = _optional_int(row, "board_boot_id")
                sequence = _optional_int(row, "board_sequence")
                board_us = _optional_int(row, "board_time_us")
                if boot is None and sequence is None and board_us is None:
                    if chain_row:
                        errors.append(f"row {line_number}: chain event has no board time")
                    continue
                timestamped += 1
                if None in (boot, sequence, board_us):
                    errors.append(f"row {line_number}: partial board timing envelope")
                    continue
                envelopes.setdefault(boot, []).append((
                    line_number, sequence, board_us,
                    row.get("board_timestamp_kind") or "", _tracker_gap(row),
                ))

                aligned = _optional_float(row, "board_aligned_perf_time")
                model_id = row.get("board_clock_model_id") or None
                uncertainty = _optional_float(row, "board_clock_uncertainty_seconds")
                transport = _optional_float(row, "estimated_transport_delay_seconds")
                event_perf = _optional_float(row, "event_perf_time")
                method = row.get("event_timestamp_method")
                confidence = row.get("event_timing_confidence")
                if aligned is None:
                    if method == "board_clock_affine" or confidence == "board_timestamp":
                        errors.append(f"row {line_number}: board confidence lacks aligned time")
                    continue
                if not model_id or uncertainty is None or uncertainty < 0:
                    errors.append(f"row {line_number}: aligned board time lacks a valid clock model")
                else:
                    model_ids.add(model_id)
                if method == "board_clock_affine":
                    if event_perf is None or abs(event_perf - aligned) > 1e-9:
                        errors.append(f"row {line_number}: selected event time differs from board alignment")
                    if confidence != "board_timestamp":
                        errors.append(f"row {line_number}: board event has incorrect confidence")
                # A chain row's is from the chain's time, and the model's uncertainty says nothing of that:
                # how far past the receive it may be is _chain_row_checks's to judge.
                if transport is not None and uncertainty is not None and not (chain_row and transport < 0):
                    if transport < -uncertainty:
                        errors.append(f"row {line_number}: transport delay precedes uncertainty bound")
                    elif transport < 0:
                        warnings.append(f"row {line_number}: transport delay is slightly negative")
                    elif transport > 1.0:
                        warnings.append(f"row {line_number}: transport delay exceeds 1 s")
            except (TypeError, ValueError) as error:
                errors.append(f"row {line_number}: {error}")
    # device.csv is ordered by event time, and a board stamps observed and
    # physical events before the frame that reports them is queued, so a
    # board's rows are judged in the order the board numbered them. Loss is
    # not read off the sequence numbers of the rows: most of a board's frames
    # are not rows (its pressure stream, its no-op frames), so they skip
    # numbers on a healthy board. It is the tracker's own count (_tracker_gap).
    for entries in envelopes.values():
        entries.sort(key=lambda entry: entry[1])
        previous_sequence = None
        latest_queue_us = None
        for line_number, sequence, board_us, kind, missing in entries:
            if previous_sequence is not None and sequence == previous_sequence:
                errors.append(f"row {line_number}: duplicate board sequence {sequence}")
            if missing:
                warnings.append(f"row {line_number}: {missing} board message(s) missing")
            previous_sequence = sequence
            if kind == "tx_queue":
                if latest_queue_us is not None and board_us < latest_queue_us - _QUEUE_CLOCK_TOLERANCE_US:
                    errors.append(f"row {line_number}: board clock moved backward")
                latest_queue_us = board_us if latest_queue_us is None else max(latest_queue_us, board_us)
    _chain_row_checks(context, chain_rows, errors)
    if not timestamped and not chain_count:
        return _result(
            "events.board_time", "not_applicable",
            "No board timing envelopes were present; host receive timing remains in use",
        )
    session_gaps = _session_gap_totals(context)
    # First, so the 20 details shown always include the session's own account.
    warnings[:0] = [
        f"board boot {boot}: the live tracker counted {missing} missing message(s) this session"
        for boot, missing in session_gaps
    ]
    status = "fail" if errors else ("warning" if warnings else "pass")
    details = errors or warnings
    return _result(
        "events.board_time", status,
        "; ".join(details[:20]) if details else "Board clocks, sequences, and aligned events are valid",
        observed={
            "timestamped_rows": timestamped,
            "boot_epochs": len(envelopes),
            "session_missing_messages": sum(missing for _, missing in session_gaps),
            "clock_models": sorted(model_ids),
            "chain_rows": chain_count,
            "warnings": len(warnings),
            "errors": len(errors),
        },
        paths=(path.as_posix(),),
    )
_board_time_rule.RULE_ID = "events.board_time"
_board_time_rule.MINIMUM = ValidationProfile.FAST


# Board time between two analog blocks that came one after the other: two scans 1000 us
# apart. The recorder states it again (session_data_recorder._IO_ANALOG_BLOCK_US).
_IO_ANALOG_BLOCK_US = 2000
# io_analog.h5 is read this many blocks at a time.
_IO_ANALOG_SLAB_ROWS = 65536
# How much earlier than the session a stream's last block may be before the stream is
# called ended. At 500 blocks a second a block is 2 ms; the rest is the reader's lag.
_IO_ANALOG_END_SLACK_SECONDS = 1.0
# A stop explains a stream's end if it was recorded at the last block or after it, to
# within the board clock's alignment error. One before that is a gap the stream came back from.
_IO_STOP_ALIGNMENT_SECONDS = 0.1
_IO_ANALOG_DATASETS = (
    "samples", "board_time_us", "board_boot_id", "board_sequence",
    "host_perf_time", "event_perf_time", "board_ni_seconds", "captured_event_perf_time",
)


def _io_streams_rule(context):
    digital_path = context.path("streams/io_digital.csv")
    analog_path = context.path("streams/io_analog.h5")
    if not digital_path.is_file() and not analog_path.is_file():
        return _result("io_module.streams", "not_applicable", "The session has no IO module streams")
    errors, warnings, observed = [], [], {}
    if digital_path.is_file():
        _io_digital_checks(context, digital_path, errors, warnings, observed, _io_input_mask(context))
    if analog_path.is_file():
        _io_analog_checks(context, analog_path, errors, warnings, observed)
    status = "fail" if errors else ("warning" if warnings else "pass")
    details = errors or warnings
    return _result(
        "io_module.streams", status,
        "; ".join(details[:20]) if details else "IO module streams are consistent",
        observed=observed,
        paths=tuple(path.as_posix() for path in (digital_path, analog_path) if path.is_file()),
    )
_io_streams_rule.RULE_ID = "io_module.streams"
_io_streams_rule.MINIMUM = ValidationProfile.FAST


def _io_input_mask(context):
    """The bits of a GPIO_READ state that are digital inputs, from alignment.json's channel map, or None.

    `ioModule.channelMap.di` names each input and its GPIO index, the bit of the state. None when
    the file has no such map, or one that does not say.
    """
    try:
        indexes = context.json("streams/alignment.json")["ioModule"]["channelMap"]["di"].values()
        mask = 0
        for index in indexes:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < 64:
                return None
            mask |= 1 << index
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return mask or None


def _io_digital_checks(context, path, errors, warnings, observed, input_mask):
    """A sampled read whose inputs differ from the last state of its boot is a change message lost.

    `changed` is the read's state xor the last one of that module in that boot, written
    by the recorder over every read it kept. An observed read is the change itself.

    Only the input bits are judged, `input_mask` being the bits of the channel map's inputs.
    A host TTL pulse is followed by two SAMPLED reads, after the output is asserted and after
    it returns low, whose state carries the output's new level, and a GPIO_WRITE is restated by
    the next periodic read: those are not lost edges. With no map there is no telling an input's
    bit from an output's, and the check is skipped. Past the firmware's 2000 a second cap on
    change messages a periodic read, which the cap does not apply to, can show a change whose
    COALESCED read has not been sent yet, and is then read as a lost one.

    A read the clock chain moved (`event_timestamp_method`) is checked as device.csv's are: its
    NI seconds are finite and its event time is them through niToHost. The file has no time at
    which the host received the frame, nor a confidence of the event's own, so those two checks
    are not made.
    """
    reads = restated = 0
    first_restated = None
    chain_rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"board_timestamp_kind", "changed"} - set(reader.fieldnames or ())
        if missing:
            errors.append("io_digital.csv lacks column(s): " + ", ".join(sorted(missing)))
            return
        for line_number, row in enumerate(reader, 2):
            reads += 1
            if row.get("event_timestamp_method") == _CHAIN_EVENT_METHOD:
                try:
                    chain_rows.append((
                        line_number, _optional_float(row, "board_ni_seconds"),
                        _optional_float(row, "event_perf_time"), None, None,
                    ))
                except ValueError as error:
                    errors.append(f"io_digital.csv row {line_number}: {error}")
            if row["board_timestamp_kind"] != "sampled":
                continue
            try:
                changed = _optional_int(row, "changed")
            except ValueError:
                errors.append(f"io_digital.csv row {line_number}: changed is not a number")
                continue
            if changed and input_mask is not None and changed & input_mask:
                restated += 1
                first_restated = first_restated or line_number
    observed["digital_reads"] = reads
    if chain_rows:
        observed["digital_chain_rows"] = len(chain_rows)
        _chain_row_checks(context, chain_rows, errors, label="io_digital.csv ")
    if input_mask is None:
        observed["restated_edge_check"] = "skipped: alignment.json has no IO module channel map of digital inputs"
        return
    observed["restated_edges"] = restated
    if restated:
        warnings.append(
            f"io_digital.csv: {restated} sampled read(s) differ from the last known state of "
            f"their boot (first at row {first_restated}): a change message was lost"
        )


def _io_session_window(context):
    """(start, end) of the recorded session on the perf clock, or None when alignment.json has none."""
    try:
        boundary = context.json("streams/alignment.json")["canonicalBoundary"]
        start, end = float(boundary["startPerfTime"]), float(boundary["endPerfTime"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (start, end) if math.isfinite(start) and math.isfinite(end) else None


def _io_recorded_stops(context, warnings):
    """[(board address, offset seconds, reason)] of the analog stops the session recorded, once each.

    From the analog source's `diagnostics.stops` in the stream manifest, which holds the stops
    the stream never came back from, and from the device ledger's IO_ANALOG_STOPPED rows, which
    hold those and the gaps found by silence. A stop in both is one. A manifest that cannot be
    read, or whose sources are not the shape the recorder writes them in, costs the rule the
    first, which it says in `warnings`, and not its result.
    """
    found = {}
    unread = []
    try:
        sources = context.json("streams/stream_manifest.json").get("enabledSources", ())
        if not isinstance(sources, (list, tuple)):
            unread.append("enabledSources is not a list")
            sources = ()
    except (OSError, ValueError, AttributeError, TypeError) as error:
        unread.append(type(error).__name__)
        sources = ()
    for source in sources:
        if not isinstance(source, dict) or source.get("kind") != "io_analog":
            continue
        diagnostics = source.get("diagnostics")
        stops = diagnostics.get("stops") if isinstance(diagnostics, dict) else None
        if (diagnostics is not None and not isinstance(diagnostics, dict)) or (
            stops is not None and not isinstance(stops, (list, tuple))
        ):
            unread.append("the analog source's diagnostics.stops is not a list")
            continue
        for stop in stops or ():
            try:
                address, offset = int(stop["boardAddress"]), float(stop["offsetSeconds"])
            except (KeyError, TypeError, ValueError):
                continue
            found[(address, round(offset, 6))] = str(stop.get("reason") or "unknown")
    if unread:
        warnings.append(
            f"streams/stream_manifest.json could not be read ({'; '.join(dict.fromkeys(unread))}), so the "
            "analog stops it holds are not known")
    device = context.path("streams/device.csv")
    if device.is_file():
        with device.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if {"kind", "offset_seconds", "payload_json"} <= set(reader.fieldnames or ()):
                for row in reader:
                    if row["kind"] != "IO_ANALOG_STOPPED":
                        continue
                    try:
                        payload = json.loads(row["payload_json"])
                        address, offset = int(payload["board_address"]), float(row["offset_seconds"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    found.setdefault((address, round(offset, 6)), str(payload.get("reason") or "unknown"))
    return [(address, offset, reason) for (address, offset), reason in sorted(found.items())]


def _io_analog_checks(context, path, errors, warnings, observed):
    """io_analog.h5: its datasets agree, board time steps in whole blocks, and it ran to the end.

    Within a boot, consecutive blocks are 2000 us of board time apart. A step that is a
    larger whole number of blocks is blocks missing, a warning. One that is not a whole
    number, or does not advance, is a clock or a decode that cannot be trusted, a failure.
    A stream whose last block is more than a second before the session ended, with no
    stop recorded for its board at or after that block, ended without anyone knowing.
    """
    import h5py
    import numpy

    window = _io_session_window(context)
    stops = _io_recorded_stops(context, warnings)
    total_blocks = total_missing = 0
    with h5py.File(path, "r") as store:
        for board_name in sorted(store):
            board = store[board_name]
            if not isinstance(board, h5py.Group):
                continue
            address = int(board_name[6:]) if board_name[6:].isdigit() else None
            for instance_name in sorted(board):
                group = board[instance_name]
                name = f"{board_name}/{instance_name}"
                absent = [item for item in _IO_ANALOG_DATASETS if item not in group]
                if absent:
                    errors.append(f"{name}: lacks " + ", ".join(absent))
                    continue
                rows = int(group["samples"].shape[0])
                unequal = [item for item in _IO_ANALOG_DATASETS if group[item].shape[0] != rows]
                if unequal:
                    errors.append(f"{name}: " + ", ".join(unequal) + f" do not have the {rows} row(s) of samples")
                    continue
                total_blocks += rows
                missing = off_grid = stalled = 0
                first_off_grid = first_stalled = None
                last_event = None
                for start in range(0, rows, _IO_ANALOG_SLAB_ROWS):
                    end = min(rows, start + _IO_ANALOG_SLAB_ROWS)
                    event = group["event_perf_time"][start:end]
                    last_event = float(event.max()) if last_event is None else max(last_event, float(event.max()))
                    # One row early, so that the step on the edge between two slabs is looked at.
                    begin = max(0, start - 1)
                    board_us = group["board_time_us"][begin:end]
                    boot = group["board_boot_id"][begin:end]
                    known = (board_us >= 0) & (boot >= 0)
                    step = numpy.diff(board_us)
                    comparable = known[1:] & known[:-1] & (boot[1:] == boot[:-1])
                    on_grid = step % _IO_ANALOG_BLOCK_US == 0
                    for found, kind in (
                        (numpy.flatnonzero(comparable & (step <= 0)), "stalled"),
                        (numpy.flatnonzero(comparable & (step > 0) & ~on_grid), "off_grid"),
                    ):
                        if not found.size:
                            continue
                        first = (begin + int(found[0]) + 1, int(step[found[0]]))
                        if kind == "stalled":
                            stalled += int(found.size)
                            first_stalled = first_stalled or first
                        else:
                            off_grid += int(found.size)
                            first_off_grid = first_off_grid or first
                    skipped = step[comparable & (step > _IO_ANALOG_BLOCK_US) & on_grid]
                    missing += int((skipped // _IO_ANALOG_BLOCK_US - 1).sum())
                total_missing += missing
                if stalled:
                    errors.append(
                        f"{name}: board time does not advance at {stalled} block(s) "
                        f"(first: a step of {first_stalled[1]} us before block {first_stalled[0]})"
                    )
                if off_grid:
                    errors.append(
                        f"{name}: {off_grid} step(s) of board time are off the {_IO_ANALOG_BLOCK_US} us grid "
                        f"(first: {first_off_grid[1]} us before block {first_off_grid[0]})"
                    )
                if missing:
                    warnings.append(f"{name}: {missing} missing block(s) in board time")
                if window is not None and rows:
                    start_perf, end_perf = window
                    early = end_perf - last_event
                    last_offset = last_event - start_perf
                    explained = any(
                        stop_address == address and offset + _IO_STOP_ALIGNMENT_SECONDS >= last_offset
                        for stop_address, offset, _ in stops
                    )
                    if early > _IO_ANALOG_END_SLACK_SECONDS and not explained:
                        errors.append(
                            f"{name}: the stream ended {early:.3f} s before the session did, "
                            "with no stop recorded"
                        )
    observed["analog_blocks"] = total_blocks
    observed["gap_blocks"] = total_missing
    observed["stops"] = len(stops)
    if stops:
        warnings.append(
            f"{len(stops)} analog stop(s) recorded: " + ", ".join(
                f"board {address} at {offset:+.3f} s ({reason})" for address, offset, reason in stops
            )
        )


def _trial_rule(context):
    path = context.path("streams/trials.jsonl")
    if not path.is_file():
        return _result("trials.lifecycle", "not_applicable", "No pellet attempts were recorded")
    errors, identities = [], set()
    records = []
    terminal_outcomes = {
        "success", "failure", "pellet_missing", "no_reach", "unscored",
        "hardware_error", "incomplete", "aborted",
    }
    # Attempts left without a score; their recorded data is intact, so they warn.
    unscored_outcomes = {"incomplete", "aborted"}
    unscored = {}
    with path.open("r", encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(record)
            identity = (
                record.get("trial_id"), record.get("attempt_id"), record.get("operation_id")
            )
            if identity in identities:
                errors.append(f"row {index}: duplicate attempt identity")
            identities.add(identity)
            if not record.get("operation_id"):
                errors.append(f"row {index}: operation identity is empty")
            expected_label = (
                f"unindexed.{record.get('attempt_id')}"
                if record.get("trial_id") is None
                else f"{record.get('trial_id')}.{record.get('attempt_id')}"
            )
            if record.get("attempt_label") != expected_label:
                errors.append(f"row {index}: attempt label is inconsistent")
            send = _record_float(record, "send_perf_time", errors, index)
            ack = _record_float(record, "send_ack_perf_time", errors, index, optional=True)
            finalized = _record_float(
                record, "finalized_perf_time", errors, index, optional=True,
            )
            if ack is not None and send is not None and ack < send:
                errors.append(f"row {index}: acknowledgement precedes SEND")
            if finalized is not None and ack is not None and finalized < ack:
                errors.append(f"row {index}: finalization precedes acknowledgement")
            if record.get("outcome") not in terminal_outcomes:
                errors.append(f"row {index}: nonterminal outcome {record.get('outcome')!r}")
            if record.get("outcome") in unscored_outcomes:
                reason = record.get("error") or "no reason recorded"
                unscored.setdefault((record.get("outcome"), reason), []).append(
                    str(record.get("attempt_label"))
                )
            if finalized is None:
                errors.append(f"row {index}: finalized time is missing")
            if int(record.get("reach_count", 0)) < 0:
                errors.append(f"row {index}: negative reach count")
            if int(record.get("success_count", 0)) > int(record.get("reach_count", 0)):
                errors.append(f"row {index}: successes exceed reaches")
    summary_path = context.path("streams/trial_summary.json")
    if summary_path.is_file():
        summary = context.json("streams/trial_summary.json")
        if int(summary.get("physical_attempts", -1)) != len(records):
            errors.append("trial summary physical_attempts differs from trials.jsonl")
        incomplete = sum(item.get("outcome") in unscored_outcomes for item in records)
        if int(summary.get("incomplete_attempts", incomplete)) != incomplete:
            errors.append(
                f"trial summary incomplete_attempts={summary.get('incomplete_attempts')}; "
                f"recomputed={incomplete}"
            )
        recomputed = {
            "physical_attempts": len(records),
            "hardware_errors": sum(
                item.get("outcome") == "hardware_error" for item in records
            ),
            "pending_analysis_attempts": sum(
                item.get("outcome") == "pending_analysis" for item in records
            ),
            # PelletTrialLedger.count(PRESENTED): logical trials with an
            # acknowledged attempt that did not end in a hardware error, so a
            # retried trial counts once.
            "pellets_presented": len({
                item.get("trial_id") for item in records
                if item.get("trial_id") is not None
                and item.get("send_ack_perf_time") is not None
                and item.get("outcome") != "hardware_error"
            }),
            "reaches": sum(int(item.get("reach_count", 0)) for item in records),
            "successful_reaches": sum(
                int(item.get("success_count", 0)) for item in records
            ),
            "pellets_consumed": sum(
                int(item.get("consumption_count", 0)) for item in records
            ),
        }
        for key, value in recomputed.items():
            if int(summary.get(key, -1)) != value:
                errors.append(f"trial summary {key}={summary.get(key)}; recomputed={value}")
    warnings = [
        f"{outcome} {'attempt' if len(labels) == 1 else 'attempts'} "
        f"{', '.join(labels)}: {reason}"
        for (outcome, reason), labels in unscored.items()
    ]
    status = "fail" if errors else ("warning" if warnings else "pass")
    return _result(
        "trials.lifecycle", status,
        "; ".join(errors or warnings) if (errors or warnings)
        else "Pellet-attempt identities and summary are complete",
    )
_trial_rule.RULE_ID = "trials.lifecycle"
_trial_rule.MINIMUM = ValidationProfile.FAST


def _record_float(record, field, errors, row_index, *, optional=False):
    value = record.get(field)
    if value is None and optional:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        errors.append(f"row {row_index}: invalid {field}")
        return None
    if not math.isfinite(value):
        errors.append(f"row {row_index}: nonfinite {field}")
        return None
    return value


def _protocol_action_rule(context):
    path = context.path("streams/trials.jsonl")
    if not path.is_file():
        return _result("trials.protocol", "not_applicable", "No pellet attempts were recorded")
    errors, checked = [], 0
    laser_events = {}
    laser_path = context.path("streams/laser.csv")
    if laser_path.is_file():
        with laser_path.open("r", encoding="utf-8", newline="") as laser_stream:
            for laser_row in csv.DictReader(laser_stream):
                operation_id = laser_row.get("operation_id")
                # A manual Run Pulse is never a trial's laser evidence.
                if operation_id and not _is_manual_pulse(operation_id):
                    laser_events.setdefault(operation_id, set()).add(
                        laser_row.get("event")
                    )
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            protocol = record.get("protocol_context") or {}
            selected_protocol = protocol.get("protocol_id")
            operation = record.get("protocol_operation")
            if not selected_protocol:
                continue
            checked += 1
            if not operation:
                errors.append(f"row {line_number}: selected protocol lacks action evidence")
                continue
            recipe = operation.get("recipe") or {}
            requested = recipe.get("requested_row") or {}
            if str(recipe.get("protocol_id")) != str(selected_protocol):
                errors.append(f"row {line_number}: protocol identity differs")
            if recipe.get("logical_trial_id") != record.get("trial_id"):
                errors.append(f"row {line_number}: recipe trial identity differs")
            if recipe.get("attempt_id") != record.get("attempt_id"):
                errors.append(f"row {line_number}: recipe attempt identity differs")
            if requested.get("trial_id") != record.get("trial_id"):
                errors.append(f"row {line_number}: frozen row identity differs")
            snapshotted = protocol.get("compiled_recipe") or {}
            if snapshotted and snapshotted != recipe:
                errors.append(f"row {line_number}: compiled recipe snapshot differs")
            if operation.get("state") not in {"completed", "failed", "cancelled"}:
                errors.append(f"row {line_number}: protocol operation is not terminal")
            observations = operation.get("observations") or ()
            times = [item.get("perf_time") for item in observations]
            try:
                if any(not math.isfinite(float(item)) for item in times):
                    raise ValueError
                if any(float(b) < float(a) for a, b in zip(times, times[1:])):
                    errors.append(f"row {line_number}: action observations moved backward")
            except (TypeError, ValueError):
                errors.append(f"row {line_number}: invalid action observation time")
            for field in (
                "resolved_dcs_target", "resolved_motor_target", "position_evidence",
                "stimulus_selected", "stimulus_seed", "stimulus_draw",
            ):
                if field not in recipe:
                    errors.append(f"row {line_number}: recipe lacks {field}")
            position = recipe.get("position_evidence") or {}
            if requested.get("position_mode") == "reach_derived_automatic":
                policy = position.get("automatic_policy") or {}
                recommendation = position.get("automatic_recommendation")
                policy_id = requested.get("automatic_shift_policy_id")
                if policy.get("policy_id") != policy_id:
                    errors.append(
                        f"row {line_number}: automatic shift policy snapshot differs"
                    )
                for field in (
                    "revision", "eligible_outcomes", "reduction_method",
                    "target_reach_offset_dcs", "deadbands_mm",
                    "maximum_update_mm", "maximum_absolute_mm",
                    "apply_automatically",
                ):
                    if field not in policy:
                        errors.append(
                            f"row {line_number}: automatic policy lacks {field}"
                        )
                status = position.get("automatic_status")
                if status == "applied":
                    if not recommendation or not recommendation.get(
                        "apply_automatically"
                    ):
                        errors.append(
                            f"row {line_number}: applied automatic target lacks an "
                            "applicable recommendation"
                        )
                    elif list(recipe.get("resolved_dcs_target") or ()) != list(
                        recommendation.get("resolved_target_dcs") or ()
                    ):
                        errors.append(
                            f"row {line_number}: applied automatic target differs "
                            "from its recommendation"
                        )
                elif status == "recommendation_only":
                    if not recommendation or recommendation.get(
                        "apply_automatically", True
                    ):
                        errors.append(
                            f"row {line_number}: recommend-only evidence is inconsistent"
                        )
                elif status != "insufficient_history":
                    errors.append(
                        f"row {line_number}: unknown automatic status {status!r}"
                    )
            laser_profile = recipe.get("laser_profile")
            if laser_profile is not None:
                laser_action = (operation.get("actions") or {}).get("laser")
                if not laser_action:
                    errors.append(
                        f"row {line_number}: laser recipe lacks operation result"
                    )
                    continue
                laser_state = laser_action.get("state")
                if (
                    operation.get("state") == "completed"
                    and laser_state != "completed"
                ):
                    errors.append(
                        f"row {line_number}: completed trial has laser state "
                        f"{laser_state!r}"
                    )
                laser_operation_id = laser_action.get("operation_id")
                observed_events = laser_events.get(laser_operation_id, set())
                if "prepared" not in observed_events:
                    errors.append(
                        f"row {line_number}: laser prepared event is absent"
                    )
                if not observed_events.intersection(
                    {"completed", "failed", "cancelled"}
                ):
                    errors.append(
                        f"row {line_number}: laser terminal event is absent"
                    )
    if not checked:
        return _result("trials.protocol", "not_applicable", "Session used No protocol mode")
    return _result(
        "trials.protocol", "fail" if errors else "pass",
        "; ".join(errors[:20]) if errors
        else "Frozen protocol recipes and action lifecycles are complete",
        observed=checked, paths=(path.as_posix(),),
    )
_protocol_action_rule.RULE_ID = "trials.protocol"
_protocol_action_rule.MINIMUM = ValidationProfile.FAST
