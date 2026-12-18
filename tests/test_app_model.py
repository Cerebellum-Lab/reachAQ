import dataclasses
import math
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from reachaq.core import (
    CameraId,
    EventManager,
    NidaqSignalChannelConfiguration,
    NidaqSignalStreamConfiguration,
    SystemStatusMessageKind,
    SystemCommandKind,
)
from reachaq.core.interfaces import RecordingEndingReason
from reachaq.core.capture import CaptureProcessStatus
from reachaq.behavior.behavior_algorithm import BehaviorAlgoStatus
from reachaq.behavior.pellet_trial import (
    HardwareErrorKind,
    PelletTrialLedger,
    TrialOutcome,
)
from reachaq.device import CanFailure, CanFailureKind, Tone, Target
from reachaq.inference import InferenceStatus
from reachaq.app.model.app_model import (
    app_status_to_api_app_mode,
    app_status_to_behavior_algo_status,
    protocol_state_to_api_training_mode,
)
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
from reachaq.app.model.session_boundary import SessionBoundary
from reachaq.app.model.stimulus_profile_repository import (
    PROFILE_SCHEMA_VERSION,
)
from reachaq.app.model.inference_model import InferenceModel
from reachaq.app.model.intertrial_analysis import (
    IntertrialAnalysisRequest,
    IntertrialAnalysisResult,
    PelletMisplacement,
    PelletPresence,
    PelletStateEvidence,
    ReachTrajectory,
)
from reachaq.app.model.live_tracking_buffer import (
    LiveTrackingSample,
    TrackingWindow,
)
from reachaq.app.model.session_stop_policy import (
    SessionStopConfiguration,
    SessionStopDecision,
    SessionStopPolicy,
    SessionStopReason,
)
from reachaq.app.model.session_validation_controller import SessionValidationState
from reachaq.app.model.subsystem_status import (
    SubsystemId,
    SubsystemState,
)
from reachaq.app.model.trial_protocol_repository import (
    TrialProtocolRepository,
)
from reachaq.app.model.trial_protocol_schedule import (
    ProtocolPatch,
    TrialProtocolDocument,
)

from reachaq.core.api import ApiApplicationMode, ApiTrainingMode

import top_fixtures


class TestStatus:

    @pytest.mark.parametrize("app_model_status", list(AppModelStatus))
    def test_it_can_translate_to_api_app_mode(self, app_model_status: AppModelStatus) -> None:
        api_app_mode = app_status_to_api_app_mode(app_model_status)
        assert isinstance(api_app_mode, ApiApplicationMode)

    @pytest.mark.parametrize("app_model_status", list(AppModelStatus))
    def test_it_can_translate_to_behavior_status(self, app_model_status: AppModelStatus):
        algo_status = app_status_to_behavior_algo_status(app_model_status)
        if app_model_status in {AppModelStatus.CALIBRATION_3D, AppModelStatus.CALIBRATION_DCS}:
            assert algo_status is None
        else:
            assert isinstance(algo_status, BehaviorAlgoStatus)
            expected = (
                BehaviorAlgoStatus.RUNNING
                if app_model_status is AppModelStatus.RUNNING
                else BehaviorAlgoStatus.IDLE
            )
            assert algo_status is expected


@pytest.mark.parametrize(
    ("has_plan", "automatic", "expected"),
    (
        (False, False, ApiTrainingMode.MANUAL),
        (False, True, ApiTrainingMode.MANUAL),
        (True, False, ApiTrainingMode.MANUAL_WITH_PROTOCOL),
        (True, True, ApiTrainingMode.AUTOMATIC),
    ),
)
def test_api_training_mode_is_derived_from_protocol_state(
    has_plan,
    automatic,
    expected,
):
    plan = SimpleNamespace() if has_plan else None
    assert protocol_state_to_api_training_mode(
        plan,
        automatic_advance=automatic,
    ) is expected


def test_public_status_has_no_retired_alarm_tunnel_or_magnet_fields(app_model):
    status = app_model._make_api_system_status_payload()
    payload = dataclasses.asdict(status)

    assert payload["schema_version"] == 1
    assert "alarms" not in payload
    assert "tunnel_device" not in payload
    assert "magnet" not in json.dumps(payload).lower()
    assert payload["recording_state"] == "ready"
    assert set(payload["session_counts"]) == {
        "reaches", "presented", "success", "consumed"
    }


def test_automatic_protocol_advance_updates_live_runner(app_model):
    app_model.set_automatic_protocol_advance_enabled(True)

    session_control = app_model.behavior.algorithm.active_config.session_control
    assert session_control.automatic_protocol_advance_enabled is True
    assert app_model._protocol_runner.automatic_advance is True


def test_ordered_protocol_selection_is_separate_from_training_plan(
    app_model,
    tmp_path,
):
    app_model._trial_protocol_repository = TrialProtocolRepository(
        tmp_path / "trial_protocols"
    )
    document = TrialProtocolDocument(
        protocol_id="ordered-a",
        name="Ordered A",
        trial_count=3,
        defaults=ProtocolPatch.from_mapping({"enabled": True}),
    )

    saved = app_model.save_ordered_protocol(document)

    assert app_model.selected_ordered_protocol == saved
    assert app_model.trial_protocol_state["selected_protocol"] == {
        "protocol_id": "ordered-a",
        "name": "Ordered A",
        "revision": 1,
    }
    assert len(app_model.trial_protocol_rows) == 3
    context = app_model._current_trial_protocol_context(1)
    assert context["protocol_id"] == "ordered-a"
    assert context["protocol_revision"] == 1
    assert "training_plan_id" in context


def test_future_ordered_row_edit_persists_new_revision(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    saved = app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="ordered-edit",
        name="Ordered Edit",
        trial_count=2,
        defaults=ProtocolPatch.from_mapping({
            "enabled": True,
            "position_mode": "fixed_manual",
        }),
    ))

    assert app_model.update_trial_protocol_row(2, "shift_y_mm", "1.5")

    updated = app_model.selected_ordered_protocol
    assert updated.revision == saved.revision + 1
    assert updated.resolve()[1].row.shift_y_mm == 1.5
    reloaded = TrialProtocolRepository(tmp_path)
    reloaded.reload()
    assert reloaded.get("ordered-edit").revision == updated.revision


def test_no_protocol_mode_has_safe_disabled_rows(app_model):
    app_model._select_ordered_protocol_internal(None, persist_animal=False)

    assert app_model.selected_ordered_protocol is None
    assert all(not row["enabled"] for row in app_model.trial_protocol_rows)
    assert not app_model.update_trial_protocol_row(1, "enabled", True)


def test_ordered_protocol_authoring_scopes_resolve_and_persist(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="scoped",
        name="Scoped",
        trial_count=5,
        defaults=ProtocolPatch.from_mapping({"enabled": True}),
    ))

    app_model.apply_ordered_protocol_values(
        range(1, 6),
        {"position_lane": "left"},
        scope_kind="protocol",
    )
    app_model.apply_ordered_protocol_values(
        (2, 3, 4),
        {"cover_policy": "reveal"},
        scope_kind="epoch",
        scope_name="training",
    )
    app_model.apply_ordered_protocol_values(
        (3, 4),
        {"tone_profile_id": "cue", "tone_phase": "before_send"},
        scope_kind="block",
        scope_name="cued",
        parent_epoch="training",
    )
    result = app_model.apply_ordered_protocol_values(
        (1, 4),
        {"position_lane": "right"},
        scope_kind="bulk",
        scope_name="selected-right",
    )
    app_model.apply_ordered_protocol_values(
        (4,),
        {"position_lane": "center"},
    )

    assert result["changed_trial_ids"] == (1, 4)
    rows = app_model.selected_ordered_protocol.resolve()
    assert rows[0].row.position_lane.value == "right"
    assert rows[1].row.cover_policy.value == "reveal"
    assert rows[2].row.tone_profile_id == "cue"
    assert rows[3].row.position_lane.value == "center"
    assert dict(rows[3].sources)["position_lane"] == "trial:4"
    reloaded = TrialProtocolRepository(tmp_path)
    reloaded.reload()
    assert reloaded.get("scoped").to_record() == (
        app_model.selected_ordered_protocol.to_record()
    )


def test_ordered_protocol_bulk_edit_skips_active_trial(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="locking",
        name="Locking",
        trial_count=3,
        defaults=ProtocolPatch.from_mapping({"enabled": True}),
    ))
    ledger = PelletTrialLedger("session-lock")
    ledger.begin_send(1.0, 2.0, operation_id="active")
    app_model._trial_ledger = ledger

    result = app_model.apply_ordered_protocol_values(
        (1, 2, 3),
        {"position_lane": "right"},
        scope_kind="bulk",
        scope_name="future-right",
    )

    assert result["changed_trial_ids"] == (2, 3)
    assert result["skipped_trial_ids"] == (1,)
    rows = app_model.selected_ordered_protocol.resolve()
    assert rows[0].row.position_lane.value == "center"
    assert rows[1].row.position_lane.value == "right"


def test_ordered_protocol_library_operations(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path / "lib")
    created = app_model.create_ordered_protocol("source", "Source", trial_count=2)
    copied = app_model.duplicate_ordered_protocol(
        created.protocol_id,
        protocol_id="copy",
        name="Copy",
    )
    renamed = app_model.rename_ordered_protocol(
        copied.protocol_id,
        protocol_id="renamed",
        name="Renamed",
    )
    exported = app_model.export_ordered_protocol(
        renamed.protocol_id,
        tmp_path / "renamed-export.json",
    )

    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path / "other")
    imported = app_model.import_ordered_protocol(exported)

    assert imported.protocol_id == "renamed"
    assert app_model.selected_ordered_protocol.protocol_id == "renamed"
    assert app_model.reload_ordered_protocols()


def test_ordered_protocol_row_patterns_publish_one_revision(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    first = app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="pattern",
        name="Pattern",
        trial_count=4,
        defaults=ProtocolPatch.from_mapping({"enabled": True}),
    ))

    result = app_model.apply_ordered_protocol_row_patches({
        1: {"position_lane": "left"},
        2: {"position_lane": "right"},
        3: {"position_lane": "left"},
        4: {"position_lane": "right"},
    })

    assert result["revision"] == first.revision + 1
    assert [
        item.row.position_lane.value
        for item in app_model.selected_ordered_protocol.resolve()
    ] == ["left", "right", "left", "right"]


def test_ordered_protocol_trial_compiles_absolute_target(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="runtime",
        name="Runtime",
        trial_count=1,
        defaults=ProtocolPatch.from_mapping({
            "enabled": True,
            "position_mode": "fixed_manual",
            "shift_x_mm": 0.5,
        }),
    ))
    app_model._selected_animal = SimpleNamespace(
        pellet_x=1.0,
        pellet_y=2.0,
        pellet_z=3.0,
    )
    _previous, token = app_model._recording_session.begin_record("session001", {})
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    app_model._protocol_session_seed = 7
    _use_dcs(app_model)

    recipe = app_model._compile_protocol_trial(token, 1)

    assert recipe.logical_trial_id == 1
    assert recipe.resolved_dcs_target == (1.5, 2.0, 3.0)
    assert recipe.requested_row["enabled"] is True


def _use_dcs(app_model):
    """A DCS for the compile tests: with none, a manual shift or a plan offset (DCS values) is
    refused. Unit scale, no offsets: DCS targets convert by the axis flips only."""
    from reachaq.core import Offset3DTuple
    from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig

    zero = Offset3DTuple(0.0, 0.0, 0.0)
    app_model.behavior.algorithm.diamond_triangle_config = DiamondTriangleOffsetConfig(
        used_position=zero, measured_offset=zero, diamond_coord=zero, raw_diamond_coord=zero,
        version=DiamondTriangleOffsetConfig.current_config_version)


def test_protocol_automatic_shift_updates_future_absolute_target(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="automatic",
        name="Automatic",
        trial_count=2,
        defaults=ProtocolPatch.from_mapping({
            "enabled": True,
            "position_mode": "reach_derived_automatic",
            "automatic_window_size": 1,
        }),
    ))
    app_model._selected_animal = SimpleNamespace(
        pellet_x=10.0,
        pellet_y=20.0,
        pellet_z=30.0,
        target_y_limit=None,
    )
    row = app_model._trial_protocol_schedule.row(1)
    finalized = SimpleNamespace(
        trial_id=1,
        attempt_label="1.1",
        protocol_context={"trial_row": row.to_record()},
    )
    result = SimpleNamespace(reaches=(ReachTrajectory(
        start_perf=1.0,
        closest_perf=1.1,
        end_perf=1.2,
        closest_offset=(2.5, -3.0, 1.0),
        consumed=False,
    ),))

    assert app_model._update_protocol_automatic_shift(result, finalized)
    controller = app_model._automatic_shift_controller(row)
    assert controller.latest.recommended_shift_dcs == (1.0, 0.0, 0.0)
    assert controller.accepted_target == (11.0, 20.0, 30.0)


def test_protocol_automatic_shift_keeps_each_lane_to_its_own_target(app_model, tmp_path):
    # B5-03: one controller served every lane, so a right-lane row was
    # compiled at the left lane's target.
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="automatic",
        name="Automatic",
        trial_count=2,
        defaults=ProtocolPatch.from_mapping({
            "enabled": True,
            "position_mode": "reach_derived_automatic",
            "automatic_window_size": 1,
        }),
    ))
    app_model._selected_animal = SimpleNamespace(
        pellet_x=0.0, pellet_y=0.0, pellet_z=0.0, target_y_limit=None,
    )
    delivery = app_model.behavior.algorithm.active_config.pellet_delivery
    delivery.lane_left_offset_dcs = (-4.0, 0.0, 0.0)
    delivery.lane_right_offset_dcs = (4.0, 0.0, 0.0)
    left = app_model._trial_protocol_schedule.row(1).from_record({
        **app_model._trial_protocol_schedule.row(1).to_record(),
        "position_lane": "left",
    })
    right = app_model._trial_protocol_schedule.row(2).from_record({
        **app_model._trial_protocol_schedule.row(2).to_record(),
        "position_lane": "right",
    })
    on_target = SimpleNamespace(reaches=(ReachTrajectory(
        start_perf=1.0, closest_perf=1.1, end_perf=1.2,
        closest_offset=(1.5, -3.0, 1.0), consumed=False,
    ),))

    assert app_model._update_protocol_automatic_shift(on_target, SimpleNamespace(
        trial_id=1, attempt_label="1.1",
        protocol_context={"trial_row": left.to_record()},
    ))

    assert app_model._automatic_shift_controller(left).accepted_target == (
        -4.0, 0.0, 0.0)
    assert app_model._automatic_shift_controller(right).latest is None


def test_protocol_automatic_shift_reads_the_target_the_trial_ran_at(app_model, tmp_path):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="automatic",
        name="Automatic",
        trial_count=2,
        defaults=ProtocolPatch.from_mapping({
            "enabled": True,
            "position_mode": "reach_derived_automatic",
            "automatic_window_size": 1,
        }),
    ))
    app_model._selected_animal = SimpleNamespace(
        pellet_x=10.0, pellet_y=20.0, pellet_z=30.0, target_y_limit=None,
    )
    row = app_model._trial_protocol_schedule.row(1)
    finalized = SimpleNamespace(
        trial_id=1,
        attempt_label="1.1",
        protocol_context={
            "trial_row": row.to_record(),
            "compiled_recipe": {"resolved_dcs_target": [11.0, 20.0, 30.0]},
        },
    )
    result = SimpleNamespace(reaches=(ReachTrajectory(
        start_perf=1.0, closest_perf=1.1, end_perf=1.2,
        closest_offset=(1.5, -3.0, 1.0), consumed=False,
    ),))

    assert app_model._update_protocol_automatic_shift(result, finalized)
    controller = app_model._automatic_shift_controller(row)
    # The hand was on target relative to the pellet at x = 11.
    assert controller.accepted_target == (11.0, 20.0, 30.0)


def test_scored_trial_limit_is_available_with_live_intertrial_scoring(app_model):
    control = app_model.behavior.algorithm.active_config.session_control
    control.trial_limit = 5
    control.trial_count_basis = "scored"
    control.intertrial_analysis_enabled = True

    assert not any("Scored trials" in blocker for blocker in app_model.recording_blockers)


def test_intertrial_analysis_requires_live_inference_before_record(app_model):
    control = app_model.behavior.algorithm.active_config.session_control
    control.intertrial_analysis_enabled = True
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=False)
    try:
        assert any(
            "Live intertrial analysis requires live inference" in blocker
            for blocker in app_model.recording_blockers
        )

        control.intertrial_analysis_enabled = False
        assert not any(
            "Live intertrial analysis requires live inference" in blocker
            for blocker in app_model.recording_blockers
        )
    finally:
        app_model._inference = previous_inference


def test_it_drain_record_stop_sema_on_session_recording_start(app_model):
    app_model._cams_record_start_perf.value = 123.0
    app_model._record_stop_sema.release()
    app_model._record_stop_sema.release()
    app_model.behavior.algorithm.start_session(reason="manual")
    assert app_model._record_stop_sema.acquire(block=False) is False, "cannot acquire after: it should be back to 0"
    assert math.isnan(app_model._cams_record_start_perf.value)


def test_preallocated_session_id_is_not_changed_by_behavior_start(app_model):
    algorithm = app_model.behavior.algorithm
    project = app_model.project
    project.calculate_next_session_index()
    reserved_session_id = project.short_id

    assert algorithm.start_session(
        reason="preallocated-test",
        allocate_project_session=False,
    )

    assert project.short_id == reserved_session_id


def test_record_commands_are_serialized_before_session_allocation(app_model):
    entered_first = threading.Event()
    release_first = threading.Event()
    entered_second = threading.Event()
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0
    calls = 0

    def start_locked():
        nonlocal active, maximum_active, calls
        with state_lock:
            calls += 1
            call_number = calls
            active += 1
            maximum_active = max(maximum_active, active)
        if call_number == 1:
            entered_first.set()
            assert release_first.wait(1)
        else:
            entered_second.set()
        with state_lock:
            active -= 1
        return True

    app_model._start_recording_locked = start_locked
    first = threading.Thread(target=app_model.start_recording)
    second = threading.Thread(target=app_model.start_recording)
    first.start()
    assert entered_first.wait(1)
    second.start()
    assert not entered_second.wait(0.05)
    release_first.set()
    first.join(1)
    second.join(1)

    assert not first.is_alive()
    assert not second.is_alive()
    assert entered_second.is_set()
    assert maximum_active == 1


def test_recording_camera_set_includes_all_recordable_reach_cameras(app_model):
    for camera in app_model.reach_cameras:
        camera.is_enabled = True
        camera.is_recording_enabled = True
    assert app_model._get_recording_cams() == app_model._ordered_reach_cameras(
        enabled_only=True,
    )


def test_recording_requires_a_selected_subject(app_model):
    app_model._acquisition.started = True
    app_model._status = AppModelStatus.RUNNING

    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.start_recording() is False

    on_error.assert_called_once_with(
        "Recording unavailable",
        "Scan an RFID tag or select a subject before recording.",
    )


def test_configuration_mutators_reject_active_session(app_model):
    app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)
    try:
        with pytest.raises(RuntimeError, match="output location.*recording"):
            app_model.output_location = app_model.output_location
        with pytest.raises(RuntimeError, match="Loading configuration.*recording"):
            app_model.load_configuration()
        with pytest.raises(RuntimeError, match="DAQ port configuration.*recording"):
            app_model.update_daq_port_configuration(None, None)
        with pytest.raises(RuntimeError, match="intertrial analysis.*recording"):
            app_model.set_intertrial_analysis_enabled(False)
        with pytest.raises(RuntimeError, match="protocol advancement.*recording"):
            app_model.set_automatic_protocol_advance_enabled(False)
        with pytest.raises(RuntimeError, match="session configuration.*recording"):
            app_model.update_session_control_option("trial_limit", 5)
        changed = []
        with pytest.raises(RuntimeError, match="pellet behavior.*recording"):
            app_model.update_behavior_configuration(
                "Changing pellet behavior",
                lambda _algorithm: changed.append(True),
            )
        assert changed == []
        with pytest.raises(RuntimeError, match="live inference.*recording"):
            app_model.set_live_inference_enabled(True)
        with pytest.raises(RuntimeError, match="inference model.*recording"):
            app_model.set_inference_model_location("other-model")
        with pytest.raises(RuntimeError, match="preference serial_number.*recording"):
            app_model.update_user_preference("serial_number", "other-rig")
        with pytest.raises(RuntimeError, match="subject.*recording"):
            app_model.selected_animal = SimpleNamespace(id="other-subject")
        with pytest.raises(RuntimeError, match="selected protocol.*recording"):
            app_model.set_training_plan(SimpleNamespace(plan_id="other-protocol"))
    finally:
        app_model._set_session_recording_status(SessionRecordingStatus.READY)


def _lock_held_elsewhere(lock) -> bool:
    """Whether another thread holds `lock`: this one cannot take it without waiting."""
    taken = []

    def try_it():
        taken.append(lock.acquire(blocking=False))
        if taken[0]:
            lock.release()

    thread = threading.Thread(target=try_it)
    thread.start()
    thread.join()
    return not taken[0]


def _record_set_active(app_model, monkeypatch):
    import importlib

    module = importlib.import_module("reachaq.app.model.app_model")
    calls = []

    def set_active(root, calibration_id, *, by):
        calls.append(("set_active", calibration_id, by,
                      _lock_held_elsewhere(app_model._session_lifecycle_command_lock)))

    def reload_calib(calib_dir):
        calls.append(("reload", calib_dir, _lock_held_elsewhere(app_model._session_lifecycle_command_lock)))

    monkeypatch.setattr(module, "set_active", set_active)
    monkeypatch.setattr(app_model, "reload_calib", reload_calib)
    return calls


def test_set_active_refused_while_recording(app_model, monkeypatch):
    calls = _record_set_active(app_model, monkeypatch)
    for status in (SessionRecordingStatus.RECORDING,):
        app_model._set_session_recording_status(status)
        try:
            assert app_model.set_active_calibration("a" * 32) == f"set active is not possible while {status.value}"
        finally:
            app_model._set_session_recording_status(SessionRecordingStatus.READY)
    assert calls == []


def test_set_active_refused_during_dcs(app_model, monkeypatch):
    calls = _record_set_active(app_model, monkeypatch)
    previous = app_model._status
    try:
        app_model._status = AppModelStatus.CALIBRATION_DCS
        assert (app_model.set_active_calibration("a" * 32)
                == "set active is not possible while the coordinate system is calibrated")
        app_model._status = AppModelStatus.CALIBRATION_3D
        assert app_model.set_active_calibration("a" * 32) == "set active is not possible while a 3D calibration runs"
    finally:
        app_model._status = previous
    assert calls == []


def test_set_active_reloads_under_the_lock(app_model, monkeypatch):
    calls = _record_set_active(app_model, monkeypatch)

    assert app_model.set_active_calibration("a" * 32, by="ben") is None

    # Written, then reloaded, both while the session lock is held: no Record can start between.
    assert calls == [("set_active", "a" * 32, "ben", True), ("reload", None, True)]
    assert not _lock_held_elsewhere(app_model._session_lifecycle_command_lock)


def test_set_active_errors_are_refusals(app_model, monkeypatch):
    import importlib

    from reachaq.inference.multires_calibration.store import CalibrationResolutionError

    module = importlib.import_module("reachaq.app.model.app_model")

    def missing(root, calibration_id, *, by):
        raise CalibrationResolutionError(f"the calibration library {root} has no calibration {calibration_id}")

    monkeypatch.setattr(module, "set_active", missing)
    refusal = app_model.set_active_calibration("a" * 32)
    assert refusal.startswith("aaaaaaaa was not set active: the calibration library ")

    def unloadable(calib_dir):
        raise ValueError("bad preset")

    monkeypatch.setattr(module, "set_active", lambda root, calibration_id, *, by: None)
    monkeypatch.setattr(app_model, "reload_calib", unloadable)
    assert app_model.set_active_calibration("a" * 32) == (
        "Set active, but it could not be loaded: bad preset. Restart the app.")


def test_disabling_analysis_changes_scored_counting_to_completed(app_model):
    control = app_model.behavior.algorithm.active_config.session_control
    control.intertrial_analysis_enabled = True
    control.trial_count_basis = "scored"

    app_model.set_intertrial_analysis_enabled(False)

    assert control.trial_count_basis == "completed"


def test_animal_metadata_refresh_is_a_temporary_recording_blocker(app_model):
    with app_model._animal_metadata_refresh_lock:
        app_model._animal_metadata_refresh_busy = True

    assert "Animal metadata refresh is still running" in (
        app_model.recording_blockers
    )


def test_writer_finalization_waits_for_all_reach_cameras_and_pose(app_model):
    for camera in app_model.reach_cameras:
        camera.is_enabled = True
        camera.is_recording_enabled = True
    recording_cameras = app_model._get_recording_cams()

    class InferenceWithPoseWriterAck:
        def __init__(self):
            self.waited_for = []

        def wait_session_pose_closed(self, project, *, timeout):
            self.waited_for.append((project.short_id, timeout))
            return True

    inference = InferenceWithPoseWriterAck()
    previous_inference = app_model._inference
    app_model._inference = inference
    app_model._abort_had_recording_started = True
    reservation = app_model._recording_session.begin_record(
        app_model.project.short_id,
        {},
    )
    assert reservation is not None
    _, token = reservation
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    camera_closures = {}
    try:
        with mock.patch.object(
            app_model,
            "_merge_camera_timestamp_files",
        ) as merge, mock.patch.object(
            app_model,
            "_complete_stopped_recording",
        ) as complete:
            for camera in recording_cameras[:-1]:
                app_model._handle_proc_msg(
                    (
                        SystemStatusMessageKind.CAMERA_RECORDING_CLOSED_FINISHED,
                        (
                            camera.camera_index,
                            10,
                            app_model.project,
                            token.generation,
                        ),
                    ),
                    cams_closed_finished=camera_closures,
                )
                complete.assert_not_called()

            camera = recording_cameras[-1]
            app_model._handle_proc_msg(
                (
                    SystemStatusMessageKind.CAMERA_RECORDING_CLOSED_FINISHED,
                    (
                        camera.camera_index,
                        10,
                        app_model.project,
                        token.generation,
                    ),
                ),
                cams_closed_finished=camera_closures,
            )

        merge.assert_called_once_with(
            app_model.project,
            tuple(camera for camera in recording_cameras if camera in app_model.reach_cameras),
        )
        assert inference.waited_for == [(app_model.project.short_id, 10.0)]
        complete.assert_called_once_with(app_model.project, token=token)
    finally:
        app_model._inference = previous_inference


def test_startup_project_exists_before_periodic_status_is_published(app_model):
    assert app_model.project is not None
    assert EventManager.default().project is app_model.project


def test_default_output_path_uses_canonical_lowercase_directory():
    # Every test runs with the default moved under tmp; this is the value the
    # fixture replaced.
    assert top_fixtures.PRODUCTION_DEFAULT_OUTPUT_PATH == Path("~/Documents/rawdatalocal")


def test_session_manifest_includes_enabled_streams_independent_of_plot_selection(
    app_model,
):
    channels = (
        NidaqSignalChannelConfiguration(
            "barcode",
            "InputCard/port0/line1",
            kind="digital",
        ),
        NidaqSignalChannelConfiguration(
            "tone1",
            "InputCard/port0/line2",
            kind="digital",
        ),
        NidaqSignalChannelConfiguration(
            "laser_feedback",
            "InputCard/ai0",
        ),
    )
    app_model._nidaq_signal_monitor = SimpleNamespace(
        hardware_enabled=True,
        configuration=NidaqSignalStreamConfiguration(
            channels=channels,
            is_enabled=True,
            display_channels=(),
        ),
    )
    app_model._inference = SimpleNamespace(is_enabled=True)
    app_model._hardware = SimpleNamespace(requires_connection=True, io_module_enabled=False)
    app_model._laser = SimpleNamespace(
        configuration=SimpleNamespace(backend="nidaq"),
    )
    app_model._get_recording_cams = lambda: (
        SimpleNamespace(
            name="left",
            camera_source=SimpleNamespace(url="spinnaker://left"),
        ),
    )

    manifest = {
        source["id"]: source
        for source in app_model._build_session_source_manifest()
    }

    assert tuple(manifest) == (
        "camera.left",
        "pose",
        "nidaq.barcode",
        "nidaq.tone1",
        "nidaq.laser_feedback",
        "device",
        "laser_outputs",
        "session_logs",
        "trials",
    )
    assert manifest["nidaq.barcode"]["binding"] == "InputCard/port0/line1"
    assert manifest["nidaq.tone1"]["path"] == "streams/nidaq.h5"
    assert manifest["nidaq.laser_feedback"]["kind"] == "nidaq_analog"


def test_session_manifest_lists_the_io_module_streams_only_when_the_module_is_enabled(app_model):
    app_model._nidaq_signal_monitor = SimpleNamespace(hardware_enabled=False)
    app_model._inference = SimpleNamespace(is_enabled=False)
    app_model._laser = SimpleNamespace(configuration=SimpleNamespace(backend="disabled"))
    app_model._get_recording_cams = lambda: ()

    app_model._hardware = SimpleNamespace(requires_connection=True, io_module_enabled=True)
    enabled = app_model._build_session_source_manifest()
    app_model._hardware = SimpleNamespace(requires_connection=True, io_module_enabled=False)
    disabled = app_model._build_session_source_manifest()

    assert [source["id"] for source in enabled] == [
        "device", "io_module.digital", "io_module.analog", "session_logs", "trials"]
    assert [(source["id"], source["kind"], source["path"]) for source in enabled[1:3]] == [
        ("io_module.digital", "io_digital_events", "streams/io_digital.csv"),
        ("io_module.analog", "io_analog", "streams/io_analog.h5"),
    ]
    assert all(isinstance(source["runtimeState"], str) for source in enabled[1:3])
    assert [source["id"] for source in disabled] == ["device", "session_logs", "trials"]


def test_pellet_send_and_ack_create_session_trial_attempt(app_model):
    algorithm = app_model.behavior.algorithm
    assert algorithm.start_session(reason="trial-ledger-test")
    assert app_model._trial_ledger is not None

    app_model._on_pellet_sending(
        perf_c=10.0,
        context="send-context",
    )
    with mock.patch.object(
        app_model._protocol_runner,
        "begin_trial",
    ) as begin_trial:
        app_model._on_pellet_sent(
            perf_c=10.25,
            context="send-context",
        )

    attempt = app_model._trial_ledger.active_attempt
    assert attempt.attempt_label == "1.1"
    assert attempt.operation_id == "send-context"
    assert attempt.send_perf_time == 10.0
    assert attempt.send_ack_perf_time == 10.25
    assert app_model._trial_ledger.summary()["pellets_presented"] == 1
    begin_trial.assert_called_once_with("1.1")


def test_pellet_ack_does_not_erase_live_behavior_counts(app_model):
    algorithm = app_model.behavior.algorithm
    assert algorithm.start_session(reason="live-count-test")
    algorithm.pellet_reaches = 3
    algorithm.successful_reaches = 2
    algorithm.pellets_consumed = 1
    app_model._on_pellet_sending(perf_c=10.0, context="send-context")

    app_model._on_pellet_sent(perf_c=10.25, context="send-context")

    assert algorithm.pellets_presented == 1
    assert algorithm.pellet_reaches == 3
    assert algorithm.successful_reaches == 2
    assert algorithm.pellets_consumed == 1


def test_mismatched_pellet_ack_does_not_present_or_count_trial(app_model):
    algorithm = app_model.behavior.algorithm
    assert algorithm.start_session(reason="trial-ledger-test")
    app_model._on_pellet_sending(perf_c=10.0, context="expected")

    app_model._on_pellet_sent(perf_c=10.25, context="stale")

    assert not app_model._trial_ledger.active_attempt.is_presented
    assert algorithm.pellets_presented == 0


def test_ack_timeout_finalizes_attempt_and_runtime_retry_uses_same_trial(app_model):
    algorithm = app_model.behavior.algorithm
    assert algorithm.start_session(reason="hardware-error-test")
    app_model._on_pellet_sending(perf_c=10.0, context="send-1")

    app_model._on_hardware_command_failed(CanFailure(
        CanFailureKind.ACKNOWLEDGEMENT_TIMEOUT,
        "pellet send acknowledgement timed out",
        command=SystemCommandKind.SEND_PELLET,
        context="send-1",
        perf_time=10.5,
        wall_time=110.5,
    ))

    failed = app_model._trial_ledger.attempts[0]
    assert failed.attempt_label == "1.1"
    assert failed.outcome is TrialOutcome.HARDWARE_ERROR
    assert failed.hardware_error_kind is HardwareErrorKind.ACKNOWLEDGEMENT_TIMEOUT
    assert app_model._trial_ledger.count() == 0

    app_model._on_pellet_sending(perf_c=11.0, context="send-2")
    assert app_model._trial_ledger.active_attempt.attempt_label == "1.2"


def test_failed_send_dispatch_is_persisted_without_counting_trial(app_model):
    algorithm = app_model.behavior.algorithm
    assert algorithm.start_session(reason="dispatch-error-test")

    app_model._on_hardware_command_failed(CanFailure(
        CanFailureKind.COMMAND,
        "command could not be queued",
        command=SystemCommandKind.SEND_PELLET,
        context="send-rejected",
        perf_time=10.0,
        wall_time=110.0,
    ))

    failed = app_model._trial_ledger.attempts[0]
    assert failed.operation_id == "send-rejected"
    assert failed.hardware_error_kind is HardwareErrorKind.MOTOR_FAILURE
    assert app_model._trial_ledger.summary()["hardware_errors"] == 1
    assert app_model._trial_ledger.count() == 0


@pytest.mark.parametrize(
    "failure_kind, command, expected_error_kind",
    (
        (
            CanFailureKind.ACKNOWLEDGEMENT_TIMEOUT,
            SystemCommandKind.SEND_PELLET,
            HardwareErrorKind.ACKNOWLEDGEMENT_TIMEOUT,
        ),
        (
            CanFailureKind.TRANSPORT,
            SystemCommandKind.SEND_PELLET,
            HardwareErrorKind.TRANSPORT_FAILURE,
        ),
        (
            CanFailureKind.COMMAND,
            SystemCommandKind.SEND_PELLET,
            HardwareErrorKind.MOTOR_FAILURE,
        ),
        (
            CanFailureKind.COMMAND,
            SystemCommandKind.PLAY_TONE,
            HardwareErrorKind.COMMAND_FAILURE,
        ),
        (
            CanFailureKind.OPERATION_UNKNOWN,
            SystemCommandKind.SEND_PELLET,
            HardwareErrorKind.OPERATION_UNKNOWN,
        ),
    ),
)
def test_production_can_failure_kinds_finalize_the_active_attempt(
    app_model,
    failure_kind,
    command,
    expected_error_kind,
):
    algorithm = app_model.behavior.algorithm
    assert algorithm.start_session(reason="typed-hardware-error-test")
    app_model._on_pellet_sending(perf_c=10.0, context="send-1")

    app_model._on_hardware_command_failed(CanFailure(
        failure_kind,
        "typed failure",
        command=command,
        context="send-1",
        perf_time=10.5,
        wall_time=110.5,
    ))

    attempt = app_model._trial_ledger.attempts[0]
    assert attempt.outcome is TrialOutcome.HARDWARE_ERROR
    assert attempt.hardware_error_kind is expected_error_kind
    assert app_model._trial_ledger.active_attempt is None
    assert app_model._trial_ledger.count() == 0


def test_automatic_stop_finishes_active_trial_normally_before_stopping(
    app_model,
    monkeypatch,
):
    ledger = PelletTrialLedger(app_model.project.short_id)
    ledger.begin_send(5.0, 105.0, operation_id="send-1")
    ledger.acknowledge_presentation(5.1, 105.1)
    policy = SessionStopPolicy(
        SessionStopConfiguration(
            duration_seconds=10,
            drain_timeout_seconds=15,
        ),
    )
    policy.start(0.0)
    app_model._trial_ledger = ledger
    app_model._session_stop_policy = policy
    app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)
    now = iter((10.0, 11.0, 11.0))
    monkeypatch.setattr(
        "reachaq.app.model.app_model.get_perf_now",
        lambda: next(now),
    )

    try:
        with mock.patch.object(app_model, "on_error") as on_error, mock.patch.object(
            app_model,
            "_stop_recording_with_reason",
        ) as stop:
            draining = app_model._evaluate_automatic_stop_policy()
            app_model._on_pellet_loading_for_trial()

        assert draining.decision is SessionStopDecision.FINISH_ACTIVE_TRIAL
        assert not draining.is_error
        on_error.assert_not_called()
        stop.assert_called_once_with(
            SessionStopReason.DURATION_LIMIT,
            SessionStopDecision.STOP,
        )
        assert ledger.active_attempt is None
        assert ledger.summary()["trials_completed"] == 1
    finally:
        app_model._cancel_automatic_stop_timers()


def test_pellet_cycle_completion_finishes_trial_before_automatic_stop(
    app_model,
):
    ledger = PelletTrialLedger(app_model.project.short_id)
    ledger.begin_send(5.0, 105.0, operation_id="send-1")
    ledger.acknowledge_presentation(5.1, 105.1)
    policy = SessionStopPolicy(
        SessionStopConfiguration(trial_limit=1),
    )
    policy.start(0.0)
    app_model._trial_ledger = ledger
    app_model._session_stop_policy = policy
    app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)

    with mock.patch.object(
        app_model,
        "_stop_recording_with_reason",
    ) as stop, mock.patch.object(
        app_model._protocol_runner,
        "finish_trial",
    ) as finish_trial:
        app_model._on_pellet_cycle_completed(perf_c=6.0)

    stop.assert_called_once_with(
        SessionStopReason.TRIAL_LIMIT,
        SessionStopDecision.STOP,
    )
    assert ledger.active_attempt is None
    assert ledger.summary()["trials_completed"] == 1
    # Protocol progress waits for the per-attempt offline outcome.
    finish_trial.assert_not_called()


def test_live_intertrial_result_finalizes_attempt_persists_and_syncs_counts(
    app_model,
):
    project = app_model.project
    ledger = PelletTrialLedger(project.short_id)
    ledger.begin_send(100.5, 1000.5, operation_id="send-1")
    ledger.acknowledge_presentation(100.55, 1000.55)
    ledger.close_active_for_analysis(101.5, 1001.5)
    app_model._trial_ledger = ledger
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    tracking_window = TrackingWindow(
        100.6, 101.5, (), 0, 0, (), (), True,
    )
    request = IntertrialAnalysisRequest(
        token.generation,
        token.session_id,
        1,
        1,
        "send-1",
        tracking_window,
        PelletStateEvidence(
            PelletPresence.PRESENT,
            PelletMisplacement.NOT_MISPLACED,
            10,
            10,
            10,
            5.0,
        ),
    )
    result = IntertrialAnalysisResult(
        request=request,
        outcome=TrialOutcome.SUCCESS,
        reaches=(ReachTrajectory(100.7, 100.8, 100.9, (1, 2, 3), True),),
        reach_count=1,
        success_count=1,
        consumption_count=1,
        recommended_shift=None,
        interpolated_points=0,
        long_gap_count=0,
        analysis_seconds=0.02,
    )

    with mock.patch.object(
        app_model._session_data_recorder,
        "trial_stream_references",
        return_value=(
            ({"perf_time": 100.8, "channel": "tone1"},),
            ({"perf_time": 100.9, "channel": "left"},),
        ),
    ), mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_ledger",
    ) as update, mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_tracking",
    ), mock.patch.object(
        app_model._protocol_runner,
        "record_trial_outcome",
    ) as protocol_outcome:
        app_model._on_intertrial_analysis_result(result)

    attempt = ledger.attempts[0]
    assert attempt.outcome is TrialOutcome.SUCCESS
    assert attempt.reach_count == 1
    assert attempt.success_count == 1
    assert attempt.consumption_count == 1
    assert attempt.tone_references[0]["channel"] == "tone1"
    assert attempt.laser_references[0]["channel"] == "left"
    assert ledger.summary()["pending_analysis_attempts"] == 0
    assert app_model.behavior.algorithm.pellet_reaches == 1
    assert app_model.behavior.algorithm.pellets_presented == 1
    assert app_model.behavior.algorithm.successful_reaches == 1
    assert app_model.behavior.algorithm.pellets_consumed == 1
    protocol_outcome.assert_called_once_with(
        "1.1",
        TrialOutcome.SUCCESS,
        reach_count=1,
        success_count=1,
        consumption_count=1,
    )
    update.assert_called_once_with(
        project,
        ledger.to_records(),
        ledger.summary(),
    )


def test_live_analysis_reserves_configured_behavioral_retry(app_model):
    project = app_model.project
    ledger = PelletTrialLedger(project.short_id)
    ledger.begin_send(100.5, 1000.5, operation_id="send-1")
    ledger.acknowledge_presentation(100.55, 1000.55)
    ledger.close_active_for_analysis(101.5, 1001.5)
    app_model._trial_ledger = ledger
    control = app_model.behavior.algorithm.active_config.session_control
    control.intertrial_analysis_enabled = True
    control.behavioral_retry_outcomes = (TrialOutcome.NO_REACH.value,)
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    window = TrackingWindow(100.6, 101.5, (), 0, 0, (), (), True)
    request = IntertrialAnalysisRequest(
        token.generation, token.session_id, 1, 1, "send-1", window,
        PelletStateEvidence(
            PelletPresence.PRESENT, PelletMisplacement.UNKNOWN, 0, 0, 0, None,
        ),
    )
    result = IntertrialAnalysisResult(
        request, TrialOutcome.NO_REACH, (), 0, 0, 0, None, 0, 0, 0.01,
    )

    with mock.patch.object(
        app_model._session_data_recorder,
        "trial_stream_references",
        return_value=((), ()),
    ), mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_ledger",
    ), mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_tracking",
    ), mock.patch.object(
        app_model._protocol_runner,
        "record_trial_outcome",
    ):
        app_model._on_intertrial_analysis_result(result)

    retry = ledger.begin_send(102.0, 1002.0, operation_id="send-2")
    assert ledger.attempts[0].logical_trial_complete is False
    assert retry.attempt_label == "1.2"


def test_missing_pellet_retry_finishes_synchronously_without_analysis(app_model):
    project = app_model.project
    ledger = PelletTrialLedger(project.short_id)
    ledger.begin_send(5.0, 105.0, operation_id="send-1")
    ledger.acknowledge_presentation(5.1, 105.1)
    app_model._trial_ledger = ledger
    control = app_model.behavior.algorithm.active_config.session_control
    control.intertrial_analysis_enabled = False
    control.behavioral_retry_outcomes = (TrialOutcome.PELLET_MISSING.value,)
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    samples = tuple(
        LiveTrackingSample(
            sequence=index,
            primary_frame_ids=(index,),
            primary_frame_perf_times=(5.2 + index * 0.01,),
            source_start_perf=5.2 + index * 0.01,
            source_end_perf=5.2 + index * 0.01,
            processing_perf=5.3 + index * 0.01,
            pellet_seen=False,
            locations_3d=(),
            offsets_3d=(),
        )
        for index in range(5)
    )
    tracking_window = TrackingWindow(
        5.2,
        6.0,
        samples,
        5,
        5,
        (),
        (),
        True,
    )
    app_model._trial_window_start = ("send-1", 5.2)

    with mock.patch.object(
        app_model._live_tracking,
        "window",
        return_value=tracking_window,
    ), mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_tracking",
    ), mock.patch.object(
        app_model._session_data_recorder,
        "trial_stream_references",
        return_value=((), ()),
    ), mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_ledger",
    ), mock.patch.object(
        app_model._intertrial_analysis,
        "submit",
    ) as submit:
        app_model._complete_pellet_trial_window(
            6.0,
            close_reason="pellet cycle completed",
        )

    attempt = ledger.attempts[0]
    assert attempt.outcome is TrialOutcome.PELLET_MISSING
    assert attempt.logical_trial_complete is False
    assert ledger.begin_send(6.1, 106.1).attempt_label == "1.2"
    submit.assert_not_called()


def test_validated_nidaq_tone2_is_the_authoritative_trial_boundary(app_model):
    ledger = PelletTrialLedger(app_model.project.short_id)
    ledger.begin_send(5.0, 105.0, operation_id="send-1")
    app_model._trial_ledger = ledger
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    monitor = app_model._nidaq_signal_monitor
    monitor._is_running = True
    monitor._configuration = NidaqSignalStreamConfiguration(
        is_enabled=True,
        channels=(NidaqSignalChannelConfiguration(
            name="tone2",
            physical_channel="Dev1/port0/line1",
            kind="digital",
        ),),
    )

    app_model._on_intertrial_device_message(
        SystemStatusMessageKind.STIMULUS_INPUTS,
        (False, True, False, False),
        5.110,
        105.110,
    )
    assert app_model._trial_window_start is None

    app_model._on_intertrial_nidaq_tone_edge(
        channel="tone2",
        perf_time=5.0023,
        wall_time=105.0023,
        sample_index=123,
    )

    assert app_model._trial_window_start == ("send-1", 5.0023)


def test_immediate_can_tone_status_is_fallback_without_nidaq(app_model):
    ledger = PelletTrialLedger(app_model.project.short_id)
    ledger.begin_send(5.0, 105.0, operation_id="send-1")
    app_model._trial_ledger = ledger
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    tone = Tone(Target.PELLET_DEVICE, time_remaining_ms=300, frequency_hz=6000)
    tone.index = 5_004_000_000

    app_model._on_intertrial_device_message(
        SystemStatusMessageKind.TONE_STATUS,
        tone,
        5.010,
        105.010,
    )

    assert app_model._trial_window_start == ("send-1", 5.004)


def test_failed_retry_dependent_analysis_requires_explicit_resolution(app_model):
    project = app_model.project
    ledger = PelletTrialLedger(project.short_id)
    ledger.begin_send(100.5, 1000.5, operation_id="send-1")
    ledger.acknowledge_presentation(100.55, 1000.55)
    ledger.close_active_for_analysis(101.5, 1001.5)
    app_model._trial_ledger = ledger
    control = app_model.behavior.algorithm.active_config.session_control
    control.intertrial_analysis_enabled = True
    control.behavioral_retry_outcomes = (TrialOutcome.NO_REACH.value,)
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    window = TrackingWindow(100.6, 101.5, (), 0, 0, (), (), True)
    request = IntertrialAnalysisRequest(
        token.generation,
        token.session_id,
        1,
        1,
        "send-1",
        window,
        PelletStateEvidence(
            PelletPresence.PRESENT,
            PelletMisplacement.UNKNOWN,
            0,
            0,
            0,
            None,
        ),
    )
    result = IntertrialAnalysisResult(
        request,
        TrialOutcome.INCOMPLETE,
        (),
        0,
        0,
        0,
        None,
        0,
        0,
        0.01,
        "analysis worker failed",
    )

    with mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_tracking",
    ):
        app_model._on_intertrial_analysis_result(result)

    assert ledger.attempts[0].outcome is TrialOutcome.PENDING_ANALYSIS
    assert app_model.trial_protocol_state["analysis"]["resolution_required"]
    assert app_model.behavior.algorithm.pellet_send_block_reason

    with mock.patch.object(
        app_model._session_data_recorder,
        "trial_stream_references",
        return_value=((), ()),
    ), mock.patch.object(
        app_model._session_data_recorder,
        "persist_trial_ledger",
    ):
        assert app_model.continue_without_pending_intertrial_result()

    assert ledger.attempts[0].outcome is TrialOutcome.INCOMPLETE
    assert not app_model.trial_protocol_state["analysis"]["resolution_required"]
    assert app_model.behavior.algorithm.pellet_send_block_reason == ""


def test_abort_removes_whole_session_and_resets_counts(app_model):
    project = app_model.project
    project.session = 1
    session_path = Path(project.get_session_path().location)
    nested_file = session_path / "streams" / "partial.csv"
    nested_file.parent.mkdir(parents=True, exist_ok=True)
    nested_file.write_text("partial data")

    algorithm = app_model.behavior.algorithm
    algorithm.increase_pellets_presented(2)
    algorithm.increase_pellets_consumed(1)
    algorithm.increase_pellet_total_reaches(3)
    algorithm.increase_successful_reaches(1)

    app_model._aborting_project = project.to_local_value()
    app_model._set_session_recording_status(SessionRecordingStatus.ABORTING)
    app_model._finish_abort_recording()

    assert not session_path.exists()
    assert project.session == 0
    assert app_model.session_recording_status is SessionRecordingStatus.READY
    assert algorithm.pellets_presented == 0
    assert algorithm.pellets_consumed == 0
    assert algorithm.pellet_reaches == 0
    assert algorithm.successful_reaches == 0


def test_tokenized_abort_transitions_ready_before_invalidating_generation(
    app_model,
):
    project = app_model.project
    project.session = 1
    session_path = Path(project.get_session_path().location)
    session_path.mkdir(parents=True, exist_ok=True)
    reservation = app_model._recording_session.begin_record(
        project.short_id,
        {},
    )
    assert reservation is not None
    _, token = reservation
    assert app_model._recording_session.transition(
        SessionRecordingStatus.ABORTING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    ) is SessionRecordingStatus.ARMING
    app_model._aborting_project = project.to_local_value()

    app_model._finish_abort_recording(token=token)

    assert app_model.session_recording_status is SessionRecordingStatus.READY
    assert app_model._recording_session.token() is None
    assert app_model._recording_session.generation > token.generation
    assert not session_path.exists()


def test_failed_arming_uses_abort_cleanup_without_reverting_to_arming(
    app_model,
):
    project = app_model.project
    project.session = 1
    reservation = app_model._recording_session.begin_record(
        project.short_id,
        {},
    )
    assert reservation is not None
    _, token = reservation
    timer = mock.Mock()

    with mock.patch.object(
        app_model.behavior.algorithm,
        "end_capture_session",
        return_value=False,
    ), mock.patch(
        "reachaq.app.model.app_model.make_daemon_timer",
        return_value=timer,
    ):
        assert app_model.abort_recording(token=token)

    assert app_model.session_recording_status is SessionRecordingStatus.ABORTING
    assert app_model._aborting_project.short_id == project.short_id
    timer.start.assert_called_once_with()


def test_abort_during_analysis_cancels_analysis_and_removes_session(
    app_model,
):
    project = app_model.project
    project.session = 1
    session_path = Path(project.get_session_path().location)
    analysis_file = session_path / "analysis" / "partial.h5"
    analysis_file.parent.mkdir(parents=True, exist_ok=True)
    analysis_file.write_text("partial analysis")
    app_model.behavior.algorithm.increase_pellets_presented(2)
    app_model._recording_session.analysis_finished = False
    app_model._acquisition.started = True
    app_model._set_subsystem_status(
        SubsystemId.REACH_SYNCHRONIZATION,
        SubsystemState.READY,
    )
    app_model._set_session_recording_status(SessionRecordingStatus.ANALYZING)

    with mock.patch.object(
        app_model._intertrial_analysis,
        "cancel_session",
    ) as cancel, mock.patch.object(app_model._inference, "stop") as stop:
        assert app_model.abort_recording()

    cancel.assert_called_once_with()
    stop.assert_not_called()
    assert not session_path.exists()
    assert project.session == 0
    assert app_model.behavior.algorithm.pellets_presented == 0
    assert app_model.session_recording_status is SessionRecordingStatus.READY


def test_the_recording_end_bounds_the_nidaq_copies(app_model):
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    camera = app_model._identify_session_reference_cam_idx()

    with mock.patch.object(
        app_model._session_data_recorder, "end_nidaq_capture_after",
    ) as end, mock.patch.object(app_model.behavior.algorithm, "set_capture_status"):
        app_model._handle_proc_msg(
            (SystemStatusMessageKind.CAMERA_STATUS_CHANGE,
             (camera, CaptureProcessStatus.RUNNING, 12.5, 999, token.generation)),
            cams_closed_finished={},
        )

    assert app_model._recording_session.pending_end_perf == 12.5
    end.assert_called_once_with(12.5)


def test_frame_stats_of_the_stimulation_stim_camera_are_not_posed_frames(app_model):
    # B5-09: the 900 Hz stimCam set "frames acquired" for the session.
    stim = app_model._cameras[0]
    with mock.patch.object(app_model._session_telemetry, "record_capture") as record, \
            mock.patch.object(type(app_model), "_is_independent_stim_camera",
                              staticmethod(lambda camera: camera is stim)):
        app_model._handle_proc_msg(
            (SystemStatusMessageKind.CAMERA_FRAME_STATS,
             (stim.camera_index, 9000, 0)),
            cams_closed_finished={},
        )
    record.assert_called_once_with(stim.camera_index, acquired=9000, dropped=0, posed=False)


def test_stop_finishes_auxiliary_data_after_raw_writers_close(app_model):
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.set_pending_end(12.5, token)
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=app_model.project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    ), token)
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )

    with mock.patch.object(
        app_model._session_data_recorder, "stop"
    ) as stop, mock.patch.object(
        app_model, "_save_project_metadata"
    ) as save_metadata, mock.patch.object(
        app_model._intertrial_analysis, "is_idle", return_value=False,
    ), mock.patch.object(
        app_model, "_wait_and_finish_intertrial_session",
    ):
        app_model._complete_stopped_recording(app_model.project)

    stop.assert_called_once_with(12.5)
    save_metadata.assert_called_once_with(
        app_model.project,
        caller="raw_writers_closed",
    )
    assert app_model.session_recording_status is SessionRecordingStatus.ANALYZING


def test_stop_snapshots_trial_ledger_with_pending_analysis_outcome(app_model):
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.set_pending_end(12.5, token)
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=app_model.project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    ), token)
    ledger = PelletTrialLedger(app_model.project.short_id)
    ledger.begin_send(10.5, 100.5, operation_id="send-1")
    ledger.acknowledge_presentation(10.75, 100.75)
    app_model._trial_ledger = ledger
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )

    with mock.patch.object(
        app_model._session_data_recorder,
        "set_trial_ledger",
    ) as set_trial_ledger, mock.patch.object(
        app_model._session_data_recorder,
        "stop",
    ), mock.patch.object(
        app_model,
        "_save_project_metadata",
    ):
        app_model._complete_stopped_recording(app_model.project)

    attempt = ledger.attempts[0]
    assert attempt.outcome is TrialOutcome.INCOMPLETE
    assert attempt.finalized_perf_time == 12.5
    assert "stopped before the pellet cycle completed" in attempt.error
    set_trial_ledger.assert_called_once_with(
        ledger.to_records(),
        ledger.summary(),
    )


def test_final_metadata_uses_canonical_boundary_not_stale_project_timestamp(
    app_model,
    tmp_path,
):
    project = app_model.project.to_local_value()
    project.start_record_timestamp = math.nan
    app_model._recording_session.boundary = SessionBoundary(
        session_id=project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=1_800_000_000.25,
        camera_when=1_000_000.0,
        end_perf_time=12.0,
        end_wall_time=1_800_000_002.25,
    )
    app_model._on_session_capture_ended(RecordingEndingReason.MANUAL_STOP)
    session_dir = tmp_path / "session003"
    streams_dir = session_dir / "streams"
    streams_dir.mkdir(parents=True)
    (streams_dir / "alignment.json").write_text("{}")
    (streams_dir / "trial_summary.json").write_text("{}")
    output = session_dir / "metadata"

    app_model._save_metadata(
        project,
        project.when,
        str(output),
        project.session,
    )

    serialized_json = output.with_suffix(".json").read_text()
    saved = json.loads(serialized_json)
    assert saved["metadataSchemaVersion"] == 4
    assert saved["scope"] == "session"
    assert saved["recording"]["firstPelletDeliveryOffsetSeconds"] is None
    assert saved["recording"]["firstPelletPresentationOffsetSeconds"] is None
    assert "NaN" not in output.with_suffix(".json").read_text()
    assert ".nan" not in output.with_suffix(".yaml").read_text().lower()
    assert saved["boundary"]["startWallTime"] == 1_800_000_000.25
    assert saved["boundary"]["endPerfTime"] == 12.0
    assert saved["boundary"]["durationSeconds"] == 2.0
    assert saved["recording"]["stopReason"] == "ManualStop"
    assert saved["stimulusProfileLibrary"]["schema_version"] == (
        PROFILE_SCHEMA_VERSION
    )
    assert saved["stimulusProfileLibrary"]["automatic_shift_profiles"][0][
        "policy_id"
    ] == "default"
    assert "enabledSources" not in saved
    assert "trialSummary" not in saved
    assert "hardwareRuntimeAtRecord" not in saved
    assert set(saved["configuration"]) >= {
        "version",
        "cameras",
        "hardware",
        "inference",
        "laser",
        "nidaq_ports",
        "nidaq_stream",
        "behavior",
        "persistence",
        "watchdog",
    }
    # Keep the authoritative document bounded while retaining the complete
    # versioned tone, laser, and automatic-shift policy snapshot, the capture
    # and inference shape recorded for every camera, and schema 3's camera
    # identity and calibration fields: hardware.configured.calibration3d and each
    # camera's serial, cameraId, inCalibration and uncalibratedReason. Measured
    # 20_992 bytes on a clean tree (2026-11-20); a dirty tree's version suffix
    # (.dYYYYMMDD) adds 10.
    assert len(serialized_json) < 23_000
    assert saved["artifacts"]["alignment"]["$ref"] == "streams/alignment.json"
    assert saved["artifacts"]["trialSummary"]["$ref"] == "streams/trial_summary.json"
    # The live counters the operator watched are kept with the session, so the
    # same numbers can be read back afterwards rather than only having existed
    # on screen.
    assert set(saved["capture"]) >= {
        "elapsedSeconds",
        "framesAcquired",
        "framesDropped",
        "framesDroppedByCamera",
        "framesInferenced",
        "inferencedPercent",
        "inferenceCallMeanMs",
        "inferenceCallMaxMs",
        "sensorToResultMeanMs",
        "sensorToResultMaxMs",
    }
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert saved["metadataGenerationId"] == manifest["metadataGenerationId"]
    assert manifest["authoritativeMetadata"] == "metadata.json"
    assert {item["path"] for item in manifest["files"]} == {
        "metadata.json",
        "metadata.yaml",
    }


def test_inference_returning_to_live_after_stop_keeps_the_session_figures(
    app_model,
):
    """After Stop the pose process handles EOF_RECORDING, goes offline and
    comes straight back to live, while the session is still being finalized.

    That used to re-baseline the counters for preview. The final freeze then
    used the last recorded frame's time, which predates the new baseline, so
    every healthy session on christielab10 saved 0.0 s and 0 frames, and the
    panel showed the same after Stop.
    """
    telemetry = app_model.session_telemetry
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    telemetry.begin(10.0)
    telemetry.record_capture(0, acquired=18_000, dropped=0)
    telemetry.record_capture(1, acquired=18_000, dropped=0)
    telemetry.record_inference(17_900, mean_ms=5.0, max_ms=13.0)
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.RECORDING,),
        token=token,
    )
    app_model._on_session_capture_ended(RecordingEndingReason.MANUAL_STOP)
    stopped = telemetry.summary()

    app_model._on_inference_property_changed(
        InferenceModel.STATUS, InferenceStatus.live, None,
    )
    telemetry.record_inference(18_200, mean_ms=6.0, max_ms=7.0)
    # _complete_stopped_recording, with the last recorded frame's time.
    telemetry.end(130.0)

    assert telemetry.summary() == stopped
    assert stopped["framesAcquired"] == 18_000
    assert stopped["framesInferenced"] == 17_900


def test_session_metadata_keeps_the_capture_figures_it_was_finalized_with(
    app_model,
    tmp_path,
):
    """A note saved after Stop rewrites the session metadata. By then the
    counters may have been re-baselined for preview - acquisition restarted,
    inference came back to live - and the session's figures must not follow.
    """
    telemetry = app_model.session_telemetry
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.set_pending_end(12.5, token)
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=app_model.project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    ), token)
    telemetry.begin(10.0)
    telemetry.record_capture(0, acquired=375, dropped=0)
    telemetry.record_inference(370, mean_ms=5.0, max_ms=13.0)
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    with mock.patch.object(
        app_model._session_data_recorder, "stop"
    ), mock.patch.object(
        app_model, "_save_project_metadata"
    ), mock.patch.object(
        app_model._intertrial_analysis, "is_idle", return_value=False,
    ), mock.patch.object(
        app_model, "_wait_and_finish_intertrial_session",
    ):
        app_model._complete_stopped_recording(app_model.project)
    finalized = telemetry.summary()

    telemetry.begin()
    telemetry.record_capture(0, acquired=900, dropped=0)
    telemetry.record_inference(880, mean_ms=6.0, max_ms=7.0)
    project = app_model.project.to_local_value()
    output = tmp_path / "metadata"
    app_model._save_metadata(project, project.when, str(output), project.session)

    saved = json.loads(output.with_suffix(".json").read_text())
    # No session files were written here, so there are no exact counts.
    assert saved["capture"] == {**finalized, "exact": None}
    assert saved["capture"]["elapsedSeconds"] == 2.5
    assert saved["capture"]["framesAcquired"] == 375
    assert saved["capture"]["framesInferenced"] == 370


def test_finalized_capture_carries_exact_counts_from_the_session_files(
    app_model,
):
    project = app_model.project
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.set_pending_end(12.5, token)
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    ), token)
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    streams_dir = Path(project.get_session_path().location) / "streams"
    streams_dir.mkdir(parents=True, exist_ok=True)
    (streams_dir / "camera_alignment.json").write_text(json.dumps({
        "primaryFrameCount": 4,
        "cameras": {"left": {"presentFrames": 4}},
    }))
    _, _, posed_path = project.get_video_path("left", allow_overwrite=True)
    Path(posed_path).write_text("0\n1\n3\n")

    with mock.patch.object(
        app_model._session_data_recorder, "stop"
    ), mock.patch.object(
        app_model, "_save_project_metadata"
    ), mock.patch.object(
        app_model._intertrial_analysis, "is_idle", return_value=False,
    ), mock.patch.object(
        app_model, "_wait_and_finish_intertrial_session",
    ):
        app_model._complete_stopped_recording(project)

    assert app_model._recording_session.capture_telemetry["exact"] == {
        "framesRecorded": 4,
        "cameras": {
            "left": {"framesDropped": 0, "framesPosed": 3, "posedPercent": 75.0},
        },
    }
    # The panel shows the same figures, and the boundary's duration.
    telemetry = app_model.session_telemetry
    assert telemetry.exact_capture == (
        app_model._recording_session.capture_telemetry["exact"])
    assert telemetry.exact_duration_seconds == pytest.approx(2.5)


def test_metadata_pair_is_not_replaced_when_yaml_serialization_fails(
    app_model,
    tmp_path,
):
    project = app_model.project.to_local_value()
    output = tmp_path / "metadata"
    json_path = output.with_suffix(".json")
    yaml_path = output.with_suffix(".yaml")
    json_path.write_text("previous json")
    yaml_path.write_text("previous yaml")

    with mock.patch(
        "reachaq.app.model.app_model.yaml.dump",
        side_effect=RuntimeError("serialization failed"),
    ):
        with pytest.raises(RuntimeError, match="serialization failed"):
            app_model._save_metadata(
                project,
                project.when,
                str(output),
                project.session,
            )

    assert json_path.read_text() == "previous json"
    assert yaml_path.read_text() == "previous yaml"
    assert not (tmp_path / "metadata.json.tmp").exists()
    assert not (tmp_path / "metadata.yaml.tmp").exists()


def test_incomplete_auxiliary_streams_are_not_reported_as_fully_saved(
    app_model,
):
    _, token = app_model._recording_session.begin_record(
        app_model.project.short_id, {},
    )
    app_model._recording_session.set_pending_end(12.0, token)
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=app_model.project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    ), token)
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )
    result = {
        "sessionComplete": False,
        "incompleteReasons": ("nidaq.barcode reported 1 acquisition gap(s)",),
        "enabledSources": ({"id": "nidaq.barcode", "sampleCount": 10},),
        "cameraNidaqAlignment": {"matchedSampleIndex": 100},
    }

    with mock.patch.object(
        app_model._session_data_recorder,
        "stop",
        return_value=result,
    ), mock.patch.object(
        app_model,
        "_save_project_metadata",
    ), mock.patch.object(
        app_model,
        "on_error",
    ) as on_error:
        app_model._complete_stopped_recording(app_model.project)

    assert app_model._recording_session.data_complete is False
    assert app_model._recording_session.enabled_sources == result["enabledSources"]
    assert app_model._recording_session.boundary.nidaq_sample_index == 100
    assert (
        app_model.subsystem_statuses[SubsystemId.INTERTRIAL_ANALYSIS.value].state
        is SubsystemState.FAILED
    )
    assert app_model.session_recording_status is SessionRecordingStatus.READY
    on_error.assert_called_once()


def test_record_start_timeout_aborts_partial_session(app_model):
    app_model._set_session_recording_status(SessionRecordingStatus.ARMING)
    with mock.patch.object(app_model, "on_error") as on_error, mock.patch.object(
        app_model, "abort_recording"
    ) as abort:
        app_model._record_start_timed_out()

    on_error.assert_called_once()
    abort.assert_called_once_with()


def test_writer_close_timeout_preserves_session_and_marks_invariant(app_model):
    reservation = app_model._recording_session.begin_record(
        app_model.project.short_id,
        {},
    )
    assert reservation is not None
    _, token = reservation
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=token,
    )

    with mock.patch.object(app_model, "on_error") as on_error:
        app_model._writer_close_timed_out(token)

    assert app_model.session_recording_status is SessionRecordingStatus.STOPPING
    assert app_model._recording_session.data_complete is False
    assert app_model._session_invariant_unknown is True
    on_error.assert_called_once()


def test_stale_session_generation_cannot_timeout_or_close_new_session(app_model):
    first_reservation = app_model._recording_session.begin_record(
        app_model.project.short_id,
        {},
    )
    assert first_reservation is not None
    _, first_token = first_reservation
    app_model._recording_session.transition(
        SessionRecordingStatus.ABORTING,
        expected=(SessionRecordingStatus.ARMING,),
        token=first_token,
    )
    app_model._recording_session.transition(
        SessionRecordingStatus.READY,
        expected=(SessionRecordingStatus.ABORTING,),
        token=first_token,
    )
    second_reservation = app_model._recording_session.begin_record(
        app_model.project.short_id,
        {},
    )
    assert second_reservation is not None
    _, second_token = second_reservation

    with mock.patch.object(app_model, "abort_recording") as abort:
        app_model._record_start_timed_out(first_token)
    abort.assert_not_called()
    assert app_model._recording_session.is_current(
        second_token,
        statuses=(SessionRecordingStatus.ARMING,),
    )
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING,
        expected=(SessionRecordingStatus.ARMING,),
        token=second_token,
    )

    camera = app_model.reach_cameras[0]
    camera.is_enabled = True
    camera.is_recording_enabled = True
    camera_closures = {}
    with mock.patch.object(app_model, "_complete_stopped_recording") as complete:
        app_model._handle_proc_msg(
            (
                SystemStatusMessageKind.CAMERA_RECORDING_CLOSED_FINISHED,
                (
                    camera.camera_index,
                    10,
                    app_model.project.to_local_value(),
                ),
            ),
            cams_closed_finished=camera_closures,
        )
        app_model._handle_proc_msg(
            (
                SystemStatusMessageKind.CAMERA_RECORDING_CLOSED_FINISHED,
                (
                    camera.camera_index,
                    10,
                    app_model.project.to_local_value(),
                    first_token.generation,
                ),
            ),
            cams_closed_finished=camera_closures,
        )
    assert camera_closures == {}
    complete.assert_not_called()


def test_required_failed_subsystem_is_exposed_as_recording_blocker(app_model):
    app_model._acquisition.started = True
    app_model._set_subsystem_status(
        SubsystemId.NIDAQ_STREAM,
        SubsystemState.FAILED,
        required_for_recording=True,
        error="configured input device unavailable",
    )

    assert app_model.recording_blockers == (
        "nidaq_stream: configured input device unavailable",
    )


def test_required_nidaq_runtime_loss_preserves_session_and_acquisition(
    app_model,
):
    app_model._acquisition.started = True
    app_model._set_subsystem_status(
        SubsystemId.NIDAQ_STREAM,
        SubsystemState.READY,
        required_for_recording=True,
    )
    app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)

    with mock.patch.object(app_model, "abort_recording") as abort, \
            mock.patch.object(app_model, "_stop_recording") as stop:
        app_model._set_subsystem_status(
            SubsystemId.NIDAQ_STREAM,
            SubsystemState.FAILED,
            error="worker stopped",
        )
        app_model._handle_recording_subsystem_failure(
            SubsystemId.NIDAQ_STREAM,
            "worker stopped",
        )

    abort.assert_not_called()
    stop.assert_not_called()
    assert app_model.session_recording_status is SessionRecordingStatus.RECORDING
    assert app_model.acquisition_started


def test_primary_camera_runtime_loss_requests_preserving_stop(app_model):
    primary = app_model.reach_cameras[0]
    primary.set_runtime_primary(True)
    primary.is_enabled = True
    primary.is_recording_enabled = True
    app_model._set_subsystem_status(
        SubsystemId.camera(primary.name),
        SubsystemState.FAILED,
        required_for_recording=True,
        error="transport lost",
    )
    app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)

    with mock.patch.object(app_model, "_stop_recording") as stop, \
            mock.patch.object(app_model, "abort_recording") as abort:
        app_model._handle_recording_subsystem_failure(
            SubsystemId.camera(primary.name), "transport lost"
        )

    stop.assert_called_once_with(
        RecordingEndingReason.REQUIRED_SOURCE_FAILURE,
        token=None,
    )
    abort.assert_not_called()


def test_secondary_camera_runtime_loss_does_not_stop_recording(app_model):
    primary, secondary = app_model.reach_cameras[:2]
    primary.set_runtime_primary(True)
    for camera in (primary, secondary):
        camera.is_enabled = True
        camera.is_recording_enabled = True
    app_model._set_subsystem_status(
        SubsystemId.camera(secondary.name),
        SubsystemState.FAILED,
        required_for_recording=True,
        error="frame timeout",
    )
    app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)

    with mock.patch.object(app_model, "_stop_recording") as stop, \
            mock.patch.object(app_model, "abort_recording") as abort:
        app_model._handle_recording_subsystem_failure(
            SubsystemId.camera(secondary.name), "frame timeout"
        )

    stop.assert_not_called()
    abort.assert_not_called()


def test_startup_summary_correlates_camera_and_nidaq_without_claiming_cause(
    app_model,
    caplog,
):
    app_model._set_subsystem_status(
        SubsystemId.camera("right"),
        SubsystemState.FAILED,
        error="no frame received from hardware-triggered camera",
    )
    app_model._set_subsystem_status(
        SubsystemId.NIDAQ_STREAM,
        SubsystemState.FAILED,
        error="configured chassis is unavailable",
    )

    with caplog.at_level("INFO"):
        app_model._log_acquisition_startup_summary()

    assert "SUMMARY | camera.right | state=failed" in caplog.text
    assert "SUMMARY | nidaq_stream | state=failed" in caplog.text
    assert "may share a physical power, timing, trigger, or ground dependency" in caplog.text
    assert "NI-DAQ software initialization does not trigger the cameras" in caplog.text


def test_reach_secondaries_are_armed_before_primary_first_frame_validation(
    app_model,
):
    events = []

    def camera(name, *, is_primary):
        result = mock.Mock()
        result.name = name
        result.is_primary = is_primary
        result.last_error = ""
        result.last_captured_frame_index = 0
        result.video_status = CaptureProcessStatus.RUNNING
        result.on_prepare_capture.side_effect = (
            lambda *_args, **_kwargs: events.append(f"prepare:{name}") or True
        )
        result.wait_for_capture_status.return_value = True
        result.on_capture_start.side_effect = (
            lambda: events.append(f"arm:{name}")
        )
        result.wait_for_first_frame.side_effect = (
            lambda **_kwargs: events.append(f"frame:{name}") or True
        )
        return result

    primary = camera("primary", is_primary=True)
    secondary = camera("secondary", is_primary=False)
    app_model._ordered_reach_cameras = lambda **_kwargs: (primary, secondary)
    app_model._inference_queue = None

    assert app_model._start_reach_camera_domains({})
    assert events.index("arm:secondary") < events.index("arm:primary")
    assert events.index("arm:primary") < events.index("frame:secondary")


def test_standalone_camera_role_is_restored_for_synchronized_capture(app_model):
    primary, secondary = app_model.reach_cameras[:2]
    primary._configured_is_primary = True
    secondary._configured_is_primary = False
    primary.is_enabled = False
    secondary.is_enabled = True

    app_model._ensure_reach_primary_camera()

    assert secondary.is_primary

    primary.is_enabled = True
    app_model._ensure_reach_primary_camera()

    assert primary.is_primary
    assert not secondary.is_primary


def test_can_start_failure_is_scoped_to_can_domain(app_model):
    app_model.hardware._can_enabled = True
    app_model.hardware._pellet_controller_enabled = True

    with mock.patch.object(
        app_model,
        "_ensure_pellet_controller_connected",
        side_effect=RuntimeError("PXI/CAN interface unavailable"),
    ):
        with mock.patch.object(
            app_model.hardware,
            "safety_shutdown",
        ) as safety_shutdown:
            with mock.patch.object(app_model, "capture_stop") as capture_stop:
                assert not app_model._start_can_domain(wait_connected=True)

    status = app_model.subsystem_statuses[SubsystemId.CAN_PELLET.value]
    assert status.state is SubsystemState.FAILED
    assert "PXI/CAN interface unavailable" in status.error
    safety_shutdown.assert_called_once()
    capture_stop.assert_not_called()


def test_runtime_can_failure_preserves_session_and_only_can_status_recovers(app_model):
    app_model._acquisition.started = True
    app_model._set_subsystem_status(
        SubsystemId.CAN_PELLET,
        SubsystemState.READY,
        required_for_recording=True,
    )
    monitor = app_model.analysis.watchdog_monitor

    with mock.patch.object(monitor, "unregister_watchdog") as unregister, \
            mock.patch.object(monitor, "register_watchdog") as register:
        app_model._on_can_connection_state_changed({
            "state": "failed",
            "error": "CAN adapter removed",
        })
        failed = app_model.subsystem_statuses[SubsystemId.CAN_PELLET.value]
        assert failed.state is SubsystemState.FAILED
        assert failed.error == "CAN adapter removed"
        assert unregister.call_count == 2

        app_model._on_can_connection_state_changed({"state": "ready", "error": ""})
        ready = app_model.subsystem_statuses[SubsystemId.CAN_PELLET.value]
        assert ready.state is SubsystemState.READY
        assert register.call_count == 2


def test_session_end_home_is_acknowledged_once_and_recorded(app_model):
    app_model._set_subsystem_status(
        SubsystemId.CAN_PELLET,
        SubsystemState.READY,
    )
    with mock.patch.object(
        type(app_model.hardware),
        "connected",
        new_callable=mock.PropertyMock,
        return_value=True,
    ), mock.patch.object(
        app_model.hardware,
        "send_home_and_wait",
        return_value="home-token",
    ) as send_home:
        app_model._request_session_end_home("stop")
        app_model._request_session_end_home("stop")

    send_home.assert_called_once_with(timeout=15.0)
    action = app_model._recording_session.end_actions[0]
    assert action["status"] == "completed"
    assert action["ending"] == "stop"
    assert action["insideRecordedBoundary"] is False
    assert action["commandToken"] == "home-token"


def test_session_end_home_failure_does_not_raise_or_change_can_status(app_model):
    app_model._set_subsystem_status(
        SubsystemId.CAN_PELLET,
        SubsystemState.READY,
    )
    with mock.patch.object(
        type(app_model.hardware),
        "connected",
        new_callable=mock.PropertyMock,
        return_value=True,
    ), mock.patch.object(
        app_model.hardware,
        "send_home_and_wait",
        side_effect=TimeoutError("home timed out"),
    ), mock.patch.object(app_model, "on_error") as on_error:
        app_model._request_session_end_home("abort")

    action = app_model._recording_session.end_actions[0]
    assert action["status"] == "failed"
    assert action["error"] == "home timed out"
    assert app_model.subsystem_statuses[
        SubsystemId.CAN_PELLET.value
    ].state is SubsystemState.READY
    on_error.assert_called_once()


def _analyzing_session(app_model):
    project = app_model.project
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=project.short_id, primary_camera="left", primary_frame_id=42,
        start_perf_time=10.0, start_wall_time=100.0, camera_when=1_000_000.0,
    ), token)
    app_model._recording_session.transition(
        SessionRecordingStatus.STOPPING, expected=(SessionRecordingStatus.ARMING,), token=token)
    app_model._recording_session.set_analysis_started(time.perf_counter())
    app_model._recording_session.transition(
        SessionRecordingStatus.ANALYZING, expected=(SessionRecordingStatus.STOPPING,), token=token)
    return project, token


def test_the_session_is_sealed_before_the_final_save_and_quick_validation(app_model):
    project, token = _analyzing_session(app_model)
    order = mock.Mock()
    with mock.patch.object(
        app_model._session_data_recorder, "load_trial_tracking_requests", return_value=((), ()),
    ), mock.patch.object(app_model, "_save_project_metadata") as save, mock.patch.object(
        app_model._session_data_recorder, "seal_session",
    ) as seal, mock.patch.object(app_model._session_validation, "start") as start:
        order.attach_mock(save, "save")
        order.attach_mock(seal, "seal")
        order.attach_mock(start, "start")
        app_model._finish_intertrial_session(project, token)

    session_path = Path(project.get_session_path(skip_ensure=True).location).resolve()
    assert order.mock_calls == [
        mock.call.seal(project.short_id),
        mock.call.save(project, caller="intertrial_analysis_finished"),
        mock.call.start(session_path, "quick", automatic=True),
    ]
    assert app_model.last_stopped_session_path == session_path
    assert app_model.session_recording_status is SessionRecordingStatus.READY


def test_a_failed_final_save_still_seals_but_does_not_validate(app_model):
    project, token = _analyzing_session(app_model)
    with mock.patch.object(
        app_model._session_data_recorder, "load_trial_tracking_requests", return_value=((), ()),
    ), mock.patch.object(
        app_model, "_save_project_metadata", side_effect=RuntimeError("disk full"),
    ), mock.patch.object(app_model._session_data_recorder, "seal_session") as seal, mock.patch.object(
        app_model._session_validation, "start",
    ) as start:
        app_model._finish_intertrial_session(project, token)

    # The stream files were already published by _write_session; arm() lifts the seal.
    seal.assert_called_once_with(project.short_id)
    start.assert_not_called()
    assert app_model._pending_metadata_project is not None
    assert "final metadata save failed: disk full" in app_model._recording_session.data_errors
    assert app_model.session_recording_status is SessionRecordingStatus.READY


def test_notes_save_without_a_running_validation_writes_at_once(app_model):
    app_model._editable_notes_project = app_model.project.to_local_value()
    with mock.patch.object(app_model, "_save_project_metadata") as save:
        assert app_model.persist_stopped_session_notes() is True
    save.assert_called_once_with(app_model._editable_notes_project, caller="session_notes_updated")


def test_a_notes_save_changes_only_the_notes_of_the_finished_session(app_model):
    # A notes save rebuilt the whole session document from live state: one
    # made after the operator set up the next session wrote that session's
    # settings into this one. Here the live stop reason stands in for them.
    project = app_model.project.to_local_value()
    _, token = app_model._recording_session.begin_record(project.short_id, {})
    app_model._recording_session.set_boundary(SessionBoundary(
        session_id=project.short_id,
        primary_camera="left",
        primary_frame_id=42,
        start_perf_time=10.0,
        start_wall_time=100.0,
        camera_when=1_000_000.0,
    ), token)
    streams = Path(project.get_session_path().location) / "streams"
    streams.mkdir(parents=True, exist_ok=True)
    (streams / "alignment.json").write_text(json.dumps({
        "canonicalBoundary": {"startPerfTime": 10.0, "startWallTime": 100.0},
    }))
    app_model._recording_ending_reason = RecordingEndingReason.MANUAL_STOP
    app_model._notes = "typed during the session"
    app_model._save_project_metadata(project, caller="intertrial_analysis_finished")
    metadata = Path(project.get_metadata_file(project.session, project.when) + ".json")
    finalized = json.loads(metadata.read_text())

    app_model._recording_ending_reason = RecordingEndingReason.STORAGE_LIMIT
    app_model._notes = "typed after the session"
    app_model._save_project_metadata(project, caller="session_notes_updated")

    saved = json.loads(metadata.read_text())
    assert saved["notes"] == "typed after the session"
    assert saved["recording"]["stopReason"] == "ManualStop"
    assert {**saved, "notes": None} == {**finalized, "notes": None}


def test_notes_wait_for_a_running_validation_and_are_saved_when_it_ends(app_model):
    app_model._editable_notes_project = app_model.project.to_local_value()
    states = [SessionValidationState(status="running", profile="quick")]
    with mock.patch.object(
        type(app_model._session_validation), "state",
        new_callable=mock.PropertyMock, side_effect=lambda: states[-1],
    ), mock.patch.object(app_model, "_save_project_metadata") as save:
        assert app_model.persist_stopped_session_notes() is False
        save.assert_not_called()
        app_model._on_session_validation_state(states[-1])  # still running: nothing
        save.assert_not_called()
        states.append(SessionValidationState(status="pass", profile="quick"))
        app_model._on_session_validation_state(states[-1])
        save.assert_called_once_with(
            app_model._editable_notes_project, caller="session_notes_updated")
        app_model._on_session_validation_state(states[-1])  # a second end state: no second save
        save.assert_called_once()


def test_record_with_notes_waiting_on_a_validation_cancels_it_and_saves_them(app_model):
    app_model._editable_notes_project = app_model.project.to_local_value()
    app_model._notes_save_pending = True
    states = [SessionValidationState(status="running", profile="quick")]

    def cancel():
        states.append(SessionValidationState(status="cancelled", profile="quick"))
        app_model._on_session_validation_state(states[-1])
        return True

    with mock.patch.object(
        type(app_model._session_validation), "state",
        new_callable=mock.PropertyMock, side_effect=lambda: states[-1],
    ), mock.patch.object(
        app_model._session_validation, "cancel", side_effect=cancel,
    ) as cancelled, mock.patch.object(app_model, "_save_project_metadata") as save:
        app_model._flush_stopped_session_notes_now()

    cancelled.assert_called_once_with()
    save.assert_called_once_with(app_model._editable_notes_project, caller="session_notes_updated")
    assert app_model._notes_save_pending is False


def test_record_without_pending_notes_saves_without_touching_validation(app_model):
    app_model._editable_notes_project = app_model.project.to_local_value()
    with mock.patch.object(app_model._session_validation, "cancel") as cancelled, \
            mock.patch.object(app_model, "_save_project_metadata") as save:
        app_model._flush_stopped_session_notes_now()

    cancelled.assert_not_called()
    save.assert_called_once_with(app_model._editable_notes_project, caller="session_notes_updated")


def test_record_within_the_autosave_window_of_a_running_validation_saves_the_notes(app_model):
    project = app_model.project.to_local_value()
    app_model._editable_notes_project = project
    states = [SessionValidationState(status="running", profile="quick")]
    saved_while_set = []

    def cancel():
        states.append(SessionValidationState(status="cancelled", profile="quick"))
        app_model._on_session_validation_state(states[-1])
        return True

    with mock.patch.object(
        type(app_model._session_validation), "state",
        new_callable=mock.PropertyMock, side_effect=lambda: states[-1],
    ), mock.patch.object(
        app_model._session_validation, "cancel", side_effect=cancel,
    ) as cancelled, mock.patch.object(
        app_model, "_save_project_metadata",
        side_effect=lambda *_args, **_kwargs: saved_while_set.append(
            app_model._editable_notes_project),
    ) as save:
        app_model.notes = "typed"  # Record comes before the 500 ms autosave fires
        assert app_model._notes_save_pending is False
        app_model._flush_stopped_session_notes_now()

    cancelled.assert_called_once_with()
    save.assert_called_once_with(project, caller="session_notes_updated")
    assert saved_while_set == [project]
    assert app_model._notes_save_pending is False


def test_record_with_saved_notes_leaves_a_running_validation_alone(app_model):
    project = app_model.project.to_local_value()
    app_model._editable_notes_project = project
    app_model.notes = "typed"
    with mock.patch.object(app_model, "_save_metadata"):
        app_model._save_project_metadata(project, caller="NA")  # writes the live notes
    with mock.patch.object(
        type(app_model._session_validation), "state", new_callable=mock.PropertyMock,
        return_value=SessionValidationState(status="running", profile="quick"),
    ), mock.patch.object(app_model._session_validation, "cancel") as cancelled, \
            mock.patch.object(app_model, "_save_project_metadata") as save:
        app_model._flush_stopped_session_notes_now()

    cancelled.assert_not_called()
    save.assert_not_called()
    assert app_model._notes_save_pending is False  # no replay is queued to race Record


def test_only_a_successful_session_metadata_save_marks_the_live_notes_saved(app_model):
    project = app_model.project.to_local_value()
    app_model._editable_notes_project = project
    app_model.notes = "typed"
    with mock.patch.object(app_model, "_save_metadata"):
        app_model._save_project_metadata(project, session=None, caller="capture_start")
    assert app_model._notes_saved_revision != app_model._notes_revision  # no notes in it
    with mock.patch.object(app_model, "_save_metadata", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            app_model._save_project_metadata(project, caller="NA")
    assert app_model._notes_saved_revision != app_model._notes_revision
    with mock.patch.object(app_model, "_save_metadata"):
        app_model._save_project_metadata(project, caller="NA")
    assert app_model._notes_saved_revision == app_model._notes_revision


def test_live_inference_is_started_with_the_live_queue_cameras_in_queue_order(app_model, system_config):
    """Live pose names its cameras by the queue: primary first, no stimulation-mode stimCam.

    Configured left, right, stimCam with right primary and all three recording, so
    project.camera_names (configuration order, recording cameras) is left, right, stimCam
    and differs from the queue's right, left.
    """
    assert app_model.load_configuration() is True
    # Cameras are named by their ids (here, with no confirmed order, in slot order); the slots
    # say which is which.
    cameras = {camera.camera_id: camera for camera in app_model.reach_cameras}
    left, right, stim = cameras[CameraId.Left], cameras[CameraId.Right], cameras[CameraId.Camera3]
    assert (left.name, right.name, stim.name) == ("camera1", "camera2", "camera3")
    assert (left.nickname, right.nickname, stim.nickname) == ("left", "right", "stimCam")
    for camera in (left, right, stim):
        camera.is_enabled = True
        camera.is_recording_enabled = True
    left._configured_is_primary = False
    right._configured_is_primary = True
    app_model._ensure_reach_primary_camera()
    app_model.project = app_model.make_project_info()
    assert app_model.project.camera_names == ("camera1", "camera2", "camera3")

    started = []

    def start(live_queue, *, camera_names):
        started.append(tuple(camera_names))
        return True

    previous_inference = app_model._inference
    try:
        with mock.patch.object(
            type(app_model), "_is_independent_stim_camera", side_effect=lambda camera: camera is stim,
        ):
            app_model._inference_cameras = app_model._select_inference_cameras()
        app_model._inference_queue = object()
        app_model._inference = SimpleNamespace(is_enabled=True, start=start, stop=lambda: None)

        assert app_model._start_inference_domain(
            reach_synchronization_ready=True, preflight_error=None)
    finally:
        app_model._inference = previous_inference

    assert started == [("camera2", "camera1")]
