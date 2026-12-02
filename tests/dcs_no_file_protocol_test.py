"""Ordered protocols with no DCS file (Ben, 2026-12-01).

Only motor positions can be sent: a center-lane trial at the animal's motor base runs; a trial
that uses a left or right lane offset, automatic positioning, a manual shift, a training-plan
pellet offset or an animal position given in DCS is refused, and Record is blocked with the row
and the reason. Before, those DCS values went to the motor unconverted: no flips (so y and z went
the wrong way), no DCS reference and no stage scale.
"""

from types import SimpleNamespace

import pytest

from reachaq.app.model.app_model_status import SessionRecordingStatus
from reachaq.app.model.dcs_state import DcsState
from reachaq.app.model.trial_protocol_repository import TrialProtocolRepository
from reachaq.app.model.trial_protocol_schedule import ProtocolPatch, TrialProtocolDocument
from reachaq.behavior.training import TrainingPlan, parse_plan
from reachaq.core import Offset3DTuple
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig

LANE = Offset3DTuple(0.0, 2.0, -1.5)  # a right lane offset on y and z, in DCS


def _protocol(app_model, tmp_path, *, is_pellet_dcs=False, **row):
    app_model._trial_protocol_repository = TrialProtocolRepository(tmp_path)
    app_model.save_ordered_protocol(TrialProtocolDocument(
        protocol_id="nodcs", name="No DCS", trial_count=1,
        defaults=ProtocolPatch.from_mapping({"enabled": True, **row}),
    ))
    app_model._selected_animal = SimpleNamespace(
        name="m1", pellet_x=1.0, pellet_y=2.0, pellet_z=3.0, is_pellet_dcs=is_pellet_dcs, target_y_limit=None)
    app_model.behavior.algorithm.active_config.pellet_delivery.lane_right_offset_dcs = LANE
    _previous, token = app_model._recording_session.begin_record("session001", {})
    app_model._recording_session.transition(
        SessionRecordingStatus.RECORDING, expected=(SessionRecordingStatus.ARMING,), token=token)
    app_model._protocol_session_seed = 7
    return token


def _use_unit_dcs(app_model):
    zero = Offset3DTuple(0.0, 0.0, 0.0)
    app_model.behavior.algorithm.diamond_triangle_config = DiamondTriangleOffsetConfig(
        used_position=zero, measured_offset=zero, diamond_coord=zero, raw_diamond_coord=zero,
        version=DiamondTriangleOffsetConfig.current_config_version)


def _blocker(app_model):
    return [line for line in app_model.recording_blockers if "no coordinate system file" in line]


def test_a_center_lane_trial_at_the_motor_base_runs(app_model, tmp_path):
    token = _protocol(app_model, tmp_path)
    assert app_model.dcs_state is DcsState.MISSING
    assert _blocker(app_model) == []
    recipe = app_model._compile_protocol_trial(token, 1)
    assert recipe.resolved_motor_target == (1.0, 2.0, 3.0)


def test_the_y_z_lane_offset_is_refused_with_no_dcs_and_flipped_with_one(app_model, tmp_path):
    token = _protocol(app_model, tmp_path, position_lane="right")
    expected = "Trial 1 uses the right lane offset, which is given in the coordinate system"
    with pytest.raises(RuntimeError, match=expected):
        app_model._compile_protocol_trial(token, 1)
    assert len(_blocker(app_model)) == 1 and _blocker(app_model)[0].startswith(expected)
    # With a DCS the same trial goes where the lane says: y and z flip into motor axes. The
    # identity map would have sent (1, 4, 1.5), the wrong way on both.
    _use_unit_dcs(app_model)
    assert _blocker(app_model) == []
    assert app_model._compile_protocol_trial(token, 1).resolved_motor_target == (1.0, -4.0, -1.5)


@pytest.mark.parametrize("row, part", [
    ({"position_mode": "reach_derived_automatic"}, "automatic positioning"),
    ({"position_mode": "fixed_manual", "shift_y_mm": 0.5}, "a manual pellet shift"),
])
def test_a_dcs_valued_row_is_refused_and_blocks_record(app_model, tmp_path, row, part):
    token = _protocol(app_model, tmp_path, **row)
    message = f"Trial 1 uses {part}, which is given in the coordinate system, and there is no coordinate system file"
    with pytest.raises(RuntimeError) as refused:
        app_model._compile_protocol_trial(token, 1)
    assert str(refused.value) == message
    assert _blocker(app_model) == [message]


def test_a_dcs_animal_position_is_refused(app_model, tmp_path):
    token = _protocol(app_model, tmp_path, is_pellet_dcs=True)
    with pytest.raises(RuntimeError, match="m1's pellet position"):
        app_model._compile_protocol_trial(token, 1)
    assert _blocker(app_model)


def test_a_training_plan_offset_is_refused_and_blocks_record(app_model, tmp_path):
    token = _protocol(app_model, tmp_path)
    plan = TrainingPlan(parse_plan({"schemaVersion": 1, "planId": "p", "phases": [
        {"phaseId": "p0", "trialActions": [], "device": {"sendOffset": {"y": -1.0}}}]}))
    algorithm = SimpleNamespace(pellet_delivery_enabled=True, pellet_cover_enabled=False,
                                intersession_pellet_shift_enabled=True)
    app_model._protocol_runner.attach(plan, algorithm, object())
    with pytest.raises(RuntimeError, match="Trial 1 uses a training-plan pellet offset"):
        app_model._compile_protocol_trial(token, 1)
    assert _blocker(app_model) == [
        "Training plan phase p0 moves the pellet target, which is given in the coordinate system, and there is "
        "no coordinate system file"]
