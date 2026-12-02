"""The stage scale: DCS and 3D values are true mm, motor positions commanded mm.

A calibration measures motor_scale, the true mm the stage moves per commanded mm. The DCS
records it (stage_scale) and every conversion between DCS and the motor goes through it:
the animal's base position, the intersession shift and the drift monitor. A DCS without
it converts by the axis flips alone, exactly as before. See docs/design/stage-scale.md.
"""
import dataclasses
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from reachaq.app.model.dcs_state import (
    SETTINGS_UNREADABLE, STAGE_SCALE_RECORDING_BLOCKER, STAGE_SCALE_UNUSABLE, STALE_FRAME_BLOCKER,
    STALE_RECORDING_BLOCKER, DcsState,
    dcs_state, stale_reason,
    stage_scale_of,
)
from reachaq.behavior import PelletDeviceProtocol, SystemMachine
from reachaq.core import Offset3DTuple
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.inference.triangulation import MOTOR_FRAME_MARKER

S = 0.9853698555515615  # christielab10, calibration 758099ae
USED = Offset3DTuple(0.48, 19.01, 5.98)
OFFSET = Offset3DTuple(-7.2, 16.1, -8.2)


def _dcs(scale=(S, S, S)):
    return DiamondTriangleOffsetConfig(
        used_position=USED,
        measured_offset=OFFSET,
        diamond_coord=Offset3DTuple(0, 0, 0),
        raw_diamond_coord=Offset3DTuple(10.5, -0.9, 24.9),
        version=DiamondTriangleOffsetConfig.current_config_version,
        calibration_id="758099aeed5f49f49ab9e161fc2a72e7",
        stage_scale=Offset3DTuple(*scale),
        frame=MOTOR_FRAME_MARKER,
    )


def _close(a, b, tol=1e-9):
    return all(math.isclose(x, y, abs_tol=tol) for x, y in zip(a, b))


def test_a_30_mm_dcs_move_commands_30_over_s_on_each_axis():
    dcs = _dcs()
    flips = dcs.flips_motor_diamond
    for axis in range(3):
        target = list(OFFSET)
        target[axis] += 30.0
        motor = dcs.diamond_to_motor(Offset3DTuple(*target))
        expected = list(USED)
        expected[axis] += flips[axis] * 30.0 / S
        assert _close(motor, expected)
        # The stage then moves s * 30 / s = 30 true mm.
        assert math.isclose(abs(motor[axis] - USED[axis]) * S, 30.0)


def test_motor_to_diamond_is_the_inverse_and_reports_true_mm():
    dcs = _dcs(scale=(0.98, 1.01, 0.995))
    for motor in [(0, 0, 0), (12.5, 3.0, 40.0), (-3, 25, 7)]:
        motor = Offset3DTuple(*motor)
        d = dcs.motor_to_diamond(motor)
        assert _close(dcs.diamond_to_motor(d), motor)
        assert _close(d - OFFSET, dcs.flips_motor_diamond * dcs.stage_scale * (motor - USED))


def test_per_axis_conversion_matches_the_full_conversion():
    # set_dcs_x/y/z and the capture's _dcs_axis_to_motor convert one axis with zeros elsewhere.
    dcs = _dcs(scale=(0.98, 1.01, 0.995))
    full = dcs.diamond_to_motor(Offset3DTuple(4.0, -6.0, 9.0))
    assert math.isclose(dcs.diamond_to_motor(Offset3DTuple(4.0, 0, 0)).x, full.x)
    assert math.isclose(dcs.diamond_to_motor(Offset3DTuple(0, -6.0, 0)).y, full.y)
    assert math.isclose(dcs.diamond_to_motor(Offset3DTuple(0, 0, 9.0)).z, full.z)


def test_inference_to_diamond_does_not_depend_on_the_scale():
    # 3D to DCS is true mm to true mm (the misplaced-pellet monitor).
    point = Offset3DTuple(3.0, -2.0, 11.0)
    assert _close(_dcs().inference_to_diamond(point), _dcs(scale=(1, 1, 1)).inference_to_diamond(point))
    dcs = _dcs(scale=(0.98, 1.01, 0.995))
    assert _close(dcs.inference_to_motor(dcs.motor_to_inference(USED + 5)), USED + 5)


def test_motor_delta_is_the_difference_of_two_conversions():
    dcs = _dcs(scale=(0.98, 1.01, 0.995))
    shift = Offset3DTuple(1.0, -2.0, 0.5)
    a = Offset3DTuple(2.0, 3.0, -1.0)
    assert _close(dcs.motor_delta(shift), dcs.diamond_to_motor(a + shift) - dcs.diamond_to_motor(a))


def test_unit_scale_is_exactly_the_flips_conversion():
    dcs = _dcs(scale=(1, 1, 1))
    d = Offset3DTuple(1.25, -3.5, 7.0)
    assert dcs.diamond_to_motor(d) == USED + dcs.flips_motor_diamond * (d - OFFSET)
    assert dcs.motor_to_diamond(USED + 2) == dcs.flips_motor_diamond * Offset3DTuple(2, 2, 2) + OFFSET


@pytest.mark.parametrize("bad", [(0, 1, 1), (1, -1, 1), (1, math.nan, 1), (math.inf, 1, 1),
                                 (0.2, 0.2, 0.2), (1, 1.2, 1), (0.89, 1, 1)])
def test_a_scale_that_is_not_finite_and_within_the_bound_is_refused(bad):
    with pytest.raises(ValueError, match="stage_scale"):
        _dcs(scale=bad)


def test_the_file_round_trips_the_scale(tmp_path):
    path = tmp_path / "dcs.yaml"
    _dcs().to_file(path)
    assert yaml.safe_load(path.read_text())["stage_scale"] == [S, S, S]
    loaded = DiamondTriangleOffsetConfig.from_file(path)
    assert tuple(loaded.stage_scale) == (S, S, S)
    assert loaded.fully_valid


def test_a_file_without_the_key_reads_as_unit_and_is_saved_without_it(tmp_path):
    path = tmp_path / "dcs.yaml"
    _dcs(scale=(1, 1, 1)).to_file(path)
    assert "stage_scale" not in yaml.safe_load(path.read_text())
    loaded = DiamondTriangleOffsetConfig.from_file(path)
    assert tuple(loaded.stage_scale) == (1.0, 1.0, 1.0)
    assert loaded.fully_valid


# Where the DCS gets it: the active calibration's index.

def test_stage_scale_of_a_legacy_calibration_is_unit():
    assert stage_scale_of(None) == (1.0, 1.0, 1.0)


def test_stage_scale_of_an_index_is_its_motor_scale_on_every_axis():
    assert stage_scale_of(SimpleNamespace(id="a", motor_scale=S, stage_axis_scale=None)) == (S, S, S)


def test_stage_scale_of_an_index_with_per_axis_scales_uses_them():
    index = SimpleNamespace(id="a", motor_scale=0.99, stage_axis_scale=(0.98, 1.0, 0.99))
    assert stage_scale_of(index) == (0.98, 1.0, 0.99)


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf, 0.2, 0.89, 1.11, 5.0])
def test_stage_scale_of_a_bad_or_implausible_index_raises(scale):
    with pytest.raises(ValueError, match="stage scale"):
        stage_scale_of(SimpleNamespace(id="a", motor_scale=scale, stage_axis_scale=None))


@pytest.mark.parametrize("per_axis", [(0.98, 1.0), (0.98, math.nan, 1.0), (0.98, 1.0, 1.0, 1.0), (0.98, 1.0, 0.5)])
def test_stage_scale_of_a_bad_per_axis_scale_raises(per_axis):
    with pytest.raises(ValueError, match="stage scale"):
        stage_scale_of(SimpleNamespace(id="a", motor_scale=0.99, stage_axis_scale=per_axis))


def test_stage_scale_of_an_affine_calibration_without_per_axis_scales_warns(caplog):
    index = SimpleNamespace(id="a", motor_scale=0.99, stage_axis_scale=None, capture={"placement": "affine"})
    with caplog.at_level("WARNING"):
        assert stage_scale_of(index) == (0.99, 0.99, 0.99)
    assert "affine" in caplog.text


# A DCS whose recorded scale is not the active calibration's is stale: one saved before the
# scale was recorded would otherwise stay valid and move the stage 1.5 % short.

ACTIVE = SimpleNamespace(id="758099aeed5f49f49ab9e161fc2a72e7", motor_scale=S, stage_axis_scale=None, capture={},
                         format=3)


def test_a_dcs_recording_the_active_scale_is_valid():
    assert dcs_state(_dcs(), ACTIVE) is DcsState.VALID


def test_a_format_3_dcs_needs_the_motor_frame_as_well_as_the_scale():
    # The two are independent: a pair-frame DCS with the right scale is still stale, and its
    # reason is the frame (redo DCS), not the scale.
    unmarked = dataclasses.replace(_dcs(), frame=None)
    assert dcs_state(unmarked, ACTIVE) is DcsState.STALE
    assert stale_reason(unmarked, ACTIVE) == STALE_FRAME_BLOCKER
    assert dcs_state(unmarked, SimpleNamespace(**{**vars(ACTIVE), "format": 2})) is DcsState.VALID


def test_a_dcs_saved_before_the_scale_was_recorded_is_stale():
    assert dcs_state(_dcs(scale=(1, 1, 1)), ACTIVE) is DcsState.STALE


def test_a_unit_dcs_is_valid_under_a_calibration_measuring_unit_scale():
    assert dcs_state(_dcs(scale=(1, 1, 1)), SimpleNamespace(**{**vars(ACTIVE), "motor_scale": 1.0})) is DcsState.VALID


def test_any_dcs_is_stale_when_the_active_scale_is_unusable():
    assert dcs_state(_dcs(), SimpleNamespace(**{**vars(ACTIVE), "motor_scale": 0.5})) is DcsState.STALE


def test_a_file_with_an_unusable_scale_does_not_load(tmp_path):
    path = tmp_path / "dcs.yaml"
    _dcs().to_file(path)
    data = yaml.safe_load(path.read_text())
    data["stage_scale"] = [0.0, 1.0, 1.0]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="stage_scale"):
        DiamondTriangleOffsetConfig.from_file(path)


# The intersession shift (DCS, true mm) becomes relative SETs (commanded mm).

def _machine(dcs):
    device = mock.create_autospec(PelletDeviceProtocol)
    device.refuse_shift_outside_travel.return_value = False
    algo = SimpleNamespace(intersession_pellet_shift_enabled=True, diamond_triangle_config=dcs)
    return SimpleNamespace(_algorithm=algo, _pellet_device=device), device


def test_the_shift_is_sent_divided_by_the_stage_scale():
    machine, device = _machine(_dcs())
    shift = Offset3DTuple(1.0, 6.0, 0.0)
    assert SystemMachine._apply_processed_shift_xyz(machine, shift) is None
    flips = DiamondTriangleOffsetConfig.flips_motor_diamond
    (delta,), _ = device.refuse_shift_outside_travel.call_args
    assert _close(delta, (flips[0] / S, 6.0 * flips[1] / S, 0.0))
    (x,), _ = device.set_x.call_args
    (y,), _ = device.set_y.call_args
    assert math.isclose(x, flips[0] / S) and math.isclose(y, 6.0 * flips[1] / S)
    device.set_z.assert_not_called()


def test_the_shift_is_refused_without_a_dcs():
    # The DCS is held off (stale, or live 3D off) after the session's send position was taken.
    machine, device = _machine(None)
    assert "no coordinate system" in SystemMachine._apply_processed_shift_xyz(machine, Offset3DTuple(1.0, 6.0, 0.0))
    device.refuse_shift_outside_travel.assert_not_called()
    device.set_x.assert_not_called()
    device.set_y.assert_not_called()


def test_the_shift_with_a_unit_dcs_is_sent_as_before():
    machine, device = _machine(_dcs(scale=(1, 1, 1)))
    assert SystemMachine._apply_processed_shift_xyz(machine, Offset3DTuple(1.0, 6.0, 0.0)) is None
    flips = DiamondTriangleOffsetConfig.flips_motor_diamond
    device.set_x.assert_called_once_with(1.0 * flips[0], absolute=False, sender="processed_shift_xyz")
    device.set_y.assert_called_once_with(6.0 * flips[1], absolute=False, sender="processed_shift_xyz")


# Drift: the triangle - diamond offset (true mm) against the motor position (commanded mm).

def test_no_drift_when_the_stage_moved_s_true_mm_per_commanded_mm():
    dcs = _dcs()
    flips = dcs.flips_motor_diamond
    commanded = Offset3DTuple(5.0, -8.0, 12.0)
    motor = USED + commanded
    # What the cameras see: the triangle moved s * commanded along each axis, signed into DCS.
    offset = OFFSET + flips * commanded * S
    assert _close(dcs.diamond_to_motor(offset) - motor, (0, 0, 0))
    # The flips-only conversion called the same stage 1.5 % short.
    unit = _dcs(scale=(1, 1, 1))
    drift = unit.diamond_to_motor(offset) - motor
    assert _close(drift, commanded * (S - 1), tol=1e-9)


def test_a_reference_copy_with_the_same_scale_keeps_the_dcs_valid():
    # A copy duplicates its parent's index, scale included (fit_lineage ids).
    copy = SimpleNamespace(**{**vars(ACTIVE), "id": "copy"})
    assert dcs_state(_dcs(), copy, (ACTIVE.id,)) is DcsState.VALID


# The operator is told the cause.

def test_stale_reason_names_another_calibration():
    other = SimpleNamespace(**{**vars(ACTIVE), "id": "other"})
    assert stale_reason(_dcs(), other) == STALE_RECORDING_BLOCKER


def test_stale_reason_names_the_missing_stage_scale():
    assert stale_reason(_dcs(scale=(1, 1, 1)), ACTIVE) == STAGE_SCALE_RECORDING_BLOCKER


def test_stale_reason_names_an_unusable_calibration_scale():
    reason = stale_reason(_dcs(), SimpleNamespace(**{**vars(ACTIVE), "motor_scale": 0.5}))
    assert reason.startswith(STAGE_SCALE_UNUSABLE) and "0.5" in reason


def test_no_stale_reason_when_valid():
    assert stale_reason(_dcs(), ACTIVE) is None
    assert stale_reason(None, ACTIVE) is None


# The stage scale measured on the rig (library settings) replaces the calibration's.

MEASURED = {"stage_axis_scale": [0.9853, 0.9986, 0.9873]}


def test_the_measured_setting_replaces_the_calibration_scale():
    assert stage_scale_of(ACTIVE, MEASURED) == (0.9853, 0.9986, 0.9873)


def test_the_measured_setting_does_not_apply_to_a_legacy_calibration():
    assert stage_scale_of(None, MEASURED) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("bad", [[0.98, 1.0], [0.98, "x", 1.0], [0.98, 1.0, 1.5], 0.98, [0.98, math.nan, 1.0]])
def test_a_bad_measured_setting_raises_naming_it(bad):
    with pytest.raises(ValueError, match="stage_axis_scale"):
        stage_scale_of(ACTIVE, {"stage_axis_scale": bad})


def test_a_dcs_recording_the_measured_scale_is_valid_and_one_recording_the_calibration_scale_is_stale():
    assert dcs_state(_dcs(scale=(0.9853, 0.9986, 0.9873)), ACTIVE, (), MEASURED) is DcsState.VALID
    assert dcs_state(_dcs(), ACTIVE, (), MEASURED) is DcsState.STALE
    assert stale_reason(_dcs(), ACTIVE, (), MEASURED) == STAGE_SCALE_RECORDING_BLOCKER


def test_a_bad_measured_setting_holds_every_dcs_stale_with_its_reason():
    reason = stale_reason(_dcs(), ACTIVE, (), {"stage_axis_scale": [2, 2, 2]})
    assert reason.startswith(STAGE_SCALE_UNUSABLE) and "stage_axis_scale" in reason


def test_a_per_axis_scale_moves_each_axis_by_its_own_factor():
    dcs = _dcs(scale=(0.9853, 0.9986, 0.9873))
    delta = dcs.motor_delta(Offset3DTuple(30.0, 30.0, 29.0))
    flips = dcs.flips_motor_diamond
    assert _close(delta, (flips[0] * 30.0 / 0.9853, flips[1] * 30.0 / 0.9986, flips[2] * 29.0 / 0.9873))


# An unreadable settings.yaml hides any stage_axis_scale: refused, never the calibration's scale.

def test_unreadable_settings_refuse_the_scale_instead_of_falling_back():
    with pytest.raises(ValueError, match="cannot be read"):
        stage_scale_of(ACTIVE, {SETTINGS_UNREADABLE: "YAML error: x"})
    assert stale_reason(_dcs(), ACTIVE, (), {SETTINGS_UNREADABLE: "YAML error: x"}).startswith(STAGE_SCALE_UNUSABLE)


@pytest.mark.parametrize("text, unreadable", [
    (None, False), ("", False), ("live3d: true\n", False),
    ("stage_axis_scale: [0.98, 1.0\n", True), ("- a list\n", True),
])
def test_unreadable_settings_are_told_from_missing_or_empty(tmp_path, text, unreadable):
    from reachaq.app.model.app_model import _unreadable_settings

    path = tmp_path / "settings.yaml"
    if text is not None:
        path.write_text(text)
    assert bool(_unreadable_settings(path)) is unreadable


def test_the_app_reads_the_scale_with_the_calibration_and_marks_an_unreadable_file(app_model):
    from reachaq.inference.multires_calibration.library import settings_path

    path = settings_path(app_model.calibration_library_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stage_axis_scale: [0.9853, 0.9986, 0.9873]\n")
    app_model.reload_calib(app_model.active_calibration_dir)
    assert app_model.stage_scale_settings == {"stage_axis_scale": [0.9853, 0.9986, 0.9873]}
    path.write_text("stage_axis_scale: [0.98, 1.0\n")
    app_model.reload_calib(app_model.active_calibration_dir)
    assert SETTINGS_UNREADABLE in app_model.stage_scale_settings


def test_settings_writes_refuse_an_unreadable_file_instead_of_erasing_it(app_model):
    from reachaq.inference.multires_calibration.library import settings_path

    path = settings_path(app_model.calibration_library_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    corrupt = "stage_axis_scale: [0.98, 1.0\n"
    path.write_text(corrupt)
    with pytest.raises(OSError, match="cannot be read"):
        app_model.update_moved_camera_check("reference_image", enabled=True)
    assert path.read_text() == corrupt


def test_a_hand_edited_scale_outside_the_bound_cannot_be_loaded(tmp_path):
    # The pellet-delivery app and the calibration capture read the file directly, with no
    # staleness check: the bound must hold at load.
    path = tmp_path / "dcs.yaml"
    _dcs().to_file(path)
    data = yaml.safe_load(path.read_text())
    data["stage_scale"] = [0.2, 0.2, 0.2]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="stage_scale"):
        DiamondTriangleOffsetConfig.from_file(path)


def test_a_dcs_recording_a_scale_under_a_legacy_calibration_is_stale():
    legacy = dataclasses.replace(_dcs(), calibration_id=None)
    assert dcs_state(legacy, None) is DcsState.STALE
    assert stale_reason(legacy, None) == STAGE_SCALE_RECORDING_BLOCKER
    assert dcs_state(dataclasses.replace(legacy, stage_scale=Offset3DTuple(1, 1, 1)), None) is DcsState.VALID


@pytest.mark.parametrize("bad", [None, "111", [True, True, True], ["0.98", "1.0", "0.99"]])
def test_a_measured_setting_that_is_not_three_plain_numbers_is_refused(bad):
    with pytest.raises(ValueError, match="stage_axis_scale"):
        stage_scale_of(ACTIVE, {"stage_axis_scale": bad})
