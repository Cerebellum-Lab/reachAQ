"""The pellet-delivery tool takes the acquisition app's DCS decision (Ben, 2026-12-01).

It loads the DCS file on its own, so after a new 3D calibration it kept converting with an
old or stale DCS. Now the DCS converts only when the acquisition app would use it: measured
against the active calibration's fit, with its stage scale, fully valid. Otherwise moves given
in DCS are refused with the reason the app gives; motor moves stay allowed.
"""

import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from reachaq.app.model.dcs_state import (
    DCS_FILE_UNUSABLE, NO_DCS_FILE, STAGE_SCALE_RECORDING_BLOCKER, STALE_RECORDING_BLOCKER, library_dcs_gate,
)
from reachaq.core import ObservableObject, Offset3DTuple, SystemCommandKind
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.device.coordinate_system import CoordinateSystem
from reachaq.inference.multires_calibration.library import add_entry, library_root, set_active, settings_path
from reachaq.pellet_delivery.model.app_model import AppModel
from reachaq.pellet_delivery.view.pellet_control import PelletControl

FORMAT2 = Path(__file__).parent / "inference" / "multires_format2_calibration"
FORMAT2_ID = "2692b0b23fa2499f8189447f9631aa4a"  # motor_scale 1.0


def _library(tmp_path) -> Path:
    """A configuration location whose calibration library has the format-2 fixture active."""
    config = tmp_path / "reachAQ"
    root = library_root(config)
    built = tmp_path / "built" / FORMAT2_ID
    shutil.copytree(FORMAT2, built)
    assert add_entry(root, built) == FORMAT2_ID
    set_active(root, FORMAT2_ID, by="test")
    return config


def _dcs(path: Path, calibration_id=FORMAT2_ID, **overrides) -> Path:
    zero = Offset3DTuple(0.0, 0.0, 0.0)
    values = dict(used_position=Offset3DTuple(7.0, 4.5, 6.5), measured_offset=Offset3DTuple(4.7, -34.0, -8.4),
                  diamond_coord=zero, raw_diamond_coord=zero,
                  version=DiamondTriangleOffsetConfig.current_config_version, calibration_id=calibration_id)
    values.update(overrides)
    DiamondTriangleOffsetConfig(**values).to_file(path)
    return path


def _model(config: Path, dcs_path: Path) -> AppModel:
    model = object.__new__(AppModel)
    ObservableObject.__init__(model)
    model._diamond_triangle_config_path = dcs_path
    model._configuration_location = config
    model._diamond_triangle_config = None
    model._dcs_unavailable_reason = None
    model._last_command = None
    model.reload_dcs()
    return model


def test_a_dcs_measured_against_the_active_calibration_converts(tmp_path):
    config = _library(tmp_path)
    model = _model(config, _dcs(tmp_path / "dcs.yaml"))
    assert model.dcs_unavailable_reason is None
    assert model.to_motor_coordinates(Offset3DTuple(4.7, -34.0, -8.4)) == Offset3DTuple(7.0, 4.5, 6.5)


def test_a_dcs_of_another_calibration_is_refused_with_the_apps_reason(tmp_path):
    config = _library(tmp_path)
    model = _model(config, _dcs(tmp_path / "dcs.yaml", calibration_id="f" * 32))
    assert model.dcs_unavailable_reason == STALE_RECORDING_BLOCKER
    assert all(math.isnan(v) for v in model.to_motor_coordinates(Offset3DTuple(1.0, 2.0, 3.0)))


def test_a_dcs_with_another_stage_scale_is_refused(tmp_path):
    config = _library(tmp_path)
    settings_path(library_root(config)).write_text("stage_axis_scale: [0.9853, 0.9986, 0.9873]\n")
    model = _model(config, _dcs(tmp_path / "dcs.yaml"))  # records scale 1
    assert model.dcs_unavailable_reason == STAGE_SCALE_RECORDING_BLOCKER


def test_an_unusable_dcs_file_is_refused_with_its_reason(tmp_path):
    config = _library(tmp_path)
    path = _dcs(tmp_path / "dcs.yaml")
    data = yaml.safe_load(path.read_text())
    data["stage_scale"] = [0.2, 0.2, 0.2]
    path.write_text(yaml.safe_dump(data))
    model = _model(config, path)
    reason = model.dcs_unavailable_reason
    assert reason.startswith(DCS_FILE_UNUSABLE) and "stage_scale" in reason


def test_a_dcs_file_that_is_not_fully_valid_is_refused(tmp_path):
    config = _library(tmp_path)
    model = _model(config, _dcs(tmp_path / "dcs.yaml", version=1))
    assert model.dcs_unavailable_reason == f"{DCS_FILE_UNUSABLE} (version 1, expected 2)"


def test_no_dcs_file_is_refused(tmp_path):
    config = _library(tmp_path)
    model = _model(config, tmp_path / "absent.yaml")
    assert model.dcs_unavailable_reason == NO_DCS_FILE


def test_no_active_calibration_is_refused(tmp_path):
    cfg, reason = library_dcs_gate(tmp_path / "empty", _dcs(tmp_path / "dcs.yaml"))
    assert cfg is None and "no active 3D calibration" in reason


def test_redoing_dcs_is_taken_at_the_next_reload(tmp_path):
    config = _library(tmp_path)
    path = _dcs(tmp_path / "dcs.yaml", calibration_id="f" * 32)
    model = _model(config, path)
    assert model.dcs_unavailable_reason
    _dcs(path)
    model.reload_dcs()
    assert model.dcs_unavailable_reason is None


def _control(model, coordinate_system):
    combo = SimpleNamespace(currentData=lambda: coordinate_system)
    return SimpleNamespace(_app_model=model, _combo_coordinate_system=combo)


def test_a_move_given_in_dcs_is_refused_and_the_reason_shown(tmp_path):
    config = _library(tmp_path)
    model = _model(config, _dcs(tmp_path / "dcs.yaml", calibration_id="f" * 32))
    control = _control(model, CoordinateSystem.Diamond)
    with mock.patch("reachaq.pellet_delivery.view.pellet_control.QMessageBox") as box:
        assert PelletControl._to_motor(control, Offset3DTuple(1.0, 2.0, 3.0)) is None
    shown = box.warning.call_args.args[2]
    assert STALE_RECORDING_BLOCKER in shown and "Motor moves are still allowed" in shown


def test_motor_moves_stay_allowed(tmp_path):
    config = _library(tmp_path)
    model = _model(config, _dcs(tmp_path / "dcs.yaml", calibration_id="f" * 32))
    control = _control(model, CoordinateSystem.Motor)
    with mock.patch("reachaq.pellet_delivery.view.pellet_control.QMessageBox") as box:
        assert PelletControl._to_motor(control, Offset3DTuple(1.0, 2.0, 3.0)) == Offset3DTuple(1.0, 2.0, 3.0)
    box.warning.assert_not_called()
    with mock.patch.object(model, "_send_command") as send:
        model.set_x(12.5)
    send.assert_called_once()
    assert send.call_args.args[:2] == (SystemCommandKind.SET_X, 12.5)


def test_a_nan_move_is_refused_by_the_model_too(tmp_path):
    config = _library(tmp_path)
    model = _model(config, tmp_path / "absent.yaml")
    with mock.patch.object(model, "_send_command") as send:
        assert model.set_y(model.to_motor_coordinates(Offset3DTuple(0.0, 1.0, 0.0)).y) is None
    send.assert_not_called()


def _wired_control(model, coordinate_system, value=5.0):
    spin = SimpleNamespace(value=lambda: value)
    control = _control(model, coordinate_system)
    control._x_pos = control._y_pos = control._z_pos = spin
    control._to_motor = lambda xyz: PelletControl._to_motor(control, xyz)
    control._send_axis = lambda command, axis: PelletControl._send_axis(control, command, axis)
    return control


def test_a_set_button_in_dcs_sends_nothing_while_refused_and_the_converted_axis_once_usable(tmp_path):
    config = _library(tmp_path)
    path = _dcs(tmp_path / "dcs.yaml", calibration_id="f" * 32)
    model = _model(config, path)
    control = _wired_control(model, CoordinateSystem.Diamond, value=4.7)
    with mock.patch.object(model, "_send_command") as send, \
            mock.patch("reachaq.pellet_delivery.view.pellet_control.QMessageBox"):
        PelletControl._set_x(control)
        send.assert_not_called()
        # DCS redone in reachAQ while the tool stays connected: the next move takes it.
        _dcs(path)
        PelletControl._set_x(control)
    send.assert_called_once()
    assert send.call_args.args[:2] == (SystemCommandKind.SET_X, 7.0)


def test_a_dcs_that_goes_stale_while_connected_is_refused_at_the_next_move(tmp_path):
    config = _library(tmp_path)
    path = _dcs(tmp_path / "dcs.yaml")
    model = _model(config, path)
    assert model.dcs_unavailable_reason is None
    # A new active calibration's settings measure another stage scale.
    settings_path(library_root(config)).write_text("stage_axis_scale: [0.9853, 0.9986, 0.9873]\n")
    control = _wired_control(model, CoordinateSystem.Diamond)
    with mock.patch.object(model, "_send_command") as send, \
            mock.patch("reachaq.pellet_delivery.view.pellet_control.QMessageBox") as box:
        PelletControl._move_y(control)
    send.assert_not_called()
    assert STAGE_SCALE_RECORDING_BLOCKER in box.warning.call_args.args[2]
