"""reload_calib loads a calibration for live 3D at the live frames' pixels.

Live frames reach inference pooled to the base capture, so each camera's configured
base geometry is its pixel space. A format-3 calibration gives live 3D any 2 or more of
its calibrated cameras, matched by serial and bound by name, each at its own geometry:
a geometry the calibration has no file for is derived from its sensor fit, never
substituted by another preset's. A geometry that cannot be read turns live 3D off with
the reason shown to the operator. A legacy calibration loads as before. A missing camera_offsets.pkl, which a fresh calibration has until
DCS is redone, gives zero offsets instead of a crash.
"""

import dataclasses
import hashlib
import json
import logging
import os
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional
from unittest import mock

import cv2
import numpy as np
import pytest
import yaml

import top_fixtures
from reachaq.behavior import BehaviorAlgorithm
from reachaq.core import CameraConfiguration, CameraId
from reachaq.core.configuration import DEFAULT_3D_CALIB_DIR_NAME
from reachaq.core.logging import unregister_fatal_exception_callback
from reachaq.inference.analysis.prepare_jetson_data import DEFAULT_CAM_OFFSET_FILE_NAME
from reachaq.inference.multires_calibration import store
from reachaq.inference.multires_calibration.fit import BoardSpec, CaptureCamera
from reachaq.inference.multires_calibration.geometry import PresetGeometry, presets_from_base
from reachaq.inference.multires_calibration.report import CameraVerdict, QualityReport
from reachaq.inference.multires_calibration import library
from reachaq.inference.multires_calibration.geometry import map_intrinsics, sensor_to_preset_points
from reachaq.inference.pose_algorithm import PoseAlgorithm
from reachaq.inference.multires_calibration.products import motor_to_inference_signs
from multires_calibration_fakes import BASE, FIT
from reachaq.app.model.app_model import AppModel, SetupDifference


BASE_PARAMS = dict(hbin=4, vbin=4, width=256, height=256, offsetx=52, offsety=6)
PARTS = ['Pellet', 'RH_flat', 'RH_spread', 'RH_grab', 'LH_flat', 'LH_spread', 'LH_grab',
         'Star', 'Tongue_mid', 'Tongue_tip', 'Nose', 'Triangle', 'Mouth', 'Diamond']
ZERO_OFFSETS = {"x_off": 0.0, "y_off": 0.0, "z_off": 0.0}
_REPORT = QualityReport(created="2026-10-20T12:00:00-06:00", verdict="pass", metrics=[],
                        thresholds={}, notes=[])


def _write_multires(folder: Path, base=BASE, *, binnings=(4, 2, 1), offsets=None) -> Path:
    folder.parent.mkdir(parents=True, exist_ok=True)
    store.write_calibration(folder, fit=FIT, presets=presets_from_base(base, binnings),
                            board=BoardSpec(), report=_REPORT, capture={})
    if offsets is not None:
        with (folder / DEFAULT_CAM_OFFSET_FILE_NAME).open("wb") as fh:
            pickle.dump(offsets, fh)
    return folder


def _legacy_copy_without_offsets(calib_dir: Path, tmp_path: Path, folder: Optional[Path] = None) -> Path:
    folder = folder or tmp_path / "legacy" / DEFAULT_3D_CALIB_DIR_NAME
    (folder / "camera_matrix").mkdir(parents=True)
    for name in ("camera_matrix/stereo_params.pickle", "calibration_userset.yaml"):
        shutil.copyfile(calib_dir / name, folder / name)
    # The camera names come from the source videos' file names alone.
    (folder / "source_videos").mkdir()
    for video in (calib_dir / "source_videos").iterdir():
        (folder / "source_videos" / video.name).touch()
    return folder


def _configure_live_pair(app_model, **params):
    """Configure left and right at the same params: live 3D needs the pair at one geometry."""
    for camera, camera_id in ((app_model.left_camera, CameraId.Left), (app_model.right_camera, CameraId.Right)):
        camera.load_configuration(
            CameraConfiguration(id=camera_id, name=str(camera_id), scheme="random", params=dict(params)))


def _save_live_pair_params(system_config, trainer_config_dir, **params):
    """Set the left and right cameras' params in the configuration file load_configuration reads."""
    for camera in system_config.cameras:
        if camera.id in (CameraId.Left, CameraId.Right):
            camera.params = {**camera.params, **params}
    system_config.save_default(trainer_config_dir)


def _entry_of(app_model, legacy_or_format2_folder: Path) -> Path:
    """The library entry the app imported `legacy_or_format2_folder` as, which it then loads."""
    root = library.library_root(Path(app_model._preferences.configuration_location))
    entry = root / library.active_id(root)
    assert entry.is_dir() and legacy_or_format2_folder.is_dir()
    return entry


def _calibration_errors(on_error):
    return [call.args[1] for call in on_error.call_args_list if call.args[0] == "3D calibration"]


def _assert_live_matches_reference(algorithm, seed=0):
    """Live 3D runs and agrees with the reference on one confident frame per camera."""
    count = len(algorithm._measure_offset_parts)
    data = np.random.default_rng(seed).uniform(20.0, 230.0, size=(2, 1, count, 3))
    data[:, :, :, 2] = 1.0
    detection = [data[0], data[1]]
    live_raw, live_3d = algorithm._compute_3d_locations(detection)
    ref_raw, ref_3d = algorithm._reference_3d_locations(detection)
    assert live_3d and sorted(map(str, live_3d)) == sorted(map(str, ref_3d))
    for live, ref in ((live_raw, ref_raw), (live_3d, ref_3d)):
        for part, value in live.items():
            assert tuple(value) == pytest.approx(tuple(ref[part]), rel=1e-9)


def _assert_same_frame(actual, preset_transform):
    """Format-3 live 3D is in the motor frame: M is diag(signs). The preset's pair-frame M orients
    the same displacements (triangulation_test), but is not the same matrix."""
    del preset_transform
    np.testing.assert_array_equal(actual, np.diag(np.asarray(motor_to_inference_signs(), float)))


def _preset_pixels(X, cam, geometry=BASE):
    m = FIT.cameras[cam]
    return sensor_to_preset_points(cv2.projectPoints(X, m.rvec, m.tvec, m.K, m.dist)[0].reshape(-1, 2), geometry)


def _motor_points(count, geometry=BASE):
    """`count` motor-frame points near the origin that both FIT cameras see inside `geometry`."""
    grid = np.stack(np.meshgrid(*[np.linspace(-3.0, 3.0, 5)] * 3), axis=-1).reshape(-1, 3)
    inside = np.ones(len(grid), bool)
    for cam in ("left", "right"):
        uv = _preset_pixels(grid, cam, geometry)
        inside &= (uv >= 0).all(axis=1) & (uv[:, 0] <= geometry.width - 1) & (uv[:, 1] <= geometry.height - 1)
    assert inside.sum() >= count
    return grid[inside][:count]


def _assert_live_matches_pair_path(algorithm, folder, geometry=BASE):
    """N-camera live 3D runs on consistent views and agrees with the preset's left-right pair path."""
    algorithm.initialize(PARTS)
    preset = store.load_preset(folder, geometry)
    pair = PoseAlgorithm(stereo_params=preset.stereo_params, frame_transform=preset.frame_transform,
                         cam_names=["left", "right"], cam_offsets=dict(algorithm.cam_offsets))
    pair.initialize(PARTS)
    X = _motor_points(len(PARTS), geometry)
    frames = {cam: [np.column_stack([_preset_pixels(X, cam, geometry), np.ones(len(X))])] for cam in ("left", "right")}
    queue = ("left", "right")
    ours = algorithm.process_frames(frames["left"], frames["right"], pairs_3d_offsets=(), camera_names=queue)
    theirs = pair.process_frames(frames["left"], frames["right"], pairs_3d_offsets=(), camera_names=queue)
    assert ours.locations_3d and set(ours.locations_3d) == set(theirs.locations_3d)
    # Raw: ours is the motor frame, the pair path's its rectified-left frame. Oriented: the same
    # displacements; the origins differ because the offsets are in different frames.
    R1 = np.asarray(preset.stereo_params.matrix["R1"], float)
    R_l, t_l = cv2.Rodrigues(FIT.cameras["left"].rvec)[0], np.asarray(FIT.cameras["left"].tvec, float).ravel()
    anchor = next(iter(theirs.locations_3d))
    for part in theirs.locations_3d:
        pair_in_motor = R_l.T @ (R1.T @ np.array(tuple(theirs.raw_loc_3d[part])) - t_l)
        np.testing.assert_allclose(tuple(ours.raw_loc_3d[part]), pair_in_motor, atol=1e-3)
        np.testing.assert_allclose(np.subtract(tuple(ours.locations_3d[part]), tuple(ours.locations_3d[anchor])),
                                   np.subtract(tuple(theirs.locations_3d[part]), tuple(theirs.locations_3d[anchor])),
                                   atol=1e-3)


def _live_names(algorithm):
    return [camera.name for camera in algorithm.live_cameras]


def test_reload_selects_the_base_preset(app_model, tmp_path):
    # A base other than SpinCam's defaults, so the preset can only come from the configuration,
    # and the 1024 preset written first, so taking the first preset would be caught.
    base = PresetGeometry(4, 256, 256, 40, 10)
    offsets = {"x_off": 1.5, "y_off": -2.0, "z_off": 140.0, "frame": "motor"}
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME, base, binnings=(1, 2, 4),
                             offsets=offsets)
    _configure_live_pair(app_model, hbin=4, vbin=4, width=256, height=256, offset_x=40, offset_y=10)
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    on_error.assert_not_called()

    algorithm = app_model._pose_algorithm
    expected = store.load_preset(folder, base)
    assert _live_names(algorithm) == ["left", "right"]
    for camera, i in zip(algorithm.live_cameras, (1, 2)):
        np.testing.assert_allclose(camera.matrix, expected.stereo_params.matrix[f"cameraMatrix{i}"], atol=1e-9)
    _assert_same_frame(algorithm.frame_transform, expected.frame_transform)
    assert algorithm.cam_offsets == offsets
    # The angles, the square size and the stereo pair belong to legacy and format-2 calibrations.
    assert algorithm.calib_metadata is None and algorithm.square_size is None and algorithm.stereo_params is None
    assert algorithm._live_3d_reason() is None
    assert app_model.active_calibration_dir == folder
    assert app_model.active_calibration_index == store.load_index(folder)
    _assert_live_matches_pair_path(algorithm, folder, base)


def test_the_default_is_the_library_s_active_entry_imported_on_first_load(app_model, user_pref):
    # A rig from before the library: its 4mm_6r_8c_4x folder is imported and made active.
    folder = _write_multires(Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME)
    _configure_live_pair(app_model, **BASE_PARAMS)
    app_model.reload_calib(None)
    entry = _entry_of(app_model, folder)
    assert entry.name == store.load_index(folder).id
    assert app_model.active_calibration_dir == entry
    assert app_model._pose_algorithm.frame_transform is not None
    # The old folder is only read.
    assert store.load_index(folder) == store.load_index(entry)


def test_a_geometry_with_no_preset_is_derived_not_substituted(app_model, tmp_path):
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
    # The operator moved the ROI: no preset of this calibration has these pixels, so the
    # calibration is derived at exactly these pixels from its sensor fit.
    _configure_live_pair(app_model, **{**BASE_PARAMS, "offsetx": 0, "offsety": 0})
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    assert _calibration_errors(on_error) == []
    algorithm = app_model._pose_algorithm
    assert algorithm._live_3d_reason() is None and _live_names(algorithm) == ["left", "right"]
    np.testing.assert_allclose(algorithm.live_cameras[0].matrix,
                               map_intrinsics(FIT.cameras["left"].K, PresetGeometry(4, 256, 256, 0, 0)))
    assert app_model.active_calibration_dir == folder


def test_a_geometry_that_cannot_be_read_disables_3d_with_message(app_model, tmp_path):
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
    _configure_live_pair(app_model, **{**BASE_PARAMS, "vbin": 2})
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    message, = _calibration_errors(on_error)
    assert "hbin=4 vbin=2" in message
    algorithm = app_model._pose_algorithm
    assert not algorithm.has_live_3d and algorithm._live_3d_reason() == "no stereo params"
    # 2D pose keeps working.
    algorithm.initialize(PARTS)
    frame = np.column_stack([np.linspace(20.0, 230.0, len(PARTS)),
                             np.linspace(30.0, 200.0, len(PARTS)), np.ones(len(PARTS))])
    with pytest.warns(UserWarning, match="no stereo params"):
        response = algorithm.process_frames([frame], [frame], pairs_3d_offsets=())
    assert set(PARTS) <= set(response.locations[0]) and response.locations_3d == {}


def test_unequal_binning_disables_3d_with_message(app_model, tmp_path):
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
    _configure_live_pair(app_model, **{**BASE_PARAMS, "vbin": 2})
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    on_error.assert_called_once()
    title, message = on_error.call_args.args
    assert title == "3D calibration" and "hbin=4 vbin=2" in message
    assert app_model._pose_algorithm._live_3d_reason() == "no stereo params"


def test_a_configuration_load_reloads_with_the_configured_geometry(
        app_model, tmp_path, system_config, trainer_config_dir):
    base = PresetGeometry(4, 256, 256, 40, 10)
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME, base)
    # Before any configuration the cameras are at SpinCam's default ROI, for which this
    # calibration has no preset: it is derived there.
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(folder)
    np.testing.assert_allclose(app_model._pose_algorithm.live_cameras[0].matrix,
                               map_intrinsics(FIT.cameras["left"].K, BASE))
    _save_live_pair_params(system_config, trainer_config_dir, hbin=4, vbin=4, width=256,
                             height=256, offsetx=40, offsety=10, fps=150)
    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.load_configuration() is True
    assert _calibration_errors(on_error) == []

    algorithm = app_model._pose_algorithm
    _assert_same_frame(algorithm.frame_transform, store.load_preset(folder, base).frame_transform)
    np.testing.assert_allclose(algorithm.live_cameras[0].matrix,
                               store.load_preset(folder, base).stereo_params.matrix["cameraMatrix1"], atol=1e-9)
    assert algorithm._live_3d_reason() is None
    # The folder last loaded is kept, not the default, and the reload keeps the frame rate.
    assert app_model.active_calibration_dir == folder
    assert algorithm.frame_rate == 150


def test_a_configured_roi_with_no_preset_is_derived_on_load(
        app_model, tmp_path, system_config, trainer_config_dir):
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
    app_model.reload_calib(folder)
    assert app_model._pose_algorithm._live_3d_reason() is None, "SpinCam's defaults are the base"
    # The operator's configuration moves the ROI to an offset no preset has.
    _save_live_pair_params(system_config, trainer_config_dir, hbin=4, vbin=4, width=256,
                             height=256, offsetx=60, offsety=6)
    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.load_configuration() is True
    assert _calibration_errors(on_error) == []
    np.testing.assert_allclose(app_model._pose_algorithm.live_cameras[0].matrix,
                               map_intrinsics(FIT.cameras["left"].K, PresetGeometry(4, 256, 256, 60, 6)))
    assert app_model.active_calibration_dir == folder


@pytest.mark.parametrize("kind", ["truncated legacy pickle", "missing preset file"])
def test_a_broken_calibration_never_fails_a_configuration_load(
        app_model, calib_dir, tmp_path, system_config, trainer_config_dir, kind):
    if kind == "truncated legacy pickle":
        folder = _legacy_copy_without_offsets(calib_dir, tmp_path)
        broken = folder / "camera_matrix" / "stereo_params.pickle"
    else:
        # calibration.yaml stays valid and the configured geometry has a preset, so
        # neither of the failures reload_calib reports itself applies.
        folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
        _save_live_pair_params(system_config, trainer_config_dir, **BASE_PARAMS)
        broken = folder / "presets" / BASE.name / "calibration.toml"
    app_model.reload_calib(folder)
    assert app_model._pose_algorithm._live_3d_reason() is None, "3D ran before the damage"
    if kind == "truncated legacy pickle":
        broken.write_bytes(broken.read_bytes()[:64])
    else:
        broken.unlink()

    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.load_configuration() is True
    assert app_model._configuration_load_incomplete is False
    message, = _calibration_errors(on_error)
    assert str(folder) in message
    # Off, not left running on the calibration loaded before the damage.
    algorithm = app_model._pose_algorithm
    assert not algorithm.has_live_3d and algorithm._live_3d_reason() == "no stereo params"
    assert app_model.active_calibration_dir == folder
    # A format-2 index that still reads is kept, so the session metadata names the calibration.
    assert app_model.active_calibration_index == (
        None if kind == "truncated legacy pickle" else store.load_index(folder))
    # An explicit reload, as DCS and the 3D calibration make, still raises to its caller.
    with pytest.raises((OSError, EOFError, pickle.UnpicklingError)):
        app_model.reload_calib(folder)


def test_an_explicit_reload_that_fails_leaves_the_next_configuration_load_retrying_its_folder(
        app_model, tmp_path, system_config, trainer_config_dir):
    # As after an install whose reload fails partway: the folder that was active (the legacy
    # fixture) is not the one reloaded, and the reload cannot read a preset file. The next
    # configuration load must try the installed folder, not the one before it.
    _save_live_pair_params(system_config, trainer_config_dir, **BASE_PARAMS)
    assert app_model.load_configuration() is True
    previous = app_model.active_calibration_dir
    folder = _write_multires(tmp_path / "installed" / DEFAULT_3D_CALIB_DIR_NAME)
    assert previous is not None and previous != folder
    preset_file = folder / "presets" / BASE.name / "calibration.toml"
    kept = preset_file.read_bytes()
    preset_file.unlink()

    with pytest.raises(OSError):
        app_model.reload_calib(folder)
    assert app_model.active_calibration_dir == folder

    preset_file.write_bytes(kept)
    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.load_configuration() is True
    assert _calibration_errors(on_error) == []
    assert app_model.active_calibration_index == store.load_index(folder)
    assert app_model._pose_algorithm.has_live_3d


@pytest.mark.parametrize("index_text", ["format: [2\n", "format: 2\nid: abc\n"],
                         ids=["not yaml", "missing fields"])
def test_an_unreadable_index_disables_3d_instead_of_loading_legacy(app_model, calib_dir, tmp_path, index_text):
    # The legacy files are there too, so falling through to the legacy loader would succeed.
    folder = _legacy_copy_without_offsets(calib_dir, tmp_path)
    (folder / "calibration.yaml").write_text(index_text)
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    on_error.assert_called_once_with("3D calibration", f"calibration.yaml unreadable: {folder}")
    algorithm = app_model._pose_algorithm
    assert algorithm.stereo_params is None and algorithm._live_3d_reason() == "no stereo params"
    assert app_model.active_calibration_dir == folder
    assert app_model.active_calibration_index is None


@pytest.mark.parametrize("kind", ["legacy", "format 2"])
def test_missing_offsets_file_uses_zero_offsets(app_model, calib_dir, tmp_path, caplog, kind):
    if kind == "legacy":
        folder = _legacy_copy_without_offsets(calib_dir, tmp_path)
    else:
        folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
        _configure_live_pair(app_model, **BASE_PARAMS)
    assert not (folder / DEFAULT_CAM_OFFSET_FILE_NAME).exists()
    with caplog.at_level(logging.WARNING):
        app_model.reload_calib(folder)

    algorithm = app_model._pose_algorithm
    assert algorithm.cam_offsets == ZERO_OFFSETS
    assert any(record.levelno == logging.WARNING and DEFAULT_CAM_OFFSET_FILE_NAME in record.getMessage()
               for record in caplog.records)
    assert algorithm._live_3d_reason() is None
    assert app_model.active_calibration_dir == folder
    assert (app_model.active_calibration_index is None) == (kind == "legacy")
    if kind == "legacy":
        algorithm.initialize(PARTS)
        _assert_live_matches_reference(algorithm)
    else:
        _assert_live_matches_pair_path(algorithm, folder)


def test_a_legacy_calibration_loads_as_before(app_model, calib_dir):
    # The app_model fixture loaded the legacy fixture calibration when it was built.
    algorithm = app_model._pose_algorithm
    with (calib_dir / DEFAULT_CAM_OFFSET_FILE_NAME).open("rb") as fh:
        assert algorithm.cam_offsets == pickle.load(fh)
    with (calib_dir / "calibration_userset.yaml").open() as fh:
        assert algorithm.calib_metadata == yaml.safe_load(fh)
    assert algorithm.square_size == 4
    assert algorithm.cam_names == ["20241029_agx001_session002_left", "20241029_agx001_session002_right"]
    assert algorithm.stereo_params is not None and algorithm.frame_transform is None
    assert algorithm._live_3d_reason() is None
    assert app_model.active_calibration_dir == calib_dir
    assert app_model.active_calibration_index is None


@pytest.fixture
def start_app(mock_system, user_pref, system_config, monkeypatch, fake_system_msg_handler, caplog):
    """Start an AppModel as the application does: no calib_dir, so the default folder, and
    no camera configuration loaded yet. Returns it with the "3D calibration" errors raised
    while it was built and that build's log records.

    on_error cannot be patched on an instance that does not exist yet, so the errors are
    read from the log line AppModel's own first on_error handler writes for each one.
    """
    monkeypatch.setattr(BehaviorAlgorithm, "_no_handler_thread", True)
    apps = []

    def start():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            app = AppModel(
                user_pref,
                system_machine=mock_system.system_machine,
                analysis=mock_system.sensor_analysis,
                inference_model=mock_system.inference,
                system_message_handler=fake_system_msg_handler,
            )
        apps.append(app)
        records = list(caplog.records)
        errors = [r.getMessage() for r in records
                  if r.levelno == logging.ERROR and r.getMessage().startswith("3D calibration: ")]
        return app, errors, records

    try:
        yield start
    finally:
        for app in apps:
            unregister_fatal_exception_callback(app._on_fatal_exception)
            top_fixtures.release_multiprocessing_resources(app)


def test_startup_loads_the_base_preset_from_the_default_folder(start_app, user_pref):
    folder = _write_multires(Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME)
    app, errors, _ = start_app()
    assert errors == []
    # No camera configuration yet, so the geometry is SpinCam's default capture: the base.
    assert app.left_camera.active_config.params == {}
    algorithm = app._pose_algorithm
    _assert_same_frame(algorithm.frame_transform, store.load_preset(folder, BASE).frame_transform)
    assert algorithm.cam_offsets == ZERO_OFFSETS
    assert algorithm._live_3d_reason() is None
    assert app.active_calibration_dir == _entry_of(app, folder)
    assert app.active_calibration_index == store.load_index(folder)


def test_a_corrupt_default_calibration_never_stops_the_app_starting(start_app, user_pref, calib_dir, tmp_path):
    folder = _legacy_copy_without_offsets(
        calib_dir, tmp_path, Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME)
    pickle_path = folder / "camera_matrix" / "stereo_params.pickle"
    pickle_path.write_bytes(pickle_path.read_bytes()[:64])

    app, errors, records = start_app()
    # Imported as it was, damage included, and loaded from the library.
    entry = _entry_of(app, folder)
    assert errors == [], "construction told the operator; only the configuration load should"
    assert any(r.exc_info and str(entry) in r.getMessage() for r in records), "no traceback logged"
    assert app._pose_algorithm.stereo_params is None
    assert app._pose_algorithm._live_3d_reason() == "no stereo params"
    # The entry stays active, so the configuration load tries it again and reports it.
    assert app.active_calibration_dir == entry
    with mock.patch.object(app, "on_error") as on_error:
        assert app.load_configuration() is True
    message, = _calibration_errors(on_error)
    assert str(entry) in message


# A base away from SpinCam's default ROI, so the geometry the constructor sees (the
# defaults) has no preset in it, as on a rig whose configured ROI is not the default.
_OFF_DEFAULT_BASE = PresetGeometry(4, 256, 256, 40, 10)


def test_an_unreadable_geometry_is_reported_once_after_the_configuration_loads(
        start_app, user_pref, system_config, trainer_config_dir):
    _write_multires(Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME, _OFF_DEFAULT_BASE)
    _save_live_pair_params(system_config, trainer_config_dir, hbin=4, vbin=2, width=256,
                             height=256, offsetx=60, offsety=6)
    app, errors, records = start_app()
    assert errors == []
    with mock.patch.object(app, "on_error") as on_error:
        assert app.load_configuration() is True
    message, = _calibration_errors(on_error)
    assert "hbin=4 vbin=2" in message
    assert app._pose_algorithm._live_3d_reason() == "no stereo params"


def test_a_matching_configuration_is_never_reported(start_app, user_pref, system_config, trainer_config_dir):
    folder = _write_multires(Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME,
                             _OFF_DEFAULT_BASE)
    _save_live_pair_params(system_config, trainer_config_dir, hbin=4, vbin=4, width=256,
                             height=256, offsetx=40, offsety=10)
    app, errors, _ = start_app()
    # The constructor's defaults match no preset of this calibration, which is not the
    # operator's problem: the configured ROI does.
    assert errors == []
    with mock.patch.object(app, "on_error") as on_error:
        assert app.load_configuration() is True
    assert _calibration_errors(on_error) == []
    algorithm = app._pose_algorithm
    assert algorithm._live_3d_reason() is None
    _assert_same_frame(algorithm.frame_transform, store.load_preset(folder, _OFF_DEFAULT_BASE).frame_transform)


def test_no_calibration_folder_leaves_3d_off(app_model, tmp_path):
    app_model.reload_calib(tmp_path / "missing" / DEFAULT_3D_CALIB_DIR_NAME)
    assert app_model._pose_algorithm._live_3d_reason() == "no stereo params"
    assert app_model.active_calibration_dir is None
    assert app_model.active_calibration_index is None


# Cameras are matched to the active calibration by serial, CameraConfiguration.host of a
# Spinnaker camera: a renamed camera keeps its calibration, a swapped body loses it.
SERIALS = {"left": "21000001", "right": "21000002"}


def _set_serial(camera, serial: str) -> None:
    camera.active_config.scheme = "spinnaker"
    camera.active_config.host = serial


def _active_entry(app_model, tmp_path, *, serials=SERIALS, extra=()) -> Path:
    """A format-3 calibration of left and right with `serials`, plus `extra` (name, serial,
    reason) cameras it left 2D only, added to the app's library and made active."""
    built = tmp_path / "built" / DEFAULT_3D_CALIB_DIR_NAME
    cameras = [CaptureCamera("left", serials["left"], 0), CaptureCamera("right", serials["right"], 1)]
    cameras += [CaptureCamera(name, serial, 3 + i) for i, (name, serial, _) in enumerate(extra)]
    report = dataclasses.replace(_REPORT, cameras={name: CameraVerdict(name, False, reason) for name, _, reason in extra})
    built.parent.mkdir(parents=True)
    store.write_calibration(built, fit=FIT, presets=presets_from_base(BASE, (4, 2, 1)), cameras=cameras,
                            board=BoardSpec(), report=report, capture={})
    root = library.library_root(Path(app_model._preferences.configuration_location))
    calibration_id = library.add_entry(root, built)
    library.set_active(root, calibration_id, by="test")
    return root / calibration_id


def _configure_with_serials(app_model, serials) -> None:
    _configure_live_pair(app_model, **BASE_PARAMS)
    for name, serial in serials.items():
        _set_serial(getattr(app_model, f"{name}_camera"), serial)


def test_the_app_loads_the_active_library_entry_matched_by_serial(app_model, tmp_path):
    entry = _active_entry(app_model, tmp_path, extra=[("camera4", "21000004", "too few board views: 4 of 12 needed")])
    _configure_with_serials(app_model, SERIALS)
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(None)
    assert _calibration_errors(on_error) == []
    assert app_model.active_calibration_dir == entry
    assert app_model.calibrated_cameras == {"left": "left", "right": "right"}
    assert "left" not in app_model.uncalibrated_reasons and "right" not in app_model.uncalibrated_reasons
    algorithm = app_model._pose_algorithm
    assert algorithm._live_3d_reason() is None
    _assert_same_frame(algorithm.frame_transform, store.load_preset(entry, BASE).frame_transform)
    # camera4 is 2D only, so not live.
    assert _live_names(algorithm) == ["left", "right"]
    # camera4 is the calibration's 2D-only camera and is not configured: no difference.
    assert app_model.camera_setup_difference(["left", "right"]) == SetupDifference([], [], [], [])


def test_swapped_serial_is_a_difference(app_model, tmp_path):
    _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, {"left": "21000099", "right": SERIALS["right"]})
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(None)
    reason = "swapped: calibrated serial 21000001, now 21000099"
    assert app_model.uncalibrated_reasons["left"] == reason
    assert app_model.calibrated_cameras == {"right": "right"}
    difference = app_model.camera_setup_difference(["left", "right"])
    assert difference == SetupDifference(added=[], removed=[], swapped=["left"], uncalibrated_off=[])
    assert difference.differs
    # Live 3D does not triangulate with the old pose for the new body.
    message, = _calibration_errors(on_error)
    assert reason in message
    assert not app_model._pose_algorithm.has_live_3d
    assert app_model._live_3d_disabled_reason == message


def test_renamed_camera_with_same_serial_is_not_a_difference(app_model, tmp_path):
    # The two bodies' configured names are exchanged: each is still its calibrated self.
    _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, {"left": SERIALS["right"], "right": SERIALS["left"]})
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    assert app_model.calibrated_cameras == {"left": "right", "right": "left"}
    difference = app_model.camera_setup_difference(["left", "right"])
    assert difference == SetupDifference([], [], [], []) and not difference.differs
    # Live 3D binds each live camera to its calibration data by serial, whatever it is called now.
    assert app_model._live_3d_disabled_reason is None
    algorithm = app_model._pose_algorithm
    assert _live_names(algorithm) == ["left", "right"]
    calibrated_right = FIT.cameras["right"]
    np.testing.assert_allclose(
        algorithm.live_cameras[0].projection,
        np.hstack([cv2.Rodrigues(calibrated_right.rvec)[0], np.reshape(calibrated_right.tvec, (3, 1))]), atol=1e-12)


def test_subset_is_only_a_passive_note(app_model, tmp_path):
    _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    app_model.reload_calib(None)
    difference = app_model.camera_setup_difference(["left"])
    assert difference == SetupDifference(added=[], removed=[], swapped=[], uncalibrated_off=["right"])
    assert not difference.differs


def test_an_independent_stim_camera_is_never_added(app_model, tmp_path):
    # stimCam in stimulation mode is never 3D-posed, so recording it against a calibration
    # without it needs no confirmation. It is still 2D only, and says so. The fixture
    # configures left and right only, so right's body stands in for the stimCam.
    _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, {"left": SERIALS["left"], "right": "21000003"})
    stim = app_model.right_camera
    stim._name = "stimCam"
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    selected = ["left", "stimCam"]
    assert app_model.camera_setup_difference(selected).added == ["stimCam"]
    with mock.patch.object(AppModel, "_is_independent_stim_camera", side_effect=lambda camera: camera is stim):
        difference = app_model.camera_setup_difference(selected)
    assert difference == SetupDifference(added=[], removed=["right"], swapped=[], uncalibrated_off=[])
    assert app_model.uncalibrated_reasons["stimCam"] == "not in the active calibration"


def test_a_calibrated_camera_no_longer_configured_is_removed(app_model, tmp_path):
    _active_entry(app_model, tmp_path)
    # right's body is replaced, and right is not selected: its calibrated body is gone.
    _configure_with_serials(app_model, {"left": SERIALS["left"], "right": "21000077"})
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    difference = app_model.camera_setup_difference(["left"])
    assert difference == SetupDifference(added=[], removed=["right"], swapped=[], uncalibrated_off=[])


def test_left_and_right_may_be_at_different_geometries(app_model, tmp_path):
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME)
    _configure_live_pair(app_model, **BASE_PARAMS)
    app_model.right_camera.load_configuration(CameraConfiguration(
        id=CameraId.Right, name="right", scheme="random", params={**BASE_PARAMS, "offsetx": 40}))
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    assert _calibration_errors(on_error) == []
    algorithm = app_model._pose_algorithm
    np.testing.assert_allclose(algorithm.live_cameras[0].matrix, map_intrinsics(FIT.cameras["left"].K, BASE))
    np.testing.assert_allclose(algorithm.live_cameras[1].matrix,
                               map_intrinsics(FIT.cameras["right"].K, PresetGeometry(4, 256, 256, 40, 6)))
    # Two geometries: no single preset to record.
    assert app_model._active_calibration_preset is None


def test_dcs_offsets_for_a_library_entry_go_beside_it(app_model, tmp_path):
    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    app_model.reload_calib(None)
    root = library.library_root(Path(app_model._preferences.configuration_location))
    assert app_model.camera_offsets_path() is None, "DCS has not run against this calibration"
    offsets = {"x_off": 1.0, "y_off": 2.0, "z_off": 3.0, "frame": "motor"}
    path = app_model.write_camera_offsets(entry, offsets)
    assert path.parent == root / ".offsets" / entry.name and path.name.startswith("camera_offsets-")
    assert app_model.camera_offsets_path() == path
    app_model.reload_calib(entry)
    assert app_model._pose_algorithm.cam_offsets == offsets
    assert not (entry / DEFAULT_CAM_OFFSET_FILE_NAME).exists()
    # Not an entry, so never listed as one.
    assert [e.id for e in library.list_entries(root)] == [entry.name]


def test_two_dcs_runs_keep_both_files_and_load_the_newer(app_model, tmp_path):
    from datetime import datetime, timezone

    from calibration_metadata_test import _saved_calibration3d

    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    root = library.library_root(Path(app_model._preferences.configuration_location))
    first = library.write_offsets(root, entry.name, pickle.dumps({"x_off": 1.0, "y_off": 1.0, "z_off": 1.0, "frame": "motor"}),
                                  now=datetime(2026, 11, 20, 9, tzinfo=timezone.utc))
    newer = {"x_off": 2.0, "y_off": 2.0, "z_off": 2.0, "frame": "motor"}
    second = app_model.write_camera_offsets(entry, newer)

    app_model.reload_calib(None)

    assert first.is_file() and second.is_file() and first != second
    assert app_model._pose_algorithm.cam_offsets == newer
    recorded = _saved_calibration3d(app_model, tmp_path)
    assert recorded["id"] == entry.name
    assert recorded["offsetsFile"] == {"name": second.name, "sha256": hashlib.sha256(second.read_bytes()).hexdigest()}


def test_live_and_offline_read_the_same_offsets_file(app_model, tmp_path):
    from datetime import datetime, timezone

    from reachaq.inference.analysis.prepare_jetson_data import _load_saved_offsets

    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    root = library.library_root(Path(app_model._preferences.configuration_location))
    for hour, value in ((9, 1.0), (10, 2.0), (11, 3.0)):
        library.write_offsets(root, entry.name, pickle.dumps({"x_off": value, "y_off": value, "z_off": value, "frame": "motor"}),
                              now=datetime(2026, 11, 20, hour, tzinfo=timezone.utc))

    app_model.reload_calib(None)
    offline, save = _load_saved_offsets(str(entry))

    assert app_model.camera_offsets_path() == library.current_offsets_path(root, entry.name)
    assert app_model.camera_offsets_path().name == "camera_offsets-20261120T110000Z.pkl"
    assert offline == app_model._pose_algorithm.cam_offsets == {"x_off": 3.0, "y_off": 3.0, "z_off": 3.0, "frame": "motor"}
    assert save is False


@pytest.mark.parametrize("where", ["alone in .offsets", "in an imported legacy entry"])
def test_a_plain_legacy_offsets_file_still_loads(app_model, tmp_path, where):
    from calibration_metadata_test import _saved_calibration3d

    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    root = library.library_root(Path(app_model._preferences.configuration_location))
    offsets = {"x_off": 4.0, "y_off": 5.0, "z_off": 6.0, "frame": "motor"}
    if where == "alone in .offsets":
        plain = root / ".offsets" / entry.name / DEFAULT_CAM_OFFSET_FILE_NAME
        plain.parent.mkdir(parents=True)
    else:
        # As an imported legacy folder brings it; entries are never written, so a test stands in.
        plain = entry / DEFAULT_CAM_OFFSET_FILE_NAME
    plain.write_bytes(pickle.dumps(offsets))

    app_model.reload_calib(None)

    assert app_model._pose_algorithm.cam_offsets == offsets
    assert _saved_calibration3d(app_model, tmp_path)["offsetsFile"]["name"] == DEFAULT_CAM_OFFSET_FILE_NAME


def test_a_library_with_entries_and_no_pointer_imports_but_never_activates(app_model, user_pref, tmp_path):
    # A rig whose active.yaml went missing: an old folder is still there. It is imported, but
    # making its calibration active would do it behind the operator's back.
    entry = _active_entry(app_model, tmp_path)
    old = _write_multires(Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME)
    root = entry.parent
    (root / library.ACTIVE_FILE).unlink()
    _configure_with_serials(app_model, SERIALS)

    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(None)

    assert _calibration_errors(on_error) == [], "no roll-forward note without a pointer"
    assert app_model.active_calibration_dir is None
    assert app_model._live_3d_disabled_reason == f"no active calibration in {root}: active.yaml is missing"
    assert not app_model._pose_algorithm.has_live_3d, "2D only"
    assert not (root / library.ACTIVE_FILE).exists()
    assert sorted(e.id for e in library.list_entries(root)) == sorted([entry.name, store.load_index(old).id])
    assert library.latest_decision(root, store.load_index(old).id, "import") == {"source": DEFAULT_3D_CALIB_DIR_NAME}


def _legacy_folder(folder: Path, content: bytes, when: float) -> Path:
    """A legacy calibration folder as an older version installs it: its pickle, dated `when`."""
    pickle_path = folder / "camera_matrix" / "stereo_params.pickle"
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    pickle_path.write_bytes(content)
    os.utime(pickle_path, (when, when))
    return folder


def test_a_newer_calibration_of_an_older_version_is_imported_not_activated(app_model, user_pref, tmp_path):
    # Rolled back, then forward: the older version installed into 4mm_6r_8c_4x meanwhile.
    entry = _active_entry(app_model, tmp_path)
    root = entry.parent
    made = store.calibration_created(entry).timestamp()
    folder = _legacy_folder(Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME, b"first",
                            made - 86400)
    _configure_with_serials(app_model, SERIALS)
    pointer = (root / library.ACTIVE_FILE).read_bytes()

    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(None)
    first = library.legacy_id(folder / "camera_matrix" / "stereo_params.pickle")
    assert sorted(e.id for e in library.list_entries(root)) == sorted([entry.name, first])
    assert _calibration_errors(on_error) == [], "older than the active calibration: no note"

    # The older version recalibrated after the first import: a new content id, imported again.
    later = made + 86400
    _legacy_folder(folder, b"second", later)
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(None)

    second = library.legacy_id(folder / "camera_matrix" / "stereo_params.pickle")
    assert second != first
    assert sorted(e.id for e in library.list_entries(root)) == sorted([entry.name, first, second])
    assert (root / library.ACTIVE_FILE).read_bytes() == pointer and library.active_id(root) == entry.name
    assert app_model.active_calibration_dir == entry
    assert library.latest_decision(root, second, "import") == {"source": DEFAULT_3D_CALIB_DIR_NAME}
    date = datetime.fromtimestamp(later).strftime("%Y-%m-%d %H:%M")
    assert _calibration_errors(on_error) == [
        f"A calibration made by an older version ({date}) is in the calibration library; set it active"
        " there to use it."]


def test_a_calibration_that_fails_to_load_puts_no_camera_in_it(app_model, tmp_path):
    from calibration_metadata_test import _saved_calibration3d

    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    # Entries never change; this stands in for a disk error under one of its presets.
    (entry / "presets" / BASE.name / "camera_matrix" / "stereo_params.pickle").unlink()
    for camera in (app_model.left_camera, app_model.right_camera):
        camera.is_recording_enabled = True

    with pytest.raises(OSError):
        app_model.reload_calib(None)

    reason = app_model.uncalibrated_reasons["left"]
    assert reason.startswith(f"the active calibration {entry.name} could not be read: FileNotFoundError")
    assert app_model.uncalibrated_reasons == {name: reason for name in app_model.uncalibrated_reasons}
    assert app_model.calibrated_cameras == {}
    calibration3d = _saved_calibration3d(app_model, tmp_path)
    assert calibration3d["id"] == entry.name and calibration3d["matchesRecording"] is False
    saved = (tmp_path / "session003" / "metadata.json").read_text()
    cameras = json.loads(saved)["hardware"]["configured"]["cameras"]
    assert {name: (c["inCalibration"], c["uncalibratedReason"]) for name, c in cameras.items()
            if name in ("left", "right")} == {"left": (False, reason), "right": (False, reason)}


def test_an_unreadable_active_entry_says_so_for_every_camera(app_model, tmp_path):
    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    (entry / store.INDEX_FILE).write_text("format: 3\nid: [half-written\n")

    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(entry)

    reason = app_model.uncalibrated_reasons["left"]
    assert reason.startswith(f"the active calibration {entry.name} could not be read: ")
    assert "not valid YAML" in reason
    assert app_model.calibrated_cameras == {}


def test_dcs_is_refused_without_an_active_calibration(app_model, user_pref):
    root = library.library_root(Path(user_pref.configuration_location))
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    assert app_model.active_calibration_dir is None
    assert app_model.dcs_refusal() == (
        "Calibrate Coordinate System needs an active 3D calibration, and there is none:"
        " make or activate a 3D calibration first")
    assert not (Path(user_pref.configuration_location) / DEFAULT_3D_CALIB_DIR_NAME).exists()
    assert not root.joinpath(".offsets").exists()


def _session_recording(tmp_path, offsets_file):
    from datetime import datetime

    from reachaq.core import ProjectInfo

    project = ProjectInfo(root=(tmp_path / "Data").as_posix(), device_id="rig", when=datetime(2026, 11, 20), session=3)
    path = Path(project.get_metadata_file() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metadataSchemaVersion": 3, "hardware": {"configured": {
        "calibration3d": {"offsetsFile": offsets_file}}}}), encoding="utf-8")
    return project


def test_reprocessing_uses_the_offsets_the_session_recorded(app_model, tmp_path, caplog):
    from reachaq.inference.analysis.prepare_jetson_data import _load_saved_offsets, session_offsets_file

    entry = _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, SERIALS)
    used = app_model.write_camera_offsets(entry, {"x_off": 1.0, "y_off": 1.0, "z_off": 1.0, "frame": "motor"})
    app_model.reload_calib(None)
    from calibration_metadata_test import _saved_calibration3d
    recorded = _saved_calibration3d(app_model, tmp_path)["offsetsFile"]
    assert recorded["name"] == used.name
    app_model.write_camera_offsets(entry, {"x_off": 2.0, "y_off": 2.0, "z_off": 2.0, "frame": "motor"})  # DCS redone later
    project = _session_recording(tmp_path, recorded)

    assert session_offsets_file(project) == recorded
    with caplog.at_level(logging.WARNING):
        assert _load_saved_offsets(str(entry), recorded=session_offsets_file(project)) == (
            {"x_off": 1.0, "y_off": 1.0, "z_off": 1.0, "frame": "motor"}, False)
    assert not [r for r in caplog.records if "recorded" in r.getMessage()]
    # Without a record, the newest.
    assert _load_saved_offsets(str(entry))[0] == {"x_off": 2.0, "y_off": 2.0, "z_off": 2.0, "frame": "motor"}


def test_reprocessing_with_a_changed_recorded_file_falls_back_and_says_so(app_model, tmp_path, caplog):
    from reachaq.inference.analysis.prepare_jetson_data import _load_saved_offsets

    entry = _active_entry(app_model, tmp_path)
    used = app_model.write_camera_offsets(entry, {"x_off": 1.0, "y_off": 1.0, "z_off": 1.0, "frame": "motor"})
    newest = app_model.write_camera_offsets(entry, {"x_off": 2.0, "y_off": 2.0, "z_off": 2.0, "frame": "motor"})
    recorded = {"name": used.name, "sha256": "0" * 64}

    with caplog.at_level(logging.WARNING):
        assert _load_saved_offsets(str(entry), recorded=recorded)[0] == {"x_off": 2.0, "y_off": 2.0, "z_off": 2.0, "frame": "motor"}
    notes = [r.getMessage() for r in caplog.records if "the session recorded" in r.getMessage()]
    assert len(notes) == 1 and used.name in notes[0] and "sha256" in notes[0] and str(newest) in notes[0]


def test_unmarked_offsets_are_not_applied_to_motor_frame_3d(app_model, tmp_path, caplog):
    """Offsets measured in a pair frame (no frame: motor) are never applied to format-3 motor-frame points."""
    folder = _write_multires(tmp_path / DEFAULT_3D_CALIB_DIR_NAME, offsets={"x_off": 1.0, "y_off": 2.0, "z_off": 3.0})
    _configure_live_pair(app_model, **BASE_PARAMS)
    with caplog.at_level(logging.WARNING):
        app_model.reload_calib(folder)
    assert app_model._pose_algorithm.cam_offsets == ZERO_OFFSETS
    assert any("not marked as motor-frame offsets" in r.getMessage() for r in caplog.records)
