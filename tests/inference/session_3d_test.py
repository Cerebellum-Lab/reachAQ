"""Reach-detection 3D from every calibrated camera (session_3d): equal to the pair path at 2 cameras."""

import cv2
import numpy as np
import pandas as pd
import pytest

from reachaq.core.configuration import DEFAULT_3D_CALIB_DIR_NAME
from reachaq.inference.analysis.offline_3d import load_anipose_toml
from reachaq.inference.analysis.prepare_jetson_data import triangulate_3d_measured
from reachaq.inference.analysis.session_3d import presence_column, triangulate_session
from reachaq.inference.multires_calibration import store
from reachaq.inference.multires_calibration.fit import CaptureCamera
from reachaq.inference.multires_calibration.geometry import PresetGeometry, presets_from_base, sensor_to_preset_points
from reachaq.inference.multires_calibration.report import QualityReport
from multires_synthetic import synthetic_rig

BASE = PresetGeometry(4, 256, 256, 52, 6)
BPTS = ["R_Hand", "L_Hand", "Pellet", "Nose", "Mouth", "Tongue_mid", "Tongue_tip", "Star", "Triangle", "Diamond"]
FRAMES = 60
_REPORT = QualityReport(created="2026-10-20T12:00:00-06:00", verdict="pass", metrics=[], thresholds={}, notes=[])


def _calibration(tmp_path, names):
    rig = synthetic_rig(cameras=names, noise_px=0.0, frame_rotation_deg=35.0)
    folder = tmp_path / DEFAULT_3D_CALIB_DIR_NAME
    store.write_calibration(folder, fit=rig.truth, presets=presets_from_base(BASE), board=rig.board, report=_REPORT,
                            capture={}, cameras=[CaptureCamera(n, f"2100000{i}", i) for i, n in enumerate(names)])
    return rig, folder


def _toml_cameras(folder, tmp_path, names):
    loaded = store.load_preset_set(folder, {n: BASE for n in names}, derived_root=tmp_path / "derived")
    by_name = {c.name: c for c in load_anipose_toml(loaded.toml_path)[1]}
    return [by_name[n] for n in names]


def _trajectories(rig, names):
    """(FRAMES, parts, 3) motor points every camera sees inside BASE, moving a little each frame."""
    X = np.concatenate([rig.world_corners(o.motor_mm) for o in rig.observations])
    inside = np.ones(len(X), bool)
    for name in names:
        uv = _pixels(rig, X, name)
        inside &= (uv >= 1).all(axis=1) & (uv[:, 0] <= BASE.width - 2) & (uv[:, 1] <= BASE.height - 2)
    X = X[inside][np.linspace(0, inside.sum() - 1, len(BPTS)).round().astype(int)]
    drift = np.linspace(0.0, 0.2, FRAMES)[:, None, None] * np.array([1.0, -0.5, 0.3])
    return X[None] + drift


def _pixels(rig, X, name):
    m = rig.truth.cameras[name]
    flat = np.asarray(X, float).reshape(-1, 3)
    return sensor_to_preset_points(cv2.projectPoints(flat, m.rvec, m.tvec, m.K, m.dist)[0].reshape(-1, 2), BASE)


def _df(rig, motor, name, likelihood=None):
    """A filtered-2D frame as extract_tracking_data gives it: (part, x/y/likelihood) columns."""
    uv = _pixels(rig, motor, name).reshape(FRAMES, len(BPTS), 2)
    p = np.ones((FRAMES, len(BPTS))) if likelihood is None else likelihood
    data = np.concatenate([uv, p[..., None]], axis=-1).reshape(FRAMES, -1)
    columns = pd.MultiIndex.from_product([BPTS, ["x", "y", "likelihood"]], names=["bodyparts", "coordinates"])
    return pd.DataFrame(data, columns=columns)


def test_two_cameras_equal_the_pair_path(tmp_path):
    names = ("left", "right")
    rig, folder = _calibration(tmp_path, names)
    motor = _trajectories(rig, names)
    likelihood = np.ones((FRAMES, len(BPTS)))
    likelihood[5:8, 0] = 0.1  # a short gap: still confident
    likelihood[20:40, 1] = 0.1  # a long one: not
    dfs = [_df(rig, motor, "left", likelihood), _df(rig, motor, "right")]
    points, confident = triangulate_session(dfs, _toml_cameras(folder, tmp_path, names), BPTS,
                                            p_thresh=0.9, min_cluster=10)
    legacy = triangulate_3d_measured(dfs, store.load_preset(folder, BASE), BPTS, 10, 0.9)
    # The pair path's raw points are in its rectified-left frame: map them to the motor frame.
    R1 = np.asarray(store.load_preset(folder, BASE).stereo_params.matrix["R1"], float)
    left = rig.truth.cameras["left"]
    R_l, t_l = cv2.Rodrigues(np.asarray(left.rvec, float))[0], np.asarray(left.tvec, float).ravel()
    for k, part in enumerate(BPTS):
        legacy_motor = (legacy[part][["x", "y", "z"]].to_numpy() @ R1 - t_l) @ R_l
        np.testing.assert_allclose(points[:, k], legacy_motor, atol=1e-4)
        np.testing.assert_array_equal(confident[:, k], legacy[part]["p"].to_numpy().astype(bool))
    assert confident[5:8, 0].all() and not confident[20:40, 1].any()


def test_three_cameras_with_one_occluded_stay_confident_and_exact(tmp_path):
    names = ("left", "right", "camera4")
    rig, folder = _calibration(tmp_path, names)
    motor = _trajectories(rig, names)
    hidden = np.zeros((FRAMES, len(BPTS)))
    dfs = [_df(rig, motor, "left"), _df(rig, motor, "right", hidden), _df(rig, motor, "camera4")]
    points, confident = triangulate_session(dfs, _toml_cameras(folder, tmp_path, names), BPTS,
                                            p_thresh=0.9, min_cluster=10)
    assert confident.all()
    np.testing.assert_allclose(points, motor, atol=1e-6)


def test_a_dropped_frame_is_not_confident(tmp_path):
    names = ("left", "camera4")
    rig, folder = _calibration(tmp_path, names)
    motor = _trajectories(rig, names)
    likelihood = np.ones((FRAMES, len(BPTS)))
    likelihood[3, :] = -1
    dfs = [_df(rig, motor, "left", likelihood), _df(rig, motor, "camera4")]
    points, confident = triangulate_session(dfs, _toml_cameras(folder, tmp_path, names), BPTS,
                                            p_thresh=0.9, min_cluster=10)
    assert not confident[3].any() and confident[np.arange(FRAMES) != 3].all()


@pytest.mark.parametrize("columns, name, position, expected", [
    (["frame_present_primary", "frame_present_secondary", "frame_present_camera4"], "camera4", 2,
     "frame_present_camera4"),
    (["frame_present_primary", "frame_present_secondary", "frame_present_cam_a"], "Cam A", 0, "frame_present_cam_a"),
    (["frame_present_primary", "frame_present_secondary"], "left", 0, "frame_present_primary"),
    (["frame_present_primary", "frame_present_secondary"], "camera4", 1, "frame_present_secondary"),
])
def test_presence_column(columns, name, position, expected):
    assert presence_column(columns, name, position) == expected


def test_a_third_camera_needs_its_own_timing_column():
    with pytest.raises(ValueError, match="frame_present_camera4"):
        presence_column(["frame_present_primary", "frame_present_secondary"], "camera4", 2)


def test_intersession_inference_writes_every_posed_recording_camera(tmp_path):
    from datetime import datetime
    from pathlib import Path

    from reachaq.core import ProjectInfo
    from reachaq.inference.analysis.intersession_inference import intersession_inference

    project = ProjectInfo(root=(tmp_path / "Data").as_posix(), device_id="rig", when=datetime(2026, 11, 30), session=1)
    project.camera_names = ["left", "right", "camera4", "stimCam"]
    Path(project.get_intersession_pose_path("left")).parent.mkdir(parents=True, exist_ok=True)
    queue = ["camera4", "left", "right"]  # posed, in queue order; the stimCam is not
    parts = ["Pellet", "Nose"]
    frames = 4
    data = np.zeros((frames * len(queue), len(parts) * 3))
    for slot in range(len(queue)):
        data[slot::len(queue), 0] = slot  # Pellet x says which camera the row is
    intersession_inference(data, parts, project, queue)
    for slot, name in enumerate(queue):
        df = pd.read_hdf(project.get_intersession_pose_path(name))
        assert (df[("Pellet", "x")] == slot).all() and len(df) == frames
    assert not Path(project.get_intersession_pose_path("stimCam")).exists()


def test_role_columns_follow_the_recording_order_not_the_cameras_used():
    from reachaq.inference.analysis.session_3d import presence_columns

    old = ["frame_present_primary", "frame_present_secondary"]
    # The primary A was left out: B is still the secondary, and C has no role column.
    assert presence_columns(old, ["B"], ["A", "B", "C"]) == ["frame_present_secondary"]
    with pytest.raises(ValueError, match="frame_present_c"):
        presence_columns(old, ["B", "C"], ["A", "B", "C"])


def test_a_minimum_of_three_cameras_is_not_met_by_two(tmp_path):
    names = ("left", "right", "camera4")
    rig, folder = _calibration(tmp_path, names)
    motor = _trajectories(rig, names)
    hidden = np.zeros((FRAMES, len(BPTS)))
    dfs = [_df(rig, motor, "left"), _df(rig, motor, "right", hidden), _df(rig, motor, "camera4")]
    cameras = _toml_cameras(folder, tmp_path, names)
    _, confident = triangulate_session(dfs, cameras, BPTS, p_thresh=0.9, min_cluster=10, min_views=3)
    assert not confident.any()
    points, confident = triangulate_session(dfs[:1] + dfs[2:], cameras[:1] + cameras[2:], BPTS,
                                            p_thresh=0.9, min_cluster=10, min_views=2)
    assert confident.all()
