"""Offline 3D from every calibrated camera a session recorded, and the pose-consistency check.

A ring of synthetic cameras looks at points near the origin. Everything is known, so the
triangulation is checked against the truth and a camera whose 2D points are shifted, as a
knocked camera's would be, is the one the check flags. The session-level tests write a real
format-3 calibration entry and the per-camera *_raw2D_live.h5 files live pose writes.
"""

import functools
import hashlib
import importlib
import json
import logging
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from reachaq.core import ProjectInfo
from reachaq.inference.analysis import offline_3d
from reachaq.inference.analysis.intersession_process import intersession_process
from reachaq.inference.analysis.offline_3d import (
    ConsistencyVerdict,
    PoseConsistencySettings,
    ResidualStats,
    attribute_moved_cameras,
    export_session_3d,
    pose_consistency,
    read_pose_consistency_settings,
    select_session_cameras,
    session_offline_3d,
    triangulate_dlt,
)
from reachaq.inference.analysis.prepare_jetson_data import DEFAULT_CAM_OFFSET_FILE_NAME, _load_saved_offsets
from reachaq.inference.multires_calibration import library, store
from reachaq.inference.multires_calibration.fit import CaptureCamera
from reachaq.inference.multires_calibration.geometry import (
    PresetGeometry,
    presets_for_cameras,
    sensor_to_preset_points,
)
from reachaq.inference.multires_calibration.report import QualityReport
from reachaq.inference.multires_calibration.store import CalibrationGeometryError, CalibrationResolutionError
from multires_offline_resolution_test import (
    BASE,
    IN_SECOND_WINDOW,
    NAME,
    PRESETS,
    _capture_process_raw_data,
    _metadata,
    _project,
    _write_format3_with_live_set,
    _write_metadata,
    _Stop,
)
from multires_synthetic import synthetic_rig

intersession_module = importlib.import_module("reachaq.inference.analysis.intersession_process")

PARTS = ["Pellet", "Nose", "Diamond", "Star"]
K = np.array([[680.0, 0.0, 128.0], [0.0, 680.0, 128.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.2, 0.05, 0.0005, -0.0003, 0.0])
LIVE_3D_OFF = "live 3D is off"
_REPORT = QualityReport(created="2026-11-20T12:00:00-07:00", verdict="pass", metrics=[], thresholds={}, notes=[])


# --- a synthetic ring of cameras ----------------------------------------------------------

def _look_at(eye: np.ndarray) -> np.ndarray:
    """The world -> camera rotation of a camera at `eye` looking at the origin, y roughly down."""
    z = -eye / np.linalg.norm(eye)
    down = np.array([0.0, 0.0, -1.0])
    x = np.cross(down, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def _ring(n: int, *, distance: float = 150.0) -> List[dict]:
    """`n` cameras around the origin, 40 degrees above it, each a {name, rvec, tvec} in mm."""
    cameras = []
    for i in range(n):
        azimuth = np.deg2rad(360.0 * i / n + 10.0)
        elevation = np.deg2rad(40.0)
        eye = distance * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                                   np.sin(elevation)])
        R = _look_at(eye)
        cameras.append({"name": f"cam{i}", "rvec": cv2.Rodrigues(R)[0].ravel(), "tvec": -R @ eye})
    return cameras


def _pair() -> List[dict]:
    """Two cameras side by side along x, 30 degrees apart: their epipolar lines run along the image x."""
    cameras = []
    for i, azimuth in enumerate((-15.0, 15.0)):
        a = np.deg2rad(azimuth)
        eye = 150.0 * np.array([np.sin(a), -np.cos(a), 0.0])
        R = _look_at(eye)
        cameras.append({"name": f"cam{i}", "rvec": cv2.Rodrigues(R)[0].ravel(), "tvec": -R @ eye})
    return cameras


def _points(frames: int, seed: int = 0) -> np.ndarray:
    """(frames, parts, 3) points within 10 mm of the origin."""
    return np.random.default_rng(seed).uniform(-10.0, 10.0, (frames, len(PARTS), 3))


def _pixels(camera: dict, X: np.ndarray) -> np.ndarray:
    shape = X.shape[:-1]
    px = cv2.projectPoints(X.reshape(-1, 3), camera["rvec"], camera["tvec"], K, DIST)[0]
    return px.reshape(*shape, 2)


def _toml_value(value) -> str:
    if isinstance(value, str):
        return json.dumps(value)
    array = np.asarray(value, float)
    if array.ndim == 0:
        return repr(float(array))
    return "[" + ", ".join(_toml_value(v) for v in array) + "]"


def _write_toml(path: Path, cameras: Sequence[dict], calibration_id: str = "c0ffee") -> Path:
    lines = []
    for i, camera in enumerate(cameras):
        lines += [f"[cam_{i}]", f"name = {_toml_value(camera['name'])}", "size = [256, 256]",
                  f"matrix = {_toml_value(K)}", f"distortions = {_toml_value(DIST)}",
                  f"rotation = {_toml_value(camera['rvec'])}", f"translation = {_toml_value(camera['tvec'])}", ""]
    lines += ["[metadata]", "adjusted = false", "error = 0.25", f"calibration_id = {_toml_value(calibration_id)}",
              'units = "mm"', 'frame = "motor"']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_pose(path: Path, pixels: np.ndarray, likelihood=None, frame_idx=None) -> Path:
    """A *_raw2D_live.h5 as live pose writes it: bodyparts/coords columns plus frame_idx."""
    frames = pixels.shape[0]
    columns = pd.MultiIndex.from_product([PARTS, ["x", "y", "likelihood"]], names=["bodyparts", "coords"])
    p = np.ones(pixels.shape[:2]) if likelihood is None else likelihood
    data = np.concatenate([pixels, p[..., None]], axis=-1).reshape(frames, -1)
    df = pd.DataFrame(data, columns=columns, index=range(frames))
    df["frame_idx"] = list(range(1, frames + 1)) if frame_idx is None else list(frame_idx)
    df.to_hdf(path, key="df_with_missing", format="table", mode="w")
    return path


def _session(tmp_path: Path, cameras: Sequence[dict], X: np.ndarray, shift: Dict[str, Sequence[float]] = None,
             likelihood: Dict[str, np.ndarray] = None):
    session = tmp_path / "session003"
    session.mkdir(exist_ok=True)
    toml = _write_toml(tmp_path / "calibration.toml", cameras)
    files = {}
    for camera in cameras:
        px = _pixels(camera, X) + np.asarray((shift or {}).get(camera["name"], (0.0, 0.0)))
        files[camera["name"]] = _write_pose(session / f"20261120_rig_session003_{camera['name']}_raw2D_live.h5", px,
                                            (likelihood or {}).get(camera["name"]))
    return session, toml, files


def _enabled(**limits) -> PoseConsistencySettings:
    return offline_3d.pose_consistency_settings({"enabled": True, **limits})


# --- triangulation ------------------------------------------------------------------------

def _normalised(camera: dict, X: np.ndarray) -> np.ndarray:
    R = cv2.Rodrigues(camera["rvec"])[0]
    Xc = X @ R.T + camera["tvec"]
    return Xc[..., :2] / Xc[..., 2:]


def _projections(cameras: Sequence[dict]) -> np.ndarray:
    return np.stack([np.hstack([cv2.Rodrigues(c["rvec"])[0], c["tvec"][:, None]]) for c in cameras])


@pytest.mark.parametrize("n", [3, 6])
def test_dlt_recovers_synthetic_points(n):
    cameras = _ring(n)
    X = _points(50)
    points = np.stack([_normalised(c, X) for c in cameras])
    mask = np.ones(points.shape[:3], bool)
    recovered = triangulate_dlt(points, _projections(cameras), mask)
    assert recovered.shape == X.shape
    assert np.abs(recovered - X).max() < 1e-6


def test_fewer_than_two_valid_views_is_nan():
    cameras = _ring(3)
    X = _points(4)
    points = np.stack([_normalised(c, X) for c in cameras])
    mask = np.ones(points.shape[:3], bool)
    mask[1:, 0, :] = False  # frame 0: one camera only
    mask[:, 1, 2] = False  # frame 1, part 2: none
    mask[0, 2, :] = False  # frame 2: two cameras
    points[1, 3, 1] = np.nan  # frame 3, part 1: a NaN point is not a view even when unmasked
    mask[2, 3, 1] = False
    recovered = triangulate_dlt(points, _projections(cameras), mask)
    assert np.isnan(recovered[0]).all()
    assert np.isnan(recovered[1, 2]).all()
    assert np.isnan(recovered[3, 1]).all()
    assert np.abs(recovered[2] - X[2]).max() < 1e-6
    assert np.isfinite(recovered[1, [0, 1, 3]]).all()


def test_low_confidence_points_are_ignored(tmp_path):
    cameras = _ring(3)
    X = _points(20)
    likelihood = np.ones((20, len(PARTS)))
    likelihood[::2] = 0.1
    # cam0's low-confidence points are 40 px off: had they been used, the 3D would be wrong.
    shift = np.zeros((20, len(PARTS), 2))
    shift[::2] = 40.0
    session, toml, files = _session(tmp_path, cameras, X, likelihood={"cam0": likelihood})
    _write_pose(files["cam0"], _pixels(cameras[0], X) + shift, likelihood)
    result = export_session_3d(session, toml, files)
    with h5py.File(result.points3d_path, "r") as fh:
        points3d = fh["points3d"][()]
    assert np.abs(points3d - X).max() < 1e-4
    with h5py.File(result.reprojections_path, "r") as fh:
        error = fh["reprojection_error"][()]
    assert np.isnan(error[0, ::2]).all() and np.isfinite(error[0, 1::2]).all()
    assert np.isfinite(error[1:]).all()


def test_export_writes_expected_datasets(tmp_path):
    cameras = _ring(4)
    X = _points(30)
    session, toml, files = _session(tmp_path, cameras, X)
    result = export_session_3d(session, toml, files)
    assert result.points3d_path == session / "points3d.h5"
    assert result.reprojections_path == session / "reprojections.h5"
    names = [c["name"] for c in cameras]
    with h5py.File(result.points3d_path, "r") as fh:
        assert fh["points3d"].shape == (30, len(PARTS), 3)
        assert [n.decode() for n in fh["node_names"][()]] == PARTS
        assert [n.decode() for n in fh["camera_names"][()]] == names
        assert fh.attrs["calibration_id"] == "c0ffee" and fh.attrs["units"] == "mm"
        np.testing.assert_array_equal(fh["frame_idx"][()], np.arange(1, 31))
        np.testing.assert_allclose(fh["points3d"][()], X, atol=1e-4)
    with h5py.File(result.reprojections_path, "r") as fh:
        assert fh["reprojections"].shape == (4, 30, len(PARTS), 2)
        assert fh["reprojection_error"].shape == (4, 30, len(PARTS))
        assert [n.decode() for n in fh["node_names"][()]] == PARTS
        assert [n.decode() for n in fh["camera_names"][()]] == names
        assert np.nanmax(fh["reprojection_error"][()]) < 1e-3
        np.testing.assert_allclose(fh["reprojections"][0], _pixels(cameras[0], X), atol=1e-3)
    assert set(result.residuals) == set(names)


def test_frames_are_matched_by_frame_index(tmp_path):
    cameras = _ring(3)
    X = _points(10)
    session, toml, files = _session(tmp_path, cameras, X)
    # cam2 dropped frame 3 (index 4): its file has nine rows, and the others' frames still pair.
    keep = [i for i in range(10) if i != 3]
    _write_pose(files["cam2"], _pixels(cameras[2], X)[keep], frame_idx=[i + 1 for i in keep])
    result = export_session_3d(session, toml, files)
    with h5py.File(result.points3d_path, "r") as fh:
        np.testing.assert_allclose(fh["points3d"][()], X, atol=1e-4)
    with h5py.File(result.reprojections_path, "r") as fh:
        assert np.isnan(fh["reprojection_error"][2, 3]).all()


def _outputs(result) -> dict:
    with h5py.File(result.points3d_path, "r") as points, h5py.File(result.reprojections_path, "r") as reprojections:
        return {"points3d": points["points3d"][()], "frame_idx": points["frame_idx"][()],
                "reprojections": reprojections["reprojections"][()],
                "reprojection_error": reprojections["reprojection_error"][()],
                "reprojection_frame_idx": reprojections["frame_idx"][()]}


def test_a_session_streamed_in_blocks_equals_one_block(tmp_path, monkeypatch):
    cameras = _ring(3)
    n = 50_000
    X = _points(n, seed=5)
    likelihood = np.ones((n, len(PARTS)))
    likelihood[::7, 1] = 0.2
    session, toml, files = _session(tmp_path, cameras, X, likelihood={"cam1": likelihood})
    # cam2 dropped frames across a block edge: frames still pair by frame_idx from block to block.
    keep = np.setdiff1d(np.arange(n), np.arange(6_990, 7_010))
    _write_pose(files["cam2"], _pixels(cameras[2], X)[keep], frame_idx=keep + 1)

    monkeypatch.setattr(offline_3d, "BLOCK_FRAMES", 10 ** 9)
    whole = export_session_3d(session, toml, files)
    expected = _outputs(whole)
    monkeypatch.setattr(offline_3d, "BLOCK_FRAMES", 7_000)
    blocked = export_session_3d(session, toml, files)
    got = _outputs(blocked)
    assert expected["points3d"].shape == (n, len(PARTS), 3)
    for key, value in expected.items():
        np.testing.assert_allclose(got[key], value, rtol=0, atol=1e-9, err_msg=key)
    for name in whole.residuals:
        np.testing.assert_array_equal(blocked.residuals[name].counts, whole.residuals[name].counts)
        np.testing.assert_array_equal(blocked.residuals[name].frame_counts, whole.residuals[name].frame_counts)
    # Chunked and compressed, and grown along the frame axis.
    with h5py.File(blocked.points3d_path, "r") as fh:
        for key, axis in (("points3d", 0), ("frame_idx", 0)):
            assert fh[key].chunks is not None and fh[key].compression == "gzip" and fh[key].maxshape[axis] is None
    with h5py.File(blocked.reprojections_path, "r") as fh:
        for key in ("reprojections", "reprojection_error"):
            assert fh[key].chunks is not None and fh[key].compression == "gzip" and fh[key].maxshape[1] is None


def test_a_failed_export_leaves_no_partial_file_and_the_old_one_as_it_was(tmp_path, monkeypatch):
    cameras = _ring(3)
    session, toml, files = _session(tmp_path, cameras, _points(30))
    export_session_3d(session, toml, files)
    before = {p.name: p.read_bytes() for p in session.iterdir()}
    assert {"points3d.h5", "reprojections.h5"} <= set(before)
    monkeypatch.setattr(offline_3d, "BLOCK_FRAMES", 10)
    calls, real = [], offline_3d.project

    def failing(points3d, camera):
        calls.append(camera.name)
        if len(calls) > 4:  # in the first block, once its points are written
            raise RuntimeError("disk full")
        return real(points3d, camera)

    monkeypatch.setattr(offline_3d, "project", failing)
    with pytest.raises(RuntimeError, match="disk full"):
        export_session_3d(session, toml, files)
    assert {p.name: p.read_bytes() for p in session.iterdir()} == before


def test_an_export_removes_the_temporary_files_a_stopped_pass_left(tmp_path):
    cameras = _ring(3)
    session, toml, files = _session(tmp_path, cameras, _points(30))
    stale = [session / "points3d.h5.1234.tmp", session / "reprojections.h5.1234.tmp"]
    other = session / "notes.tmp"
    for path in (*stale, other):
        path.write_bytes(b"partial")

    result = export_session_3d(session, toml, files)

    assert not any(path.exists() for path in stale) and other.exists()
    assert result.points3d_path.exists() and result.reprojections_path.exists()


# --- the pose-consistency check -----------------------------------------------------------

def test_moved_camera_is_flagged(tmp_path):
    cameras = _ring(6)
    X = _points(400)
    session, toml, files = _session(tmp_path, cameras, X, shift={"cam2": (12.0, 0.0)})
    result = export_session_3d(session, toml, files)
    verdicts = pose_consistency(result.residuals, _enabled())
    assert verdicts["cam2"].status == "possibly moved"
    assert verdicts["cam2"].median_px > 6.0 and verdicts["cam2"].n_obs == 400 * len(PARTS)
    for name in ("cam0", "cam1", "cam3", "cam4", "cam5"):
        assert verdicts[name].status == "ok", verdicts[name]
    assert "possibly moved: cam2, median residual" in verdicts["cam2"].describe()
    assert "limit 6.0" in verdicts["cam2"].describe()


def test_consistent_cameras_are_ok_and_per_camera_limits_apply(tmp_path):
    cameras = _ring(3)
    X = _points(400)
    session, toml, files = _session(tmp_path, cameras, X, shift={"cam1": (4.0, 0.0)})
    result = export_session_3d(session, toml, files)
    assert {v.status for v in pose_consistency(result.residuals, _enabled()).values()} == {"ok"}
    tight = _enabled(per_camera={"cam1": {"median_px": 1.0}})
    verdicts = pose_consistency(result.residuals, tight)
    assert verdicts["cam1"].status == "possibly moved"
    # The optional p95 limit is a second, independent bar.
    p95 = pose_consistency(result.residuals, _enabled(p95_px=1.0))
    assert p95["cam1"].status == "possibly moved"


def test_two_cameras_report_pair_inconsistent(tmp_path):
    cameras = _pair()
    X = _points(400)
    session, toml, files = _session(tmp_path, cameras, X)
    consistent = export_session_3d(session, toml, files)
    assert {v.status for v in pose_consistency(consistent.residuals, _enabled()).values()} == {"ok"}
    # Off its epipolar line: the pair can no longer agree, and neither camera can be named.
    session, toml, files = _session(tmp_path, cameras, X, shift={"cam1": (0.0, 12.0)})
    result = export_session_3d(session, toml, files)
    verdicts = pose_consistency(result.residuals, _enabled())
    assert {v.status for v in verdicts.values()} == {"pair inconsistent"}
    assert all(v.median_px > 6.0 for v in verdicts.values())


def test_not_enough_data(tmp_path):
    cameras = _ring(3)
    session, toml, files = _session(tmp_path, cameras, _points(50), shift={"cam0": (20.0, 0.0)})
    verdicts = pose_consistency(export_session_3d(session, toml, files).residuals, _enabled())
    assert {v.status for v in verdicts.values()} == {"not enough data"}
    # Enough frames, too few confident observations.
    session, toml, files = _session(tmp_path, cameras, _points(400))
    verdicts = pose_consistency(export_session_3d(session, toml, files).residuals,
                                _enabled(min_observations=5000))
    assert {v.status for v in verdicts.values()} == {"not enough data"}
    assert all(v.n_obs == 400 * len(PARTS) for v in verdicts.values())


def test_no_observations_is_not_enough_data_whatever_the_minimums():
    verdict = pose_consistency({"cam0": ResidualStats("cam0", leave_one_out=True)},
                               _enabled(min_observations=0, min_frames=0))["cam0"]
    assert verdict.status == "not enough data" and verdict.n_obs == 0 and verdict.median_px is None


def test_three_cameras_one_knocked_flags_only_it(tmp_path):
    cameras = _ring(3)
    session, toml, files = _session(tmp_path, cameras, _points(400), shift={"cam0": (12.0, 0.0)})
    result = export_session_3d(session, toml, files)
    # In one round each camera is measured against a point cam0 helped to place, so all are over.
    assert {v.status for v in pose_consistency(result.residuals, _enabled()).values()} == {"possibly moved"}
    verdicts = attribute_moved_cameras(result, _enabled())
    assert verdicts["cam0"].status == "possibly moved" and verdicts["cam0"].median_px > 6.0
    # Without cam0, the other two agree as a pair.
    assert verdicts["cam1"].status == "ok" and verdicts["cam2"].status == "ok"
    assert verdicts["cam1"].median_px < 1.0


def test_six_cameras_two_knocked_flags_both(tmp_path):
    cameras = _ring(6)
    session, toml, files = _session(tmp_path, cameras, _points(400),
                                    shift={"cam1": (12.0, 0.0), "cam4": (0.0, 12.0)})
    verdicts = attribute_moved_cameras(export_session_3d(session, toml, files), _enabled())
    assert {name for name, v in verdicts.items() if v.status == "possibly moved"} == {"cam1", "cam4"}
    for name in ("cam0", "cam2", "cam3", "cam5"):
        assert verdicts[name].status == "ok", verdicts[name]


def test_settings_are_read_from_settings_yaml_and_never_written(tmp_path):
    root = tmp_path / "calibrations"
    assert read_pose_consistency_settings(root) == PoseConsistencySettings()
    defaults = PoseConsistencySettings()
    assert defaults.enabled is False
    limits = defaults.for_camera("anything")
    assert (limits.median_px, limits.p95_px, limits.min_frames, limits.min_observations, limits.min_confidence) == (
        6.0, None, 300, 1000, 0.5)
    root.mkdir()
    library.update_settings(root, live3d=True, checks={"quality": "warn", "pose_consistency": {
        "enabled": True, "median_px": 5.0, "per_camera": {"camera4": {"median_px": 9.0, "p95_px": 15}}}})
    text = library.settings_path(root).read_bytes()
    settings = read_pose_consistency_settings(root)
    assert settings.enabled is True
    assert settings.for_camera("left").median_px == 5.0 and settings.for_camera("left").p95_px is None
    assert settings.for_camera("camera4").median_px == 9.0 and settings.for_camera("camera4").p95_px == 15.0
    assert settings.for_camera("camera4").min_frames == 300
    assert library.settings_path(root).read_bytes() == text
    # A value of the wrong type is ignored, with the default in its place.
    library.update_settings(root, checks={"pose_consistency": {"enabled": "yes", "median_px": "big"}})
    settings = read_pose_consistency_settings(root)
    assert settings.enabled is False and settings.for_camera("left").median_px == 6.0


# --- which cameras a session triangulates -------------------------------------------------

CALIBRATION_CAMERAS = [
    {"name": "left", "serial": "21000001", "camera_id": 0, "calibrated": True, "reason": ""},
    {"name": "right", "serial": "21000002", "camera_id": 1, "calibrated": True, "reason": ""},
    {"name": "camera4", "serial": "21000004", "camera_id": 3, "calibrated": True, "reason": ""},
    {"name": "stimCam", "serial": "20142630", "camera_id": 2, "calibrated": False,
     "reason": "too few board views: 4 of 12 needed"},
]


def test_swapped_camera_excluded_and_named():
    recorded = {
        "left": {"serial": "21000001", "inCalibration": True},
        "right": {"serial": "21000099", "inCalibration": False,
                  "uncalibratedReason": "swapped: calibrated serial 21000002, now 21000099"},
        # Renamed: the serial is camera4's, so it is camera4.
        "camera5": {"serial": "21000004", "inCalibration": True},
        "stimCam": {"serial": "20142630", "inCalibration": False,
                    "uncalibratedReason": "too few board views: 4 of 12 needed"},
        "camera6": {"serial": "21000006", "inCalibration": False},
    }
    selected = select_session_cameras(CALIBRATION_CAMERAS, recorded)
    assert selected.used == {"left": "left", "camera5": "camera4"}
    assert selected.excluded == {
        "right": "swapped: calibrated serial 21000002, now 21000099",
        "stimCam": "too few board views: 4 of 12 needed",
        "camera6": "not in the session's calibration",
    }
    # The serial decides even when the metadata says the camera was in the calibration.
    recorded["right"] = {"serial": "21000099", "inCalibration": True}
    assert select_session_cameras(CALIBRATION_CAMERAS, recorded).excluded["right"] == (
        "swapped: calibrated serial 21000002, now 21000099")
    # A camera without a serial on either side is matched by name.
    no_serials = [dict(c, serial=None) for c in CALIBRATION_CAMERAS[:2]]
    assert select_session_cameras(no_serials, {"left": {}, "right": {"serial": None}}).used == {
        "left": "left", "right": "right"}


RIG3 = synthetic_rig(noise_px=0.0, frame_rotation_deg=35.0, cameras=("left", "right", "camera4"))
CAPTURE3 = [CaptureCamera("left", "21000001", 0), CaptureCamera("right", "21000002", 1),
            CaptureCamera("camera4", "21000004", 3)]
LIVE3 = {"left": BASE, "right": BASE, "camera4": PresetGeometry(2, 300, 200, 10, 40)}


def _entry(config: Path, rig=RIG3, capture=CAPTURE3, live=LIVE3) -> Path:
    """A format-3 library entry, for left, right and camera4 by default."""
    root = library.library_root(config)
    built = config / "built"
    store.write_calibration(built, fit=rig.truth, preset_sets=presets_for_cameras(live), board=rig.board,
                            report=_REPORT, capture={}, cameras=capture)
    return library.entry_path(root, library.add_entry(root, built))


@functools.lru_cache(maxsize=None)
def _rig_abc():
    """Three cameras named a, b and c: no left-right pair."""
    return synthetic_rig(noise_px=0.0, frame_rotation_deg=35.0, cameras=("a", "b", "c"))


CAPTURE_ABC = [CaptureCamera("a", "31000001", 0), CaptureCamera("b", "31000002", 1),
               CaptureCamera("c", "31000003", 2)]
LIVE_ABC = {"a": BASE, "b": BASE, "c": BASE}


def _params(g: PresetGeometry) -> dict:
    return {"hbin": g.binning, "vbin": g.binning, "width": g.width, "height": g.height,
            "offsetx": g.offset_x, "offsety": g.offset_y}


def _motor_points(frames: int, rig=RIG3) -> np.ndarray:
    """Points every camera sees: around the middle of the board's travel."""
    centre = rig.world_corners((0.0, 22.0, -28.0)).mean(axis=0)
    return centre + np.random.default_rng(3).uniform(-4.0, 4.0, (frames, len(PARTS), 3))


def _session_pixels(cam: str, X: np.ndarray, g: PresetGeometry, rig=RIG3) -> np.ndarray:
    m = rig.truth.cameras[cam]
    sensor = cv2.projectPoints(X.reshape(-1, 3), m.rvec, m.tvec, m.K, m.dist)[0].reshape(-1, 2)
    return sensor_to_preset_points(sensor, g).reshape(*X.shape[:-1], 2)


def _pose_path(project: ProjectInfo, cam: str) -> Path:
    return Path(project.get_intersession_pose_path(cam, suffix="_live"))


def _recorded_session(tmp_path: Path, entry: Path, serials: Dict[str, str], X: np.ndarray, *,
                      live3d_reason=None, rig=RIG3, live=LIVE3, geometries=None, fps=None):
    """(project, session folder, metadata) of a session recorded with `serials`, each pose file
    where live pose writes it. `geometries` overrides a camera's recorded window, and `fps`
    records a camera's frame rate in its configuration."""
    project = _project(tmp_path)
    session = Path(project.get_session_path()[0])
    session.mkdir(parents=True, exist_ok=True)
    index = store.load_index(entry)
    calibration_serials = {c["name"]: c["serial"] for c in index.cameras}
    cameras, configuration = {}, []
    for cam, serial in serials.items():
        g = (geometries or {}).get(cam, live[cam])
        _write_pose(_pose_path(project, cam), _session_pixels(cam, X, g, rig))
        swapped = serial != calibration_serials[cam]
        cameras[cam] = {"serial": serial, "inCalibration": not swapped, "uncalibratedReason": (
            f"swapped: calibrated serial {calibration_serials[cam]}, now {serial}" if swapped else None)}
        params = _params(g)
        if fps and cam in fps:
            params["fps"] = fps[cam]
        configuration.append({"name": cam, "scheme": "spinnaker", "host": serial, "params": params})
    calibration3d = {"id": index.id, "path": f"calibrations/{index.id}", "format": 3, "preset": None}
    if live3d_reason is not None:
        calibration3d.update(live3dDisabledReason=live3d_reason, live3d={"enabled": False,
                                                                         "disabledReason": live3d_reason})
    metadata = {"metadataSchemaVersion": 3, "scope": "session",
                "hardware": {"configured": {"cameras": cameras, "calibration3d": calibration3d}},
                "configuration": {"cameras": configuration}}
    return project, session, metadata


def test_session_offline_3d_uses_every_calibrated_camera_but_the_swapped_one(tmp_path):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    before = _tree_hashes(entry)
    X = _motor_points(60)
    project, session, metadata = _recorded_session(
        tmp_path, entry, {"left": "21000001", "right": "21000099", "camera4": "21000004"}, X)
    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)
    assert result.excluded == {"right": "swapped: calibrated serial 21000002, now 21000099"}
    with h5py.File(result.points3d_path, "r") as fh:
        assert [n.decode() for n in fh["camera_names"][()]] == ["left", "camera4"]
        assert fh.attrs["calibration_id"] == entry.name
        np.testing.assert_allclose(fh["points3d"][()], X, atol=1e-3)
    report = json.loads((session / "offline3d_report.json").read_text(encoding="utf-8"))
    assert report["calibrationId"] == entry.name
    assert report["cameras"] == {"left": "left", "camera4": "camera4"}
    assert report["excluded"] == {"right": "swapped: calibrated serial 21000002, now 21000099"}
    assert report["poseConsistency"] is None, "the check is off by default"
    # camera4's 3D used its own geometry (bin 2, its own ROI), derived beside the entry.
    assert _tree_hashes(entry) == before


def test_session_offline_3d_with_fewer_than_two_cameras_is_2d_only(tmp_path):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    project, session, metadata = _recorded_session(tmp_path, entry, {"left": "21000001", "right": "21000099"},
                                                   _motor_points(10))
    assert session_offline_3d(project, entry, metadata, library_dir=entry.parent) is None
    assert not (session / "points3d.h5").exists()
    report = json.loads((session / "offline3d_report.json").read_text(encoding="utf-8"))
    assert report["twoDOnlyReason"] == "fewer than 2 calibrated cameras: left (right: swapped: calibrated serial" \
                                       " 21000002, now 21000099)"


def test_session_offline_3d_runs_the_check_when_enabled(tmp_path):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    library.update_settings(entry.parent, checks={"pose_consistency": {
        "enabled": True, "min_frames": 10, "min_observations": 10}})
    project, session, metadata = _recorded_session(
        tmp_path, entry, {"left": "21000001", "right": "21000002", "camera4": "21000004"}, _motor_points(40))
    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)
    assert {v.status for v in result.consistency.values()} == {"ok"}
    report = json.loads((session / "offline3d_report.json").read_text(encoding="utf-8"))
    assert set(report["poseConsistency"]) == {"left", "right", "camera4"}
    assert report["poseConsistency"]["camera4"]["status"] == "ok"


THREE = {"left": "21000001", "right": "21000002", "camera4": "21000004"}


def test_a_per_camera_override_is_given_by_the_configured_name(tmp_path):
    # As the reference-image check takes it: the camera's name in the app, which the session
    # maps to the calibration's name by serial (here camera4 has been renamed stimCam).
    entry = _entry(tmp_path / "reachAQ")
    library.update_settings(entry.parent, checks={"pose_consistency": {
        "enabled": True, "min_frames": 10, "min_observations": 10,
        "per_camera": {"stimCam": {"median_px": 9.0}, "camera4": {"median_px": 1.0}}}})
    project, session, metadata = _recorded_session(tmp_path, entry, THREE, _motor_points(40))
    _pose_path(project, "camera4").rename(_pose_path(project, "stimCam"))
    cameras = metadata["hardware"]["configured"]["cameras"]
    cameras["stimCam"] = cameras.pop("camera4")
    for camera in metadata["configuration"]["cameras"]:
        if camera["name"] == "camera4":
            camera["name"] = "stimCam"

    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)

    assert json.loads((session / "offline3d_report.json").read_text(encoding="utf-8"))["cameras"]["stimCam"] == "camera4"
    # stimCam's override is camera4's; the calibration name camera4 is no configured camera's.
    assert result.consistency["camera4"].median_limit_px == 9.0
    assert result.consistency["left"].median_limit_px == result.consistency["right"].median_limit_px == 6.0


def test_a_calibrated_camera_without_a_readable_pose_file_is_named(tmp_path):
    entry = _entry(tmp_path / "reachAQ")
    project, session, metadata = _recorded_session(tmp_path, entry, THREE, _motor_points(20))
    _pose_path(project, "camera4").unlink()
    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)
    assert result.excluded == {"camera4": "no 2D pose file"}
    with h5py.File(result.points3d_path, "r") as fh:
        assert [n.decode() for n in fh["camera_names"][()]] == ["left", "right"]
    # A file that cannot be read is named with the error.
    _pose_path(project, "right").write_bytes(b"not an HDF5 file")
    assert session_offline_3d(project, entry, metadata, library_dir=entry.parent) is None
    report = json.loads((session / "offline3d_report.json").read_text(encoding="utf-8"))
    assert report["excluded"]["camera4"] == "no 2D pose file"
    assert report["excluded"]["right"].startswith("2D pose file unreadable: ")


def test_a_camera_named_left_does_not_take_far_left_s_pose_file(tmp_path):
    entry = _entry(tmp_path / "reachAQ")
    project, session, metadata = _recorded_session(tmp_path, entry, THREE, _motor_points(20))
    _pose_path(project, "left").rename(_pose_path(project, "far_left"))
    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)
    assert result.excluded == {"left": "no 2D pose file"}
    with h5py.File(result.points3d_path, "r") as fh:
        assert [n.decode() for n in fh["camera_names"][()]] == ["right", "camera4"]


def test_a_camera_recorded_at_another_frame_rate_is_not_paired(tmp_path):
    entry = _entry(tmp_path / "reachAQ")
    project, session, metadata = _recorded_session(tmp_path, entry, THREE, _motor_points(20),
                                                   fps={"left": 150, "right": 150.0, "camera4": 900})
    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)
    assert result.excluded == {"camera4": "different frame rate (900 Hz vs 150 Hz)"}
    # The session metadata's camera entry, when it gives a rate, is read first; the rate most
    # cameras share is the one kept.
    metadata["hardware"]["configured"]["cameras"]["right"]["frameRateHz"] = 900
    result = session_offline_3d(project, entry, metadata, library_dir=entry.parent)
    assert result.excluded == {"left": "different frame rate (150 Hz vs 900 Hz)"}


def _tree_hashes(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


# --- intersession processing --------------------------------------------------------------

def test_intersession_live_3d_switched_off_is_not_refused(tmp_path, monkeypatch):
    root = tmp_path / "reachAQ"
    folder = root / NAME
    index = _write_format3_with_live_set(folder)
    project = _project(tmp_path)
    _write_metadata(project, _metadata(IN_SECOND_WINDOW, id=index.id, preset="512x512_bin2",
                                       live3dDisabledReason=LIVE_3D_OFF,
                                       live3d={"enabled": False, "disabledReason": LIVE_3D_OFF}))
    seen = _capture_session_reach_3d(monkeypatch)
    with pytest.raises(_Stop):
        intersession_process(project, calib_root=root)
    assert seen["folder"] == folder


def _capture_session_reach_3d(monkeypatch) -> dict:
    """Stand in for the every-camera reach 3D: record what it was handed, then stop the run."""
    seen = {}

    def fake(project, location, folder, metadata, **kwargs):
        seen.update(folder=folder, metadata=metadata)
        raise _Stop

    monkeypatch.setattr(intersession_module, "session_reach_3d", fake)
    return seen


def _touch_pose_files(project, names):
    for name in names:
        path = Path(project.get_intersession_pose_path(name))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_intersession_live_3d_off_without_a_preset_reads_the_recorded_geometry(tmp_path, monkeypatch):
    root = tmp_path / "reachAQ"
    folder = root / NAME
    index = _write_format3_with_live_set(folder)
    project = _project(tmp_path)
    data = _metadata(IN_SECOND_WINDOW, id=index.id, preset=None, live3dDisabledReason=LIVE_3D_OFF)
    data["configuration"] = {"cameras": [{"name": cam, "params": _params(PRESETS[1])} for cam in ("left", "right")]}
    _write_metadata(project, data)
    seen = _capture_session_reach_3d(monkeypatch)
    with pytest.raises(_Stop):
        intersession_process(project, calib_root=root)
    from reachaq.inference.analysis.session_3d import session_cameras
    _touch_pose_files(project, ("left", "right"))
    project.camera_names = ["left", "right"]
    assert session_cameras(project, seen["folder"], seen["metadata"]).geometries == (PRESETS[1], PRESETS[1])


def test_intersession_live_3d_off_with_a_swapped_left_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "reachAQ"
    index = _write_format3_with_live_set(root / NAME)
    project = _project(tmp_path)
    data = _metadata(IN_SECOND_WINDOW, id=index.id, preset=None, live3dDisabledReason=LIVE_3D_OFF)
    reason = "swapped: calibrated serial 21000001, now 21000099"
    data["hardware"]["configured"]["cameras"] = {
        "left": {"serial": "21000099", "inCalibration": False, "uncalibratedReason": reason},
        "right": {"serial": "21000002", "inCalibration": True, "uncalibratedReason": None},
    }
    _write_metadata(project, data)
    _touch_pose_files(project, ("left", "right"))
    # Left is left out with its reason; right alone cannot give 3D.
    with pytest.raises(CalibrationGeometryError, match="left: swapped"):
        intersession_process(project, calib_root=root)


def test_intersession_live_3d_off_with_unreadable_recorded_params_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "reachAQ"
    index = _write_format3_with_live_set(root / NAME)
    project = _project(tmp_path)
    data = _metadata(IN_SECOND_WINDOW, id=index.id, preset=None, live3dDisabledReason=LIVE_3D_OFF)
    data["configuration"] = {"cameras": [{"name": "left", "params": {"hbin": 2, "vbin": 4}},
                                         {"name": "right", "params": _params(PRESETS[1])}]}
    _write_metadata(project, data)
    _touch_pose_files(project, ("left", "right"))
    # Never read at the live set or the base preset as a guess: left is left out, with why.
    with pytest.raises(CalibrationGeometryError, match="left: its recorded camera geometry cannot be read"):
        intersession_process(project, calib_root=root)


def test_offline_3d_runs_for_a_session_without_a_left_right_pair(tmp_path, caplog):
    config = tmp_path / "reachAQ"
    rig = _rig_abc()
    entry = _entry(config, rig=rig, capture=CAPTURE_ABC, live=LIVE_ABC)
    X = _motor_points(30, rig)
    project, session, metadata = _recorded_session(
        tmp_path, entry, {"a": "31000001", "b": "31000002", "c": "31000003"}, X, rig=rig, live=LIVE_ABC)
    _write_metadata(project, metadata)
    # Reach 3D has no offline 2D pose files to read: it is refused, and offline 3D runs regardless.
    with caplog.at_level(logging.WARNING), pytest.raises(CalibrationGeometryError, match="fewer than 2"):
        intersession_process(project, calib_root=config)
    assert "the earlier analysis step of session" in caplog.text and "runs regardless" in caplog.text
    assert "the left-right 3D of session" not in caplog.text, "a segmentation failure is not a left-right failure"
    with h5py.File(session / "points3d.h5", "r") as fh:
        assert [n.decode() for n in fh["camera_names"][()]] == ["a", "b", "c"]
        np.testing.assert_allclose(fh["points3d"][()], X, atol=1e-3)


def test_offline_3d_of_a_calibration_outside_the_library_derives_into_the_session(tmp_path, monkeypatch):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    outside = tmp_path / "elsewhere" / entry.name
    shutil.copytree(entry, outside)
    home = tmp_path / "home" / "reachAQ"
    monkeypatch.setattr(intersession_module, "DEFAULT_CONFIG_DIR", home)
    # camera4 at a window no stored preset set has, so its TOML is derived.
    project, session, metadata = _recorded_session(tmp_path, entry, THREE, _motor_points(20),
                                                   geometries={"camera4": PresetGeometry(2, 300, 200, 12, 40)})
    metadata["hardware"]["configured"]["calibration3d"]["preset"] = BASE.name
    _write_metadata(project, metadata)
    monkeypatch.setattr(intersession_module, "session_reach_3d", lambda *args, **kwargs: (None, None))

    def stop(**kwargs):
        raise _Stop

    monkeypatch.setattr(intersession_module, "segment_reaches", stop)
    with pytest.raises(_Stop):
        intersession_process(project, calib_dir=outside)
    assert (session / "points3d.h5").is_file()
    assert list((session / intersession_module.OFFLINE_DERIVED_DIR).rglob("calibration.toml"))
    assert not library.derived_root(library.library_root(home)).exists()
    assert not library.derived_root(entry.parent).exists()


def test_intersession_runs_offline_3d_after_2d_processing(tmp_path, monkeypatch):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    library.set_active(entry.parent, entry.name, by="test")
    project, session, metadata = _recorded_session(
        tmp_path, entry, {"left": "21000001", "right": "21000002", "camera4": "21000004"}, _motor_points(5),
        live3d_reason=LIVE_3D_OFF)
    metadata["hardware"]["configured"]["calibration3d"]["preset"] = BASE.name
    metadata["boundary"] = {"startWallTime": IN_SECOND_WINDOW.timestamp()}
    _write_metadata(project, metadata)
    calls = []
    monkeypatch.setattr(intersession_module, "session_reach_3d",
                        lambda *args, **kwargs: calls.append("2d") or (None, None))
    monkeypatch.setattr(intersession_module, "session_offline_3d",
                        lambda project, folder, data, *, library_dir, derived_dir: calls.append(
                            ("3d", Path(project.get_session_path()[0]), folder,
                             data["hardware"]["configured"]["calibration3d"]["id"], library_dir, derived_dir)))

    def stop(**kwargs):
        raise _Stop

    monkeypatch.setattr(intersession_module, "segment_reaches", stop)
    with pytest.raises(_Stop):
        intersession_process(project, calib_root=config)
    location = Path(project.get_session_path()[0])
    assert calls == ["2d", ("3d", location, entry, entry.name, entry.parent, None)]


def _recorded_order(tmp_path, monkeypatch):
    """A session whose 2D step, segmentation, response and offline 3D are stubs that record their order."""
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    project = _project(tmp_path)
    _write_metadata(project, _metadata(IN_SECOND_WINDOW, id=entry.name, preset=BASE.name))
    calls = []
    monkeypatch.setattr(intersession_module, "session_reach_3d",
                        lambda *args, **kwargs: calls.append("2d") or (None, None))
    monkeypatch.setattr(intersession_module, "segment_reaches", lambda **kwargs: calls.append("segment") or {
        "pellets_consumed": 0, "reach_events": [], "other_events": []})
    monkeypatch.setattr(intersession_module, "IntersessionResponse",
                        lambda **fields: calls.append("response") or ("response", fields))
    monkeypatch.setattr(intersession_module, "session_offline_3d",
                        lambda project, folder, data, **kwargs: calls.append("3d"))
    return project, entry, calls


def test_intersession_builds_the_response_before_offline_3d(tmp_path, monkeypatch):
    project, entry, calls = _recorded_order(tmp_path, monkeypatch)

    response = intersession_process(project, calib_dir=entry)

    assert calls == ["2d", "segment", "response", "3d"]
    assert response == ("response", {"food_consumed": 0, "reach_events": [], "other_events": []})


def test_intersession_can_leave_offline_3d_to_its_caller(tmp_path, monkeypatch):
    # The app hands the response on first, then runs the pass (InferenceModel._offline_3d_after_detection).
    project, entry, calls = _recorded_order(tmp_path, monkeypatch)

    intersession_process(project, calib_dir=entry, offline_3d=False)
    assert calls == ["2d", "segment", "response"]
    intersession_module.intersession_offline_3d(project, calib_dir=entry)
    assert calls == ["2d", "segment", "response", "3d"]


def test_intersession_offline_3d_failure_does_not_stop_the_session(tmp_path, monkeypatch, caplog):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    project = _project(tmp_path)
    _write_metadata(project, _metadata(IN_SECOND_WINDOW, id=entry.name, preset=BASE.name))
    monkeypatch.setattr(intersession_module, "session_reach_3d", lambda *args, **kwargs: (None, None))

    def broken(*args, **kwargs):
        raise ValueError("a broken pose file")

    monkeypatch.setattr(intersession_module, "session_offline_3d", broken)

    def stop(**kwargs):
        raise _Stop

    monkeypatch.setattr(intersession_module, "segment_reaches", stop)
    with pytest.raises(_Stop):
        intersession_process(project, calib_dir=entry)
    assert "offline 3D of session" in caplog.text and "a broken pose file" in caplog.text


# --- camera offsets of a library entry ----------------------------------------------------

def test_intersession_offsets_of_a_library_entry_come_from_the_offsets_store(tmp_path):
    config = tmp_path / "reachAQ"
    entry = _entry(config)
    store_dir = entry.parent / ".offsets" / entry.name
    # None yet: generated for this run, never saved, and nothing is written in the entry.
    before = _tree_hashes(entry)
    assert _load_saved_offsets(entry.as_posix()) == (None, False)
    assert _tree_hashes(entry) == before
    # A plain camera_offsets.pkl in the store, as the app writes it today.
    store_dir.mkdir(parents=True)
    (store_dir / DEFAULT_CAM_OFFSET_FILE_NAME).write_bytes(pickle.dumps({"x_off": 1.0}))
    assert _load_saved_offsets(entry.as_posix()) == ({"x_off": 1.0}, False)
    # Timestamped DCS results: the newest by name wins over the plain file.
    (store_dir / "camera_offsets-20261119T100000Z.pkl").write_bytes(pickle.dumps({"x_off": 2.0}))
    (store_dir / "camera_offsets-20261120T090000Z.pkl").write_bytes(pickle.dumps({"x_off": 3.0}))
    assert _load_saved_offsets(entry.as_posix()) == ({"x_off": 3.0}, False)


def test_a_recorded_offsets_file_is_found_past_a_same_named_file_with_another_sha256(tmp_path):
    # B9-10: the search stopped at the first file of the recorded name, even
    # when its sha256 differed and a later place kept the right one.
    from reachaq.inference.analysis.prepare_jetson_data import _recorded_offsets_path

    entry = _entry(tmp_path / "reachAQ")
    store_dir = entry.parent / ".offsets" / entry.name
    store_dir.mkdir(parents=True)
    used = pickle.dumps({"x_off": 5.0})
    (store_dir / DEFAULT_CAM_OFFSET_FILE_NAME).write_bytes(pickle.dumps({"x_off": 6.0}))
    (entry / DEFAULT_CAM_OFFSET_FILE_NAME).write_bytes(used)
    recorded = {"name": DEFAULT_CAM_OFFSET_FILE_NAME, "sha256": hashlib.sha256(used).hexdigest()}

    assert _recorded_offsets_path(entry.as_posix(), recorded) == (entry / DEFAULT_CAM_OFFSET_FILE_NAME, "")

    (entry / DEFAULT_CAM_OFFSET_FILE_NAME).unlink()
    path, why = _recorded_offsets_path(entry.as_posix(), recorded)
    assert path is None and "does not have the sha256" in why


def test_intersession_offsets_fall_back_to_a_legacy_entry_s_own_file(tmp_path):
    config = tmp_path / "reachAQ"
    legacy = config / NAME
    (legacy / "camera_matrix").mkdir(parents=True)
    (legacy / "camera_matrix" / "stereo_params.pickle").write_bytes(b"not read")
    (legacy / DEFAULT_CAM_OFFSET_FILE_NAME).write_bytes(pickle.dumps({"x_off": 7.0}))
    legacy_id, = library.import_existing(config)
    entry = library.library_root(config) / legacy_id
    assert _load_saved_offsets(entry.as_posix()) == ({"x_off": 7.0}, False)
    # Outside the library a legacy folder keeps today's behaviour: missing offsets are saved there.
    (legacy / DEFAULT_CAM_OFFSET_FILE_NAME).unlink()
    assert _load_saved_offsets(legacy.as_posix()) == (None, True)


def test_recorded_geometry_reads_params_as_the_app_does():
    calibration_geometry = pytest.importorskip("reachaq.app.model.calibration_geometry")
    assert offline_3d.SPINCAM_DEFAULT_GEOMETRY == calibration_geometry.SPINCAM_DEFAULT_GEOMETRY
    for params in ({}, {"hbin": 2, "vbin": 2, "width": 512, "height": 400, "offset_x": 30, "offsety": "12"},
                   {"offsetx": 10, "offset_x": 20, "width": " none "}):
        assert offline_3d.recorded_geometry(params) == calibration_geometry.live_inference_geometry(params), params
    with pytest.raises(ValueError):
        offline_3d.recorded_geometry({"hbin": 2, "vbin": 4})


def test_one_pose_file_without_frame_idx_is_named_when_all_pair_by_row(caplog):
    # B9-07: every camera fell back to pairing by row, with no word of it.
    from types import SimpleNamespace

    with_index = SimpleNamespace(node_names=["Pellet"], frame_idx=np.arange(3), n_rows=3,
                                 path=Path("left_live.h5"))
    without = SimpleNamespace(node_names=["Pellet"], frame_idx=None, n_rows=3,
                              path=Path("right_live.h5"))

    with caplog.at_level(logging.WARNING):
        poses = offline_3d._SessionPoses([], [with_index, without], 0.5)

    assert list(poses.frames) == [0, 1, 2]
    assert "pairs frames by row" in caplog.text and "right_live.h5" in caplog.text
    assert "left_live.h5" not in caplog.text
