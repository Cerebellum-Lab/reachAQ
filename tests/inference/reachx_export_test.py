"""The ReachX export: ReachX's own arithmetic on the exported pair gives reachAQ's oriented frame."""

import io
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

from reachaq.inference.multires_calibration.geometry import PresetGeometry, map_intrinsics, sensor_to_preset_points
from reachaq.inference.multires_calibration.products import motor_to_inference_signs
from reachaq.inference.reachx_export import (
    OFFSETS_FILE,
    STEREO_PICKLE,
    ExportRefused,
    build_pair_export,
    export_frame,
    write_export,
)
from reachaq.inference.triangulation import LiveCamera
from multires_synthetic import synthetic_rig

BASE = PresetGeometry(4, 256, 256, 52, 6)
NAMES = ("left", "right", "camera4")
# What ReachX's restricted reader lets a stereo pickle name (reachx/autotrainer/calibration.py).
REACHX_GLOBALS = {("numpy.core.numeric", "_frombuffer"), ("numpy", "dtype"), ("numpy._core.numeric", "_frombuffer")}
REACHX_ARRAYS = {"cameraMatrix1": (3, 3), "cameraMatrix2": (3, 3), "distCoeffs1": (1, 5), "distCoeffs2": (1, 5),
                 "R1": (3, 3), "R2": (3, 3), "P1": (3, 4), "P2": (3, 4)}


@pytest.fixture(scope="module")
def rig():
    return synthetic_rig(cameras=NAMES, noise_px=0.0, frame_rotation_deg=35.0)


def _camera(fit, name):
    m = fit.cameras[name]
    return LiveCamera(name, map_intrinsics(m.K, BASE), np.asarray(m.dist, float).ravel(),
                      np.hstack([cv2.Rodrigues(np.asarray(m.rvec, float))[0], np.reshape(m.tvec, (3, 1))]))


def _pixels(fit, X, name):
    m = fit.cameras[name]
    return sensor_to_preset_points(cv2.projectPoints(X, m.rvec, m.tvec, m.K, m.dist)[0].reshape(-1, 2), BASE)


def _points(rig, pair):
    X = np.concatenate([rig.world_corners(o.motor_mm) for o in rig.observations])
    inside = np.ones(len(X), bool)
    for name in pair:
        uv = _pixels(rig.truth, X, name)
        inside &= (uv >= 0).all(axis=1) & (uv[:, 0] <= BASE.width - 1) & (uv[:, 1] <= BASE.height - 1)
    assert inside.sum() > 50
    return X[inside]


class _ReachXUnpickler(pickle.Unpickler):
    """ReachX's rule: no global but numpy's _frombuffer and dtype."""

    def __init__(self, data, allowed):
        super().__init__(io.BytesIO(data))
        self._allowed = allowed

    def find_class(self, module, name):
        if (module, name) not in self._allowed:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        return super().find_class(module, name)


def _reachx_3d(params, uv1, uv2, offsets):
    """ReachX's autotrainer 3D (AXIS_RIG) with every camera angle 0 and a 1 mm square, as in the export."""
    undistorted = []
    for i, uv in ((1, uv1), (2, uv2)):
        theta = np.radians(params["rot_cor"])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        points = (uv @ rotation.T).reshape(-1, 1, 2)
        undistorted.append(cv2.undistortPoints(src=points, cameraMatrix=params[f"cameraMatrix{i}"],
                                               distCoeffs=params[f"distCoeffs{i}"], R=params[f"R{i}"],
                                               P=params[f"P{i}"]).squeeze())
    h = cv2.triangulatePoints(params["P1"], params["P2"], undistorted[0].T, undistorted[1].T)
    traj = (h / h[3]).T[:, :3].astype(np.float32).astype(float) - np.asarray(offsets)
    x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]  # rotation by 0 degrees
    return np.column_stack([-x, -z, -y]) * 1


@pytest.mark.parametrize("pair", [("left", "right"), ("left", "camera4"), ("camera4", "right")])
@pytest.mark.parametrize("signs", [None, (1, 1, -1)], ids=["dcs signs", "improper"])
def test_reachx_arithmetic_returns_the_oriented_frame(rig, pair, signs):
    signs = motor_to_inference_signs() if signs is None else signs
    offsets_motor = np.array([1.5, -2.0, 30.0])
    export = build_pair_export([_camera(rig.truth, n) for n in pair], signs=signs, offsets_motor=offsets_motor,
                               provenance={})
    params, = pickle.loads(export.stereo).values()
    offsets = pickle.loads(export.offsets)
    X = _points(rig, pair)
    out = _reachx_3d(params, _pixels(rig.truth, X, pair[0]), _pixels(rig.truth, X, pair[1]),
                     [offsets["x_off"], offsets["y_off"], offsets["z_off"]])
    # ReachX rounds its triangulation to float32: about 1e-5 mm at these distances.
    np.testing.assert_allclose(out, (X - offsets_motor) * np.array(signs, float), atol=1e-3)
    if signs == (1, 1, -1):
        assert np.linalg.det(export_frame(signs)) < 0, "the improper case must really be improper"


def test_the_pickles_pass_reachx_reader_rules(rig):
    export = build_pair_export([_camera(rig.truth, n) for n in ("left", "camera4")], signs=motor_to_inference_signs(),
                               offsets_motor=np.zeros(3), provenance={})
    assert export.stereo[:2] == b"\x80\x05", "protocol 5"
    stereo = _ReachXUnpickler(export.stereo, REACHX_GLOBALS).load()
    assert type(stereo) is dict and list(stereo) == ["left-camera4"]
    params = stereo["left-camera4"]
    for name, shape in REACHX_ARRAYS.items():
        value = params[name]
        assert type(value) is np.ndarray and value.dtype == np.float64 and value.shape == shape
        assert np.isfinite(value).all()
    assert type(params["rot_cor"]) is float and params["rot_cor"] == 0.0
    offsets = _ReachXUnpickler(export.offsets, set()).load()
    assert all(type(offsets[k]) is float for k in ("x_off", "y_off", "z_off"))


def test_reachx_itself_accepts_the_export(rig, tmp_path):
    calibration = pytest.importorskip("reachx.autotrainer.calibration")
    export = build_pair_export([_camera(rig.truth, n) for n in ("left", "camera4")], signs=motor_to_inference_signs(),
                               offsets_motor=None, provenance={})
    params = calibration._checked_params(calibration._unpickle(export.stereo))
    assert params["rot_cor"] == 0.0


def test_writing_is_idempotent_and_never_overwrites(rig, tmp_path):
    cameras = [_camera(rig.truth, n) for n in ("left", "right")]
    signs = motor_to_inference_signs()
    export = build_pair_export(cameras, signs=signs, offsets_motor=np.ones(3), provenance={"calibrationId": "a"})
    folder = tmp_path / "x" / "1mm_1r_1c"
    assert write_export(folder, export) is True
    assert (folder / STEREO_PICKLE).is_file() and (folder / OFFSETS_FILE).is_file()
    assert json.loads((folder / "reachaq_export.json").read_text())["calibrationId"] == "a"
    assert write_export(folder, export) is False
    other = build_pair_export(cameras, signs=signs, offsets_motor=np.zeros(3), provenance={"calibrationId": "a"})
    before = (folder / OFFSETS_FILE).read_bytes()
    with pytest.raises(ExportRefused, match="camera_offsets"):
        write_export(folder, other)
    assert (folder / OFFSETS_FILE).read_bytes() == before
    without = build_pair_export(cameras, signs=signs, offsets_motor=None, provenance={"calibrationId": "a"})
    with pytest.raises(ExportRefused):
        write_export(folder, without)


# --- a session's export ----------------------------------------------------------------------

def _session(tmp_path, rig, *, right_in_calibration=True):
    """A format-3 calibration of left, right and camera4 by serial, and a session that recorded all three
    (camera4 renamed "side"), with empty 2D pose files where the export looks for them."""
    from datetime import datetime

    from reachaq.core import ProjectInfo
    from reachaq.core.configuration import DEFAULT_3D_CALIB_DIR_NAME
    from reachaq.inference.multires_calibration import store
    from reachaq.inference.multires_calibration.fit import CaptureCamera
    from reachaq.inference.multires_calibration.geometry import presets_from_base
    from reachaq.inference.multires_calibration.report import QualityReport

    serials = {"left": "21000001", "right": "21000002", "camera4": "21000004"}
    folder = tmp_path / DEFAULT_3D_CALIB_DIR_NAME
    report = QualityReport(created="2026-10-20T12:00:00-06:00", verdict="pass", metrics=[], thresholds={}, notes=[])
    store.write_calibration(folder, fit=rig.truth, presets=presets_from_base(BASE), board=rig.board, report=report,
                            capture={}, cameras=[CaptureCamera(n, serials[n], i) for i, n in enumerate(NAMES)])
    project = ProjectInfo(root=(tmp_path / "Data").as_posix(), device_id="rig", when=datetime(2026, 11, 30), session=3)
    recorded = {"left": "left", "right": "right", "side": "camera4"}
    params = dict(hbin=4, vbin=4, width=256, height=256, offsetx=52, offsety=6, fps=150)
    metadata = {
        "metadataSchemaVersion": 3,
        "configuration": {"cameras": [{"name": n, "params": params} for n in recorded]},
        "hardware": {"configured": {
            "cameras": {n: {"serial": serials[c], "inCalibration": right_in_calibration or n != "right"}
                        for n, c in recorded.items()},
            "calibration3d": {"id": store.load_index(folder).id},
        }},
    }
    meta = Path(project.get_metadata_file() + ".json")
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(metadata), encoding="utf-8")
    project.camera_names = list(recorded)
    for name in recorded:
        Path(project.get_intersession_pose_path(name)).touch()
    return project, folder


def folder_id(folder):
    from reachaq.inference.multires_calibration import store
    return store.load_index(folder).id


def test_a_session_exports_its_first_two_calibrated_cameras(rig, tmp_path):
    from reachaq.inference.reachx_export import export_session

    project, folder = _session(tmp_path, rig, right_in_calibration=False)
    out = tmp_path / "reachx"
    by_id, dated = export_session(project, out, calib_dir=folder, rig="christielab10", dated=True)
    assert dated == out / "christielab10" / "20261130" / "1mm_1r_1c"
    assert by_id == out / "_reachaq" / folder_id(folder) / "left-side" / f"{BASE.name}_{BASE.name}" / "1mm_1r_1c"
    provenance = json.loads((by_id / "reachaq_export.json").read_text())
    assert [c["calibration"] for c in provenance["cameras"]] == ["left", "camera4"]
    assert (dated / STEREO_PICKLE).read_bytes() == (by_id / STEREO_PICKLE).read_bytes()
    # Again: nothing new, nothing refused.
    assert export_session(project, out, calib_dir=folder, rig="christielab10", dated=True) == (by_id, dated)


def test_a_camera_outside_the_calibration_is_refused(rig, tmp_path):
    from reachaq.inference.reachx_export import export_session

    project, folder = _session(tmp_path, rig, right_in_calibration=False)
    with pytest.raises(ExportRefused, match="right"):
        export_session(project, tmp_path / "reachx", calib_dir=folder, cameras=["left", "right"])
