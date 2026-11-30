"""Export two cameras of any reachAQ calibration as a ReachX (v1.1.0) calibration folder.

ReachX reads one stereo pair per calibration folder (camera_matrix/stereo_params.pickle,
calibration_userset.yaml, camera_offsets.pkl) and, for autotrainer trials, turns 2D into 3D as

    u_i = undistortPoints(rot(+rot_cor) p_i, K_i, d_i, R=R_i, P=P_i)        i = 1, 2
    W   = triangulatePoints(P1, P2, u_1, u_2)
    out = F @ rotate(azimuth, elevation, -rot_cor) (W - offsets) * square_mm, F: (x, y, z) -> (-x, -z, -y)

(reachx/modeling/calibration.py, AXIS_RIG). The export sets rot_cor = 0, every camera angle to
0 and square_mm = 1 (the folder name 1mm_1r_1c), so out = F (W - offsets), and writes R_i and
P_i so that W = A @ X_motor with A = F @ diag(signs):

    R_i = A @ R_ci^T,   P_i = [K_i | K_i @ A @ R_ci^T @ t_ci]

since undistortPoints then returns K_i R_i x_cam ~ K_i (W + A R_ci^T t_ci) = P_i [W; 1], an exact
projection of W in both views. ReachX's output is then F A (X_motor - X_offset) =
diag(signs) (X_motor - X_offset): reachAQ's oriented frame in mm. Exact for any board, any
calibration and any two of its cameras. The offsets are the session's DCS offsets, mapped from
the calibration's reference frame to W.

The pickle holds only what ReachX reads: the eight float64 arrays and rot_cor as a Python float,
protocol 5, so its restricted reader (numpy _frombuffer and dtype only) accepts it.

Layout under the export root:
- `_reachaq/<calibration id>/<camA>-<camB>/<geometry A>_<geometry B>/1mm_1r_1c/` always: one
  folder per calibration, pair and pixel space, which a ReachX that picks by calibration id reads;
- `<rig>/<YYYYMMDD>/1mm_1r_1c/` with --dated: ReachX v1.1.0 picks the latest folder dated on or
  before a trial. A rig-day that already holds another export is refused, never overwritten.
Every folder also has reachaq_export.json (provenance; ReachX ignores it). Re-running writes
nothing new: a file that is already there with other content is refused.
"""

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from reachaq.core.logging import get_verbose_logger

logger = get_verbose_logger(__name__)

FOLDER_NAME = "1mm_1r_1c"
ID_ROOT = "_reachaq"
STEREO_PICKLE = Path("camera_matrix") / "stereo_params.pickle"
USERSET_FILE = "calibration_userset.yaml"
OFFSETS_FILE = "camera_offsets.pkl"
PROVENANCE_FILE = "reachaq_export.json"
# ReachX's final axis map for autotrainer rigs, (x, y, z) -> (-x, -z, -y): a proper rotation.
REACHX_AXES = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
USERSET_TEXT = "camera_pos:\n  camLele: 0\n  camRele: 0\n  camLazi: 0\n  camRazi: 0\n"


class ExportRefused(RuntimeError):
    """The export would overwrite another export, or the inputs do not allow one."""


def export_frame(signs: Sequence[int]) -> np.ndarray:
    """A, with W = A @ X_motor the frame the exported pair triangulates in."""
    return REACHX_AXES @ np.diag(np.asarray(signs, float))


def pair_stereo_params(cameras: Sequence, signs: Sequence[int]) -> Dict[str, object]:
    """The stereo parameters ReachX reads for two cameras (each with matrix, distortions, projection [R|t])."""
    if len(cameras) != 2:
        raise ValueError(f"a ReachX calibration holds exactly 2 cameras, got {len(cameras)}")
    A = export_frame(signs)
    params: Dict[str, object] = {}
    for i, camera in enumerate(cameras, start=1):
        K = np.asarray(camera.matrix, float)
        R_c = np.asarray(camera.projection, float)[:, :3]
        t_c = np.asarray(camera.projection, float)[:, 3]
        params[f"cameraMatrix{i}"] = np.ascontiguousarray(K, dtype=np.float64)
        params[f"distCoeffs{i}"] = np.ascontiguousarray(np.asarray(camera.distortions, float).reshape(1, 5))
        params[f"R{i}"] = np.ascontiguousarray(A @ R_c.T)
        params[f"P{i}"] = np.ascontiguousarray(np.hstack([K, (K @ A @ R_c.T @ t_c).reshape(3, 1)]))
    params["rot_cor"] = 0.0
    for name, value in params.items():
        if isinstance(value, np.ndarray) and not np.isfinite(value).all():
            raise ValueError(f"the exported {name} is not finite")
    return params


def stereo_pickle_bytes(pair_key: str, params: Mapping[str, object]) -> bytes:
    """{pair_key: params}, pickled as ReachX's restricted reader accepts: protocol 5."""
    return pickle.dumps({pair_key: dict(params)}, protocol=5)


def offsets_pickle_bytes(offsets_w: np.ndarray) -> bytes:
    """camera_offsets.pkl in W: plain floats, which name no global."""
    x, y, z = (float(v) for v in offsets_w)
    return pickle.dumps({"x_off": x, "y_off": y, "z_off": z}, protocol=5)


@dataclass(frozen=True)
class PairExport:
    """What one exported folder holds, as bytes, and its provenance."""

    stereo: bytes
    userset: bytes
    offsets: Optional[bytes]
    provenance: dict

    def files(self) -> Dict[Path, bytes]:
        out = {STEREO_PICKLE: self.stereo, Path(USERSET_FILE): self.userset,
               Path(PROVENANCE_FILE): (json.dumps(self.provenance, indent=2, sort_keys=True) + "\n").encode()}
        if self.offsets is not None:
            out[Path(OFFSETS_FILE)] = self.offsets
        return out


def build_pair_export(
    cameras: Sequence, *, signs: Sequence[int], offsets_motor: Optional[np.ndarray], provenance: dict,
) -> PairExport:
    """The files of one export of `cameras` (2, ReachX's camera 1 first). `offsets_motor`: the DCS
    offsets in the motor frame, or None to leave them out (ReachX then centres on the Diamond)."""
    params = pair_stereo_params(cameras, signs)
    key = "-".join(str(c.name) for c in cameras)
    offsets = None if offsets_motor is None else offsets_pickle_bytes(export_frame(signs) @ np.asarray(offsets_motor))
    return PairExport(stereo_pickle_bytes(key, params), USERSET_TEXT.encode(), offsets, dict(provenance))


def write_export(folder: Path, export: PairExport) -> bool:
    """Write `export` into `folder` (a .../1mm_1r_1c). True when anything was written; False when it
    was all there already. ExportRefused, writing nothing, when any file there differs."""
    files = export.files()
    existing = {rel: (folder / rel).read_bytes() for rel in files if (folder / rel).is_file()}
    stale = [rel for rel, data in existing.items() if data != files[rel]]
    extra = folder.is_dir() and (folder / OFFSETS_FILE).is_file() and Path(OFFSETS_FILE) not in files
    if stale or extra:
        names = ", ".join(str(r) for r in stale) or OFFSETS_FILE
        raise ExportRefused(f"{folder} already holds another export ({names} differ); nothing was written")
    if len(existing) == len(files):
        return False
    for rel, data in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return True


def id_folder(root: Path, calibration_id: str, cameras: Sequence[str], geometries: Sequence[str]) -> Path:
    return Path(root) / ID_ROOT / calibration_id / "-".join(cameras) / "_".join(geometries) / FOLDER_NAME


def dated_folder(root: Path, rig: str, day: datetime) -> Path:
    return Path(root) / rig / f"{day:%Y%m%d}" / FOLDER_NAME


# --- a session's export --------------------------------------------------------------------

def export_session(
    project, out_root: Path, *, calib_root: Optional[Path] = None, calib_dir: Optional[Path] = None,
    cameras: Optional[Sequence[str]] = None, rig: Optional[str] = None, dated: bool = False,
) -> Tuple[Path, ...]:
    """Export the pair of the session of `project` with its own calibration; the folders written or found.

    The calibration is the session's (intersession_process.resolve_session_calibration), a format-3
    one. The pair is `cameras` (recorded names), else the first two the session's 3D uses (the
    primary first; offline_3d excludes a camera at another frame rate, such as a stimulation-mode
    stimCam). The geometries are those the cameras recorded at.
    """
    # Imported here: this module's pure part needs none of the analysis stack.
    from reachaq.inference.analysis.intersession_process import (
        _session_calibration, _session_metadata, _derived_dir, _calibration3d)
    from reachaq.inference.analysis.offline_3d import load_anipose_toml
    from reachaq.inference.analysis.prepare_jetson_data import _load_saved_offsets, session_offsets_file
    from reachaq.inference.analysis.session_3d import session_cameras
    from reachaq.inference.multires_calibration.products import motor_to_inference_signs
    from reachaq.inference.multires_calibration.store import load_index, load_preset_set, load_sensor_fit
    from reachaq.inference.triangulation import offsets_vector, reference_frame

    folder = _session_calibration(project, calib_dir, calib_root)
    index = load_index(folder)
    if index.format < 3:
        raise ExportRefused(f"{folder} is a format-{index.format} calibration; only format 3 is exported"
                            " (a legacy folder is already a ReachX calibration)")
    metadata = _session_metadata(project)
    usable = session_cameras(project, folder, metadata)
    by_recorded = dict(zip(usable.names, zip(usable.calibration_names, usable.geometries)))
    chosen = list(cameras) if cameras else list(usable.names[:2])
    missing = [name for name in chosen if name not in by_recorded]
    if len(chosen) != 2 or missing:
        why = "; ".join(f"{n}: {usable.excluded.get(n, 'not recorded')}" for n in missing) or "need exactly 2"
        raise ExportRefused(f"cannot export {chosen or list(usable.names)} for session {project.short_id}: {why}")
    location = project.get_session_path()[0]
    loaded = load_preset_set(folder, {by_recorded[n][0]: by_recorded[n][1] for n in chosen},
                             derived_root=_derived_dir(folder, location, calib_root))
    toml = {c.name: c for c in load_anipose_toml(loaded.toml_path)[1]}
    pair = [toml[by_recorded[n][0]] for n in chosen]
    signs = motor_to_inference_signs()
    fit = load_sensor_fit(folder)
    frame = reference_frame({name: (m.rvec, m.tvec) for name, m in fit.cameras.items()})
    offsets, _ = _load_saved_offsets(str(folder), save_missing=False, recorded=session_offsets_file(project))
    offsets_motor = None if not offsets else frame.to_motor(offsets_vector(offsets))
    calibration3d = _calibration3d(metadata)
    provenance = {
        "calibrationId": index.id,
        "calibrationCreated": index.created.isoformat(timespec="seconds"),
        "cameras": [{"recorded": n, "calibration": by_recorded[n][0], "geometry": by_recorded[n][1].name,
                     "reachxCamera": i} for i, n in enumerate(chosen, start=1)],
        "frame": "reachAQ oriented: diag(signs) (X_motor - offsets), mm",
        "signs": list(signs),
        "offsetsFile": calibration3d.get("offsetsFile"),
    }
    export = build_pair_export(pair, signs=signs, offsets_motor=offsets_motor, provenance=provenance)
    targets = [id_folder(out_root, index.id, chosen, [by_recorded[n][1].name for n in chosen])]
    if dated:
        if not rig:
            raise ExportRefused("--dated needs --rig, the rig folder ReachX looks under")
        targets.append(dated_folder(out_root, rig, project.when))
    for target in targets:
        written = write_export(target, export)
        logger.info("%s %s", "wrote" if written else "already there:", target)
    return tuple(targets)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from reachaq.core import ProjectInfo
    from reachaq.core.config_directory import DEFAULT_CONFIG_DIR

    parser = argparse.ArgumentParser(
        prog="reachaq-export-reachx",
        description="Export a session's calibration as a ReachX calibration folder (two cameras).")
    parser.add_argument("unit")
    parser.add_argument("date", type=lambda v: datetime.strptime(v, "%Y%m%d"))
    parser.add_argument("session", type=int)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the export root ReachX's calibration root points at")
    parser.add_argument("--calib-dir", type=Path, default=None)
    parser.add_argument("--calib-root", type=Path, default=DEFAULT_CONFIG_DIR.expanduser())
    parser.add_argument("--cameras", nargs=2, metavar=("CAMERA1", "CAMERA2"),
                        help="the recorded cameras ReachX gets, its camera 1 first (default: the first two)")
    parser.add_argument("--dated", action="store_true", help="also write <rig>/<YYYYMMDD>/ for ReachX v1.1.0")
    parser.add_argument("--rig", help="the rig folder name for --dated")
    args = parser.parse_args(argv)
    project = ProjectInfo(root=args.data_dir, device_id=args.unit, when=args.date, session=args.session)
    try:
        for target in export_session(project, args.out, calib_root=args.calib_root, calib_dir=args.calib_dir,
                                     cameras=args.cameras, rig=args.rig, dated=args.dated):
            print(target)
    except ExportRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
