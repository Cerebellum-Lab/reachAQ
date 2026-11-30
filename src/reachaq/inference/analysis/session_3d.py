"""Reach-detection 3D of a session from every calibrated camera, for a format-3 calibration.

The left-right pair path (process_raw_data) triangulates the cameras named left and right.
This path takes every camera the session recorded that the calibration calibrated, matched
by serial (offline_3d.select_session_cameras), recorded at one frame rate, with a 2D pose
file (<prefix>_raw2D.h5). It needs 2 or more and feeds the same centring and segmentation:

- 2D: extract_tracking_data per camera, primary first, each aligned on its own timing column
  frame_present_<camera> (frame_present_primary / _secondary for sessions recorded before
  those columns existed);
- 3D: masked N-view DLT in the motor frame (triangulation.triangulate_dlt). A part's frame is
  confident (p = 1) unless fewer than 2 cameras reach p_thresh there for min_cluster frames
  in a row, or a camera dropped it: the pair path's rule, which it equals at 2 cameras. Its
  point comes from the cameras over p_thresh when 2 or more are, else from every camera's
  interpolated point, as the pair path triangulates every frame;
- the point, in the motor frame, is centred and oriented by reorient_and_center_step1 with
  M = diag(signs). Offsets not marked as motor-frame ones are not used: the session is centred
  on its own Diamond then, as it is whenever it has 10 frames of it.
"""

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from reachaq.core import ProjectInfo
from reachaq.core.logging import get_verbose_logger
from reachaq.inference.analysis.offline_3d import (
    NO_POSE_FILE,
    configured_params,
    load_anipose_toml,
    recorded_frame_rate,
    recorded_geometry,
    select_session_cameras,
)
from reachaq.inference.analysis.prepare_jetson_data import (
    _load_saved_offsets,
    _triangulation_columns,
    extract_tracking_data,
    get_vid_name_base,
    reorient_and_center_step1,
    session_offsets_file,
)
from reachaq.inference.multires_calibration.geometry import PresetGeometry
from reachaq.inference.multires_calibration.products import motor_to_inference_signs
from reachaq.inference.multires_calibration.store import (
    CalibrationGeometryError,
    load_index,
    load_preset_set,
)
from reachaq.inference.triangulation import (
    MIN_VIEWS,
    is_motor_frame,
    oriented_transform,
    triangulate_dlt,
    undistort_normalised,
)

logger = get_verbose_logger(__name__)


@dataclass(frozen=True)
class SessionCameraSet:
    """The cameras a session's 3D uses, primary first, and those left out with why."""

    names: Tuple[str, ...]  # recorded names
    calibration_names: Tuple[str, ...]
    geometries: Tuple[PresetGeometry, ...]
    excluded: Dict[str, str] = field(default_factory=dict)


def session_cameras(project: ProjectInfo, folder: Path, metadata: Mapping, *, dlc_seg: str = "_raw2D") -> SessionCameraSet:
    """The recorded cameras the calibration in `folder` calibrated, with a 2D pose file, at one frame rate."""
    index = load_index(folder)
    configured = ((metadata.get("hardware") or {}).get("configured") or {}).get("cameras")
    if not isinstance(configured, Mapping):
        # Recorded before the metadata listed its cameras: the calibration's, matched by name.
        configured = {c["name"]: {} for c in index.cameras}
    selected = select_session_cameras(index.cameras, configured)
    excluded = dict(selected.excluded)
    params = configured_params(metadata)
    suffix = dlc_seg[len("_raw2D"):] if dlc_seg.startswith("_raw2D") else ""
    names = []
    for name in selected.used:
        if Path(project.get_intersession_pose_path(name, suffix=suffix)).is_file():
            names.append(name)
        else:
            excluded[name] = NO_POSE_FILE
    rates = {name: recorded_frame_rate(configured.get(name), params.get(name)) for name in names}
    known = [rate for rate in rates.values() if rate is not None]
    if known:
        common = Counter(known).most_common(1)[0][0]
        for name, rate in rates.items():
            if rate is not None and rate != common:
                excluded[name] = f"different frame rate ({rate:g} Hz vs {common:g} Hz)"
                names.remove(name)
    live = next((s["cameras"] for s in index.preset_sets if s["name"] == "live"), {})
    geometries = {}
    for name in names:
        calibration_name = selected.used[name]
        try:
            if name in params:
                geometries[name] = recorded_geometry(params[name])
            elif calibration_name in live:
                g = live[calibration_name]
                geometries[name] = PresetGeometry(g["binning"], g["width"], g["height"], g["offset_x"], g["offset_y"])
            else:
                excluded[name] = "its recorded camera geometry is unknown"
        except ValueError as error:
            excluded[name] = f"its recorded camera geometry cannot be read: {error}"
    # Primary first: project.camera_names starts with it, and the timing CSV's role columns follow it.
    order = {name: i for i, name in enumerate(project.camera_names)}
    used = sorted(geometries, key=lambda name: (order.get(name, len(order)), name))
    return SessionCameraSet(
        names=tuple(used),
        calibration_names=tuple(selected.used[name] for name in used),
        geometries=tuple(geometries[name] for name in used),
        excluded=excluded,
    )


def timing_field_name(camera_name: str) -> str:
    """The <field> of a camera's frame_present_<field> timing column (AppModel._camera_timing_field_name)."""
    return re.sub(r"[^0-9A-Za-z]+", "_", camera_name).strip("_").lower()


def presence_column(timing_columns: Sequence[str], camera_name: str, position: int) -> str:
    """The timing column that says which of the primary's frames `camera_name` has.

    frame_present_<camera> when the session has it; otherwise the role column of its
    `position` among the session's recording cameras (project.camera_names, primary first),
    which is all a session recorded before per-camera columns has.
    """
    own = f"frame_present_{timing_field_name(camera_name)}"
    if own in timing_columns:
        return own
    if position < 2:
        return ("frame_present_primary", "frame_present_secondary")[position]
    raise ValueError(f"the timing file has no {own} column, and {camera_name} is not the primary or the second camera")


def presence_columns(timing_columns: Sequence[str], names: Sequence[str], recording: Sequence[str]) -> List[str]:
    """presence_column of each of `names`, by its position among the `recording` cameras, not among
    `names`: a left-out primary must not hand its role column to the next camera."""
    recording = list(recording)
    return [presence_column(timing_columns, name, recording.index(name) if name in recording else len(recording))
            for name in names]


def _long_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Along axis 0, the True runs of `mask` (frames, ...) that are min_len long or longer."""
    out = np.zeros_like(mask, dtype=bool)
    flat = mask.reshape(len(mask), -1)
    res = out.reshape(len(mask), -1)
    for column in range(flat.shape[1]):
        start = None
        for i, value in enumerate(flat[:, column]):
            if value and start is None:
                start = i
            elif not value and start is not None:
                if i - start >= min_len:
                    res[start:i, column] = True
                start = None
        if start is not None and len(flat) - start >= min_len:
            res[start:, column] = True
    return out


def triangulate_session(
    dfs: Sequence[pd.DataFrame], cameras: Sequence, bpts: Sequence[str], *, p_thresh: float, min_cluster: int,
    min_views: int = MIN_VIEWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """((frames, parts, 3) motor-frame points, (frames, parts) confidence 0/1) of filtered 2D `dfs`.

    `cameras` (TomlCamera, parallel to `dfs`) are at the pixels of each df. See the module doc
    for the confidence rule and which views a point is triangulated from; `min_views` (default 2)
    replaces 2 in it.
    """
    frames = min(len(df) for df in dfs)
    arrays = []
    for df in dfs:
        mask = df.columns.get_level_values("bodyparts").isin(bpts)
        arrays.append(df.iloc[:frames].loc[:, mask].to_numpy(dtype=float).reshape(frames, -1, 3))
    data = np.stack(arrays)  # (cams, frames, parts, 3)
    likelihood = data[..., 2]
    visible = likelihood >= p_thresh
    enough = visible.sum(axis=0) >= min_views
    has_drops = (likelihood == -1).any(axis=0)
    confident = ~_long_runs(~enough, min_cluster) & ~has_drops
    views = np.where(enough[None], visible, np.isfinite(data[..., :2]).all(axis=-1))
    normalised = np.stack([undistort_normalised(data[i, ..., :2], camera) for i, camera in enumerate(cameras)])
    projections = np.stack([camera.projection for camera in cameras])
    return triangulate_dlt(normalised, projections, views, min_views=min_views), confident


def session_reach_3d(
    project: ProjectInfo,
    location: str,
    folder: Path,
    metadata: Mapping,
    *,
    center_method,
    frame_rate: int,
    derived_dir: Path,
    vid_tag: str = ".mp4",
    dlc_seg: str = "_raw2D",
    p_thresh: float = 0.9,
    min_cluster: int = 10,
    min_views: int = MIN_VIEWS,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """({camera: its filtered 2D}, the centred 3D) of the session, from every calibrated camera.

    Raises CalibrationGeometryError, naming the cameras left out and why, with fewer than `min_views`.
    """
    folder = Path(folder)
    cameras = session_cameras(project, folder, metadata, dlc_seg=dlc_seg)
    for name, reason in cameras.excluded.items():
        logger.warning("3D of session %s leaves out %s: %s", project.short_id, name, reason)
    if len(cameras.names) < min_views:
        left_out = "; ".join(f"{name}: {why}" for name, why in cameras.excluded.items())
        raise CalibrationGeometryError(
            f"session {project.short_id} has fewer than {min_views} calibrated cameras for 3D"
            f" ({', '.join(cameras.names) or 'none'}){f'; {left_out}' if left_out else ''}")
    logger.info("3D of session %s from %s", project.short_id,
                ", ".join(f"{n} (calibration {c})" for n, c in zip(cameras.names, cameras.calibration_names)))
    video_paths = [os.path.join(location, Path(project.get_intersession_pose_path(name)).name[:-len("_raw2D.h5")]
                                + vid_tag) for name in cameras.names]
    timing_columns = list(pd.read_csv(project.get_frame_timing_path(), nrows=0, skipinitialspace=True).columns)
    presence = presence_columns(timing_columns, cameras.names, project.camera_names)
    df_by_camera, bpts = extract_tracking_data(project, video_paths, dlc_seg, p_thresh, frame_rate,
                                               presence_columns=presence)
    if len(df_by_camera) != len(cameras.names):
        raise RuntimeError(f"no tracking obtained for every camera of {location}: {cameras.names}")
    vid_name_base, vid_dir = get_vid_name_base(video_paths[0])
    for path, df in zip(video_paths, df_by_camera):
        filt_path = os.path.join(vid_dir, Path(path).stem + "_filtered2D.h5")
        df.to_hdf(filt_path, key="df_with_missing", format="table", mode="w")

    loaded = load_preset_set(folder, dict(zip(cameras.calibration_names, cameras.geometries)), derived_root=derived_dir)
    by_name = {camera.name: camera for camera in load_anipose_toml(loaded.toml_path)[1]}
    motor, confident = triangulate_session(
        df_by_camera, [by_name[name] for name in cameras.calibration_names], bpts,
        p_thresh=p_thresh, min_cluster=min_cluster, min_views=min_views)
    raw = motor
    data = np.concatenate([raw, confident[..., None].astype(float)], axis=-1).reshape(len(raw), -1)
    raw_df = pd.DataFrame(data, columns=_triangulation_columns(tuple(bpts), ("x", "y", "z", "p")),
                          index=range(len(raw)))
    cam_offsets, _ = _load_saved_offsets(str(folder), save_missing=False, recorded=session_offsets_file(project))
    if cam_offsets and not is_motor_frame(cam_offsets):
        logger.warning("3D of session %s: its camera offsets are not marked as motor-frame ones; centring on"
                       " its own Diamond instead", project.short_id)
        cam_offsets = None
    centered = reorient_and_center_step1(
        df_3d=raw_df, src_dir=str(folder), bpts=bpts, center_method=center_method, frame_rate=frame_rate,
        stereo_file=None, calib_metadata=None, square_size=None, cam_names=None, cam_offsets=cam_offsets,
        save_offsets=False, frame_transform=oriented_transform(motor_to_inference_signs()),
    )
    centered.to_hdf(os.path.join(vid_dir, vid_name_base + "_centered3D.h5"), key="df_with_missing",
                    format="table", mode="w")
    return dict(zip(cameras.names, df_by_camera)), centered
