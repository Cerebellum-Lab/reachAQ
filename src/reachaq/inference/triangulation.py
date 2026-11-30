"""N-camera triangulation, shared by live and offline 3D.

Every format-3 3D path triangulates every involved camera in the calibration's motor frame
(mm) by masked N-view DLT (triangulate_dlt). That point is the `raw` 3D: what the DCS measures
the Diamond in (raw_diamond_coord) and what camera_offsets.pkl holds, marked
`frame: motor` (MOTOR_FRAME_MARKER). The oriented frame reach detection, the shift and the
drift monitor work in is

    oriented = (X_motor - offsets) @ diag(signs)        (oriented_transform)

with signs from products.motor_to_inference_signs. No camera is special and no camera name
chooses anything: the motor frame is the stage's own axes, observed by the calibration, in
true mm from the board's squares. Legacy and format-2 calibrations keep their left-right pair
path and frame.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

MIN_VIEWS = 2
MAX_VIEWS = 6
# The per-rig setting (calibrations/settings.yaml) for the views a 3D point needs.
MIN_VIEWS_SETTING = "min3dCameras"
# Points triangulated per batch: the DLT matrices of a batch take 64 * cameras bytes each.
_CHUNK = 50_000
# The key and value a format-3 calibration's offsets file and DCS configuration carry: their
# raw coordinates are in the motor frame. One without it was measured in another frame.
FRAME_KEY = "frame"
MOTOR_FRAME_MARKER = "motor"


def undistort_normalised(points: np.ndarray, camera) -> np.ndarray:
    """(..., 2) pixels to normalised coordinates, undistorted; NaN stays NaN.

    `camera` has `matrix` (3x3) and `distortions` (5), as offline_3d.TomlCamera.
    """
    points = np.asarray(points, float)
    flat = points.reshape(-1, 2)
    finite = np.isfinite(flat).all(axis=1)
    out = np.full_like(flat, np.nan)
    if finite.any():
        # The iterative form, run to convergence: the default 5 iterations leave
        # hundredths of a pixel near the image edge at the rig's distortion.
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
        out[finite] = cv2.undistortPointsIter(
            flat[finite].reshape(-1, 1, 2), camera.matrix, camera.distortions, None, None, criteria
        ).reshape(-1, 2)
    return out.reshape(points.shape)


def parse_min_views(value) -> Tuple[int, Optional[str]]:
    """(the views a 3D point needs that `value` names, None), or (MIN_VIEWS, why `value` is not one)."""
    if value is None:
        return MIN_VIEWS, None
    if isinstance(value, int) and not isinstance(value, bool) and MIN_VIEWS <= value <= MAX_VIEWS:
        return value, None
    return MIN_VIEWS, (f"{MIN_VIEWS_SETTING} {value!r} is not a whole number from {MIN_VIEWS} to {MAX_VIEWS};"
                       f" using {MIN_VIEWS}")


def triangulate_dlt(points: np.ndarray, projections: np.ndarray, mask: np.ndarray, *,
                    min_views: int = MIN_VIEWS) -> np.ndarray:
    """N-view DLT: (n_cams, n_frames, n_kp, 2) points and (n_cams, 3, 4) projections -> (n_frames, n_kp, 3).

    A view counts where `mask` (n_cams, n_frames, n_kp) is true and its point is finite. Each
    view gives the two rows x * P[2] - P[0] and y * P[2] - P[1]; a view that does not count
    gives zero rows, which leave the solution unchanged. The point is the right singular
    vector of the smallest singular value, dehomogenised. NaN where fewer than `min_views` count.
    """
    points = np.asarray(points, float)
    projections = np.asarray(projections, float)
    n_cams, n_frames, n_kp, _ = points.shape
    if projections.shape != (n_cams, 3, 4):
        raise ValueError(f"expected {n_cams} projections of shape (3, 4), got {projections.shape}")
    valid = (np.asarray(mask, bool) & np.isfinite(points).all(axis=-1)).reshape(n_cams, -1)
    flat = np.where(valid[..., None], points.reshape(n_cams, -1, 2), 0.0)
    out = np.full((flat.shape[1], 3), np.nan)
    for start in range(0, flat.shape[1], _CHUNK):
        x = flat[:, start:start + _CHUNK]  # (C, N, 2)
        w = valid[:, start:start + _CHUNK]
        enough = w.sum(axis=0) >= max(MIN_VIEWS, min_views)
        if not enough.any():
            continue
        rows = x[..., :, None] * projections[:, None, 2:3, :] - projections[:, None, :2, :]  # (C, N, 2, 4)
        rows = rows * w[..., None, None]
        A = rows.transpose(1, 0, 2, 3).reshape(x.shape[1], 2 * n_cams, 4)[enough]
        homogeneous = np.linalg.svd(A)[2][:, -1, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            xyz = homogeneous[:, :3] / homogeneous[:, 3:]
        block = out[start:start + _CHUNK]
        block[enough] = xyz
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out.reshape(n_frames, n_kp, 3)


@dataclass(frozen=True)
class LiveCamera:
    """One camera of live 3D: its live-queue name, intrinsics at its live geometry and motor-frame pose."""

    name: str
    matrix: np.ndarray  # 3x3, in the camera's live pixels
    distortions: np.ndarray  # 5
    projection: np.ndarray  # 3x4 [R|t] to normalised coordinates, t in mm


def oriented_transform(signs: Sequence[int]) -> np.ndarray:
    """M with oriented = (X_motor - offsets) @ M = diag(signs) @ (X_motor - offsets)."""
    return np.diag(np.asarray(signs, float))


def is_motor_frame(record: Optional[Mapping]) -> bool:
    """Whether an offsets dict (or a DCS configuration's fields) says it is in the motor frame."""
    return bool(record) and record.get(FRAME_KEY) == MOTOR_FRAME_MARKER


def offsets_vector(cam_offsets: Optional[Mapping[str, float]]) -> np.ndarray:
    """The x/y/z_off of a camera_offsets.pkl dict as a vector, zeros when there is none."""
    if not cam_offsets:
        return np.zeros(3)
    return np.array([cam_offsets["x_off"], cam_offsets["y_off"], cam_offsets["z_off"]], float)
