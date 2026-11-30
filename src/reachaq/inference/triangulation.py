"""N-camera triangulation and the 3D reference frame, shared by live and offline 3D.

Every format-3 3D path triangulates in the calibration's motor frame (mm) by N-view DLT
(triangulate_dlt), then maps the point into one reference frame (ReferenceFrame):

    raw      = Q @ X_motor + q
    oriented = (raw - offsets) @ M,   M = Q @ diag(signs)   (oriented_transform)

`raw` is what the DCS measures the Diamond in (raw_diamond_coord, camera_offsets.pkl), and
`oriented` the frame reach detection, the shift and drift work in. With signs from
products.motor_to_inference_signs, `oriented` is diag(signs) @ (X_motor - X_offset) whatever
Q is, so the reference frame changes only what `raw` and the offsets files hold.

The reference frame is a function of the calibration alone (reference_frame):
- one with cameras named left and right: their rectified-left frame, Q = R1 @ R_left and
  q = R1 @ t_left. That is the frame live 3D triangulated in when it was the left-right pair,
  and products.frame_transform is exactly this M for it, so the offsets and DCS
  configurations measured then stay valid;
- any other: the motor frame, Q = I and q = 0.
The names choose a compatibility frame only, never which cameras are triangulated.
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
# The cameras whose rectified-left frame is the compatibility reference frame.
COMPAT_PAIR = ("left", "right")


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


@dataclass(frozen=True)
class ReferenceFrame:
    """raw = Q @ X_motor + q: the frame `raw` 3D points and the DCS offsets are in."""

    name: str  # "left-right" (rectified left of that pair) or "motor"
    Q: np.ndarray  # 3x3, proper rotation
    q: np.ndarray  # 3, mm

    def from_motor(self, points: np.ndarray) -> np.ndarray:
        """(..., 3) motor-frame points to this frame."""
        return np.asarray(points, float) @ self.Q.T + self.q

    def to_motor(self, points: np.ndarray) -> np.ndarray:
        """(..., 3) points of this frame to the motor frame."""
        return (np.asarray(points, float) - self.q) @ self.Q


MOTOR_FRAME = ReferenceFrame("motor", np.eye(3), np.zeros(3))


def reference_frame(poses: Mapping[str, Tuple[np.ndarray, np.ndarray]]) -> ReferenceFrame:
    """The reference frame of a calibration whose cameras have motor-frame `poses` {name: (rvec, tvec)}.

    The rectified-left frame of left and right when both are there (see the module doc),
    otherwise the motor frame. R1 depends only on the pair's relative pose, not on any
    camera's intrinsics or size, so every geometry of a calibration shares one frame.
    """
    left, right = (poses.get(name) for name in COMPAT_PAIR)
    if left is None or right is None:
        return MOTOR_FRAME
    R_l = cv2.Rodrigues(np.asarray(left[0], float).reshape(3))[0]
    t_l = np.asarray(left[1], float).reshape(3)
    R_r = cv2.Rodrigues(np.asarray(right[0], float).reshape(3))[0]
    t_r = np.asarray(right[1], float).reshape(3)
    R = R_r @ R_l.T
    T = t_r - R @ t_l
    R1 = _rectification_left(R, T)
    return ReferenceFrame("-".join(COMPAT_PAIR), R1 @ R_l, R1 @ t_l)


def _rectification_left(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """R1 of cv2.stereoRectify for the pair (R, T): any intrinsics give the same R1."""
    K = np.array([[1000.0, 0.0, 500.0], [0.0, 1000.0, 500.0], [0.0, 0.0, 1.0]])
    d = np.zeros((1, 5))
    R1 = cv2.stereoRectify(K, d, K, d, (1000, 1000), R, T.reshape(3, 1))[0]
    return np.asarray(R1, float)


def oriented_transform(frame: ReferenceFrame, signs: Sequence[int]) -> np.ndarray:
    """M with oriented = (raw - offsets) @ M = diag(signs) @ (X_motor - X_offsets)."""
    return frame.Q @ np.diag(np.asarray(signs, float))


def offsets_vector(cam_offsets: Optional[Mapping[str, float]]) -> np.ndarray:
    """The x/y/z_off of a camera_offsets.pkl dict as a vector, zeros when there is none."""
    if not cam_offsets:
        return np.zeros(3)
    return np.array([cam_offsets["x_off"], cam_offsets["y_off"], cam_offsets["z_off"]], float)
