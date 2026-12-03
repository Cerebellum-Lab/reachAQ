"""Locate the fiducial markers in 3D from several cameras, and say how well the views agree.

For each marker, every view offers the blobs marker_locator says could be it. Each combination
is triangulated (N-view DLT in the calibration's motor frame, as live 3D) and reprojected into
every view it used; its residual is the largest reprojection error over those views, in the
frame's pixels. A glint in one view does not land on the same 3D point as the others, so it
does not pass the residual limit. Of the combinations that pass, the one with the most views,
then the brightest, is the marker: the markers are retro-reflective and the brightest objects
the cameras see.

The residual is also the quality the DCS gate judges. On christielab10 (calibration 64ad82d7,
live 256 px, 2026-12-02) real marker centroids reproject to within 0.36-0.85 px over three
views; the live pose model's points for the same markers missed by 14-78 px.
"""

import itertools
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from reachaq.inference.marker_locator import DIAMOND, STAR, TRIANGLE, MarkerBlob, find_blobs
from reachaq.inference.triangulation import LiveCamera, triangulate_dlt, undistort_normalised

#: A combination of three or more views whose residual is above this (px) is not a marker.
#: The DCS gate is tighter.
MAX_ASSOCIATION_RESIDUAL_PX = 3.0
#: The same for two views, which DLT fits far more easily: a real pair reprojects to within
#: 0.01-0.03 px (christielab10 left-right), so a pair needs to agree much more closely.
MAX_PAIR_RESIDUAL_PX = 1.0
#: Each marker's physical area (mm^2, physical_area_mm2): a combination outside its range is not that
#: marker, whatever its 2D shape. Measured on christielab10 (2026-12-02, live exposure, fixture and
#: all 27 grid positions): Diamond 11.2-12.6, Triangle 3.75-5.4, Star 2.0-6.7. A 45 mg pellet
#: (about 3.5 mm across) is 9-10 mm^2, outside the Triangle's range; it is inside the Diamond's,
#: which its round shape keeps out (marker_locator.MAX_DIAMOND_QUAD_FIT).
MARKER_AREA_MM2 = {DIAMOND: (8.0, 16.0), TRIANGLE: (2.5, 6.5), STAR: (1.5, 9.0)}
#: Candidates per view considered for one marker, brightest first.
MAX_CANDIDATES_PER_VIEW = 6


@dataclass(frozen=True)
class MarkerFix:
    """One marker in 3D: motor-frame point (mm), the views used and their pixels, residual (px)."""
    point: np.ndarray
    views: Tuple[str, ...]
    pixels: Tuple[Tuple[float, float], ...]
    residual_px: float
    #: The marker's physical area (mm^2): each view's blob area scaled by (depth / focal)^2,
    #: the median over the views. Independent of the 2D shape cuts (marker_size_refusal).
    area_mm2: float = float("nan")


def reproject(point: np.ndarray, camera: LiveCamera) -> np.ndarray:
    """The pixel (x, y) where `camera` sees the motor-frame `point`."""
    rotation, _ = cv2.Rodrigues(np.asarray(camera.projection[:, :3], float))
    pixel, _ = cv2.projectPoints(np.asarray(point, float).reshape(1, 1, 3), rotation,
                                 np.asarray(camera.projection[:, 3], float), camera.matrix, camera.distortions)
    return pixel.reshape(2)


def _normalised(pixel, camera: LiveCamera) -> np.ndarray:
    return undistort_normalised(np.asarray(pixel, float).reshape(1, 2), camera)[0]


def _solve(normalised: Sequence[np.ndarray], pixels: Sequence[Tuple[float, float]],
           cameras: Sequence[LiveCamera]) -> Tuple[np.ndarray, float]:
    projections = np.stack([camera.projection for camera in cameras])
    stacked = np.stack(normalised)[:, None, None, :]  # (C, 1 frame, 1 point, 2)
    point = triangulate_dlt(stacked, projections, np.ones((len(cameras), 1, 1), bool))[0, 0]
    if not np.isfinite(point).all():
        return point, float("inf")
    residual = max(float(np.linalg.norm(reproject(point, camera) - np.asarray(pixel, float)))
                   for pixel, camera in zip(pixels, cameras))
    return point, residual


def triangulate_views(pixels: Sequence[Tuple[float, float]],
                      cameras: Sequence[LiveCamera]) -> Tuple[np.ndarray, float]:
    """(motor-frame point, largest reprojection error in px) for one pixel per camera."""
    return _solve([_normalised(pixel, camera) for pixel, camera in zip(pixels, cameras)], pixels, cameras)


def physical_area_mm2(point: np.ndarray, blobs: Sequence[MarkerBlob], cameras: Sequence[LiveCamera]) -> float:
    """The median over views of each blob's area in mm^2 at the depth of `point`."""
    areas = []
    for blob, camera in zip(blobs, cameras):
        depth = float((np.asarray(camera.projection[:, :3], float) @ point + camera.projection[:, 3])[2])
        focal = float(np.sqrt(camera.matrix[0, 0] * camera.matrix[1, 1]))
        if depth > 0 and focal > 0:
            areas.append(blob.area * (depth / focal) ** 2)
    return float(np.median(areas)) if areas else float("nan")


def _best_fix(candidates: Mapping[str, Sequence[MarkerBlob]], cameras: Mapping[str, LiveCamera],
              max_residual_px: float, used: Mapping[str, set], normalised: Dict[int, np.ndarray],
              min_views: int, area_range: Tuple[float, float] = (0.0, float("inf"))) -> Optional[MarkerFix]:
    """The combination the most views agree on (residual within `max_residual_px`), and among
    those the brightest: the lowest sum of each blob's brightness rank in its view. The
    residual only breaks ties. It cannot rank on its own: on christielab10 a bright edge of
    the diamond's mount is seen consistently by all three cameras (0.3 px) and would beat the
    real triangle (0.8 px). Fewer agreeing views never beat more: two views always fit better
    than three, because DLT has more freedom."""
    names = [name for name in candidates if candidates[name]]
    for size in range(len(names), max(min_views, 2) - 1, -1):
        best = None
        for subset in itertools.combinations(names, size):
            options = [[(rank, blob) for rank, blob in enumerate(candidates[name])
                        if id(blob) not in used.get(name, ())] for name in subset]
            views = [cameras[name] for name in subset]
            for choice in itertools.product(*options):
                pixels = tuple((blob.x, blob.y) for _, blob in choice)
                point, residual = _solve([normalised[id(blob)] for _, blob in choice], pixels, views)
                if residual > (max_residual_px if size > 2 else min(max_residual_px, MAX_PAIR_RESIDUAL_PX)):
                    continue
                area = physical_area_mm2(point, [blob for _, blob in choice], views)
                if not area_range[0] <= area <= area_range[1]:
                    continue  # the views agree on something, but not something this marker's size
                key = (sum(rank for rank, _ in choice), residual)
                if best is None or key < best[0]:
                    best = (key, MarkerFix(point, subset, pixels, residual), [blob for _, blob in choice])
        if best is not None:
            _, fix, blobs = best
            for name, blob in zip(fix.views, blobs):
                used.setdefault(name, set()).add(id(blob))
            return MarkerFix(fix.point, fix.views, fix.pixels, fix.residual_px,
                             physical_area_mm2(fix.point, blobs, [cameras[name] for name in fix.views]))
    return None


def locate_markers(frames: Mapping[str, np.ndarray], cameras: Sequence[LiveCamera], *,
                   markers: Sequence[str] = (DIAMOND, TRIANGLE),
                   max_residual_px: float = MAX_ASSOCIATION_RESIDUAL_PX,
                   min_views: Optional[int] = None) -> Dict[str, MarkerFix]:
    """Each of `markers` that `min_views` of `cameras` agree on, from one frame per camera.

    `frames` is keyed by camera name; a camera without a frame is left out. `min_views`
    defaults to every camera with a frame (at least 2). That is deliberate: when one view of a
    marker is unusable (saturated and bloomed into the arm, say), two views alone can agree
    on the wrong pair of blobs to within a pixel, as they did on christielab10 at 4x the live
    exposure. The marker is then absent, and DCS refuses for too few detections, rather than
    measuring the wrong point. A blob serves one marker at most, the markers taken in the order given.
    """
    by_name = {camera.name: camera for camera in cameras if frames.get(camera.name) is not None}
    blobs = {name: find_blobs(frames[name]) for name in by_name}
    used: Dict[str, set] = {}
    normalised: Dict[int, np.ndarray] = {}
    fixes = {}
    for marker in markers:
        candidates = {name: [blob for blob in found if marker in blob.classes][:MAX_CANDIDATES_PER_VIEW]
                      for name, found in blobs.items()}
        for name, listed in candidates.items():
            for blob in listed:
                if id(blob) not in normalised:
                    normalised[id(blob)] = _normalised((blob.x, blob.y), by_name[name])
        fix = _best_fix(candidates, by_name, max_residual_px, used, normalised,
                        len(by_name) if min_views is None else min_views,
                        MARKER_AREA_MM2.get(marker, (0.0, float("inf"))))
        if fix is not None:
            fixes[marker] = fix
    return fixes
