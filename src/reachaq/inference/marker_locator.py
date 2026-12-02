"""Find the rig's bright fiducial markers (Diamond, Triangle, Star) in one camera frame.

The Coordinate System calibration (DCS) measures where the Diamond and the Triangle are. The
pose model cannot be trusted for that: on christielab10 (2026-12-02) the live model put both
markers in empty background, 30-50 px from the real ones, at 0.98 confidence. The markers
are bright retro-reflective shapes on a dark rig, so they can be measured directly instead.
A blob's intensity-weighted centroid repeats to 0.005-0.03 px between frames, where the
model jittered by 1-3.6 px.

This module only finds candidates and says what shape each could be. At the live 256 px a
marker is 10-25 px across, so one view cannot always tell a triangle from a bright glint of
the same size. marker_triangulation picks, per marker, the candidates whose 3D point the
cameras agree on, which a glint in one view does not survive.

Everything is relative to the frame's own brightness: a local top-hat removes the background
and each blob is cut at half its own peak, so the LED ring dimming or the rig opening does
not change which pixels count.
"""

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Tuple

import cv2
import numpy as np

DIAMOND = "Diamond"
TRIANGLE = "Triangle"
STAR = "Star"
MARKERS = (DIAMOND, TRIANGLE, STAR)

#: Background structuring element (px): larger than any marker at the live 256 px.
BACKGROUND_KERNEL = 41
#: A seed must stand this many grey levels above the local background, and this many robust
#: noise sigmas.
MIN_CONTRAST = 12.0
MIN_CONTRAST_SIGMAS = 8.0
#: Each blob is cut at this fraction of its own peak above the background.
HALF_LEVEL = 0.5
#: Seeds peaking below this share of the frame's brightest seed are texture, not markers. The
#: dimmest marker on christielab10 peaked at 0.34 of the brightest (the left Star).
MIN_RELATIVE_PEAK = 0.15
#: Two seeds whose blobs' centroids are closer than this (px) found the same blob.
DUPLICATE_DISTANCE = 1.5
#: Blob area range (px at 256); markers measured 59-314 px on christielab10.
MIN_AREA = 15
MAX_AREA = 1500
_PAD = 6


@dataclass(frozen=True)
class MarkerBlob:
    """One bright blob: its sub-pixel centroid (pixel centres on integers) and shape."""
    x: float
    y: float
    area: int
    peak: float  # above the local background
    solidity: float  # area / convex hull area
    triangle_fill: float  # area / minimum enclosing triangle
    rectangle_fill: float  # area / minimum-area rectangle
    aspect: float  # long / short side of that rectangle
    touches_edge: bool
    saturated: float  # share of the blob's pixels at the frame's maximum value

    @property
    def classes(self) -> FrozenSet[str]:
        return marker_classes(self)


def marker_classes(blob: MarkerBlob) -> FrozenSet[str]:
    """The markers `blob` could be. Deliberately loose: identity is settled across views.

    Measured on christielab10 at 175 and 700 us (2026-12-02):
    Diamond solidity 0.91-0.98, rectangle fill 0.73-0.94, triangle fill 0.54-0.56, aspect
    1.04-1.39; Triangle solidity 0.77-0.94, triangle fill 0.63-0.76, rectangle fill 0.59-0.66;
    Star solidity 0.55-0.66, triangle fill 0.32-0.38. The triangle-fill cut at 0.6 is what keeps
    a diamond from also passing as a triangle. A blob cut by the frame edge has a biased
    centroid and is none.
    """
    if blob.touches_edge or not MIN_AREA <= blob.area <= MAX_AREA:
        return frozenset()
    found = set()
    if blob.solidity >= 0.85 and blob.rectangle_fill >= 0.7 and blob.aspect <= 1.8:
        found.add(DIAMOND)
    if blob.solidity >= 0.72 and blob.triangle_fill >= 0.6 and blob.aspect <= 2.6:
        found.add(TRIANGLE)
    if 0.4 <= blob.solidity <= 0.78 and blob.triangle_fill <= 0.48:
        found.add(STAR)
    return frozenset(found)


def to_grey(frame: np.ndarray) -> np.ndarray:
    """A camera frame as a 2D float32 image; colour or single-channel 3D frames are averaged."""
    image = np.asarray(frame)
    if image.ndim == 3:
        image = image.mean(axis=2)
    if image.ndim != 2:
        raise ValueError(f"expected a 2D frame, got shape {np.asarray(frame).shape}")
    return image.astype(np.float32)


def _measure(blob: np.ndarray, roi: np.ndarray, image: np.ndarray, peak: float, full_scale: float,
             box: Tuple[int, int, int, int], rows: np.ndarray, cols: np.ndarray) -> Optional[MarkerBlob]:
    """The MarkerBlob for the cut `blob` (a mask over `roi`, the top-hat inside `box`)."""
    x0, y0, x1, y1 = box
    height, width = image.shape
    area = int(blob.sum())
    if area < MIN_AREA:
        return None
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    contour_area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    triangle_area, _ = cv2.minEnclosingTriangle(contour.astype(np.float32))
    (_, _), (side_a, side_b), _ = cv2.minAreaRect(contour)
    # The centroid weights every pixel of the cut blob by its height above the background;
    # the one-pixel dilation keeps the blob's soft edge, which carries sub-pixel position.
    mask = cv2.dilate(blob, np.ones((3, 3), np.uint8)).astype(bool)
    weight = np.clip(roi, 0.0, None) * mask
    total = float(weight.sum())
    if total <= 0.0:
        return None
    inside = blob.astype(bool)
    blob_rows, blob_cols = rows[inside], cols[inside]
    pixels = image[y0:y1, x0:x1][inside]
    return MarkerBlob(
        x=float((weight * cols).sum() / total),
        y=float((weight * rows).sum() / total),
        area=area,
        peak=peak,
        solidity=float(contour_area / hull_area) if hull_area > 0 else 0.0,
        triangle_fill=float(contour_area / triangle_area) if triangle_area > 0 else 0.0,
        rectangle_fill=float(contour_area / (side_a * side_b)) if side_a * side_b > 0 else 0.0,
        aspect=float(max(side_a, side_b) / max(min(side_a, side_b), 1e-6)),
        # Within a pixel of the frame edge: part of the marker may be cut off.
        touches_edge=bool(blob_rows.min() <= 1 or blob_cols.min() <= 1
                          or blob_rows.max() >= height - 2 or blob_cols.max() >= width - 2),
        saturated=float((pixels >= full_scale).mean()) if pixels.size and full_scale >= 255 else 0.0,
    )


def find_blobs(frame: np.ndarray) -> List[MarkerBlob]:
    """Every bright compact blob in `frame`, brightest first, each once."""
    image = to_grey(frame)
    height, width = image.shape
    full_scale = float(image.max()) if image.size else 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BACKGROUND_KERNEL, BACKGROUND_KERNEL))
    tophat = image - cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    noise = 1.4826 * float(np.median(np.abs(tophat - np.median(tophat))))
    seeds = (tophat > max(MIN_CONTRAST, MIN_CONTRAST_SIGMAS * noise)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
    if count <= 1:
        return []
    seed_peaks = np.zeros(count, np.float32)
    np.maximum.at(seed_peaks, labels.ravel(), tophat.ravel())
    floor = MIN_RELATIVE_PEAK * float(seed_peaks[1:].max())
    blobs = []
    rows, cols = np.mgrid[0:height, 0:width]
    for index in range(1, count):
        if seed_peaks[index] < floor:
            continue
        x, y, w, h, _ = stats[index]
        x0, y0 = max(x - _PAD, 0), max(y - _PAD, 0)
        x1, y1 = min(x + w + _PAD, width), min(y + h + _PAD, height)
        roi = tophat[y0:y1, x0:x1]
        in_seed = labels[y0:y1, x0:x1] == index
        seed_peak = float(roi[in_seed].max())
        # One seed can hold several blobs: a marker and a glint beside it, joined by a faint
        # bridge. Each part above half the seed's peak is cut again at half its own peak, so
        # a saturated single-pixel glint cannot take the seed from the marker next to it.
        part_count, parts, part_stats, _ = cv2.connectedComponentsWithStats(
            (roi > HALF_LEVEL * seed_peak).astype(np.uint8))
        for part in range(1, part_count):
            if part_stats[part, cv2.CC_STAT_AREA] < MIN_AREA // 2:
                continue  # a speck: even cut lower it stays below MIN_AREA in practice
            in_part = (parts == part) & in_seed
            if not in_part.any():
                continue
            weighted = np.where(in_part, roi, -np.inf)
            py, px = np.unravel_index(int(np.argmax(weighted)), roi.shape)
            peak = float(roi[py, px])
            _, cut = cv2.connectedComponents((roi > HALF_LEVEL * peak).astype(np.uint8))
            blob = (cut == cut[py, px]).astype(np.uint8)
            measured = _measure(blob, roi, image, peak, full_scale, (x0, y0, x1, y1),
                                rows[y0:y1, x0:x1], cols[y0:y1, x0:x1])
            if measured is not None:
                blobs.append(measured)
    blobs.sort(key=lambda b: -b.peak)
    unique: List[MarkerBlob] = []
    for blob in blobs:
        if all(abs(blob.x - kept.x) > DUPLICATE_DISTANCE or abs(blob.y - kept.y) > DUPLICATE_DISTANCE
               for kept in unique):
            unique.append(blob)
    return unique
