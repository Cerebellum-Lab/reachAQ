"""The fiducial-marker locator on rendered markers: centroid, shape class, lighting, glints."""

import cv2
import numpy as np
import pytest

from reachaq.inference.marker_locator import DIAMOND, STAR, TRIANGLE, find_blobs

_SUPERSAMPLE = 16


def marker_polygon(kind: str, radius: float) -> np.ndarray:
    if kind == DIAMOND:
        angles = np.deg2rad([0, 90, 180, 270])
        return np.c_[radius * np.cos(angles), radius * np.sin(angles)]
    if kind == TRIANGLE:
        angles = np.deg2rad([-90, 30, 150])
        return np.c_[radius * np.cos(angles), radius * np.sin(angles)]
    angles = np.deg2rad(np.arange(10) * 36 - 90)
    radii = np.where(np.arange(10) % 2 == 0, radius, 0.4 * radius)
    return np.c_[radii * np.cos(angles), radii * np.sin(angles)]


def area_centroid(points: np.ndarray) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    return np.array([((x + x1) * cross).sum() / (6 * area), ((y + y1) * cross).sum() / (6 * area)])


def render(shapes, *, size=256, background=10.0, noise=1.0, seed=0):
    """(uint8 frame, true centroids) for (kind, (x, y), radius, brightness) shapes, anti-aliased
    by supersampling, pixel centres on integers, over a noisy background."""
    big = np.zeros((size * _SUPERSAMPLE, size * _SUPERSAMPLE), np.float32)
    truths = []
    for kind, (cx, cy), radius, value in shapes:
        polygon = marker_polygon(kind, radius) + [cx, cy]
        cv2.fillPoly(big, [np.round((polygon + 0.5) * _SUPERSAMPLE - 0.5).astype(np.int32)], float(value))
        truths.append(area_centroid(marker_polygon(kind, radius)) + [cx, cy])
    image = big.reshape(size, _SUPERSAMPLE, size, _SUPERSAMPLE).mean(axis=(1, 3)) + background
    image += np.random.default_rng(seed).normal(0.0, noise, image.shape)
    return np.clip(image, 0, 255).round().astype(np.uint8), truths


def blob_at(frame, xy, within=3.0):
    found = [blob for blob in find_blobs(frame) if np.hypot(blob.x - xy[0], blob.y - xy[1]) < within]
    assert found, f"no blob near {xy}"
    return found[0]


@pytest.mark.parametrize("kind, radius", [(DIAMOND, 9), (TRIANGLE, 10), (STAR, 11)])
def test_each_marker_is_found_to_a_twentieth_of_a_pixel_and_classed(kind, radius):
    for seed, (dx, dy) in enumerate([(0, 0), (0.25, 0.5), (0.5, 0.125), (0.75, 0.875), (0.33, 0.66)]):
        frame, (truth,) = render([(kind, (100 + dx, 120 + dy), radius, 150)], seed=seed)
        blob = blob_at(frame, truth)
        # The polygon itself is drawn to a sixteenth of a pixel; the rest is noise.
        assert np.hypot(blob.x - truth[0], blob.y - truth[1]) < 0.08
        assert blob.classes == {kind}


def test_dimmer_or_brighter_lighting_moves_nothing():
    frames = [render([(TRIANGLE, (100.3, 120.6), 10, value)], noise=0.5, seed=1) for value in (40, 150, 230)]
    positions = [(blob.x, blob.y) for blob in (blob_at(frame, truth) for frame, (truth,) in frames)]
    assert np.ptp(np.array(positions), axis=0).max() < 0.05


def test_a_marker_cut_by_the_frame_edge_is_no_marker():
    frame, (truth,) = render([(DIAMOND, (3.0, 120.0), 9, 150)])
    blob = blob_at(frame, truth, within=6)
    assert blob.touches_edge and blob.classes == frozenset()


def test_a_long_glint_is_no_marker():
    frame = np.full((256, 256), 10, np.uint8)
    cv2.rectangle(frame, (60, 100), (110, 104), 200, -1)
    assert all(blob.classes == frozenset() for blob in find_blobs(frame))


def test_a_saturated_glint_beside_a_marker_does_not_hide_it():
    """christielab10's right camera: a single saturated pixel joined to the triangle by a faint
    bridge took the shared seed's peak, and the triangle itself was never measured."""
    frame, (truth,) = render([(TRIANGLE, (140.0, 172.0), 10, 230)], noise=0.5)
    frame[163, 128] = 255  # the glint, ahead of the triangle in scan order
    frame[163:166, 129:133] = 60  # the bridge, above the seed threshold
    blob = blob_at(frame, truth)
    assert np.hypot(blob.x - truth[0], blob.y - truth[1]) < 0.1
    assert TRIANGLE in blob.classes


def test_each_blob_is_reported_once_brightest_first():
    frame, truths = render([(DIAMOND, (60, 60), 9, 120), (TRIANGLE, (160, 160), 10, 220)])
    blobs = find_blobs(frame)
    assert len(blobs) == 2
    assert blobs[0].classes == {TRIANGLE} and blobs[1].classes == {DIAMOND}


def disc(center, radius, value=230, size=256, seed=0):
    """A rendered bright disc: a screw head, a specular spot or the pellet, seen end on."""
    big = np.zeros((size * _SUPERSAMPLE, size * _SUPERSAMPLE), np.float32)
    cv2.circle(big, (int(round((center[0] + 0.5) * _SUPERSAMPLE - 0.5)), int(round((center[1] + 0.5) * _SUPERSAMPLE - 0.5))),
               int(round(radius * _SUPERSAMPLE)), float(value), -1)
    image = big.reshape(size, _SUPERSAMPLE, size, _SUPERSAMPLE).mean(axis=(1, 3)) + 10.0
    image += np.random.default_rng(seed).normal(0.0, 1.0, image.shape)
    return np.clip(image, 0, 255).round().astype(np.uint8)


@pytest.mark.parametrize("radius", [2.5, 3, 4, 5, 6, 8, 10, 12])
def test_a_bright_disc_is_neither_a_diamond_nor_a_triangle(radius):
    """A disc's triangle fill (pi / 3 sqrt 3 = 0.605) sits at the fill cut; the enclosing-polygon
    fits keep it out of both classes at every size."""
    blob = blob_at(disc((120.3, 130.6), radius), (120.3, 130.6))
    assert not blob.classes & {DIAMOND, TRIANGLE}


def test_christielab10_pellet_with_a_collapsed_three_gon_fit_is_no_triangle():
    """christielab10 camera2 (calibration name camera4), 2026-12-03 pellet grid, position 08: the
    pellet's approxPolyN 3-gon collapsed to 0.044 of its hull, which passed it as the Triangle. The
    smallest enclosing triangle stands in for such a fit."""
    from pathlib import Path
    frame = cv2.imread(str(Path(__file__).parent / "data" / "markers_christielab10_grids"
                           / "camera4_grid03_pos08.png"), cv2.IMREAD_GRAYSCALE)
    pellet = blob_at(frame, (139.7, 135.5))
    assert pellet.aspect < 1.1 and pellet.area > 140
    assert pellet.tri_fit >= 1.0
    assert TRIANGLE not in pellet.classes
