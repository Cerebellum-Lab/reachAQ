"""Markers located in 3D across cameras: association, the residual, and christielab10's frames.

The cameras are christielab10's calibration 64ad82d7 at the live geometry (256 px). The real
frames were taken there on 2026-12-02 with the stage still, cameras only: three frames per
camera at the live exposure (175 us) and one at 4x (700 us), where the triangle saturates and
blooms into the pellet arm in two views.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from reachaq.inference.analysis.offline_3d import load_anipose_toml
from reachaq.inference.marker_locator import DIAMOND, TRIANGLE
from reachaq.inference.marker_triangulation import locate_markers, reproject, triangulate_views
from reachaq.inference.triangulation import LiveCamera

from marker_locator_test import disc, render

DATA = Path(__file__).parent / "data" / "markers_christielab10_20261202"
NAMES = ("left", "right", "camera4")
# The means of 60 live frames each (motor frame, mm), measured by this locator.
DIAMOND_REFERENCE = np.array([-15.605, 16.389, 25.056])
TRIANGLE_REFERENCE = np.array([5.428, -12.480, 31.523])
# The same two in independently written ROI centroid code: 36.268 mm.
DIAMOND_TRIANGLE_MM = 36.299


# Physical areas (mm^2) the synthetic markers are rendered at: christielab10's measured sizes.
DIAMOND_MM2, TRIANGLE_MM2, PELLET_MM2 = 11.8, 4.3, 9.6


def radius_px(kind, point, camera):
    """The rendered half-diagonal (Diamond), circumradius (Triangle) or radius (pellet disc), in
    px, that gives the marker its physical size at its depth in `camera`."""
    depth = float((camera.projection[:, :3] @ point + camera.projection[:, 3])[2])
    focal = float(np.sqrt(camera.matrix[0, 0] * camera.matrix[1, 1]))
    if kind == DIAMOND:
        mm = np.sqrt(DIAMOND_MM2 / 2)
    elif kind == TRIANGLE:
        mm = np.sqrt(4 * TRIANGLE_MM2 / (3 * np.sqrt(3)))
    else:
        mm = np.sqrt(PELLET_MM2 / np.pi)
    return mm * focal / depth


@pytest.fixture(scope="module")
def cameras():
    _, toml_cameras = load_anipose_toml(DATA / "calibration_live.toml")
    return tuple(LiveCamera(c.name, c.matrix, c.distortions, c.projection) for c in toml_cameras)


def real_frames(tag):
    return {name: cv2.imread(str(DATA / f"{name}_{tag}.png"), cv2.IMREAD_GRAYSCALE) for name in NAMES}


def rendered_views(cameras, markers, *, extra=None, skip=(), seed=0):
    """One frame per camera with each (kind, 3D point, brightness) marker drawn at its projection."""
    frames = {}
    for index, camera in enumerate(cameras):
        shapes = [(kind, tuple(reproject(point, camera)), radius_px(kind, point, camera), value)
                  for kind, point, value in markers if (camera.name, kind) not in skip]
        shapes += (extra or {}).get(camera.name, [])
        frames[camera.name], _ = render(shapes, seed=seed + index)
    return frames


def test_rendered_markers_come_back_in_3d_to_hundredths_of_a_millimetre(cameras):
    frames = rendered_views(cameras, [(DIAMOND, DIAMOND_REFERENCE, 150), (TRIANGLE, TRIANGLE_REFERENCE, 220)])
    fixes = locate_markers(frames, cameras)
    assert np.linalg.norm(fixes[DIAMOND].point - DIAMOND_REFERENCE) < 0.02
    assert np.linalg.norm(fixes[TRIANGLE].point - TRIANGLE_REFERENCE) < 0.02
    assert fixes[TRIANGLE].views == NAMES and fixes[TRIANGLE].residual_px < 0.3


def test_a_triangle_glint_in_one_view_does_not_win(cameras):
    """Brighter than the real triangle and the right shape, but no other view sees it there."""
    glint = {"right": [(TRIANGLE, (60.0, 200.0), 10, 245)]}
    frames = rendered_views(cameras, [(TRIANGLE, TRIANGLE_REFERENCE, 200)], extra=glint)
    fix = locate_markers(frames, cameras, markers=(TRIANGLE,))[TRIANGLE]
    assert np.linalg.norm(fix.point - TRIANGLE_REFERENCE) < 0.02


def test_the_brightest_consistent_candidate_wins_not_the_smallest_residual(cameras):
    """christielab10: a bright edge of the diamond's mount is seen consistently by all three
    cameras and reprojects better (0.3 px) than the real triangle (0.8 px); brightness decides."""
    decoy = DIAMOND_REFERENCE + [0.0, 0.0, 6.0]
    frames = rendered_views(cameras, [(TRIANGLE, TRIANGLE_REFERENCE, 220), (TRIANGLE, decoy, 90)])
    fix = locate_markers(frames, cameras, markers=(TRIANGLE,))[TRIANGLE]
    assert np.linalg.norm(fix.point - TRIANGLE_REFERENCE) < 0.02


def test_a_marker_missing_from_one_of_three_views_is_absent_unless_two_are_allowed(cameras):
    frames = rendered_views(cameras, [(TRIANGLE, TRIANGLE_REFERENCE, 220)], skip={("camera4", TRIANGLE)})
    assert TRIANGLE not in locate_markers(frames, cameras, markers=(TRIANGLE,))
    fix = locate_markers(frames, cameras, markers=(TRIANGLE,), min_views=2)[TRIANGLE]
    assert fix.views == ("left", "right")
    assert np.linalg.norm(fix.point - TRIANGLE_REFERENCE) < 0.05


def test_an_error_in_one_of_three_views_shows_as_about_a_third_of_it(cameras):
    """N-view DLT spreads one view's error over all three, so the residual the gate judges is
    about 0.3 of it: the 2 px gate refuses a single-view error from about 6.5 px. The live
    model's phantom points were 14-78 px off."""
    pixels = [tuple(reproject(TRIANGLE_REFERENCE, camera)) for camera in cameras]
    _, exact = triangulate_views(pixels, cameras)
    assert exact < 1e-6
    residuals = []
    for shift in (5.0, 10.0, 14.0):
        moved = list(pixels)
        moved[1] = (pixels[1][0] + shift, pixels[1][1])
        residuals.append(triangulate_views(moved, cameras)[1])
    assert residuals[0] < 2.0 < residuals[1] < residuals[2]


@pytest.mark.parametrize("tag", ["175us_000", "175us_100", "175us_200"])
def test_christielab10_frames_give_both_markers_in_all_three_views(cameras, tag):
    fixes = locate_markers(real_frames(tag), cameras)
    for marker, reference in ((DIAMOND, DIAMOND_REFERENCE), (TRIANGLE, TRIANGLE_REFERENCE)):
        assert fixes[marker].views == NAMES
        assert fixes[marker].residual_px < 1.0
        assert np.linalg.norm(fixes[marker].point - reference) < 0.05
    distance = np.linalg.norm(fixes[TRIANGLE].point - fixes[DIAMOND].point)
    assert distance == pytest.approx(DIAMOND_TRIANGLE_MM, abs=0.05)


@pytest.mark.parametrize("gain", [0.6, 0.35])
def test_christielab10_frames_dimmed_give_the_same_points(cameras, gain):
    frames = {name: (frame.astype(np.float32) * gain).round().astype(np.uint8)
              for name, frame in real_frames("175us_000").items()}
    fixes = locate_markers(frames, cameras)
    assert np.linalg.norm(fixes[DIAMOND].point - DIAMOND_REFERENCE) < 0.05
    assert np.linalg.norm(fixes[TRIANGLE].point - TRIANGLE_REFERENCE) < 0.05


def test_christielab10_at_four_times_the_exposure_refuses_the_bloomed_triangle(cameras):
    """The triangle saturates and merges with the arm in the right and camera4 views. It is
    absent rather than measured from two views that agree on the wrong blobs. The diamond,
    unsaturated, moves by 0.08 mm with the exposure."""
    fixes = locate_markers(real_frames("700us_000"), cameras)
    assert TRIANGLE not in fixes
    assert np.linalg.norm(fixes[DIAMOND].point - DIAMOND_REFERENCE) < 0.15


def _with_pellet(cameras, pellet, triangle_value=200):
    frames = {}
    for index, camera in enumerate(cameras):
        image, _ = render([(TRIANGLE, tuple(reproject(TRIANGLE_REFERENCE, camera)),
                            radius_px(TRIANGLE, TRIANGLE_REFERENCE, camera), triangle_value)], seed=index)
        x, y = reproject(pellet, camera)
        round_one = disc((x, y), radius_px("pellet", pellet, camera), value=250, seed=index)
        frames[camera.name] = np.maximum(image, round_one)
    return frames


def test_a_pellet_beside_the_triangle_is_not_taken_for_it(cameras):
    """The presented pellet: brighter than the Triangle, round, a few mm away and seen by every
    camera at one 3D point, so the residual cannot tell them apart. Its shape and size can."""
    pellet = TRIANGLE_REFERENCE + [0.0, 8.0, 0.0]  # clear of the Triangle in every view (22-41 px)
    fix = locate_markers(_with_pellet(cameras, pellet), cameras, markers=(TRIANGLE,))[TRIANGLE]
    assert np.linalg.norm(fix.point - TRIANGLE_REFERENCE) < 0.05
    assert 2.5 <= fix.area_mm2 <= 6.5


def test_a_pellet_touching_the_triangle_leaves_it_absent_not_misplaced(cameras):
    """Where the pellet's blob merges with the Triangle's in a view, that view has no Triangle;
    the marker is absent (and DCS refuses for too few detections) rather than measured wrong."""
    pellet = TRIANGLE_REFERENCE + [0.0, 0.0, 2.5]
    fixes = locate_markers(_with_pellet(cameras, pellet), cameras, markers=(TRIANGLE,))
    if TRIANGLE in fixes:
        assert np.linalg.norm(fixes[TRIANGLE].point - TRIANGLE_REFERENCE) < 0.05


def test_a_round_object_alone_is_found_as_no_marker(cameras):
    """With only a bright round object in view, consistent in 3D, nothing is reported."""
    frames = {}
    for index, camera in enumerate(cameras):
        x, y = reproject(DIAMOND_REFERENCE, camera)
        frames[camera.name] = disc((x, y), radius_px(DIAMOND, DIAMOND_REFERENCE, camera) * 1.1, value=250, seed=index)
    assert locate_markers(frames, cameras) == {}


@pytest.mark.parametrize("tag", ["175us_000"])
def test_christielab10_markers_have_their_physical_size(cameras, tag):
    fixes = locate_markers(real_frames(tag), cameras)
    assert 11.0 <= fixes[DIAMOND].area_mm2 <= 12.5
    assert 3.5 <= fixes[TRIANGLE].area_mm2 <= 4.5
