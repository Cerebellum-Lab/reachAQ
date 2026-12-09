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


def _triangle_with_third_view(cameras, third):
    """The Triangle face-on in left and right; in camera4 `third(x, y)` draws what is there."""
    frames = rendered_views(cameras, [(TRIANGLE, TRIANGLE_REFERENCE, 220)], skip={("camera4", TRIANGLE)})
    camera = next(c for c in cameras if c.name == "camera4")
    x, y = reproject(TRIANGLE_REFERENCE, camera)
    frames["camera4"] = np.maximum(frames["camera4"], third(x, y))
    return frames


def _sliver(x, y):
    """The Triangle seen edge-on: a thin bright strip whose centroid is off the face's (3 px)."""
    image = np.zeros((256, 256), np.uint8)
    cv2.ellipse(image, (int(round(x + 3)), int(round(y))), (2, 7), 0, 0, 360, 210, -1)
    return cv2.GaussianBlur(image, (3, 3), 0)


def test_a_triangle_seen_edge_on_in_one_view_is_confirmed_there_not_triangulated(cameras):
    """christielab10 camera2 at the delivery spoon angle: the Triangle is a sliver no triangle
    rule accepts. Two face-on views give the point; the sliver confirms it is there and takes no
    part in the point (triangulating it moved the real one 0.34 mm)."""
    fix = locate_markers(_triangle_with_third_view(cameras, _sliver), cameras, markers=(TRIANGLE,))[TRIANGLE]
    assert fix.views == ("left", "right") and fix.confirmed_views == ("camera4",)
    assert np.linalg.norm(fix.point - TRIANGLE_REFERENCE) < 0.05
    assert fix.residual_px < 1.0


def test_a_round_blob_where_the_triangle_projects_does_not_confirm_it(cameras):
    """A pellet is round: it never stands in for an edge-on Triangle, so the marker stays absent."""
    camera = next(c for c in cameras if c.name == "camera4")

    def pellet(x, y):
        return disc((x, y), radius_px("pellet", TRIANGLE_REFERENCE, camera), value=250, seed=7)
    assert TRIANGLE not in locate_markers(_triangle_with_third_view(cameras, pellet), cameras, markers=(TRIANGLE,))


@pytest.mark.parametrize("index", [0, 1])
def test_christielab10_after_a_send_the_triangle_is_measured_from_its_face_on_views(cameras, index):
    """christielab10, 2026-12-03, stage at park after Load + Send, pellet on the spoon: camera4
    (camera2 by id) sees the Triangle edge-on and the left/right pair gives it, confirmed there.
    Before CONFIRM_BY_3D, DCS got no Triangle in 31 of 31 frames here."""
    folder = Path(__file__).parent / "data" / "markers_christielab10_20261203"
    frames = {name: cv2.imread(str(folder / f"{name}_sent_{index}.png"), cv2.IMREAD_GRAYSCALE) for name in NAMES}
    fixes = locate_markers(frames, cameras)
    triangle = fixes[TRIANGLE]
    assert triangle.views == ("left", "right") and triangle.confirmed_views == ("camera4",)
    assert triangle.residual_px < 1.0
    assert 2.5 <= triangle.area_mm2 <= 6.5
    assert fixes[DIAMOND].views == NAMES


def _shifted_triangle(dx):
    def third(x, y):
        image, _ = render([(TRIANGLE, (x + dx, y), 6.0, 220)], seed=11)
        return image
    return third


def test_a_third_view_within_the_limit_stays_in_the_point(cameras):
    frames = _triangle_with_third_view(cameras, _shifted_triangle(1.0))
    fix = locate_markers(frames, cameras, markers=(TRIANGLE,))[TRIANGLE]
    assert fix.views == NAMES and fix.confirmed_views == ()


GRID = Path(__file__).parent / "data" / "markers_christielab10_grids"
#: The Triangle at 12-03 pellet grid position 08 (motor frame, mm): the left/right point in 4 of
#: its 5 frame sets, 2.0 mm in z from position 07's, as the grid steps.
GRID03_POS08_TRIANGLE = np.array([4.69, -9.79, 28.75])


def grid_frames(tag):
    return {name: cv2.imread(str(GRID / f"{name}_{tag}.png"), cv2.IMREAD_GRAYSCALE) for name in NAMES}


def test_christielab10_grid_face_on_triangle_keeps_all_three_views(cameras):
    """2026-12-02 empty-hopper grid, position 00: camera2 sees the Triangle's face. All 135 frame
    sets of that grid gave 3-view Triangles at 0.81-1.13 px, the Diamond's level (0.45-0.88 px)."""
    fixes = locate_markers(grid_frames("grid02_pos00"), cameras)
    assert fixes[TRIANGLE].views == NAMES and fixes[TRIANGLE].confirmed_views == ()
    assert fixes[TRIANGLE].residual_px < 1.0


@pytest.mark.parametrize("tag", ["grid03_pos01", "grid03_pos11"])
def test_christielab10_grid_oblique_triangle_is_measured_from_the_face_on_pair(cameras, tag):
    """2026-12-03 pellet grid: camera2's oblique Triangle passed the shape test and joined 3-view
    fixes at 1.42-1.93 px (positions 01, 02, 10, 11, 14, 24, 26), pulling the point 0.32-0.47 mm
    from the left/right pair. Now left/right give it and camera2 confirms. At position 01 a fresh
    search by brightness took the left/camera2 pair instead, 0.9 mm off."""
    fixes = locate_markers(grid_frames(tag), cameras)
    triangle = fixes[TRIANGLE]
    assert triangle.views == ("left", "right") and triangle.confirmed_views == ("camera4",)
    assert triangle.residual_px < 1.0
    assert 2.5 <= triangle.area_mm2 <= 6.5


def test_christielab10_grid_pellet_is_not_taken_for_the_triangle(cameras):
    """2026-12-03 pellet grid, position 08: camera2's pellet (aspect 1.00, triangle fill 0.604) got
    the Triangle class from a collapsed 3-gon fit (0.044) and joined a 2.9 px fix, 0.77 mm off."""
    fixes = locate_markers(grid_frames("grid03_pos08"), cameras)
    triangle = fixes[TRIANGLE]
    assert triangle.views == ("left", "right") and triangle.confirmed_views == ("camera4",)
    assert np.linalg.norm(triangle.point - GRID03_POS08_TRIANGLE) < 0.05


@pytest.mark.parametrize("tag", ["175us_000"])
def test_christielab10_markers_have_their_physical_size(cameras, tag):
    fixes = locate_markers(real_frames(tag), cameras)
    assert 11.0 <= fixes[DIAMOND].area_mm2 <= 12.5
    assert 3.5 <= fixes[TRIANGLE].area_mm2 <= 4.5
