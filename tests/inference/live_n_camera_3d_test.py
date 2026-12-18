"""Live 3D over any number of cameras, bound to the live queue by name, and the seen policy."""

import cv2
import numpy
import pytest

from reachaq.core.configuration import DEFAULT_3D_CALIB_DIR_NAME
from reachaq.core.pose_elements import SceneElement
from reachaq.inference.multires_calibration import store
from reachaq.inference.multires_calibration.geometry import (
    PresetGeometry,
    map_intrinsics,
    presets_from_base,
    sensor_to_preset_points,
)
from reachaq.inference.multires_calibration.products import motor_to_inference_signs
from reachaq.inference.multires_calibration.report import QualityReport
from reachaq.inference.pose_algorithm import (
    DEFAULT_SEEN_POLICY,
    PoseAlgorithm,
    PoseResponse,
    parse_seen_policy,
)
from reachaq.inference.triangulation import LiveCamera, oriented_transform
from multires_synthetic import synthetic_rig

_MODEL_PARTS = [
    'Pellet', 'RH_flat', 'RH_spread', 'RH_grab', 'LH_flat', 'LH_spread', 'LH_grab',
    'Star', 'Tongue_mid', 'Tongue_tip', 'Nose', 'Triangle', 'Mouth', 'Diamond',
]
_BASE = PresetGeometry(4, 256, 256, 52, 6)
_OFFSETS = {"x_off": 4.0, "y_off": -6.0, "z_off": 150.0}
_THREE = ("left", "right", "camera4")


@pytest.fixture(scope="module")
def rig():
    return synthetic_rig(cameras=_THREE, noise_px=0.0, frame_rotation_deg=35.0)


def _live_cameras(fit, names, g=_BASE):
    return tuple(
        LiveCamera(
            name=name,
            matrix=map_intrinsics(fit.cameras[name].K, g),
            distortions=numpy.asarray(fit.cameras[name].dist, float).ravel(),
            projection=numpy.hstack([cv2.Rodrigues(numpy.asarray(fit.cameras[name].rvec, float))[0],
                                     numpy.asarray(fit.cameras[name].tvec, float).reshape(3, 1)]),
        )
        for name in names
    )


def _n_camera_algorithm(fit, names, *, seen_policy=DEFAULT_SEEN_POLICY):
    algorithm = PoseAlgorithm(
        live_cameras=_live_cameras(fit, names),
        frame_transform=oriented_transform(motor_to_inference_signs()),
        cam_offsets=dict(_OFFSETS),
        seen_policy=seen_policy,
    )
    algorithm.initialize(_MODEL_PARTS)
    return algorithm


def _pixels(fit, X, names, g=_BASE):
    out = {}
    for name in names:
        m = fit.cameras[name]
        out[name] = sensor_to_preset_points(cv2.projectPoints(X, m.rvec, m.tvec, m.K, m.dist)[0].reshape(-1, 2), g)
    return out


def _points_in_view(rig, count, names=_THREE, g=_BASE):
    X = numpy.concatenate([rig.world_corners(o.motor_mm) for o in rig.observations])
    inside = numpy.ones(len(X), dtype=bool)
    for uv in _pixels(rig.truth, X, names, g).values():
        inside &= (uv >= 0).all(axis=1) & (uv[:, 0] <= g.width - 1) & (uv[:, 1] <= g.height - 1)
    X = X[inside]
    assert len(X) >= count, "too few points every camera sees"
    return X[numpy.linspace(0, len(X) - 1, count).round().astype(int)]


def _frames(pixels, queue, likelihood=None):
    """One frame per queue camera, in queue order."""
    out = []
    for name in queue:
        p = numpy.ones(len(pixels[name])) if likelihood is None else likelihood[name]
        out.append([numpy.column_stack([pixels[name], p])])
    return out


def _check_frame(algorithm, response, X):
    signs = numpy.array(motor_to_inference_signs(), dtype=float)
    anchor = SceneElement.Diamond
    oriented = {part: numpy.array(tuple(v)) for part, v in response.locations_3d.items()}
    assert len(oriented) == len(algorithm._measure_offset_parts)
    for part, value in oriented.items():
        expected = signs * (X[algorithm.get_part_index(part)] - X[algorithm.get_part_index(anchor)])
        numpy.testing.assert_allclose(value - oriented[anchor], expected, atol=1e-6)


@pytest.mark.parametrize("queue", [
    ("left", "right", "camera4"),
    ("camera4", "right", "left"),
    ("right", "camera4", "left"),
])
def test_three_cameras_bind_by_name_whatever_the_queue_order(rig, queue):
    algorithm = _n_camera_algorithm(rig.truth, _THREE)
    X = _points_in_view(rig, len(_MODEL_PARTS))
    pixels = _pixels(rig.truth, X, _THREE)
    response = algorithm.process_frames(*_frames(pixels, queue), pairs_3d_offsets=(), camera_names=queue)
    _check_frame(algorithm, response, X)


def test_two_cameras_match_the_left_right_pair_path(rig, tmp_path):
    """At N = 2 the N-camera path gives the pair path's points: raw in the motor frame rather than the
    pair's rectified-left frame, and the same oriented displacements."""
    folder = tmp_path / DEFAULT_3D_CALIB_DIR_NAME
    report = QualityReport(created="2026-10-20T12:00:00-06:00", verdict="pass", metrics=[], thresholds={}, notes=[])
    two = synthetic_rig(noise_px=0.0, frame_rotation_deg=35.0)
    store.write_calibration(folder, fit=two.truth, presets=presets_from_base(_BASE), board=two.board,
                            report=report, capture={})
    preset = store.load_preset(folder, _BASE)
    pair = PoseAlgorithm(stereo_params=preset.stereo_params, frame_transform=preset.frame_transform,
                         cam_names=["left", "right"], cam_offsets=dict(_OFFSETS))
    pair.initialize(_MODEL_PARTS)
    n_cam = _n_camera_algorithm(two.truth, ("left", "right"))
    X = _points_in_view(two, len(_MODEL_PARTS), ("left", "right"))
    frames = _frames(_pixels(two.truth, X, ("left", "right")), ("left", "right"))
    ours = n_cam.process_frames(*frames, pairs_3d_offsets=(), camera_names=("left", "right"))
    theirs = pair.process_frames(*frames, pairs_3d_offsets=(), camera_names=("left", "right"))
    assert set(ours.raw_loc_3d) == set(theirs.raw_loc_3d) and ours.raw_loc_3d
    R1 = numpy.asarray(preset.stereo_params.matrix["R1"], float)
    left = two.truth.cameras["left"]
    R_l, t_l = cv2.Rodrigues(numpy.asarray(left.rvec, float))[0], numpy.asarray(left.tvec, float).ravel()
    anchor = SceneElement.Diamond
    for part in theirs.raw_loc_3d:
        # The pair path undistorts in float32 (2e-6 mm an ulp at these presets).
        pair_in_motor = R_l.T @ (R1.T @ numpy.array(tuple(theirs.raw_loc_3d[part])) - t_l)
        numpy.testing.assert_allclose(tuple(ours.raw_loc_3d[part]), pair_in_motor, atol=1e-4)
        numpy.testing.assert_allclose(
            numpy.subtract(tuple(ours.locations_3d[part]), tuple(ours.locations_3d[anchor])),
            numpy.subtract(tuple(theirs.locations_3d[part]), tuple(theirs.locations_3d[anchor])), atol=1e-4)


def test_a_part_needs_two_confident_views(rig):
    algorithm = _n_camera_algorithm(rig.truth, _THREE)
    X = _points_in_view(rig, len(_MODEL_PARTS))
    pixels = _pixels(rig.truth, X, _THREE)
    n = len(X)
    one_hidden = {"left": numpy.ones(n), "right": numpy.zeros(n), "camera4": numpy.ones(n)}
    response = algorithm.process_frames(*_frames(pixels, _THREE, one_hidden), pairs_3d_offsets=(),
                                        camera_names=_THREE)
    _check_frame(algorithm, response, X)
    two_hidden = {"left": numpy.ones(n), "right": numpy.zeros(n), "camera4": numpy.zeros(n)}
    response = algorithm.process_frames(*_frames(pixels, _THREE, two_hidden), pairs_3d_offsets=(),
                                        camera_names=_THREE)
    assert response.locations_3d == {}


def test_a_live_camera_missing_from_the_queue_is_left_out(rig):
    algorithm = _n_camera_algorithm(rig.truth, _THREE)
    X = _points_in_view(rig, len(_MODEL_PARTS))
    queue = ("camera4", "left")
    response = algorithm.process_frames(*_frames(_pixels(rig.truth, X, queue), queue), pairs_3d_offsets=(),
                                        camera_names=queue)
    _check_frame(algorithm, response, X)


def test_no_queue_names_no_n_camera_3d(rig):
    algorithm = _n_camera_algorithm(rig.truth, _THREE)
    X = _points_in_view(rig, len(_MODEL_PARTS))
    response = algorithm.process_frames(*_frames(_pixels(rig.truth, X, _THREE), _THREE), pairs_3d_offsets=())
    assert response.locations_3d == {}


def test_the_pair_path_binds_its_pair_by_name_wherever_the_queue_has_it(tmp_path):
    two = synthetic_rig(noise_px=0.0)
    folder = tmp_path / DEFAULT_3D_CALIB_DIR_NAME
    report = QualityReport(created="2026-10-20T12:00:00-06:00", verdict="pass", metrics=[], thresholds={}, notes=[])
    store.write_calibration(folder, fit=two.truth, presets=presets_from_base(_BASE), board=two.board,
                            report=report, capture={})
    preset = store.load_preset(folder, _BASE)
    pair = PoseAlgorithm(stereo_params=preset.stereo_params, frame_transform=preset.frame_transform,
                         cam_names=["left", "right"], cam_offsets=dict(_OFFSETS))
    pair.initialize(_MODEL_PARTS)
    X = _points_in_view(two, len(_MODEL_PARTS), ("left", "right"))
    pixels = _pixels(two.truth, X, ("left", "right"))
    straight = pair.process_frames(*_frames(pixels, ("left", "right")), pairs_3d_offsets=(),
                                   camera_names=("left", "right"))
    assert len(straight.locations_3d) == len(pair._measure_offset_parts)
    swapped = pair.process_frames(*_frames(pixels, ("right", "left")), pairs_3d_offsets=(),
                                  camera_names=("right", "left"))
    assert swapped.locations_3d == straight.locations_3d
    # The pair named by its slots' ids, as the app gives it, with another camera first in the queue.
    by_id = PoseAlgorithm(stereo_params=preset.stereo_params, frame_transform=preset.frame_transform,
                          cam_names=["left", "right"], cam_offsets=dict(_OFFSETS),
                          pair_queue_names=("camera3", "camera4"))
    by_id.initialize(_MODEL_PARTS)
    queue = ("camera2", "camera3", "camera4")
    frames = _frames({"camera2": pixels["left"], "camera3": pixels["left"], "camera4": pixels["right"]}, queue)
    assert by_id.process_frames(*frames, pairs_3d_offsets=(), camera_names=queue).locations_3d == straight.locations_3d
    missing = by_id.process_frames(*frames[:2], pairs_3d_offsets=(), camera_names=queue[:2])
    assert missing.locations_3d == {}


# --- the seen policy -----------------------------------------------------------------------

def _response(policy, seen, names=("left", "right", "camera4")):
    flags = [{SceneElement.Pellet: s, SceneElement.Nose: s} for s in seen]
    every = {SceneElement.Pellet: all(seen), SceneElement.Nose: all(seen)}
    return PoseResponse(parts_flags=tuple(flags + [every]), camera_names=names, seen_policy=policy)


@pytest.mark.parametrize("policy, seen, expected", [
    ("all", (True, True, True), True),
    ("all", (True, True, False), False),
    ("any", (False, False, True), True),
    ("any", (False, False, False), False),
    ("majority", (True, True, False), True),
    ("majority", (True, False, False), False),
    ("camera:camera4", (False, False, True), True),
    ("camera:left", (False, False, True), False),
    # A camera that is not live reads as "all".
    ("camera:stimCam", (True, True, False), False),
    ("camera:stimCam", (True, True, True), True),
])
def test_seen_policy(policy, seen, expected):
    response = _response(policy, seen)
    assert response.pellet_seen is expected
    assert response.mouse_seen is expected


def test_the_default_policy_is_todays_all_cameras_entry():
    response = PoseResponse(parts_flags=({SceneElement.Pellet: True}, {SceneElement.Pellet: True},
                                         {SceneElement.Pellet: False}))
    assert DEFAULT_SEEN_POLICY == "all" and response.pellet_seen is False


@pytest.mark.parametrize("value, expected, refused", [
    (None, "all", False), ("any", "any", False), (" majority ", "majority", False),
    ("camera: camera4", "camera:camera4", False), ("camera:", "all", True), ("last", "all", True), (3, "all", True),
])
def test_parse_seen_policy(value, expected, refused):
    policy, problem = parse_seen_policy(value)
    assert policy == expected and (problem is not None) is refused


def test_process_frames_carries_the_queue_names_and_policy(rig):
    algorithm = _n_camera_algorithm(rig.truth, _THREE, seen_policy="any")
    X = _points_in_view(rig, len(_MODEL_PARTS))
    response = algorithm.process_frames(*_frames(_pixels(rig.truth, X, _THREE), _THREE), pairs_3d_offsets=(),
                                        camera_names=_THREE)
    assert response.camera_names == _THREE and response.seen_policy == "any"
    assert response.round().seen_policy == "any"


def test_a_minimum_of_three_cameras_drops_parts_two_see(rig):
    algorithm = PoseAlgorithm(live_cameras=_live_cameras(rig.truth, _THREE),
                              frame_transform=oriented_transform(motor_to_inference_signs()),
                              cam_offsets=dict(_OFFSETS), min_views=3)
    algorithm.initialize(_MODEL_PARTS)
    X = _points_in_view(rig, len(_MODEL_PARTS))
    pixels = _pixels(rig.truth, X, _THREE)
    n = len(X)
    every = algorithm.process_frames(*_frames(pixels, _THREE), pairs_3d_offsets=(), camera_names=_THREE)
    _check_frame(algorithm, every, X)
    one_hidden = {"left": numpy.ones(n), "right": numpy.zeros(n), "camera4": numpy.ones(n)}
    response = algorithm.process_frames(*_frames(pixels, _THREE, one_hidden), pairs_3d_offsets=(),
                                        camera_names=_THREE)
    assert response.locations_3d == {}


@pytest.mark.parametrize("value, expected, refused", [
    (None, 2, False), (3, 3, False), (6, 6, False), (1, 2, True), (7, 2, True), (True, 2, True), ("3", 2, True)])
def test_parse_min_views(value, expected, refused):
    from reachaq.inference.triangulation import parse_min_views
    views, problem = parse_min_views(value)
    assert views == expected and (problem is not None) is refused



def test_a_part_the_model_lacks_is_missing_not_the_last_part(rig):
    # B4-10: a part the model lacks has index -1, so the last part's position was used.
    parts = [part for part in _MODEL_PARTS if part != "Star"]
    algorithm = PoseAlgorithm(
        live_cameras=_live_cameras(rig.truth, _THREE),
        frame_transform=oriented_transform(motor_to_inference_signs()),
        cam_offsets=dict(_OFFSETS),
    )
    algorithm.initialize(parts)
    X = _points_in_view(rig, len(parts))

    response = algorithm.process_frames(*_frames(_pixels(rig.truth, X, _THREE), _THREE),
                                        pairs_3d_offsets=(), camera_names=_THREE)

    assert SceneElement.Diamond in response.locations_3d
    assert SceneElement.Star not in response.locations_3d
