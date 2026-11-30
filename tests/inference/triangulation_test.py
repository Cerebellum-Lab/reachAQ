"""The shared triangulation module: the motor frame gives the oriented frame the pair path did, and the DLT."""

import cv2
import numpy as np
import pytest

from reachaq.inference.multires_calibration.products import (
    frame_transform,
    motor_to_inference_signs,
    preset_stereo_params,
)
from reachaq.inference.triangulation import is_motor_frame, oriented_transform, triangulate_dlt
from multires_products_test import PRESETS, RIGS, exact_raw, preset_id, preset_pixels, working_volume_points


@pytest.mark.parametrize("frame", RIGS)
@pytest.mark.parametrize("g", PRESETS, ids=preset_id)
def test_the_motor_frame_gives_the_pair_path_s_oriented_frame(g, frame):
    """Displacements oriented from motor-frame points equal the left-right pair path's: moving
    format-3 3D to the motor frame changes raw coordinates and offsets, never oriented ones."""
    fit = RIGS[frame].truth
    stereo = preset_stereo_params(fit, g)
    signs = motor_to_inference_signs()
    X = working_volume_points(RIGS[frame])
    raw_pair = exact_raw(stereo, preset_pixels(X, g, fit))
    pair = (raw_pair - raw_pair[0]) @ frame_transform(fit, stereo, signs)
    motor = (X - X[0]) @ oriented_transform(signs)
    np.testing.assert_allclose(motor, pair, atol=1e-6)
    np.testing.assert_allclose(motor, (X - X[0]) * np.array(signs), atol=1e-12)


@pytest.mark.parametrize("record, expected", [
    ({"x_off": 1.0, "y_off": 2.0, "z_off": 3.0, "frame": "motor"}, True),
    ({"x_off": 1.0, "y_off": 2.0, "z_off": 3.0}, False),
    ({"x_off": 1.0, "y_off": 2.0, "z_off": 3.0, "frame": "left-right"}, False),
    (None, False),
])
def test_is_motor_frame(record, expected):
    assert is_motor_frame(record) is expected


def test_dlt_of_two_views_equals_opencv():
    rng = np.random.default_rng(3)
    fit = RIGS["turned"].truth
    X = working_volume_points(RIGS["turned"])[:200]
    projections, normalised = [], []
    for name in ("left", "right"):
        m = fit.cameras[name]
        P = np.hstack([cv2.Rodrigues(m.rvec)[0], np.reshape(m.tvec, (3, 1))])
        x = (X @ P[:, :3].T + P[:, 3])
        x = x[:, :2] / x[:, 2:] + rng.normal(0, 1e-3, (len(X), 2))  # noisy, so the two need not agree by luck
        projections.append(P)
        normalised.append(x)
    ours = triangulate_dlt(np.stack(normalised)[:, :, None, :], np.stack(projections),
                           np.ones((2, len(X), 1), bool))[:, 0]
    h = cv2.triangulatePoints(projections[0], projections[1], normalised[0].T, normalised[1].T)
    np.testing.assert_allclose(ours, (h[:3] / h[3]).T, atol=1e-7)
