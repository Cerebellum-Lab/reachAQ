"""The shared triangulation module: the reference frame is today's live frame exactly, and the DLT."""

import cv2
import numpy as np
import pytest

from reachaq.inference.multires_calibration.products import (
    frame_transform,
    motor_to_inference_signs,
    preset_stereo_params,
)
from reachaq.inference.triangulation import (
    MOTOR_FRAME,
    oriented_transform,
    reference_frame,
    triangulate_dlt,
)
from multires_products_test import PRESETS, RIGS, exact_raw, preset_id, preset_pixels, working_volume_points
from multires_synthetic import synthetic_rig


def _poses(fit):
    return {name: (m.rvec, m.tvec) for name, m in fit.cameras.items()}


@pytest.mark.parametrize("frame", RIGS)
@pytest.mark.parametrize("g", PRESETS, ids=preset_id)
def test_left_right_reference_frame_is_the_live_pair_frame(g, frame):
    """raw from the motor point equals the left-right pair's own triangulation, and M equals frame_transform."""
    fit = RIGS[frame].truth
    stereo = preset_stereo_params(fit, g)
    ref = reference_frame(_poses(fit))
    assert ref.name == "left-right"
    signs = motor_to_inference_signs()
    np.testing.assert_allclose(oriented_transform(ref, signs), frame_transform(fit, stereo, signs), atol=1e-12)
    X = working_volume_points(RIGS[frame])
    np.testing.assert_allclose(ref.from_motor(X), exact_raw(stereo, preset_pixels(X, g, fit)), atol=1e-6)


@pytest.mark.parametrize("frame", RIGS)
def test_oriented_is_signed_motor_displacement_in_any_frame(frame):
    fit = RIGS[frame].truth
    X = working_volume_points(RIGS[frame])
    signs = motor_to_inference_signs()
    for ref in (reference_frame(_poses(fit)), MOTOR_FRAME):
        offsets = ref.from_motor(X[0])
        oriented = (ref.from_motor(X) - offsets) @ oriented_transform(ref, signs)
        np.testing.assert_allclose(oriented, (X - X[0]) * np.array(signs), atol=1e-9)
        np.testing.assert_allclose(ref.to_motor(ref.from_motor(X)), X, atol=1e-9)


def test_without_left_and_right_the_frame_is_the_motor_frame():
    fit = synthetic_rig(cameras=("left", "camera4", "camera5"), noise_px=0.0).truth
    assert reference_frame(_poses(fit)) is MOTOR_FRAME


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
