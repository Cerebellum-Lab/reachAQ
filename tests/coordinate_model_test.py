from reachaq.core import Offset3DTuple
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.core.pose_elements import SceneElement
from reachaq.inference import PoseResponse

from reachaq.app.model.coordinate_model import CoordinateModel


def _configuration():
    zero = Offset3DTuple.get_zero()
    return DiamondTriangleOffsetConfig(
        used_position=zero,
        measured_offset=zero,
        diamond_coord=zero,
        raw_diamond_coord=zero,
    )


def _response(location):
    return PoseResponse(
        locations_3d={SceneElement.Diamond: location},
        raw_loc_3d={SceneElement.Diamond: location},
    )


def test_valid_coordinate_clears_warning_state():
    model = CoordinateModel()
    model.warned_bad = True
    model.triggered_bad = True

    assert model.validate_pose(
        _response(Offset3DTuple.get_zero()),
        _configuration(),
        inference_started_perf=0.0,
        paused=False,
        perf_now=10.0,
    ) is None
    assert model.previous_valid_perf == 10.0
    assert model.warned_bad is False
    assert model.triggered_bad is False


def test_invalid_coordinate_reports_only_once_when_enabled():
    model = CoordinateModel()
    model.report_error = True
    bad = _response(Offset3DTuple(10.0, 0.0, 0.0))

    message = model.validate_pose(
        bad,
        _configuration(),
        inference_started_perf=0.0,
        paused=False,
        perf_now=10.0,
    )
    assert "Could not ensure valid diamond position" in message
    assert model.validate_pose(
        bad,
        _configuration(),
        inference_started_perf=0.0,
        paused=False,
        perf_now=11.0,
    ) is None


def test_a_non_finite_diamond_is_not_a_valid_one():
    # A NaN distance compares False against the limit and counted as valid (B5-26).
    model = CoordinateModel()
    nan = float("nan")

    model.validate_pose(
        _response(Offset3DTuple(nan, nan, nan)),
        _configuration(),
        inference_started_perf=0.0,
        paused=False,
        perf_now=10.0,
    )

    assert model.previous_valid_perf != 10.0


def test_a_first_bad_sample_after_warmup_does_not_trigger_at_once():
    # With no valid sample yet the invalid time counted from -inf, so the
    # first bad sample past the warm-up triggered (B5-26). It counts from the
    # start of inference instead.
    model = CoordinateModel()
    model.report_error = True
    bad = _response(Offset3DTuple(10.0, 0.0, 0.0))

    assert model.validate_pose(
        bad, _configuration(), inference_started_perf=0.0, paused=False, perf_now=4.0,
    ) is None
    assert "Could not ensure" in model.validate_pose(
        bad, _configuration(), inference_started_perf=0.0, paused=False, perf_now=5.5,
    )
