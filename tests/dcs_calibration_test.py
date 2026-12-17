"""Calibrate Coordinate System without the GUI: app/model/dcs_calibration.py.

The GUI's own path through it is covered by dcs_staleness_test (MainWindow's handler);
these cover the capture, the checks and run_dcs, the local API's whole job.
"""

import dataclasses
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest
import yaml

from reachaq.core import Offset3DTuple
from reachaq.core.event.api_event_kind import ApiEventKind
from reachaq.core.pose_elements import SceneElement
from reachaq.app.model import dcs_calibration
from reachaq.app.model.app_model_status import AppModelStatus
from reachaq.app.model.dcs_calibration import (
    DcsCapture,
    DcsFailure,
    DcsSamples,
    MarkerSource,
    dcs_run_refusal,
    evaluate_dcs,
    run_dcs,
)
from reachaq.inference.analysis.offline_3d import load_anipose_toml
from reachaq.inference.marker_locator import DIAMOND, TRIANGLE
from reachaq.inference.marker_triangulation import locate_markers
from reachaq.inference.triangulation import LiveCamera
from reachaq.app.model.dcs_state import DcsState
from dcs_staleness_test import dcs_path, stale  # noqa: F401 - fixtures


def _pose(offset=Offset3DTuple(4.0, -33.0, -8.0), diamond=Offset3DTuple(0.1, 0.2, 0.3),
          raw=Offset3DTuple(3.0, -19.0, 0.5)):
    return SimpleNamespace(
        get_parts_3d_offset=lambda a, b: offset if (a, b) == (SceneElement.Diamond, SceneElement.Triangle) else None,
        locations_3d={SceneElement.Diamond: diamond},
        raw_loc_3d={SceneElement.Diamond: raw},
    )


def _good_samples(raw=Offset3DTuple(3.0, -19.0, 0.5)) -> DcsSamples:
    return DcsSamples(
        positions=[Offset3DTuple(7.0, 4.5, 6.5)] * 10,
        offsets=[Offset3DTuple(4.0, -33.0, -8.0)] * 10,
        diamond_locs3d=[Offset3DTuple(0.1, 0.2, 0.3)] * 10,
        raw_diamond_3d=[raw] * 10,
    )


@pytest.fixture(autouse=True)
def arms_set(monkeypatch):
    """The servo step before a capture is dcs_arms_test's; here the arms are set at once."""
    arms = {"loadArm": 104.0, "coverArm": 105.0}
    monkeypatch.setattr(dcs_calibration, "set_delivery_arms", lambda *_args: dict(arms))
    return arms


def _start(capture):
    """Start, and wait until it measures (the arms are set on the capture's own thread)."""
    capture.start()
    capture._arms_thread.join(5)


@pytest.fixture
def running(app_model, monkeypatch):
    """Acquisition running, the only status DCS starts from (without starting any hardware)."""
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)


def test_the_capture_holds_delivery_and_status_and_gives_them_back(app_model, running):
    algo = app_model.behavior.algorithm
    algo.pellet_delivery_enabled = True
    before = app_model.status
    done = []
    capture = DcsCapture(app_model, duration=0.0, timeout=60, on_done=lambda: done.append(1))
    _start(capture)
    try:
        assert app_model.status is AppModelStatus.CALIBRATION_DCS
        assert algo.pellet_delivery_enabled is False
        capture._record(_pose())
        capture._record(_pose())  # after the duration: ignored, and done is not called again
    finally:
        samples = capture.stop()
        capture.restore_status()
    assert done == [1]
    assert len(samples.offsets) == 1 and len(samples.raw_diamond_3d) == 1
    assert algo.pellet_delivery_enabled is True
    assert app_model.status is before


def test_the_capture_ends_once_whether_by_timeout_or_duration(app_model, running):
    done = []
    capture = DcsCapture(app_model, duration=60, timeout=60, on_done=lambda: done.append(1))
    _start(capture)
    try:
        capture._finish()  # the timeout (the test fixtures disable the real timer)
        capture._finish()
    finally:
        capture.stop()
        capture.restore_status()
    assert done == [1]


def _jittered(n, *, jitter=0.5, ramp=0.0, offset=Offset3DTuple(4.0, -33.0, -8.0),
              raw=Offset3DTuple(3.0, -19.0, 0.5), positions=None, frames=0):
    """`n` frames of steady keypoint jitter (+-jitter mm, alternating, so the per-frame stdev
    is about `jitter`) around fixed values, with `ramp` mm of drift from first to last."""
    def at(base, i):
        delta = (jitter if i % 2 else -jitter) + ramp * i / max(n - 1, 1)
        return Offset3DTuple(base.x + delta, base.y - delta, base.z + delta)
    return DcsSamples(
        positions=positions or [Offset3DTuple(7.0, 4.5, 6.5)] * n,
        offsets=[at(offset, i) for i in range(n)],
        diamond_locs3d=[Offset3DTuple(0.1, 0.2, 0.3)] * n,
        raw_diamond_3d=[at(raw, i) for i in range(n)],
        frames=frames,
    )


@pytest.mark.parametrize("samples, reason", [
    (DcsSamples(), "MissingData"),
    # The stage moving: its reported position spreads.
    (_jittered(20, jitter=0.0, positions=[Offset3DTuple(0, 0, 0), Offset3DTuple(5, 0, 0)] * 10), "StageMoved"),
    # Jitter the average cannot beat in so few frames: standard error 0.5 / sqrt(20) = 0.11 mm.
    (_jittered(20), "NoisyData"),
    # Far beyond jitter: mis-detection.
    (_jittered(400, jitter=3.0), "NoisyData"),
    # A steady 1 mm walk across the capture.
    (_jittered(400, jitter=0.1, ramp=1.0), "Drift"),
    # Markers in 100 of 400 frames.
    (_jittered(100, frames=400), "LowDetection"),
])
def test_bad_data_fails_with_its_event(app_model, samples, reason):
    events = []
    with pytest.raises(DcsFailure) as raised:
        evaluate_dcs(app_model, samples, post_event=lambda kind, data=None: events.append((kind, data)))
    assert raised.value.reason == reason
    assert events == [(ApiEventKind.calibrationDcsFailed, dict(reason=reason))]


def test_good_data_posts_completed(app_model, stale):
    events = []
    measurement = evaluate_dcs(app_model, _good_samples(),
                               post_event=lambda kind, data=None: events.append(kind))
    assert events == [ApiEventKind.calibrationDcsCompleted]
    assert measurement.calibration_index is app_model.active_calibration_index


def test_a_run_is_refused_without_acquisition(app_model, stale):
    assert app_model.status is AppModelStatus.IDLE
    assert "acquisition running" in dcs_run_refusal(app_model)
    with pytest.raises(DcsFailure, match="acquisition running"):
        run_dcs(app_model)


def test_a_run_is_refused_without_an_active_calibration(app_model):
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    with pytest.raises(DcsFailure, match="needs an active 3D calibration"):
        run_dcs(app_model)


class _InstantCapture:
    """A capture that has its samples at once, for run_dcs."""

    def __init__(self, app_model, *, duration, timeout, on_done, samples):
        self._on_done = on_done
        self._samples = samples
        self.started = self.restored = False

    def start(self):
        self.started = True
        self._on_done()

    def stop(self):
        return self._samples

    def restore_status(self):
        self.restored = True


@pytest.fixture
def instant_capture(monkeypatch):
    captures = []

    def make(app_model, **kwargs):
        capture = _InstantCapture(app_model, samples=_good_samples(Offset3DTuple(2.0, -18.0, 0.25)), **kwargs)
        captures.append(capture)
        return capture

    monkeypatch.setattr(dcs_calibration, "DcsCapture", make)
    monkeypatch.setattr(dcs_calibration, "dcs_run_refusal", lambda app_model: None)
    return captures


def test_run_dcs_saves_applies_and_reports(app_model, stale, dcs_path, instant_capture):
    dcs_path.unlink()
    result = run_dcs(app_model, post_event=lambda *args: None)

    assert [c.restored for c in instant_capture] == [True]
    written = yaml.safe_load(dcs_path.read_text())
    assert written["calibration_id"] == app_model.active_calibration_index.id
    assert result["path"] == dcs_path.as_posix()
    assert result["calibrationId"] == app_model.active_calibration_index.id
    assert result["rawDiamondCoord"] == [2.0, -18.0, 0.25]
    assert result["dcsState"] == DcsState.VALID.value
    assert app_model.dcs_state is DcsState.VALID


def test_run_dcs_replaces_an_existing_file_only_when_told(app_model, stale, dcs_path, instant_capture):
    assert dcs_path.exists()
    with pytest.raises(DcsFailure, match="pass overwrite"):
        run_dcs(app_model, post_event=lambda *args: None)
    assert instant_capture == [], "refused before anything was captured"
    run_dcs(app_model, overwrite=True, post_event=lambda *args: None)
    assert app_model.dcs_state is DcsState.VALID


def test_run_dcs_saves_to_another_path(app_model, stale, dcs_path, instant_capture, tmp_path):
    other = tmp_path / "elsewhere.yaml"
    result = run_dcs(app_model, save_path=other, post_event=lambda *args: None)
    assert other.is_file() and result["path"] == other.as_posix()


def test_run_dcs_says_when_the_reload_fails(app_model, stale, dcs_path, instant_capture, monkeypatch):
    def reload_fails(_folder):
        raise OSError("stereo_params.pickle is missing")

    monkeypatch.setattr(app_model, "reload_calib", reload_fails)
    with pytest.raises(DcsFailure, match="could not be loaded: stereo_params.pickle is missing"):
        run_dcs(app_model, overwrite=True, post_event=lambda *args: None)
    assert dcs_path.exists()


def test_steady_jitter_averaged_over_enough_frames_passes(app_model, stale):
    # The rig's case: 0.5 mm per frame, which the old per-frame gate (0.2 mm) always refused.
    measurement = evaluate_dcs(app_model, _jittered(400, frames=420), post_event=lambda *a: None)
    stats = measurement.stats
    assert max(stats["offset"]["stdev"]) == pytest.approx(0.5, abs=0.01)
    assert max(stats["offset"]["standardError"]) < 0.03
    assert stats["detectionRate"]["offset"] == pytest.approx(400 / 420, abs=0.001)
    # The saved averages are the unrounded means.
    assert measurement.measured_offset == pytest.approx(Offset3DTuple(4.0, -33.0, -8.0), abs=1e-9)


def test_a_refusal_carries_the_numbers(app_model):
    with pytest.raises(DcsFailure) as raised:
        evaluate_dcs(app_model, _jittered(20), post_event=lambda *a: None)
    stats = raised.value.stats
    assert stats["offset"]["n"] == 20 and max(stats["offset"]["standardError"]) > 0.05
    assert "known only to" in str(raised.value) and "--duration" in str(raised.value)


def test_the_capture_counts_every_pose_frame(app_model, monkeypatch):
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    capture = DcsCapture(app_model, duration=60, timeout=60)
    _start(capture)
    try:
        capture._record(_pose())
        capture._record(SimpleNamespace(get_parts_3d_offset=lambda a, b: None, locations_3d={}, raw_loc_3d={}))
    finally:
        samples = capture.stop()
        capture.restore_status()
    assert samples.frames == 2 and len(samples.offsets) == 1


def test_run_dcs_reports_the_numbers(app_model, stale, dcs_path, instant_capture):
    result = run_dcs(app_model, overwrite=True, post_event=lambda *args: None)
    assert result["stats"]["offset"]["n"] == 10


def test_a_dry_run_saves_nothing_and_posts_nothing(app_model, stale, dcs_path, instant_capture, monkeypatch):
    before = dcs_path.read_bytes()
    monkeypatch.setattr(dcs_calibration, "save_dcs", pytest.fail)
    events = []
    result = run_dcs(app_model, dry_run=True, post_event=lambda *a: events.append(a))
    assert result["dryRun"] is True and result["stats"]["offset"]["n"] == 10
    assert result["rawDiamondCoord"] == [2.0, -18.0, 0.25]
    assert dcs_path.read_bytes() == before and events == []
    assert [c.restored for c in instant_capture] == [True]



# --- view agreement (reprojection) ------------------------------------------------------

def _camera(name, rotation_deg, translation):
    import cv2
    import numpy as np

    from reachaq.inference.triangulation import LiveCamera

    rotation, _ = cv2.Rodrigues(np.radians(np.asarray(rotation_deg, float)).reshape(3, 1))
    projection = np.hstack([rotation, np.asarray(translation, float).reshape(3, 1)])
    matrix = np.array([[900.0, 0, 320], [0, 900.0, 240], [0, 0, 1]])
    distortions = np.array([-0.1, 0.02, 0.0, 0.0, 0.0])
    return LiveCamera(name, matrix, distortions, projection)


CAMERAS_3 = (
    _camera("left", (0, 15, 0), (-20, 0, 300)),
    _camera("right", (0, -15, 0), (20, 0, 300)),
    _camera("camera4", (20, 0, 0), (0, -15, 280)),
)
MARKERS_3D = {"Diamond": (5.0, -3.0, 20.0), "Triangle": (8.0, 30.0, 12.0)}


def _seen(camera, point):
    import cv2
    import numpy as np

    rvec, _ = cv2.Rodrigues(camera.projection[:, :3])
    pixel, _ = cv2.projectPoints(np.asarray(point, float).reshape(1, 1, 3), rvec, camera.projection[:, 3],
                                 camera.matrix, camera.distortions)
    return tuple(float(v) for v in pixel.reshape(2))


def _views(n_frames=20, *, shift=None, cameras=CAMERAS_3, jitter=0.3):
    """Each camera sees each marker where it is, with +-jitter px; `shift` = (camera, marker, dx)
    moves one camera's detection off the marker, as a phantom does."""
    frames = []
    for i in range(n_frames):
        frame = {}
        for camera in cameras:
            frame[camera.name] = {}
            for marker, point in MARKERS_3D.items():
                x, y = _seen(camera, point)
                d = jitter if i % 2 else -jitter
                if shift and shift[0] == camera.name and shift[1] == marker:
                    x += shift[2]
                    y += shift[3] if len(shift) > 3 else 0.0
                frame[camera.name][marker] = (x + d, y - d)
        frames.append(frame)
    return frames


@pytest.mark.parametrize("cameras", [CAMERAS_3, CAMERAS_3[:2]], ids=["3 views", "left/right"])
def test_views_on_the_real_markers_agree(cameras):
    result = dcs_calibration.view_agreement(_views(cameras=cameras), cameras)
    assert result["available"] is True
    for marker, entry in result["markers"].items():
        assert entry["views"] == [c.name for c in cameras]
        assert max(entry["residualPx"].values()) < 0.5, (marker, entry)
        assert entry["point"] == pytest.approx(MARKERS_3D[marker], abs=0.5)


@pytest.mark.parametrize("cameras, shift", [
    (CAMERAS_3, ("camera4", "Diamond", 40.0)),
    # Across the epipolar line: two views can only see that component.
    (CAMERAS_3[:2], ("right", "Triangle", 0.0, 8.0)),
], ids=["3 views, 40 px off", "left/right, 8 px off the epipolar line"])
def test_a_phantom_detection_is_refused_as_view_disagreement(cameras, shift):
    stats = {"viewAgreement": dcs_calibration.view_agreement(_views(shift=shift, cameras=cameras), cameras),
             "position": {"stdev": [0, 0, 0]}}
    reason, message = dcs_calibration._stability_refusal(stats)
    assert reason == "ViewDisagreement" and shift[1] in message
    residuals = stats["viewAgreement"]["markers"][shift[1]]["residualPx"]
    assert max(residuals.values()) > dcs_calibration.DCS_MAX_REPROJECTION_PX


def test_a_marker_in_one_camera_only_cannot_be_checked_and_is_refused():
    frames = _views()
    for frame in frames:
        for name in ("right", "camera4"):
            frame[name].pop("Triangle")
    stats = {"viewAgreement": dcs_calibration.view_agreement(frames, CAMERAS_3)}
    reason, message = dcs_calibration._stability_refusal(stats)
    assert reason == "ViewDisagreement" and "fewer than 2 cameras" in message


def test_a_camera_that_saw_a_marker_in_too_few_frames_is_not_a_view():
    frames = _views()
    for frame in frames[2:]:
        frame["camera4"].pop("Diamond")
    entry = dcs_calibration.view_agreement(frames, CAMERAS_3)["markers"]["Diamond"]
    assert entry["views"] == ["left", "right"]


@pytest.mark.parametrize("points, cameras, reason", [
    (lambda: _views(), (), "no live 3D cameras"),
    (lambda: [{} for _ in range(5)], CAMERAS_3, "no per-camera 2D points"),
])
def test_without_cameras_or_points_the_check_says_it_did_not_run(points, cameras, reason):
    result = dcs_calibration.view_agreement(points(), cameras)
    assert result["available"] is False and reason in result["reason"]
    assert dcs_calibration._stability_refusal({"viewAgreement": result, "position": {"stdev": [0, 0, 0]},
                                               "offset": {"stdev": [0, 0, 0], "standardError": [0, 0, 0]},
                                               "rawDiamond": {"stdev": [0, 0, 0], "standardError": [0, 0, 0]}}) \
        == (None, None)


def test_the_capture_records_each_cameras_marker_points(app_model, monkeypatch):
    from reachaq.inference.pose_algorithm import PoseLocation

    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    capture = DcsCapture(app_model, duration=60, timeout=60)
    response = SimpleNamespace(
        get_parts_3d_offset=lambda a, b: Offset3DTuple(1, 2, 3),
        locations_3d={}, raw_loc_3d={},
        camera_names=("left", "right"),
        locations=[{"Diamond": PoseLocation(3, 10.0, 20.0), "Triangle": PoseLocation(4, 30.0, 40.0)},
                   {"Diamond": PoseLocation(3, -1, -1)}],
    )
    _start(capture)
    try:
        capture._record(response)
    finally:
        samples = capture.stop()
        capture.restore_status()
    assert samples.points_2d == [{"left": {"Diamond": (10.0, 20.0), "Triangle": (30.0, 40.0)}}]


def test_evaluate_refuses_a_capture_whose_views_disagree(app_model, stale):
    samples = _jittered(400)
    samples.points_2d = _views(400, shift=("camera4", "Diamond", 40.0))
    events = []
    with pytest.raises(DcsFailure) as raised:
        evaluate_dcs(app_model, samples, cameras=CAMERAS_3, post_event=lambda kind, data=None: events.append(data))
    assert raised.value.reason == "ViewDisagreement"
    assert events == [dict(reason="ViewDisagreement")]
    assert raised.value.stats["viewAgreement"]["markers"]["Diamond"]["residualPx"]["camera4"] > 3


def test_two_views_cannot_see_an_error_along_the_epipolar_line_and_a_third_can():
    # Left and right here are side by side, so an x shift runs along the epipolar line: it
    # moves the triangulated point and reprojects exactly. A third camera sees it.
    shift = ("right", "Triangle", 40.0)
    pair = dcs_calibration.view_agreement(_views(shift=shift, cameras=CAMERAS_3[:2]), CAMERAS_3[:2])
    assert max(pair["markers"]["Triangle"]["residualPx"].values()) < 1.0
    three = dcs_calibration.view_agreement(_views(shift=shift), CAMERAS_3)
    assert max(three["markers"]["Triangle"]["residualPx"].values()) > dcs_calibration.DCS_MAX_REPROJECTION_PX



def _stats_with(agreement):
    zero = {"stdev": [0, 0, 0], "standardError": [0, 0, 0]}
    return {"viewAgreement": agreement, "position": {"stdev": [0, 0, 0]}, "offset": zero, "rawDiamond": zero}


@pytest.mark.parametrize("cameras", [CAMERAS_3, CAMERAS_3[:2]], ids=["3 views", "left/right"])
def test_real_views_have_a_small_per_frame_residual(cameras):
    frames = dcs_calibration.view_agreement(_views(cameras=cameras), cameras)["frames"]
    assert frames["n"] == 20 and frames["medianPx"] < 0.5 and frames["overLimitShare"] == 0
    assert dcs_calibration._stability_refusal(_stats_with(
        dcs_calibration.view_agreement(_views(cameras=cameras), cameras))) == (None, None)


@pytest.mark.parametrize("residuals, refused", [
    ([0.4] * 90 + [6.0] * 10, False),   # a few frames off: they are misses, the median is fine
    ([2.5] * 100, True),                # the median above 2 px
    ([0.4] * 40 + [6.0] * 60, True),    # most frames off
])
def test_the_sources_own_per_frame_residuals_are_gated(residuals, refused):
    agreement = dcs_calibration.view_agreement([], (), reprojection_px=residuals)
    assert agreement["available"] is True and agreement["source"] == "source"
    assert agreement["frames"]["n"] == len(residuals)
    reason, _ = dcs_calibration._stability_refusal(_stats_with(agreement))
    assert (reason == "ViewDisagreement") is refused


def test_the_limits_agreed_with_the_marker_locator():
    assert dcs_calibration.DCS_MAX_REPROJECTION_PX == 2.0
    assert dcs_calibration.DCS_MAX_FRAME_REPROJECTION_PX == 5.0



def test_a_run_is_refused_without_live_inference(app_model, stale, monkeypatch):
    """The live-pose path (no marker source): without live inference it can only time out."""
    monkeypatch.setattr(dcs_calibration, "dcs_marker_source", lambda _app_model: None)
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(type(app_model), "acquisition_started", property(lambda self: True))
    monkeypatch.setattr(type(app_model.inference), "is_enabled", property(lambda self: False))
    assert "needs live inference on" in dcs_run_refusal(app_model)


def test_a_marker_source_run_is_not_refused_without_live_inference(app_model, stale, monkeypatch):
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(type(app_model), "acquisition_started", property(lambda self: True))
    monkeypatch.setattr(type(app_model.inference), "is_enabled", property(lambda self: False))
    monkeypatch.setattr(dcs_calibration, "dcs_marker_source", lambda _app_model: _marker_source(_real_frames()))
    assert dcs_run_refusal(app_model) is None


def test_a_capture_not_presented_by_a_send_is_refused(app_model):
    samples = _good_samples()
    samples.presented = False
    with pytest.raises(DcsFailure) as raised:
        evaluate_dcs(app_model, samples, post_event=lambda *a: None)
    assert raised.value.reason == "NotPresented"


def test_the_capture_records_whether_the_pellet_was_presented(app_model, monkeypatch):
    from reachaq.behavior.pellet import PelletState
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(dcs_calibration, "dcs_marker_source", lambda _app_model: None)
    machine = app_model.behavior.system_machine.pellet
    for state, presented in ((PelletState.monitoring, True), (PelletState.home, False)):
        monkeypatch.setattr(machine, "_state", state)
        capture = DcsCapture(app_model, duration=60, timeout=60)
        _start(capture)
        samples = capture.stop()
        capture.restore_status()
        assert samples.presented is presented


def test_missing_data_says_what_was_missing(app_model):
    samples = DcsSamples(offsets=[Offset3DTuple(1, 2, 3)], frames=90)
    with pytest.raises(DcsFailure, match=r"1 offsets, 0 diamond locations in 90 pose frames") as raised:
        evaluate_dcs(app_model, samples, post_event=lambda *a: None)
    assert raised.value.reason == "MissingData"
    assert raised.value.stats["counts"]["offsets"] == 1 and raised.value.stats["frames"] == 90


# --- the markers measured in the camera frames (format-3 calibrations) -------------------

_MARKER_DATA = Path(__file__).parent / "inference" / "data" / "markers_christielab10_20261202"


def _marker_source(frames_by_name, *, transform=np.diag([1.0, -1.0, -1.0]), offsets=(1.0, 2.0, 3.0)):
    """A MarkerSource over christielab10's live calibration, each camera serving `frames_by_name`."""
    _, toml_cameras = load_anipose_toml(_MARKER_DATA / "calibration_live.toml")
    cameras = tuple(LiveCamera(c.name, c.matrix, c.distortions, c.projection) for c in toml_cameras)
    frame_sources = tuple(SimpleNamespace(name=c.name, latest_frame=lambda name=c.name: frames_by_name.get(name))
                          for c in cameras)
    return MarkerSource(frame_sources, cameras, transform, np.asarray(offsets, float))


def _real_frames():
    return {name: cv2.imread(str(_MARKER_DATA / f"{name}_175us_000.png"), cv2.IMREAD_GRAYSCALE)
            for name in ("left", "right", "camera4")}


def _capture_markers(app_model, monkeypatch, source, *, duration=0.3):
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(dcs_calibration, "dcs_marker_source", lambda _app_model: source)
    done = threading.Event()
    capture = DcsCapture(app_model, duration=duration, timeout=60, on_done=done.set)
    _start(capture)
    try:
        assert done.wait(10), "the marker capture never finished"
    finally:
        samples = capture.stop()
        capture.restore_status()
    return samples


def test_the_markers_are_measured_in_the_frames_as_live_3d_would_give_them(app_model, monkeypatch):
    transform, offsets = np.diag([1.0, -1.0, -1.0]), np.array([1.0, 2.0, 3.0])
    frames = _real_frames()
    samples = _capture_markers(app_model, monkeypatch, _marker_source(frames, transform=transform, offsets=offsets))
    fixes = locate_markers(frames, _marker_source(frames).cameras)
    diamond, triangle = fixes[DIAMOND].point, fixes[TRIANGLE].point
    # One frame set: the fake cameras hand over the same frames every time.
    assert samples.source == dcs_calibration.SOURCE_MARKERS and samples.frames == 1
    assert np.allclose(samples.raw_diamond_3d[0], diamond)
    assert np.allclose(samples.diamond_locs3d[0], (diamond - offsets) @ transform)
    assert np.allclose(samples.offsets[0], (triangle - diamond) @ transform)
    assert samples.positions == [app_model.hardware.last_position]
    # One source for the gate: the pixels, from which it computes the same residual the locator had.
    assert samples.reprojection_px == []
    residual = dcs_calibration.frame_reprojection(samples.points_2d[0], _marker_source(frames).cameras)
    assert residual == pytest.approx(max(fixes[DIAMOND].residual_px, fixes[TRIANGLE].residual_px), abs=1e-3)
    assert residual < 1.0
    assert samples.points_2d == [{
        name: {marker: pytest.approx(fixes[marker].pixels[fixes[marker].views.index(name)])
               for marker in (DIAMOND, TRIANGLE)}
        for name in ("left", "right", "camera4")}]


def test_each_new_frame_set_is_measured_once(app_model, monkeypatch):
    frames = _real_frames()
    source = _marker_source(frames)
    swaps = iter(range(2))

    def fresh_left():  # a new frame object for the first two polls, then the same one
        try:
            next(swaps)
            frames["left"] = frames["left"].copy()
        except StopIteration:
            pass
        return frames["left"]

    source.frame_sources[0].latest_frame = fresh_left
    samples = _capture_markers(app_model, monkeypatch, source)
    assert samples.frames == 2 and len(samples.offsets) == 2


def test_a_disabled_camera_is_left_out_of_the_marker_source():
    source = _marker_source({})
    model = SimpleNamespace(
        _pose_algorithm=SimpleNamespace(live_cameras=source.cameras, frame_transform=np.eye(3), cam_offsets=None),
        cameras=[SimpleNamespace(name=c.name, is_enabled=c.name != "camera4") for c in source.cameras])
    chosen = dcs_calibration.dcs_marker_source(model)
    assert [c.name for c in chosen.cameras] == ["left", "right"] and chosen.problem is None
    model.cameras[1].is_enabled = False
    chosen = dcs_calibration.dcs_marker_source(model)
    assert [c.name for c in chosen.cameras] == ["left"]
    assert "two enabled, calibrated cameras" in chosen.problem and "camera4" in chosen.problem


def test_too_few_enabled_cameras_end_the_capture_with_the_reason(app_model, monkeypatch):
    source = dataclasses.replace(_marker_source(_real_frames()), problem="the markers need two enabled cameras")
    samples = _capture_markers(app_model, monkeypatch, source, duration=60)
    assert samples.failure == ("CameraUnavailable", "the markers need two enabled cameras")
    with pytest.raises(DcsFailure) as raised:
        evaluate_dcs(app_model, samples, post_event=lambda *a: None)
    assert raised.value.reason == "CameraUnavailable"


def test_a_camera_that_never_hands_over_a_frame_is_named(app_model, monkeypatch):
    frames = _real_frames()
    frames["camera4"] = None
    samples = _capture_markers(app_model, monkeypatch, _marker_source(frames))
    assert samples.failure[0] == "CameraUnavailable" and "camera4" in samples.failure[1]


def test_a_failure_while_measuring_ends_the_capture(app_model, monkeypatch):
    source = _marker_source(_real_frames())

    def broken():
        raise RuntimeError("camera gone")

    source.frame_sources[0].latest_frame = broken
    samples = _capture_markers(app_model, monkeypatch, source, duration=60)
    assert samples.failure[0] == "CaptureFailed" and "camera gone" in samples.failure[1]


def test_a_camera_without_a_frame_measures_nothing(app_model, monkeypatch):
    frames = _real_frames()
    frames["camera4"] = None
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(dcs_calibration, "dcs_marker_source", lambda _app_model: _marker_source(frames))
    capture = DcsCapture(app_model, duration=60, timeout=60)
    _start(capture)
    try:
        time.sleep(0.2)
    finally:
        samples = capture.stop()
        capture.restore_status()
    assert samples.source == dcs_calibration.SOURCE_MARKERS and samples.frames == 0


def test_without_per_camera_live_3d_the_capture_reads_live_pose(app_model, monkeypatch):
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(dcs_calibration, "dcs_marker_source", lambda _app_model: None)
    capture = DcsCapture(app_model, duration=60, timeout=60)
    _start(capture)
    try:
        capture._record(_pose())
    finally:
        samples = capture.stop()
        capture.restore_status()
    assert samples.source == dcs_calibration.SOURCE_POSE and len(samples.offsets) == 1


def test_a_legacy_calibration_has_no_marker_source_and_reads_live_pose(app_model):
    """The fixture's calibration is a legacy left/right pair: no per-camera projections."""
    assert dcs_calibration.live_dcs_cameras(app_model) == ()
    assert dcs_calibration.dcs_marker_source(app_model) is None
