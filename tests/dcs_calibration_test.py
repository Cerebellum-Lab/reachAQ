"""Calibrate Coordinate System without the GUI: app/model/dcs_calibration.py.

The GUI's own path through it is covered by dcs_staleness_test (MainWindow's handler);
these cover the capture, the checks and run_dcs, the local API's whole job.
"""

from types import SimpleNamespace
from unittest import mock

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
    dcs_run_refusal,
    evaluate_dcs,
    run_dcs,
)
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
    capture.start()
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
    capture.start()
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
    capture.start()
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
