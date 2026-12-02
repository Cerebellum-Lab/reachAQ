"""Calibrate Coordinate System (DCS): capture, evaluate and save, without any dialog.

The GUI (Tools → Calibrate Coordinate System) and the local API (``reachaq-ctl calib dcs``)
both run it from here. The GUI keeps its questions (overwrite? where to?) and messages and
passes the answers in; ``run_dcs`` is the whole job with the answers given up front.

A run captures the diamond-to-triangle offset, the stage position and the diamond's 3D
location from live pose for ``duration`` seconds (the timeout ends it early when too few
offsets come), averages them, refuses noisy data, and saves the averaged configuration
beside the active 3D calibration, which is then reloaded so the DCS applies at once.
"""

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from reachaq.core import EventManager, Offset3DTuple, calculate_std_dev_manual
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.core.event.api_event_kind import ApiEventKind
from reachaq.core.logging import get_verbose_logger
from reachaq.core.multiproc import make_daemon_timer
from reachaq.core.pose_elements import SceneElement
from reachaq.inference.analysis.prepare_jetson_data import make_cam_offsets_dict
from reachaq.inference.triangulation import FRAME_KEY, MOTOR_FRAME_MARKER
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
from reachaq.app.model.dcs_state import stage_scale_of

logger = get_verbose_logger(__name__)

DEFAULT_DCS_DURATION = 3  # seconds of data captured
DEFAULT_DCS_TIMEOUT = 30  # ends a capture that gets too few offsets
DCS_MIN_OFFSETS = 3
DCS_MIN_DIAMOND_LOCATIONS = 10

# The gate. Keypoint jitter is steady and unbiased: a still stage on christielab10 (1501
# frames, 2026-12-02) gave 1-3.6 px in the 256 px model input, 0.2-0.7 mm per frame in 3D,
# with no outliers, while the mean was good to about 0.03 mm. So what is saved, the average,
# is judged by its standard error (per-frame stdev / sqrt(n)), not by the per-frame spread;
# a longer --duration brings it down. The other checks catch what averaging cannot fix.
#: Largest standard error (mm, per axis) of each saved average: the offset and the raw diamond.
DCS_MAX_STANDARD_ERROR = 0.05
#: Per-frame spread above this (mm, per axis) is mis-detection, not jitter.
DCS_MAX_FRAME_STDEV = 2.0
#: The stage must stand still: the reported motor position may not spread more than this (mm).
DCS_MAX_STAGE_STDEV = 0.05
#: A shift between the capture's first and second half (mm, per axis) larger than this, and
#: than 3 times its own standard error, is drift (the stage, the board or a camera moving).
DCS_MAX_DRIFT = 0.2
#: The markers must be seen in at least this share of the capture's pose frames.
DCS_MIN_DETECTION_RATE = 0.5
#: Before 2026-12-02 every per-frame stdev had to stay under this; kept for the view's name.
DCS_NOISY_DISTANCE = 0.2

PostEvent = Callable[..., Any]


class DcsFailure(Exception):
    """The run measured nothing usable, or could not save it. `reason` is the
    calibrationDcsFailed event's reason, None when no event is posted for it; `stats` are the
    capture's numbers when it was measured (dcs_statistics)."""

    def __init__(self, message: str, reason: Optional[str] = None, stats: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.reason = reason
        self.stats = stats


@dataclass
class DcsSamples:
    positions: List[Offset3DTuple] = field(default_factory=list)  # motor coordinate system
    offsets: List[Offset3DTuple] = field(default_factory=list)  # diamond-to-triangle, inference coordinates
    diamond_locs3d: List[Offset3DTuple] = field(default_factory=list)
    raw_diamond_3d: List[Offset3DTuple] = field(default_factory=list)
    #: Pose frames seen during the capture, markers or not; 0 when not counted.
    frames: int = 0


@dataclass(frozen=True)
class DcsMeasurement:
    """What a good run measured, and the calibration it was measured in."""
    used_position: Offset3DTuple
    measured_offset: Offset3DTuple
    raw_diamond_coord: Offset3DTuple
    stage_scale: Offset3DTuple
    calibration_index: Any  # CalibrationIndex or None (legacy)
    #: The capture's numbers (dcs_statistics).
    stats: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class DcsSaved:
    path: Path
    config: DiamondTriangleOffsetConfig
    camera_offsets_path: Path
    #: Why the calibration did not reload after the save; the DCS is then applied on the next start.
    load_error: Optional[str] = None


def _default_post_event(_app_model) -> PostEvent:
    # The same manager the GUI posts its calibration events to.
    return EventManager.default().post_event_content


def dcs_run_refusal(app_model) -> Optional[str]:
    """Why a DCS run cannot start now, or None. The GUI's rule for enabling the action
    (ui_availability: a Ready session, acquisition running, a fully valid DCS loaded so a
    stale one can be redone), plus AppModel.dcs_refusal."""
    refusal = app_model.dcs_refusal()
    if refusal is not None:
        return refusal
    if app_model.session_recording_status is not SessionRecordingStatus.READY:
        return f"Calibrate Coordinate System is not possible while a session is {app_model.session_recording_status.value}"
    if app_model.status is not AppModelStatus.RUNNING or not app_model.acquisition_started:
        return "Calibrate Coordinate System needs acquisition running (capture start)"
    cfg = app_model.behavior.algorithm.loaded_diamond_triangle_config
    if cfg is None or not cfg.fully_valid:
        return "Calibrate Coordinate System needs a valid DCS configuration loaded"
    return None


class DcsCapture:
    """Collects DCS samples from live pose until `duration` has passed (`on_done` is called
    once, on the inference thread) or the timeout fires (`on_done` from the timer thread).

    start() sets the app to CALIBRATION_DCS and holds pellet delivery off; stop() gives
    delivery back and returns the samples; restore_status() gives the app its status back,
    which the caller does after evaluating and saving, as the GUI always did."""

    def __init__(self, app_model, *, duration: float = DEFAULT_DCS_DURATION,
                 timeout: float = DEFAULT_DCS_TIMEOUT, on_done: Callable[[], None] = lambda: None):
        self._app_model = app_model
        self._duration = duration
        self._timeout = timeout
        self._on_done = on_done
        self.samples = DcsSamples()
        self._recording = False
        self._start_perf_c = 0.0
        self._timer = None
        self._prev_status = None
        self._prev_delivery = None
        self._done_lock = threading.Lock()
        self._done = False

    def start(self) -> None:
        app_model = self._app_model
        logger.notice("Starting diamond-triangle calibration .. duration=%.1f second(s)", self._duration)
        self._prev_status, app_model.status = app_model.status, AppModelStatus.CALIBRATION_DCS
        algo = app_model.behavior.algorithm
        self._prev_delivery = algo.pellet_delivery_enabled
        algo.pellet_delivery_enabled = False
        self._recording = True
        self._start_perf_c = time.perf_counter()
        app_model.inference.pose_response_ready += self._record
        self._timer = make_daemon_timer(self._timeout, self._finish)
        self._timer.start()

    def _finish(self) -> None:
        with self._done_lock:
            if self._done:
                return
            self._done = True
        self._on_done()

    def _record(self, pose_response) -> None:
        if not self._recording:
            return
        samples = self.samples
        samples.frames += 1
        if len(samples.offsets) > 2 and self._timer is not None:
            self._timer.cancel()
        new_offset = pose_response.get_parts_3d_offset(SceneElement.Diamond, SceneElement.Triangle)
        if new_offset is not None:
            samples.offsets.append(new_offset)
            samples.positions.append(self._app_model.hardware.last_position)
        dia_loc3d = pose_response.locations_3d.get(SceneElement.Diamond)
        raw_dia_3d = pose_response.raw_loc_3d.get(SceneElement.Diamond)
        if dia_loc3d is not None:
            samples.diamond_locs3d.append(dia_loc3d)
        if raw_dia_3d is not None:
            samples.raw_diamond_3d.append(raw_dia_3d)
        if time.perf_counter() - self._start_perf_c > self._duration:
            self._recording = False
            self._finish()

    def cancel(self) -> None:
        """Stop collecting and cancel the timeout, so on_done is not called from here on (the
        window closing). stop() still gives the samples and delivery back."""
        self._recording = False
        with self._done_lock:
            self._done = True
        if self._timer is not None:
            self._timer.cancel()

    def stop(self) -> DcsSamples:
        logger.notice("finished diamond-triangle calibration")
        self._recording = False
        if self._timer is not None:
            self._timer.cancel()
        app_model = self._app_model
        app_model.inference.pose_response_ready -= self._record
        app_model.behavior.algorithm.pellet_delivery_enabled = self._prev_delivery
        return self.samples

    def restore_status(self) -> None:
        if self._prev_status is not None:
            self._app_model.status = self._prev_status


def _axes(value) -> List[float]:
    return [round(float(v), 4) for v in value]


def _series(values: List[Offset3DTuple]) -> Dict[str, Any]:
    """Mean, per-frame stdev, standard error of the mean and first-to-second-half drift of
    `values`, per axis. The drift's own standard error says whether it is more than jitter."""
    n = len(values)
    mean, stdev = calculate_std_dev_manual(values)
    result = {"n": n, "mean": _axes(mean), "stdev": _axes(stdev),
              "standardError": _axes(Offset3DTuple(*(s / math.sqrt(n) for s in stdev)))}
    if n >= 4:
        first, second = values[:n // 2], values[n // 2:]
        (m1, s1), (m2, s2) = calculate_std_dev_manual(first), calculate_std_dev_manual(second)
        result["drift"] = _axes(Offset3DTuple(*(b - a for a, b in zip(m1, m2))))
        result["driftStandardError"] = _axes(Offset3DTuple(*(
            math.sqrt(a * a / len(first) + b * b / len(second)) for a, b in zip(s1, s2))))
    return result


def dcs_statistics(samples: DcsSamples) -> Dict[str, Any]:
    """The capture's numbers, as the refusal or the result reports them (mm)."""
    stats: Dict[str, Any] = {
        "frames": samples.frames,
        "position": _series(samples.positions),
        "offset": _series(samples.offsets),
        "rawDiamond": _series(samples.raw_diamond_3d),
    }
    if samples.frames:
        stats["detectionRate"] = {
            "offset": round(len(samples.offsets) / samples.frames, 3),
            "rawDiamond": round(len(samples.raw_diamond_3d) / samples.frames, 3),
        }
    return stats


def _stability_refusal(stats: Dict[str, Any]):
    """(reason, message) for the first check `stats` fails, or (None, None).

    The markers must be seen, the stage must stand still, no frame may be far off (a
    mis-detection, not jitter), nothing may drift across the capture, and each saved average
    must be known to DCS_MAX_STANDARD_ERROR."""
    rates = stats.get("detectionRate") or {}
    low = {name: rate for name, rate in rates.items() if rate < DCS_MIN_DETECTION_RATE}
    if low:
        return "LowDetection", (
            f"the markers were seen in too few frames ({low}, at least {DCS_MIN_DETECTION_RATE} needed); "
            "make sure the pellet is presented and the triangle is visible in both cameras")
    moved = max(stats["position"]["stdev"])
    if moved > DCS_MAX_STAGE_STDEV:
        return "StageMoved", (
            f"the stage moved during the capture (position stdev {moved:.3f} mm, at most "
            f"{DCS_MAX_STAGE_STDEV} mm); wait for it to stop and retry")
    saved = ("offset", "rawDiamond")
    spread = max(max(stats[key]["stdev"]) for key in saved)
    if spread > DCS_MAX_FRAME_STDEV:
        return "NoisyData", (
            f"the frames spread {spread:.3f} mm, more than jitter (at most {DCS_MAX_FRAME_STDEV} mm): "
            "a marker is being mis-detected; check the views and retry")
    for key in saved:
        series = stats[key]
        for drift, error in zip(series.get("drift", ()), series.get("driftStandardError", ())):
            if abs(drift) > DCS_MAX_DRIFT and abs(drift) > 3 * error:
                return "Drift", (
                    f"the {key} drifted {drift:.3f} mm across the capture (at most {DCS_MAX_DRIFT} mm): "
                    "the stage, the board or a camera moved; retry once it is still")
    error = max(max(stats[key]["standardError"]) for key in saved)
    if error > DCS_MAX_STANDARD_ERROR:
        return "NoisyData", (
            f"the averages are known only to {error:.3f} mm (at most {DCS_MAX_STANDARD_ERROR} mm); "
            "retry with a longer capture (--duration)")
    return None, None


def evaluate_dcs(app_model, samples: DcsSamples, *, post_event: Optional[PostEvent] = None) -> DcsMeasurement:
    """Average the samples and check them. Raises DcsFailure (after posting calibrationDcsFailed)
    when there is too little data, it is noisy, there is no active calibration or its stage
    scale is unusable; posts calibrationDcsCompleted when they are good."""
    post_event = post_event or _default_post_event(app_model)
    stats: Optional[Dict[str, Any]] = None

    def fail(reason: str, message: str):
        post_event(ApiEventKind.calibrationDcsFailed, dict(reason=reason))
        # Warning, not info: the numbers are what the operator needs to see a refusal is right.
        logger.error("%s", message)
        if stats is not None:
            logger.warning("coordinate-system capture: %s", stats)
        raise DcsFailure(message, reason, stats)

    if (len(samples.offsets) < DCS_MIN_OFFSETS or len(samples.diamond_locs3d) < DCS_MIN_DIAMOND_LOCATIONS
            or len(samples.raw_diamond_3d) < 2):
        fail("MissingData",
             "Coordinate-system calibration failed: insufficient data. Send the pellet so the "
             "triangle is visible in both cameras, then retry calibration.")
    stats = dcs_statistics(samples)
    logger.info("coordinate-system capture: %s", stats)
    # Unrounded: the report's figures are rounded for reading.
    avg_pos = calculate_std_dev_manual(samples.positions)[0]
    avg_offset = calculate_std_dev_manual(samples.offsets)[0]
    avg_rawdia_loc3 = calculate_std_dev_manual(samples.raw_diamond_3d)[0]
    reason, message = _stability_refusal(stats)
    if reason is not None:
        fail(reason, f"Coordinate-system calibration failed: {message}")
    # The offsets are kept with the active calibration; without one (it went while DCS
    # ran) nothing is written: a stand-in folder would be a legacy calibration that is not there.
    refusal = app_model.dcs_refusal()
    if refusal is not None:
        fail("NoActiveCalibration", refusal)
    # The scale is decided here, before anything says it succeeded, and recorded with the
    # id of this same calibration.
    checked_index = app_model.active_calibration_index
    try:
        stage_scale = stage_scale_of(checked_index, app_model.stage_scale_settings)
    except ValueError as error:
        fail("StageScale", f"Coordinate-system calibration failed: {error}")
    post_event(ApiEventKind.calibrationDcsCompleted)
    return DcsMeasurement(
        used_position=avg_pos,
        measured_offset=avg_offset,
        raw_diamond_coord=avg_rawdia_loc3,
        stage_scale=Offset3DTuple(*stage_scale),
        calibration_index=checked_index,
        stats=stats,
    )


def default_dcs_path(app_model) -> Path:
    return app_model.behavior.algorithm.diamond_triangle_offset_config_path.expanduser()


def save_dcs(app_model, measurement: DcsMeasurement, save_path: Path) -> DcsSaved:
    """Write the configuration to `save_path` and the camera offsets beside the active
    calibration, reload that calibration and apply the DCS. Raises DcsFailure, writing
    nothing, when the active calibration changed since `measurement` was checked. A reload
    that fails leaves the files written and is returned as `load_error`; the DCS is then
    not applied (it loads with the calibration on the next start)."""
    save_path = Path(save_path)
    # The calibration this was measured in, and its folder: the offsets are written beside it
    # and that folder is reloaded, so the DCS fits it at once. A later 3D calibration has
    # another id, which makes this DCS stale; a legacy calibration has no id to record.
    calibration_index = app_model.active_calibration_index
    calib_dir = app_model.active_calibration_dir
    if calibration_index is not measurement.calibration_index:
        message = ("The active 3D calibration changed while the coordinate system was being saved; "
                   "nothing was saved. Redo it.")
        logger.error("%s", message)
        raise DcsFailure(message)
    motor_frame = calibration_index is not None and calibration_index.format >= 3
    new_cfg = DiamondTriangleOffsetConfig(
        used_position=measurement.used_position,
        measured_offset=measurement.measured_offset,
        # once fully calibrated twice, what we get from triangulate+reorient_and_center is
        # fully centered on diamond, which is ~0/0/0; so this allows to not have to calibrate twice.
        diamond_coord=Offset3DTuple(0, 0, 0),
        raw_diamond_coord=measurement.raw_diamond_coord,
        version=DiamondTriangleOffsetConfig.current_config_version,
        calibration_id=None if calibration_index is None else calibration_index.id,
        # DCS is in true mm, the motor in commanded mm: the calibration's measured stage scale converts.
        stage_scale=measurement.stage_scale,
        # A format-3 calibration's raw 3D is in the motor frame.
        frame=MOTOR_FRAME_MARKER if motor_frame else None,
    )
    logger.success("Saving new config %s to %s", new_cfg, save_path.as_posix())
    new_cfg.to_file(save_path)
    cam_offsets = make_cam_offsets_dict()
    cam_off = measurement.raw_diamond_coord
    cam_offsets.update(x_off=cam_off.x, y_off=cam_off.y, z_off=cam_off.z)
    if motor_frame:
        cam_offsets[FRAME_KEY] = MOTOR_FRAME_MARKER
    # Beside a library entry, never inside it: an entry is not written to once in place.
    # Each run is a new file there; the newest is the one live and offline 3D read.
    cam_offsets_path = app_model.write_camera_offsets(calib_dir, cam_offsets)
    logger.info("Wrote new camera-offsets %s to file %s", cam_offsets, cam_offsets_path)
    try:
        app_model.reload_calib(calib_dir)
    except Exception as err:
        # As after an install: reload_calib has turned live 3D off, and the saved coordinate
        # system is loaded with the calibration on the next start.
        logger.exception("coordinate system saved, but calibration %s could not be loaded", calib_dir)
        return DcsSaved(save_path, new_cfg, cam_offsets_path, load_error=str(err) or type(err).__name__)
    app_model.behavior.algorithm.diamond_triangle_config = new_cfg
    # Measured against the active calibration, so a stale DCS is valid again and its consumers
    # get it back, before the animal's position is converted below.
    app_model.refresh_dcs_state()
    animal = app_model.selected_animal
    # to ensure animal will get its x/y/z in DCS
    app_model.selected_animal = None
    app_model.selected_animal = animal
    return DcsSaved(save_path, new_cfg, cam_offsets_path)


def run_dcs(app_model, *, duration: float = DEFAULT_DCS_DURATION, timeout: float = DEFAULT_DCS_TIMEOUT,
            save_path: Optional[Path] = None, overwrite: bool = False, dry_run: bool = False,
            post_event: Optional[PostEvent] = None) -> Dict[str, Any]:
    """The whole DCS run, blocking, for the local API: refuse, capture, evaluate, save.

    `save_path` defaults to the configured DCS file. An existing file is replaced only with
    `overwrite` (the GUI asks). Returns what was saved; raises DcsFailure with the reason.

    With `dry_run` it captures and evaluates only: nothing is written, nothing reloads, no
    calibrationDcs event is posted, and the result is the measurement and its numbers."""
    refusal = dcs_run_refusal(app_model)
    if refusal is not None:
        raise DcsFailure(refusal)
    path = Path(save_path).expanduser() if save_path is not None else default_dcs_path(app_model)
    if path.exists() and not overwrite and not dry_run:
        raise DcsFailure(f"{path.as_posix()} exists; pass overwrite to replace it")
    if dry_run:
        post_event = lambda *args, **kwargs: None  # noqa: E731 - a dry run is no calibration
    done = threading.Event()
    capture = DcsCapture(app_model, duration=duration, timeout=timeout, on_done=done.set)
    capture.start()
    try:
        # The capture ends itself (duration, or the timeout); the margin covers a stalled timer.
        done.wait(timeout + duration + 5)
        samples = capture.stop()
        measurement = evaluate_dcs(app_model, samples, post_event=post_event)
        saved = None if dry_run else save_dcs(app_model, measurement, path)
    finally:
        capture.restore_status()
    if saved is None:
        return {
            "dryRun": True,
            "calibrationId": None if measurement.calibration_index is None else measurement.calibration_index.id,
            "usedPosition": list(measurement.used_position),
            "measuredOffset": list(measurement.measured_offset),
            "rawDiamondCoord": list(measurement.raw_diamond_coord),
            "stageScale": list(measurement.stage_scale),
            "samples": {"offsets": len(samples.offsets), "diamondLocations": len(samples.diamond_locs3d)},
            "stats": measurement.stats,
            "dcsState": app_model.dcs_state.value,
        }
    if saved.load_error is not None:
        raise DcsFailure(
            f"Coordinate system saved to {saved.path.as_posix()}, but the 3D calibration could not be "
            f"loaded: {saved.load_error}. Restart the app.")
    cfg = saved.config
    return {
        "path": saved.path.as_posix(),
        "cameraOffsetsPath": saved.camera_offsets_path.as_posix(),
        "calibrationId": cfg.calibration_id,
        "usedPosition": list(cfg.used_position),
        "measuredOffset": list(cfg.measured_offset),
        "rawDiamondCoord": list(cfg.raw_diamond_coord),
        "stageScale": list(cfg.stage_scale),
        "samples": {"offsets": len(samples.offsets), "diamondLocations": len(samples.diamond_locs3d)},
        "stats": measurement.stats,
        "dcsState": app_model.dcs_state.value,
    }
