"""Calibrate Coordinate System (DCS): capture, evaluate and save, without any dialog.

The GUI (Tools → Calibrate Coordinate System) and the local API (``reachaq-ctl calib dcs``)
both run it from here. The GUI keeps its questions (overwrite? where to?) and messages and
passes the answers in; ``run_dcs`` is the whole job with the answers given up front.

A run captures the diamond-to-triangle offset, the stage position and the diamond's 3D
location from live pose for ``duration`` seconds (the timeout ends it early when too few
offsets come), averages them, refuses noisy data, and saves the averaged configuration
beside the active 3D calibration, which is then reloaded so the DCS applies at once.
"""

import threading
import time
from dataclasses import dataclass, field
from itertools import chain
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
DCS_NOISY_DISTANCE = 0.2  # a standard deviation at or above this (mm) is noisy data
DCS_MIN_OFFSETS = 3
DCS_MIN_DIAMOND_LOCATIONS = 10

PostEvent = Callable[..., Any]


class DcsFailure(Exception):
    """The run measured nothing usable, or could not save it. `reason` is the
    calibrationDcsFailed event's reason, None when no event is posted for it."""

    def __init__(self, message: str, reason: Optional[str] = None):
        super().__init__(message)
        self.reason = reason


@dataclass
class DcsSamples:
    positions: List[Offset3DTuple] = field(default_factory=list)  # motor coordinate system
    offsets: List[Offset3DTuple] = field(default_factory=list)  # diamond-to-triangle, inference coordinates
    diamond_locs3d: List[Offset3DTuple] = field(default_factory=list)
    raw_diamond_3d: List[Offset3DTuple] = field(default_factory=list)


@dataclass(frozen=True)
class DcsMeasurement:
    """What a good run measured, and the calibration it was measured in."""
    used_position: Offset3DTuple
    measured_offset: Offset3DTuple
    raw_diamond_coord: Offset3DTuple
    stage_scale: Offset3DTuple
    calibration_index: Any  # CalibrationIndex or None (legacy)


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


def evaluate_dcs(app_model, samples: DcsSamples, *, post_event: Optional[PostEvent] = None) -> DcsMeasurement:
    """Average the samples and check them. Raises DcsFailure (after posting calibrationDcsFailed)
    when there is too little data, it is noisy, there is no active calibration or its stage
    scale is unusable; posts calibrationDcsCompleted when they are good."""
    post_event = post_event or _default_post_event(app_model)

    def fail(reason: str, message: str):
        post_event(ApiEventKind.calibrationDcsFailed, dict(reason=reason))
        logger.error("%s", message)
        raise DcsFailure(message, reason)

    if len(samples.offsets) < DCS_MIN_OFFSETS or len(samples.diamond_locs3d) < DCS_MIN_DIAMOND_LOCATIONS:
        fail("MissingData",
             "Coordinate-system calibration failed: insufficient data. Send the pellet so the "
             "triangle is visible in both cameras, then retry calibration.")
    avg_pos, stdev_pos = calculate_std_dev_manual(samples.positions)
    logger.info("motor-position: avg=%s stdev=%s", avg_pos, stdev_pos)
    avg_offset, stdev_offset = calculate_std_dev_manual(samples.offsets)
    logger.info("diamond-triangle-inference-offset: avg=%s stdev=%s", avg_offset, stdev_offset)
    avg_dia_loc3, stdev_dia_loc3d = calculate_std_dev_manual(samples.diamond_locs3d)
    logger.info("diamond-inference-position: avg=%s stdev=%s", avg_dia_loc3, stdev_dia_loc3d)
    avg_rawdia_loc3, stdev_rawdia_loc3d = calculate_std_dev_manual(samples.raw_diamond_3d)
    logger.info("raw-diamond-inference-position: avg=%s stdev=%s", avg_rawdia_loc3, stdev_rawdia_loc3d)
    if any(val >= DCS_NOISY_DISTANCE
           for val in chain(stdev_offset, stdev_pos, stdev_dia_loc3d, stdev_rawdia_loc3d)):
        fail("NoisyData",
             "Coordinate-system calibration failed: captured data was too noisy; retry the "
             "calibration with a longer, stable capture.")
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
            save_path: Optional[Path] = None, overwrite: bool = False,
            post_event: Optional[PostEvent] = None) -> Dict[str, Any]:
    """The whole DCS run, blocking, for the local API: refuse, capture, evaluate, save.

    `save_path` defaults to the configured DCS file. An existing file is replaced only with
    `overwrite` (the GUI asks). Returns what was saved; raises DcsFailure with the reason."""
    refusal = dcs_run_refusal(app_model)
    if refusal is not None:
        raise DcsFailure(refusal)
    path = Path(save_path).expanduser() if save_path is not None else default_dcs_path(app_model)
    if path.exists() and not overwrite:
        raise DcsFailure(f"{path.as_posix()} exists; pass overwrite to replace it")
    done = threading.Event()
    capture = DcsCapture(app_model, duration=duration, timeout=timeout, on_done=done.set)
    capture.start()
    try:
        # The capture ends itself (duration, or the timeout); the margin covers a stalled timer.
        done.wait(timeout + duration + 5)
        samples = capture.stop()
        measurement = evaluate_dcs(app_model, samples, post_event=post_event)
        saved = save_dcs(app_model, measurement, path)
    finally:
        capture.restore_status()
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
        "dcsState": app_model.dcs_state.value,
    }
