"""Calibrate Coordinate System (DCS): capture, evaluate and save, without any dialog.

The GUI (Tools → Calibrate Coordinate System) and the local API (``reachaq-ctl calib dcs``)
both run it from here. The GUI keeps its questions (overwrite? where to?) and messages and
passes the answers in; ``run_dcs`` is the whole job with the answers given up front.

A run captures the diamond-to-triangle offset, the stage position and the diamond's 3D
location for ``duration`` seconds (the timeout ends it early when too few offsets come),
averages them, refuses noisy data, and saves the averaged configuration beside the active 3D
calibration, which is then reloaded so the DCS applies at once.

First it commands the spoon arm to its delivery angle and opens the cap (set_delivery_arms): the
Triangle rides the spoon, and the servos are detached after the connect home, so a hand can push
them. On christielab10 (2026-12-17) a pushed spoon arm moved the saved Z offset by about 4 mm,
with every check below passing.

Where live 3D has per-camera projections (a format-3 calibration), the markers are measured in
the camera frames by the classical marker locator (inference.marker_triangulation), not by
the pose model: on christielab10 the live pose model put both markers in empty background
(2026-12-02), while a blob centroid locates them to about 0.01 px. Older calibrations measure
them from live pose, as before.
"""

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from reachaq.core import EventManager, Offset3DTuple, calculate_std_dev_manual
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.core.event.api_event_kind import ApiEventKind
from reachaq.core.logging import get_verbose_logger
from reachaq.core.multiproc import make_daemon_timer
from reachaq.core.pose_elements import SceneElement
from reachaq.inference.analysis.prepare_jetson_data import make_cam_offsets_dict
from reachaq.inference.marker_locator import DIAMOND, TRIANGLE
from reachaq.inference.marker_triangulation import MarkerFix, locate_markers
from reachaq.inference.triangulation import FRAME_KEY, MOTOR_FRAME_MARKER, LiveCamera, offsets_vector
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
#: The views must agree on where each marker is. In each frame, each marker's 2D points are
#: triangulated (N-view DLT, the live 3D's own) and reprojected into each view; the frame's
#: residual is the largest over views and markers (live pixels, the 256 px live frames). The
#: standard error cannot see a precise detection in the wrong place: on 2026-12-02 N_full_p36
#: put Diamond and Triangle in empty background, 30-50 px off at 0.98 confidence, with an SE of
#: 0.023 mm. On 64ad82d7 (pose-precision work) real marker centroids reproject at 0.36-0.85 px
#: over 3 views and 0.012-0.023 px over left/right; those phantoms at 14-78 px and 5.3-7.9 px.
#: A saturated Triangle blooming into the pellet arm (4x exposure) reprojects at 2.91 px while
#: biased 1.7-3.7 px, so the limit sits under it, with 2x margin over the worst real 0.85 px.
#: Agreed with the marker-locator work: the median per-frame residual may not exceed this.
DCS_MAX_REPROJECTION_PX = 2.0
#: Sensitivity (measured on 64ad82d7): with 3 views the DLT spreads one camera's error over all
#: of them, so it shows at about 0.3x (5 px off gives 1.55 px, 10 px about 3 px). The 2 px
#: median refuses a one-camera error from about 6.5 px; the 5 px frame limit is about 16 px.
#: A frame whose residual is above this does not count as a detection of the markers.
DCS_MAX_FRAME_REPROJECTION_PX = 5.0
#: A camera's median needs the marker in at least this many of its frames to count as a view.
DCS_MIN_VIEW_FRAMES = 3
#: The markers whose views must agree: the two the DCS measures.
DCS_MARKERS = ("Diamond", "Triangle")

#: Frame sets examined per second when the markers are measured in the camera frames. The
#: cameras hand the model a frame for display at a reduced rate; this only bounds the polling.
DCS_MARKER_POLL_HZ = 30.0
#: How long each arm move may take to be acknowledged (s), and the pause after the last one, for
#: the spoon to stop swinging (s). The christielab10 redo of 2026-12-17 used these.
DCS_ARM_ACK_TIMEOUT = 10.0
DCS_ARM_SETTLE = 1.5
#: DcsFailure.reason when the spoon arm and the cap could not be set.
ARMS_NOT_SET = "ArmsNotSet"

#: Where the samples come from (DcsSamples.source).
SOURCE_MARKERS = "markers"
SOURCE_POSE = "pose"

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
    #: Pose frames (or camera frame sets) seen during the capture, markers or not; 0 when not counted.
    frames: int = 0
    #: Per frame, each camera's 2D marker points: {camera name: {marker: (x, y)}}, live pixels.
    #: The view-agreement check's input; any marker source (the pose model, a marker locator)
    #: can fill it.
    points_2d: List[Dict[str, Dict[str, Tuple[float, float]]]] = field(default_factory=list)
    #: Per frame, the largest reprojection residual over views and markers (px), when the
    #: source computed it (the marker locator); empty, the gate computes it from points_2d.
    reprojection_px: List[float] = field(default_factory=list)
    #: SOURCE_MARKERS or SOURCE_POSE.
    source: str = SOURCE_POSE
    #: Whether the pellet was presented by a Send (pellet machine monitoring) when the capture
    #: started and when it stopped; None when not recorded (samples made outside DcsCapture).
    presented: Optional[bool] = None
    #: The angles the arms were set to before measuring (degrees), as the result reports them.
    arms: Optional[Dict[str, float]] = None
    #: (reason, message) when the capture itself could not measure: a live camera disabled or
    #: handing over no frames (CameraUnavailable), the measuring failed (CaptureFailed), or the
    #: arms were not set, so nothing was measured (set_delivery_arms' reasons).
    failure: Optional[Tuple[str, str]] = None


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
    if not getattr(app_model.inference, "is_enabled", True) and dcs_marker_source(app_model) is None:
        # Without a marker source it measures from live pose, so without live inference the
        # capture can only time out with no data. The marker locator reads the frames itself.
        return ("Calibrate Coordinate System needs live inference on; it is off in the configuration "
                "(start the host with --live-inference, or switch it on in Preferences)")
    cfg = app_model.behavior.algorithm.loaded_diamond_triangle_config
    if cfg is None or not cfg.fully_valid:
        return "Calibrate Coordinate System needs a valid DCS configuration loaded"
    return None


def pellet_presented(app_model) -> bool:
    """Whether the stage is where a Send put it: the pellet machine is monitoring (the pellet
    at the delivery position, after Send). Deliveries go through Send, so the coordinate system
    is measured in that same state. The board reports the commanded position, not a measured
    one: on christielab10 (2026-12-02) the stage sat at z heights more than 7 mm apart after
    different homes while reporting the same position, so the reported position cannot show
    that the stage is where a delivery would put it."""
    from reachaq.behavior.pellet import PelletState

    machine = getattr(getattr(getattr(app_model, "behavior", None), "system_machine", None), "pellet", None)
    return machine is not None and machine.state == PelletState.monitoring


_NOT_PRESENTED = ("the pellet was not presented by a Send for the whole capture. Run Send (pellet "
                  "send) first and keep the stage there, so the coordinate system is measured where "
                  "deliveries put the stage.")


def _require_stage(hardware) -> None:
    """DcsFailure when the stage is stopped, or the board is not connected and ready."""
    if hardware.pellet_stop_outstanding:
        reason = (hardware.pellet_estop or {}).get("reason", "a stop")
        raise DcsFailure(f"the pellet stage is stopped ({reason}), so the spoon arm and the cap cannot be "
                         "set. Home it, Send, then retry", ARMS_NOT_SET)
    if not hardware.pellet_ready:
        raise DcsFailure("the pellet board is not connected and ready, so the spoon arm and the cap cannot "
                         "be set", ARMS_NOT_SET)


def set_delivery_arms(app_model, cancelled: threading.Event) -> Dict[str, float]:
    """Command the spoon arm to its delivery angle, then open the cap, waiting for each
    acknowledgement and a short settle. The angles are the loaded move configuration's
    (HardwareModel.delivery_arm_targets). Returns them, in degrees.

    Raises DcsFailure, sending no further move, when the pellet is not presented, the stage is
    stopped or not ready, an angle cannot be determined, or a move is refused or not
    acknowledged. When `cancelled` is set (the run ended meanwhile) it returns early."""
    hardware = app_model.hardware
    _require_stage(hardware)
    if not pellet_presented(app_model):
        raise DcsFailure(_NOT_PRESENTED, "NotPresented")
    try:
        load, cover = hardware.delivery_arm_targets()
    except ValueError as err:
        raise DcsFailure(f"the spoon arm and the cap cannot be set: {err}", ARMS_NOT_SET) from err
    angles = {"loadArm": _arm_angle(load), "coverArm": _arm_angle(cover)}
    logger.notice("coordinate-system capture: setting the spoon arm to %s deg and the cap to %s deg",
                  angles["loadArm"], angles["coverArm"])
    pellet = app_model.behavior.system_machine.pellet
    for name, target, move in (("spoon arm", load, hardware.move_load_arm), ("cap", cover, hardware.move_cover_arm)):
        if cancelled.is_set():
            return angles
        if name == "cap":
            pellet.cap_moved_externally(None)
        token = move(target)
        if token is None:
            _require_stage(hardware)
            raise DcsFailure(f"the {name} move to {_arm_angle(target):g} deg was refused; see the app log", ARMS_NOT_SET)
        try:
            hardware.wait_pending_command_acked(token, timeout=DCS_ARM_ACK_TIMEOUT)
        except RuntimeError as err:
            _require_stage(hardware)
            raise DcsFailure(f"the {name} move to {_arm_angle(target):g} deg failed: {err}", ARMS_NOT_SET) from err
        if name == "cap":
            pellet.cap_moved_externally(False)
    cancelled.wait(DCS_ARM_SETTLE)
    _require_stage(hardware)
    return angles


def _arm_angle(target) -> float:
    return float(target[0] if isinstance(target, tuple) else target)


@dataclass(frozen=True)
class MarkerSource:
    """What the marker measurement needs: each live camera's frame source (`name`,
    `latest_frame()`), its calibration in the motor frame, the oriented frame's transform and
    the camera offsets live 3D subtracts."""
    frame_sources: Tuple[Any, ...]
    cameras: Tuple[LiveCamera, ...]
    frame_transform: np.ndarray
    cam_offsets: np.ndarray
    #: Why the markers cannot be measured with these cameras (fewer than two enabled), or None.
    problem: Optional[str] = None


def dcs_marker_source(app_model) -> Optional[MarkerSource]:
    """The MarkerSource for the installed live 3D, or None when there is no per-camera live 3D
    (a legacy or format-2 calibration). The cameras are live_dcs_cameras', the ones the
    view-agreement gate reprojects into, less any that is disabled: a disabled camera hands
    over no frames, and every frame set needs all of them. With fewer than two left the source
    says why (`problem`), and the capture refuses with that rather than timing out."""
    algorithm = getattr(app_model, "_pose_algorithm", None)
    live = live_dcs_cameras(app_model)
    if algorithm is None or not live or algorithm.frame_transform is None:
        return None
    by_name = {camera.name: camera for camera in app_model.cameras}
    cameras = tuple(camera for camera in live
                    if camera.name in by_name and getattr(by_name[camera.name], "is_enabled", True))
    left_out = [camera.name for camera in live if camera not in cameras]
    problem = None
    if len(cameras) < 2:
        problem = (f"the markers need two enabled, calibrated cameras; only "
                   f"{', '.join(c.name for c in cameras) or 'none'} {'is' if len(cameras) == 1 else 'are'} "
                   f"available ({', '.join(left_out)} disabled or not in the configuration)")
    return MarkerSource(
        frame_sources=tuple(by_name[camera.name] for camera in cameras),
        cameras=cameras,
        frame_transform=np.asarray(algorithm.frame_transform, float),
        cam_offsets=offsets_vector(algorithm.cam_offsets),
        problem=problem,
    )


class DcsCapture:
    """Collects DCS samples until `duration` has passed (`on_done` is called once, on the
    thread that measured: the marker poller, or the inference thread for live pose) or the
    timeout fires (`on_done` from the timer thread). The markers are measured in the camera
    frames when dcs_marker_source has a source (and `use_markers`), else from live pose.

    start() sets the app to CALIBRATION_DCS, holds pellet delivery off and returns; a thread then
    sets the arms (set_delivery_arms) and only then starts the measuring, the duration and the
    timeout. If the arms cannot be set it ends the capture with that failure. stop() gives
    delivery back and returns the samples; restore_status() gives the app its status back,
    which the caller does after evaluating and saving, as the GUI always did."""

    def __init__(self, app_model, *, duration: float = DEFAULT_DCS_DURATION,
                 timeout: float = DEFAULT_DCS_TIMEOUT, on_done: Callable[[], None] = lambda: None,
                 use_markers: bool = True):
        self._app_model = app_model
        self._use_markers = use_markers
        self._markers: Optional[MarkerSource] = None
        self._poller: Optional[threading.Thread] = None
        self._stop_polling = threading.Event()
        self._arms_thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()  # the measuring starts, or stop() came first
        self._reading_pose = False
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
        self._arms_thread = threading.Thread(target=self._set_arms_then_measure, name="DcsArms", daemon=True)
        self._arms_thread.start()

    def _set_arms_then_measure(self) -> None:
        """Whatever happens, the capture starts or ends: a failure is recorded and on_done runs."""
        failure = None
        try:
            self.samples.arms = set_delivery_arms(self._app_model, self._stop_polling)
        except DcsFailure as err:
            failure = (err.reason, str(err))
        except Exception as err:  # noqa: BLE001 - reported as the capture's failure
            logger.exception("coordinate-system capture: setting the arms failed")
            failure = (ARMS_NOT_SET, f"setting the spoon arm and the cap failed: {err!r}")
        with self._start_lock:
            if self._stop_polling.is_set():
                return
            if failure is None:
                try:
                    self._measure()
                except Exception as err:  # noqa: BLE001 - as above
                    logger.exception("coordinate-system capture: the measuring did not start")
                    failure = ("CaptureFailed", f"the measuring did not start: {err!r}")
        if failure is not None:
            self._recording = False
            self.samples.failure = failure
            self._finish()

    def _measure(self) -> None:
        app_model = self._app_model
        self.samples.presented = pellet_presented(app_model)
        self._recording = True
        self._start_perf_c = time.perf_counter()
        self._markers = dcs_marker_source(app_model) if self._use_markers else None
        if self._markers is not None:
            self.samples.source = SOURCE_MARKERS
            logger.info("coordinate-system capture: markers measured in the frames of %s",
                        ", ".join(camera.name for camera in self._markers.cameras))
            if self._markers.problem is not None:
                self.samples.failure = ("CameraUnavailable", self._markers.problem)
            self._poller = threading.Thread(target=self._poll_markers, name="DcsMarkers", daemon=True)
            self._poller.start()
        else:
            app_model.inference.pose_response_ready += self._record
            self._reading_pose = True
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
        samples.points_2d.append(_points_2d(pose_response))
        dia_loc3d = pose_response.locations_3d.get(SceneElement.Diamond)
        raw_dia_3d = pose_response.raw_loc_3d.get(SceneElement.Diamond)
        if dia_loc3d is not None:
            samples.diamond_locs3d.append(dia_loc3d)
        if raw_dia_3d is not None:
            samples.raw_diamond_3d.append(raw_dia_3d)
        if time.perf_counter() - self._start_perf_c > self._duration:
            self._recording = False
            self._finish()

    def _poll_markers(self) -> None:
        """Measure the markers in each new set of frames until the capture stops. Whatever
        happens, the capture ends: a failure is recorded (DcsSamples.failure) and on_done runs,
        so the GUI is never left capturing."""
        try:
            self._poll_markers_until_done()
        except Exception as err:  # noqa: BLE001 - reported as the capture's failure
            logger.exception("coordinate-system capture: measuring the markers failed")
            if self.samples.failure is None:
                self.samples.failure = ("CaptureFailed", f"measuring the markers failed: {err!r}")
        finally:
            if self._recording:
                self._recording = False
                self._finish()

    def _poll_markers_until_done(self) -> None:
        source = self._markers
        if source.problem is not None:
            return
        period = 1.0 / DCS_MARKER_POLL_HZ
        last: Optional[Tuple[Any, ...]] = None
        delivered = set()
        while self._recording and not self._stop_polling.is_set():
            frames = tuple(camera.latest_frame() for camera in source.frame_sources)
            delivered.update(camera.name for camera, frame in zip(source.cameras, frames) if frame is not None)
            # Only a complete, new set: with a camera missing, two views could agree on the
            # wrong blobs (marker_triangulation.locate_markers).
            fresh = last is None or any(frame is not seen for frame, seen in zip(frames, last))
            if all(frame is not None for frame in frames) and fresh:
                last = frames
                self._record_markers(locate_markers(
                    {camera.name: frame for camera, frame in zip(source.cameras, frames)}, source.cameras))
            # The duration is checked here, not per recorded set: a camera that stops handing
            # over new frames must not hold the capture open until the timeout.
            if self._recording and time.perf_counter() - self._start_perf_c > self._duration:
                break
            self._stop_polling.wait(period)
        silent = [camera.name for camera in source.cameras if camera.name not in delivered]
        if silent and self.samples.frames == 0:
            self.samples.failure = ("CameraUnavailable",
                                    f"no frames from {', '.join(silent)} during the capture; check the cameras")

    def _record_markers(self, fixes: Mapping[str, MarkerFix]) -> None:
        """One frame set's marker fixes as DCS samples: the raw Diamond (motor frame), the
        Diamond in the oriented frame, the Diamond-to-Triangle offset in the oriented frame, as
        live 3D gives them, and each camera's marker pixels for the view-agreement gate."""
        if not self._recording:
            return
        source, samples = self._markers, self.samples
        samples.frames += 1
        diamond, triangle = fixes.get(DIAMOND), fixes.get(TRIANGLE)
        transform = source.frame_transform
        if diamond is not None:
            samples.raw_diamond_3d.append(Offset3DTuple(*(float(v) for v in diamond.point)))
            samples.diamond_locs3d.append(Offset3DTuple(*(float(v) for v in
                                                          (diamond.point - source.cam_offsets) @ transform)))
        if diamond is not None and triangle is not None:
            if len(samples.offsets) > 2 and self._timer is not None:
                self._timer.cancel()
            samples.offsets.append(Offset3DTuple(*(float(v) for v in (triangle.point - diamond.point) @ transform)))
            samples.positions.append(self._app_model.hardware.last_position)
        # Each camera's pixel for each marker, the view-agreement check's per-marker diagnosis.
        points: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for marker, fix in ((DIAMOND, diamond), (TRIANGLE, triangle)):
            if fix is not None:
                for name, pixel in zip(fix.views, fix.pixels):
                    points.setdefault(name, {})[marker] = (float(pixel[0]), float(pixel[1]))
        # The view-agreement gate computes each frame's residual from these, as for any source.
        samples.points_2d.append(points)

    def cancel(self) -> None:
        """Stop collecting and cancel the timeout, so on_done is not called from here on (the
        window closing). stop() still gives the samples and delivery back."""
        self._recording = False
        self._stop_polling.set()
        with self._done_lock:
            self._done = True
        if self._timer is not None:
            self._timer.cancel()

    def stop(self) -> DcsSamples:
        logger.notice("finished diamond-triangle calibration")
        with self._start_lock:
            self._stop_polling.set()
        if self.samples.presented:
            self.samples.presented = pellet_presented(self._app_model)
        self._recording = False
        if self._timer is not None:
            self._timer.cancel()
        app_model = self._app_model
        if self._poller is not None:
            if self._poller is not threading.current_thread():
                self._poller.join(5)
            self._poller = None
        elif self._reading_pose:
            self._reading_pose = False
            app_model.inference.pose_response_ready -= self._record
        app_model.behavior.algorithm.pellet_delivery_enabled = self._prev_delivery
        return self.samples

    def restore_status(self) -> None:
        if self._prev_status is not None:
            self._app_model.status = self._prev_status


def _points_2d(pose_response) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """The response's DCS marker points per camera (live pixels); {} when it does not name its cameras."""
    names = tuple(getattr(pose_response, "camera_names", ()) or ())
    locations = getattr(pose_response, "locations", None) or []
    points = {}
    for name, found in zip(names, locations):
        seen = {}
        for marker in DCS_MARKERS:
            location = found.get(marker) if found else None
            if location is not None and math.isfinite(location.x) and math.isfinite(location.y) \
                    and location.x >= 0 and location.y >= 0:
                seen[marker] = (float(location.x), float(location.y))
        if seen:
            points[name] = seen
    return points


def live_dcs_cameras(app_model) -> Tuple[Any, ...]:
    """The live 3D cameras (intrinsics at live geometry, motor-frame projection), or () when
    live 3D has none (a legacy or format-2 calibration, or live 3D off)."""
    algorithm = getattr(app_model, "_pose_algorithm", None)
    return tuple(getattr(algorithm, "live_cameras", ()) or ())


def _reprojection_residuals(views, observed, point) -> List[float]:
    """Each view's distance (px) from its observed point to `point` reprojected into it."""
    import cv2
    import numpy as np

    residuals = []
    for camera, seen in zip(views, observed):
        rvec, _ = cv2.Rodrigues(np.asarray(camera.projection[:, :3], float))
        projected, _ = cv2.projectPoints(np.asarray(point, float).reshape(1, 1, 3), rvec,
                                         np.asarray(camera.projection[:, 3], float),
                                         camera.matrix, camera.distortions)
        residuals.append(float(np.linalg.norm(projected.reshape(2) - np.asarray(seen, float))))
    return residuals


def _triangulate(views, observed):
    import numpy as np

    from reachaq.inference.triangulation import triangulate_dlt, undistort_normalised

    observed = np.asarray(observed, float)
    normalised = np.stack([undistort_normalised(observed[i][None], camera) for i, camera in enumerate(views)])
    projections = np.stack([camera.projection for camera in views])
    return triangulate_dlt(normalised[:, None], projections, np.ones((len(views), 1, 1), bool))[0, 0]


def frame_reprojection(frame: Dict[str, Dict[str, Tuple[float, float]]], cameras) -> Optional[float]:
    """One frame's residual: per marker seen by 2 or more cameras, its points triangulated and
    reprojected into each; the largest residual over views and markers (px). None when no
    marker was seen by 2 cameras."""
    import numpy as np

    worst = None
    for marker in DCS_MARKERS:
        views = [camera for camera in cameras if marker in frame.get(camera.name, {})]
        if len(views) < 2:
            continue
        observed = [frame[camera.name][marker] for camera in views]
        point = _triangulate(views, observed)
        if not np.isfinite(point).all():
            continue
        residual = max(_reprojection_residuals(views, observed, point))
        worst = residual if worst is None else max(worst, residual)
    return worst


def view_agreement(points_2d: List[Dict[str, Dict[str, Tuple[float, float]]]], cameras,
                   reprojection_px: Optional[List[float]] = None) -> Dict[str, Any]:
    """Whether the cameras agree on where the markers are.

    `frames`: the per-frame residual (the source's `reprojection_px` when it gave one, else
    frame_reprojection over `points_2d`) as its median, p95, max and the share of frames above
    DCS_MAX_FRAME_REPROJECTION_PX. `markers`: per marker, the cameras that saw it in at least
    DCS_MIN_VIEW_FRAMES frames and, for diagnosis, each one's residual from the point its
    median 2D points triangulate to. {"available": False, "reason": ...} when it cannot be
    checked: no live 3D cameras, or no 2D points and no residuals recorded."""
    import numpy as np

    if reprojection_px:
        residuals = [float(v) for v in reprojection_px if v is not None and math.isfinite(v)]
        source = "source"
    else:
        if not cameras:
            return {"available": False,
                    "reason": "no live 3D cameras (legacy or format-2 calibration, or live 3D off)"}
        if not any(points_2d):
            return {"available": False, "reason": "no per-camera 2D points were recorded"}
        residuals = [r for r in (frame_reprojection(frame, cameras) for frame in points_2d) if r is not None]
        source = "points2d"
    result: Dict[str, Any] = {
        "available": True,
        "source": source,
        "limitPx": DCS_MAX_REPROJECTION_PX,
        "frameLimitPx": DCS_MAX_FRAME_REPROJECTION_PX,
        "frames": {"n": len(residuals)},
        "markers": {},
    }
    if residuals:
        values = np.asarray(residuals, float)
        result["frames"].update(
            medianPx=round(float(np.median(values)), 3),
            p95Px=round(float(np.percentile(values, 95)), 3),
            maxPx=round(float(values.max()), 3),
            overLimitShare=round(float((values > DCS_MAX_FRAME_REPROJECTION_PX).mean()), 3),
        )
    if not cameras or not any(points_2d):
        return result
    for marker in DCS_MARKERS:
        views, medians = [], []
        for camera in cameras:
            seen = [frame[camera.name][marker] for frame in points_2d if marker in frame.get(camera.name, {})]
            if len(seen) >= DCS_MIN_VIEW_FRAMES:
                views.append(camera)
                medians.append(np.median(np.asarray(seen, float), axis=0))
        entry: Dict[str, Any] = {"views": [camera.name for camera in views], "residualPx": {}}
        result["markers"][marker] = entry
        if len(views) >= 2:
            point = _triangulate(views, medians)
            entry["point"] = _axes(point)
            entry["residualPx"] = {camera.name: round(r, 3) for camera, r in
                                   zip(views, _reprojection_residuals(views, medians, point))}
    return result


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


def dcs_statistics(samples: DcsSamples, cameras=()) -> Dict[str, Any]:
    """The capture's numbers, as the refusal or the result reports them (mm; residuals in px).
    `cameras` are the live 3D cameras the view-agreement check reprojects into."""
    stats: Dict[str, Any] = {
        "viewAgreement": view_agreement(samples.points_2d, cameras, samples.reprojection_px),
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

    The markers must be seen, the cameras must agree on where they are, the stage must stand
    still, no frame may be far off (a mis-detection, not jitter), nothing may drift across the
    capture, and each saved average must be known to DCS_MAX_STANDARD_ERROR."""
    rates = stats.get("detectionRate") or {}
    low = {name: rate for name, rate in rates.items() if rate < DCS_MIN_DETECTION_RATE}
    if low:
        return "LowDetection", (
            f"the markers were seen in too few frames ({low}, at least {DCS_MIN_DETECTION_RATE} needed); "
            "make sure the pellet is presented and the triangle is visible in both cameras")
    agreement = stats.get("viewAgreement") or {}
    if agreement.get("available"):
        for marker, entry in agreement.get("markers", {}).items():
            if len(entry["views"]) < 2:
                return "ViewDisagreement", (
                    f"the {marker} was found in fewer than 2 cameras ({entry['views'] or 'none'}), so the "
                    "views cannot be checked against each other")
        frames = agreement["frames"]
        if not frames["n"]:
            return "ViewDisagreement", "no frame had a marker in 2 cameras, so the views cannot be checked"
        if frames["medianPx"] > DCS_MAX_REPROJECTION_PX:
            return "ViewDisagreement", (
                f"the cameras disagree on where the markers are: median reprojection residual "
                f"{frames['medianPx']} px (at most {DCS_MAX_REPROJECTION_PX} px; per marker and camera "
                f"{ {m: e['residualPx'] for m, e in agreement['markers'].items()} }). The detections are not "
                "on one marker; check the camera views before measuring")
        if frames["overLimitShare"] > 1 - DCS_MIN_DETECTION_RATE:
            return "ViewDisagreement", (
                f"{frames['overLimitShare']:.0%} of the frames reproject more than "
                f"{DCS_MAX_FRAME_REPROJECTION_PX} px off; too few agree")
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


def evaluate_dcs(app_model, samples: DcsSamples, *, post_event: Optional[PostEvent] = None,
                 cameras: Optional[Tuple[Any, ...]] = None) -> DcsMeasurement:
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

    if samples.failure is not None:
        fail(samples.failure[0], f"Coordinate-system calibration failed: {samples.failure[1]}")
    if (len(samples.offsets) < DCS_MIN_OFFSETS or len(samples.diamond_locs3d) < DCS_MIN_DIAMOND_LOCATIONS
            or len(samples.raw_diamond_3d) < 2):
        # Not enough to compute the statistics; the counts say what was missing.
        stats = {"frames": samples.frames, "counts": {
            "offsets": len(samples.offsets), "diamondLocations": len(samples.diamond_locs3d),
            "rawDiamond": len(samples.raw_diamond_3d), "framesWith2dPoints": sum(1 for f in samples.points_2d if f)}}
        fail("MissingData",
             "Coordinate-system calibration failed: insufficient data "
             f"({stats['counts']['offsets']} offsets, {stats['counts']['diamondLocations']} diamond locations "
             f"in {samples.frames} pose frames). Send the pellet so the triangle is visible in both cameras, "
             "then retry calibration.")
    if samples.presented is False:
        fail("NotPresented", f"Coordinate-system calibration failed: {_NOT_PRESENTED}")
    stats = dcs_statistics(samples, live_dcs_cameras(app_model) if cameras is None else cameras)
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
    """The whole DCS run, blocking, for the local API: refuse, set the arms, capture,
    evaluate, save.

    `save_path` defaults to the configured DCS file. An existing file is replaced only with
    `overwrite` (the GUI asks). Returns what was saved; raises DcsFailure with the reason.

    With `dry_run` it sets the arms, captures and evaluates only: nothing is written, nothing reloads, no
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
        # The capture ends itself (the arms, the duration, or the timeout); the margin covers a
        # stalled timer.
        done.wait(2 * DCS_ARM_ACK_TIMEOUT + DCS_ARM_SETTLE + timeout + duration + 5)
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
            "arms": samples.arms,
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
        "arms": samples.arms,
        "samples": {"offsets": len(samples.offsets), "diamondLocations": len(samples.diamond_locs3d)},
        "stats": measurement.stats,
        "dcsState": app_model.dcs_state.value,
    }
