"""Make 3D calibration without the GUI: Tools → Make 3D calibration with every answer given up front.

The GUI asks which cameras (CalibrationDialog), whether to go on after the scout's advice,
whether to capture reference images, and, once the report is in, whether to install and
activate it. Here the caller gives those answers: the cameras (all that can be calibrated
by default), whether to accept the scout's advice, and an activation policy. A
calibration that failed its quality checks is never installed from here; the GUI's
override stays an operator decision. Reference images are not captured: that needs
someone to remove the board.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from reachaq.core.event.api_event_kind import ApiEventKind
from reachaq.core import EventManager
from reachaq.core.logging import get_verbose_logger
from reachaq.inference.multires_calibration.extract import MAX_CAMERAS, MIN_CAMERAS
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
from reachaq.app.model.calibration_install import install_new_calibration
from reachaq.app.model.camera_setup_check import camera_unavailable_reason

logger = get_verbose_logger(__name__)

ACTIVATE_POLICIES = ("never", "if-pass", "always")
MOVE_LISTS = ("handwritten", "scout")


class Calibration3dRefused(RuntimeError):
    """The calibration was not started, or it failed; the message says why."""


def calibration_3d_refusal(app_model) -> Optional[str]:
    """Why Make 3D calibration cannot start now, or None: the GUI's rule (an idle app with a
    Ready session and acquisition stopped)."""
    if app_model.session_recording_status is not SessionRecordingStatus.READY:
        return f"Make 3D calibration is not possible while a session is {app_model.session_recording_status.value}"
    if app_model.status is not AppModelStatus.IDLE or app_model.acquisition_started:
        return "Make 3D calibration needs System Mode Idle (capture stop)"
    return None


def choose_cameras(app_model, names: Optional[Sequence[str]]) -> List[Any]:
    """The cameras to calibrate, in the GUI's order: the configured primary first, then
    camera-list order. `names` None takes every camera that can be calibrated. Raises
    Calibration3dRefused for an unknown or unavailable name, or a count outside 2 to 6."""
    cameras = list(app_model.cameras)
    by_name = {camera.name: camera for camera in cameras}
    if names is None:
        chosen = [camera for camera in cameras if camera_unavailable_reason(camera) is None]
    else:
        unknown = [name for name in names if name not in by_name]
        if unknown:
            raise Calibration3dRefused(
                f"unknown camera(s) {', '.join(unknown)}; configured: {', '.join(by_name)}")
        unavailable = [f"{name} ({camera_unavailable_reason(by_name[name])})"
                       for name in names if camera_unavailable_reason(by_name[name]) is not None]
        if unavailable:
            raise Calibration3dRefused(f"cannot calibrate {', '.join(unavailable)}")
        wanted = set(names)
        chosen = [camera for camera in cameras if camera.name in wanted]
    if not MIN_CAMERAS <= len(chosen) <= MAX_CAMERAS:
        raise Calibration3dRefused(
            f"a calibration takes {MIN_CAMERAS} to {MAX_CAMERAS} cameras; got {len(chosen)}")
    return [c for c in chosen if c.is_primary] + [c for c in chosen if not c.is_primary]


def _wants_active(policy: str, verdict: str) -> bool:
    if policy == "always":
        return True
    if policy == "if-pass":
        return verdict == "pass"
    return False


def run_3d_calibration(
    app_model,
    *,
    cameras: Optional[Sequence[str]] = None,
    move_list: str = "handwritten",
    rescout: bool = False,
    accept_scout_advice: bool = False,
    activate: str = "never",
    post_event: Optional[Callable[..., Any]] = None,
    make_calibration: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Capture, calibrate and install, blocking. Moves the stage through the waypoints.

    `activate`: "never" keeps a passing or warning calibration in the library only (set it
    active later), "if-pass" activates it on a pass, "always" on a pass or a warn. Posts
    calibration3dCompleted or calibration3dFailed, as the GUI does. Returns what was
    produced; raises Calibration3dRefused with the reason."""
    if move_list not in MOVE_LISTS:
        raise Calibration3dRefused(f"move list must be one of {', '.join(MOVE_LISTS)}")
    if activate not in ACTIVATE_POLICIES:
        raise Calibration3dRefused(f"activate must be one of {', '.join(ACTIVATE_POLICIES)}")
    refusal = calibration_3d_refusal(app_model)
    if refusal is not None:
        raise Calibration3dRefused(refusal)
    chosen = choose_cameras(app_model, cameras)
    post_event = post_event or EventManager.default().post_event_content
    if make_calibration is None:
        from reachaq.app.model.handle_3d_calibration import make_3d_calib as make_calibration
    advice_seen: Dict[str, str] = {}

    def confirm_scout(advice: Mapping[str, str]) -> bool:
        advice_seen.update(advice)
        logger.warning("scout advice %s; %s", dict(advice),
                       "going on (accepted)" if accept_scout_advice else "cancelled (not accepted)")
        return accept_scout_advice

    prev_status, app_model.status = app_model.status, AppModelStatus.CALIBRATION_3D
    result: Dict[str, Any] = {"cameras": [camera.name for camera in chosen], "scoutAdvice": advice_seen}
    error: Optional[BaseException] = None
    # As the GUI (_finish_3d_calib): the app is given back once the install and the reload are
    # done, on every path, before the event says how it went.
    try:
        try:
            _capture_dir, new_dir, index, report = make_calibration(
                app_model, chosen, move_list=move_list, confirm_scout=confirm_scout,
                capture_references=False, rescout=rescout)
            installed = install_new_calibration(
                new_dir, index, report, Path(app_model.preferences.configuration_location),
                ask_override=lambda: False,
                ask_activate=lambda: _wants_active(activate, report.verdict))
        except Exception as err:
            logger.exception("3d-calib failed: %s", err)
            error = err
        else:
            result.update(calibrationId=index.id, verdict=report.verdict, report=report.to_text(),
                          installed=installed is not None, active=False, path=None, loadError=None)
            if installed is not None:
                installed_dir, _report, activated = installed
                result.update(path=Path(installed_dir).as_posix(), active=activated)
                if activated:
                    try:
                        app_model.reload_calib(installed_dir)
                    except Exception as err:
                        logger.exception("3D calibration %s: installed, but could not be loaded", index.id)
                        result["loadError"] = str(err) or type(err).__name__
    finally:
        app_model.status = prev_status
    if error is not None:
        post_event(ApiEventKind.calibration3dFailed, dict(reason=str(error)))
        raise Calibration3dRefused(f"3D calibration failed: {error or type(error).__name__}") from error
    post_event(ApiEventKind.calibration3dCompleted)
    if result.get("loadError"):
        raise Calibration3dRefused(
            f"3D calibration {result['calibrationId']} is installed and active, but could not be loaded: "
            f"{result['loadError']}. Restart the app.")
    return result
