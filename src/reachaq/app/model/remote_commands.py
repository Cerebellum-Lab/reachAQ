"""The operator commands the local API runs: ``reachaq-ctl``'s server side.

A request is ``ApiCommand.USER_DEFINED`` with ``customCommand`` one of COMMANDS and
``data`` a JSON object. Each command runs the same model code as the GUI's button or menu
item, under the same guards (ESTOP, travel limits, needs-home, presentation block, a
Ready session, the app's status). What the GUI decides in a dialog the caller gives in
``data``.

Commands that move the stage or its arms name ``"motion"`` in ``data["confirm"]``, and commands that can
fire the laser or a stimulus name ``"laser"``; without them they are refused here, so a
client cannot skip the confirmation the CLI asks for. ``stage.stop`` (ESTOP) never needs one.

A command answers with ``success`` and its result in ``data``, or ``failed`` with the reason
in ``errorMessage``. Long jobs (capture start and stop, hardware refresh, DCS, 3D calibration,
waiting for a home) answer ``pending_with_notification`` first; their final response, with
the same nonce, carries the result.
"""

import dataclasses
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional

from reachaq.core import Offset3DTuple
from reachaq.core.api import (
    ApiCommandRequest,
    ApiCommandRequestErrorKind,
    ApiCommandRequestResponse,
    ApiCommandRequestResult,
)
from reachaq.core.logging import get_verbose_logger

logger = get_verbose_logger(__name__)

MOTION = "motion"
LASER = "laser"

#: The Set range of Hardware Control's position boxes (motor mm), which the API keeps.
STAGE_SET_MIN = 0.0
STAGE_SET_MAX = 35.0

#: The sender the hardware log shows for a SET from the API.
API_SET_SENDER = "API-Set"


class CommandRefused(Exception):
    """The command was not run, or did not succeed; the message says why, and `data` holds
    what the caller needs to see that (a DCS capture's numbers)."""

    def __init__(self, message: str, data: Any = None):
        super().__init__(message)
        self.data = data


@dataclass(frozen=True)
class RemoteCommand:
    name: str
    handler: Callable[[Any, Dict[str, Any]], Any]
    confirm: frozenset = frozenset()
    #: Runs on its own thread; the final response carries the result.
    long_running: bool = False
    #: Further confirmations decided from the app's state (record: a protocol with stimuli).
    extra_confirm: Optional[Callable[[Any], Iterable[str]]] = None
    help: str = ""


COMMANDS: Dict[str, RemoteCommand] = {}

#: One long job at a time (capture, refresh, DCS, 3D calibration): each checks the app's state
#: and then changes it, and two at once would both pass the check.
_job_lock = threading.Lock()
_job_name: Optional[str] = None


def _command(name: str, *, confirm: Iterable[str] = (), long_running: bool = False,
             extra_confirm=None, help: str = ""):
    def register(func):
        COMMANDS[name] = RemoteCommand(name, func, frozenset(confirm), long_running, extra_confirm, help)
        return func
    return register


# --- helpers ---------------------------------------------------------------------------

def _offset(value) -> Optional[list]:
    if value is None:
        return None
    return [None if not math.isfinite(v) else float(v) for v in value]


def _refusal_detail(app_model) -> str:
    """The hardware model's last logged refusal, when it kept one."""
    refusal = getattr(app_model.hardware, "last_command_refusal", "") or ""
    return f": {refusal}" if refusal else "; see the app log"


def _token(token, what: str, app_model) -> Dict[str, Any]:
    if token is None or token is False:
        raise CommandRefused(f"{what} refused{_refusal_detail(app_model)}")
    return {"sent": True, "token": None if token is True else str(token)}


def _stimulus_rows_enabled(app_model) -> bool:
    """Whether the selected ordered protocol has a row that can fire a stimulus (laser, STIM)."""
    from reachaq.app.model.trial_protocol_schedule import StimulusAssignment

    if app_model.selected_ordered_protocol is None:
        return False
    schedule = getattr(app_model, "_trial_protocol_schedule", None)
    rows = getattr(schedule, "rows", ()) or ()
    return any(row.enabled and row.stimulus_assignment is not StimulusAssignment.DISABLED for row in rows)


def _record_confirmations(app_model) -> Iterable[str]:
    return (LASER,) if _stimulus_rows_enabled(app_model) else ()


def _require_system_mode(app_model) -> None:
    """The GUI's System Mode rule: a Ready session, Idle or Running, and no hardware refresh."""
    from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
    from reachaq.app.model.operator_actions import REFRESH_IN_PROGRESS, refresh_in_progress

    if app_model.session_recording_status is not SessionRecordingStatus.READY:
        raise CommandRefused(f"System Mode cannot change while a session is {app_model.session_recording_status.value}")
    if app_model.status not in (AppModelStatus.IDLE, AppModelStatus.RUNNING):
        raise CommandRefused(f"System Mode cannot change while the app is {app_model.status.value}")
    if refresh_in_progress():
        raise CommandRefused(REFRESH_IN_PROGRESS)


def _require_manual_commands(app_model) -> None:
    from reachaq.app.model.operator_actions import manual_command_refusal

    refusal = manual_command_refusal(app_model)
    if refusal is not None:
        raise CommandRefused(refusal)


# --- status ----------------------------------------------------------------------------

@_command("status", help="system status, calibration, DCS, live 3D, stage and ESTOP")
def _status(app_model, data):
    hardware = app_model.hardware
    index = app_model.active_calibration_index
    payload = dataclasses.asdict(app_model._make_api_system_status_payload())
    payload.update(
        appStatus=app_model.status.value,
        acquisitionStarted=bool(app_model.acquisition_started),
        recordingBlockers=list(app_model.recording_blockers),
        calibration={
            "activeId": None if index is None else index.id,
            "activeDir": None if app_model.active_calibration_dir is None
            else app_model.active_calibration_dir.as_posix(),
            "live3d": bool(app_model.live_3d_enabled),
            "dcsState": app_model.dcs_state.value,
            "dcsStaleReason": app_model.dcs_stale_reason,
        },
        stage={
            "connected": bool(hardware.connected),
            "ready": bool(hardware.pellet_ready),
            "commandsAllowed": bool(hardware.pellet_commands_allowed),
            "estop": hardware.pellet_estop,
            "axesNeedingHome": list(hardware.pellet_axes_needing_home),
            "position": _offset(hardware.last_position),
            "setPosition": _offset(hardware.motor_send_coordinates),
            "pendingTokens": [str(t) for t in hardware.pending_tokens],
            "presentationBlocked": bool(hardware.presentation_blocked),
        },
    )
    return payload


# --- acquisition -----------------------------------------------------------------------

@_command("capture.start", confirm=(MOTION,), long_running=True,
          help="System Mode Running: connects the hardware, which homes the pellet stage")
def _capture_start(app_model, data):
    _require_system_mode(app_model)
    if not app_model.capture_start():
        raise CommandRefused("acquisition did not start; see the app log")
    return {"appStatus": app_model.status.value}


@_command("capture.stop", long_running=True, help="System Mode Idle")
def _capture_stop(app_model, data):
    from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus

    if app_model.status not in (AppModelStatus.IDLE, AppModelStatus.RUNNING):
        raise CommandRefused(f"System Mode cannot change while the app is {app_model.status.value}")
    status = app_model.session_recording_status
    if status is not SessionRecordingStatus.READY:
        raise CommandRefused(
            f"A session is {status.value}; stop it and wait for it to be saved before stopping acquisition")
    app_model.capture_stop()
    return {"appStatus": app_model.status.value}


@_command("hardware.refresh", confirm=(MOTION,), long_running=True,
          help="Refresh Hardware (a reconnect homes the pellet stage)")
def _hardware_refresh(app_model, data):
    from reachaq.app.model.operator_actions import hardware_refresh_refusal, refresh_hardware

    refusal = hardware_refresh_refusal(app_model)
    if refusal is not None:
        raise CommandRefused(refusal)
    try:
        return {"message": refresh_hardware(app_model)}
    except RuntimeError as err:
        raise CommandRefused(str(err)) from err


@_command("record.start", confirm=(MOTION,), extra_confirm=_record_confirmations,
          help="Record: the protocol sends pellets; refused on a camera-setup difference unless accepted")
def _record_start(app_model, data):
    from reachaq.app.model.camera_setup_check import check_camera_setup, current_frames

    check = check_camera_setup(app_model, current_frames(app_model))
    if check.needs_confirmation:
        if not data.get("acceptSetupDifference"):
            app_model.discard_reference_check()
            raise CommandRefused(
                "Camera setup differs from the active calibration; a calibration looks needed. "
                "Pass accept-setup-difference to record anyway. " + " | ".join(check.details))
        app_model.acknowledge_setup_difference()
    if not app_model.start_recording():
        blockers = list(app_model.recording_blockers)
        raise CommandRefused("Record refused" + (f": {'; '.join(blockers)}" if blockers else "; see the app log"))
    return {"recordingState": app_model.session_recording_status.value, "note": check.note,
            "protocolNotice": app_model.protocol_check_notice}


@_command("record.stop", help="Stop recording")
def _record_stop(app_model, data):
    if not app_model.stop_recording():
        raise CommandRefused("Stop refused; see the app log")
    return {"recordingState": app_model.session_recording_status.value}


# --- calibration -----------------------------------------------------------------------

@_command("live3d.set", help="switch live 3D on or off (data: enabled)")
def _live3d(app_model, data):
    if "enabled" not in data:
        raise CommandRefused("live3d.set needs enabled: true or false")
    try:
        app_model.live_3d_enabled = bool(data["enabled"])
    except RuntimeError as err:
        raise CommandRefused(str(err)) from err
    return {"live3d": bool(app_model.live_3d_enabled), "dcsState": app_model.dcs_state.value}


@_command("calib.list", help="the calibration library's entries")
def _calib_list(app_model, data):
    from reachaq.inference.multires_calibration.library import list_entries

    entries = list_entries(app_model.calibration_library_root)
    return {"entries": [
        {"id": e.id, "created": e.created.isoformat(), "cameras": list(e.cameras), "verdict": e.verdict,
         "active": bool(e.active), "uncalibrated": dict(e.uncalibrated), "path": e.path.as_posix()}
        for e in entries
    ]}


@_command("calib.activate", help="make a library entry the active calibration (data: id)")
def _calib_activate(app_model, data):
    import getpass

    calibration_id = str(data.get("id") or "")
    if not calibration_id:
        raise CommandRefused("calib.activate needs id")
    refusal = app_model.set_active_calibration(calibration_id, by=f"reachaq-ctl:{getpass.getuser()}")
    if refusal is not None:
        raise CommandRefused(refusal)
    index = app_model.active_calibration_index
    return {"activeId": None if index is None else index.id, "dcsState": app_model.dcs_state.value}


@_command("calib.dcs", confirm=(MOTION,), long_running=True,
          help="Calibrate Coordinate System (data: duration, path, overwrite, dryRun); the pellet must be "
               "presented, and the spoon arm and the cap move first")
def _calib_dcs(app_model, data):
    from reachaq.app.model.dcs_calibration import DEFAULT_DCS_DURATION, DcsFailure, run_dcs

    try:
        duration = DEFAULT_DCS_DURATION if data.get("duration") is None else float(data["duration"])
        if not 0 < duration <= 60:
            raise CommandRefused("duration must be more than 0 and at most 60 seconds")
        return run_dcs(app_model, duration=duration,
                       save_path=data.get("path"), overwrite=bool(data.get("overwrite")),
                       dry_run=bool(data.get("dryRun")))
    except DcsFailure as err:
        raise CommandRefused(str(err), None if err.stats is None else {"stats": err.stats}) from err


@_command("calib.make3d", confirm=(MOTION,), long_running=True,
          help="Make 3D calibration (data: cameras, moveList, rescout, acceptScoutAdvice, activate)")
def _calib_make3d(app_model, data):
    from reachaq.app.model.calibration_3d_run import Calibration3dRefused, run_3d_calibration

    try:
        return run_3d_calibration(
            app_model, cameras=data.get("cameras"), move_list=data.get("moveList") or "handwritten",
            rescout=bool(data.get("rescout")), accept_scout_advice=bool(data.get("acceptScoutAdvice")),
            activate=data.get("activate") or "never")
    except Calibration3dRefused as err:
        raise CommandRefused(str(err)) from err


# --- stage and pellet ------------------------------------------------------------------

@_command("stage.stop", help="ESTOP every pellet axis now (operator STOP; no confirmation)")
def _stage_stop(app_model, data):
    from reachaq.app.model.hardware_model import OPERATOR_STOP_REASON

    hardware = app_model.hardware
    if not hardware.estop(OPERATOR_STOP_REASON):
        data = {"sent": False, "recorded": hardware.estop_active}
        if not hardware.estop_active:
            raise CommandRefused("STOP was not sent: the pellet board is not in use on this rig", data)
        raise CommandRefused(
            "STOP could not be sent to the pellet board, so the stage may still be moving if it was. "
            "The stop is recorded and holds: the app will not home the stage until Refresh Hardware", data)
    return {"sent": True}


#: How long a pellet command may wait for the behavior thread to run its transition.
PELLET_TRANSITION_TIMEOUT_S = 10.0


def _pellet_transition(app_model, trigger: str, **kwargs) -> Dict[str, Any]:
    """Run the pellet machine's `trigger` as the GUI's button does, and say what happened.

    The GUI calls the machine's relayed trigger, which queues the transition to the behavior
    thread and returns before it runs, so its return value says nothing (a send that went out
    read as refused). Here the transition's own event is triggered on that same thread and its
    outcome brought back: False when the machine's conditions refuse it, the exception when
    the transition cannot run (a wrong state, or the device refusing the command)."""
    from reachaq.behavior import BehaviorAlgorithm

    pellet = app_model.behavior.system_machine.pellet
    event = pellet.machine.events[trigger]
    outcome: Dict[str, Any] = {}
    done = threading.Event()
    # A call the behavior thread reaches only after the caller gave up must not run: the caller
    # was told it did not, and a retry would otherwise move the stage twice.
    state_lock = threading.Lock()
    state = {"cancelled": False, "started": False}

    def run():
        with state_lock:
            if state["cancelled"]:
                logger.warning("pellet %s: dropped, the caller gave up waiting for it", trigger)
                return
            state["started"] = True
        try:
            outcome["ok"] = bool(event.trigger(pellet, **kwargs))
        except Exception as err:  # reported to the caller, not raised on the behavior thread
            outcome["error"] = f"{type(err).__name__}: {err}"
        finally:
            done.set()

    BehaviorAlgorithm.put_func_call(run, wait=False)
    if not done.wait(PELLET_TRANSITION_TIMEOUT_S):
        with state_lock:
            started = state["started"]
            if not started:
                state["cancelled"] = True
        if not started:
            raise CommandRefused(f"pellet {trigger}: the behavior thread did not run it within "
                                 f"{PELLET_TRANSITION_TIMEOUT_S:.0f} s; it was cancelled and will not run")
        # Started just before the deadline: it is running, so its outcome is worth the wait.
        done.wait()
    if "error" in outcome:
        raise CommandRefused(f"pellet {trigger} refused: {outcome['error']}{_refusal_detail(app_model)}")
    if not outcome["ok"]:
        raise CommandRefused(f"pellet {trigger} refused by the pellet machine in state {pellet.state}")
    return {"sent": True, "state": str(pellet.state)}


@_command("stage.home", confirm=(MOTION,), help="Hardware Control ▸ Home (releases an operator STOP)")
def _stage_home(app_model, data):
    _require_manual_commands(app_model)
    hardware = app_model.hardware
    if hardware.estop_active:
        # As operator_actions.stage_home: after a STOP only the operator's home releases the latch.
        return _token(hardware.home_after_estop(), "Home", app_model)
    return _pellet_transition(app_model, "move_home", force=True)


@_command("stage.set", confirm=(MOTION,),
          help="set the send position x, y, z (motor mm, or DCS mm with dcs: true); all axes or none")
def _stage_set(app_model, data):
    try:
        values = [float(data[axis]) for axis in "xyz"]
    except (KeyError, TypeError, ValueError):
        raise CommandRefused("stage.set needs numbers x, y and z") from None
    hardware = app_model.hardware
    if data.get("dcs"):
        cfg = app_model.behavior.algorithm.diamond_triangle_config
        if cfg is None or not cfg.fully_valid:
            raise CommandRefused("DCS values need a valid, current coordinate system (calib dcs)")
        # As set_dcs_x/y/z: each axis converted on its own.
        targets = [cfg.diamond_to_motor(Offset3DTuple(*(v if i == axis else 0 for i in range(3))))[axis]
                   for axis, v in enumerate(values)]
    else:
        targets = values
    outside = [f"{'xyz'[i]}={t:.2f}" for i, t in enumerate(targets)
               if not math.isfinite(t) or not STAGE_SET_MIN <= t <= STAGE_SET_MAX]
    if outside:
        raise CommandRefused(
            f"outside Hardware Control's range [{STAGE_SET_MIN}, {STAGE_SET_MAX}] mm: {', '.join(outside)}")
    _require_manual_commands(app_model)
    if hardware.refuse_xyz_outside_travel(targets):
        raise CommandRefused("outside the configured travel; nothing was set (see the app log)")
    tokens = []
    for axis, target in zip("xyz", targets):
        token = getattr(hardware, f"set_{axis}")(target, sender=API_SET_SENDER)
        if token is None:
            sent = ", ".join("xyz"[:len(tokens)]) or "none"
            raise CommandRefused(f"SET {axis.upper()} refused{_refusal_detail(app_model)}; "
                                 f"already sent: {sent} (the set position is now mixed; set again)")
        tokens.append(str(token))
    return {"sent": True, "motorTarget": targets, "tokens": tokens}


def _pellet(name: str, trigger: str, help: str, **kwargs):
    @_command(f"pellet.{name}", confirm=(MOTION,), help=help)
    def handler(app_model, data):
        _require_manual_commands(app_model)
        return _pellet_transition(app_model, trigger, force=True, **kwargs)
    return handler


_pellet("load", "load_pellet", "Load", reason="api")
_pellet("retract", "move_retract", "Retract")
_pellet("release", "release_pellet", "Release")
_pellet("cover", "cover_pellet", "Cover")


@_command("pellet.send", confirm=(MOTION,), extra_confirm=_record_confirmations, help="Send (present the pellet)")
def _pellet_send(app_model, data):
    _require_manual_commands(app_model)
    if app_model.selected_ordered_protocol is None or not app_model.behavior.algorithm.is_in_session:
        return _pellet_transition(app_model, "send_pellet", force=True)
    # In a session with an ordered protocol, Send runs the row's trial, stimulus included: its
    # preparation runs on a thread of its own, so this says only that it was handed over.
    if not app_model.request_pellet_send(force=True):
        raise CommandRefused(f"the protocol's trial send was refused{_refusal_detail(app_model)}")
    return {"sent": True, "protocolTrial": True}


# --- dispatch --------------------------------------------------------------------------

def _response(request: ApiCommandRequest, result: ApiCommandRequestResult, *, data=None,
              message: Optional[str] = None,
              error: ApiCommandRequestErrorKind = ApiCommandRequestErrorKind.NONE) -> ApiCommandRequestResponse:
    if message is not None and error is ApiCommandRequestErrorKind.NONE:
        error = ApiCommandRequestErrorKind.COMMAND_ERROR
    return ApiCommandRequestResponse(nonce=request.nonce, command=request.command, result=result,
                                     data=data, error_code=error, error_message=message)


def _run(app_model, request, command: RemoteCommand, data) -> ApiCommandRequestResponse:
    try:
        result = command.handler(app_model, data)
    except CommandRefused as err:
        logger.warning("API %s refused: %s", command.name, err)
        return _response(request, ApiCommandRequestResult.FAILED, message=str(err), data=err.data)
    except Exception as err:
        logger.exception("API %s failed: %s", command.name, err)
        return _response(request, ApiCommandRequestResult.EXCEPTION, message=f"{type(err).__name__}: {err}",
                         error=ApiCommandRequestErrorKind.SYSTEM_ERROR)
    logger.notice("API %s done", command.name)
    return _response(request, ApiCommandRequestResult.SUCCESS, data=result)


def handle_remote_command(app_model, request: ApiCommandRequest) -> ApiCommandRequestResponse:
    """Run `request` (USER_DEFINED) and answer it; a long job answers pending and sends its
    final response through the app's RPC service when it ends."""
    name = request.custom_command or ""
    command = COMMANDS.get(name)
    if command is None:
        return _response(request, ApiCommandRequestResult.UNRECOGNIZED,
                         message=f"unknown command {name!r}; known: {', '.join(sorted(COMMANDS))}")
    data = request.data if request.data is not None else {}
    if not isinstance(data, dict):
        return _response(request, ApiCommandRequestResult.FAILED, message="data must be a JSON object")
    confirmed = set(data.get("confirm") or ())
    needed = set(command.confirm)
    if command.extra_confirm is not None:
        needed |= set(command.extra_confirm(app_model))
    missing = sorted(needed - confirmed)
    if missing:
        return _response(request, ApiCommandRequestResult.FAILED,
                         message=f"{name} needs confirmation: {', '.join(missing)} "
                                 f"(reachaq-ctl: {' '.join('--confirm-' + m for m in missing)})")
    logger.notice("API %s data=%s", name, {k: v for k, v in data.items() if k != "confirm"})
    if not command.long_running:
        return _run(app_model, request, command, data)

    global _job_name
    if not _job_lock.acquire(blocking=False):
        return _response(request, ApiCommandRequestResult.FAILED,
                         message=f"{name} refused: {_job_name or 'another long command'} is still running")
    _job_name = name

    def execute():
        global _job_name
        try:
            response = _run(app_model, request, command, data)
        finally:
            _job_name = None
            _job_lock.release()
        rpc = app_model.rpc_service
        if rpc is not None:
            rpc.send_command_result(response)

    threading.Thread(target=execute, daemon=True, name=f"Api-{name}").start()
    return _response(request, ApiCommandRequestResult.PENDING_WITH_NOTIFICATION)
