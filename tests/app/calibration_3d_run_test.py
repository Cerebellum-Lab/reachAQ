"""Make 3D calibration without the GUI (calibration_3d_run), and the operator actions the
GUI and the local API share (operator_actions, camera_setup_check.current_frames)."""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reachaq.core.event.api_event_kind import ApiEventKind
from reachaq.app.model import calibration_3d_run, operator_actions
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
from reachaq.app.model.calibration_3d_run import Calibration3dRefused, choose_cameras, run_3d_calibration
from reachaq.app.model.camera_setup_check import current_frames


def _camera(name, *, primary=False, enabled=True, scheme="spinnaker"):
    return SimpleNamespace(name=name, is_primary=primary, is_enabled=enabled,
                           active_config=SimpleNamespace(scheme=scheme))


class _App:
    def __init__(self, cameras, *, status=AppModelStatus.IDLE, started=False,
                 recording=SessionRecordingStatus.READY, location="/cfg"):
        self.cameras = cameras
        self._status = status
        self.statuses = []
        self.acquisition_started = started
        self.session_recording_status = recording
        self.preferences = SimpleNamespace(configuration_location=location)
        self.reloaded = []

    @property
    def status(self):
        return self._status

    @status.setter
    def status(self, value):
        self.statuses.append(value)
        self._status = value

    def reload_calib(self, folder):
        self.reloaded.append(folder)


CAMERAS = [_camera("left"), _camera("right", primary=True), _camera("stimCam", scheme="random"),
           _camera("camera4"), _camera("off", enabled=False)]


def test_all_usable_cameras_primary_first():
    assert [c.name for c in choose_cameras(_App(CAMERAS), None)] == ["right", "left", "camera4"]


def test_named_cameras_in_the_gui_order():
    assert [c.name for c in choose_cameras(_App(CAMERAS), ["camera4", "right"])] == ["right", "camera4"]


@pytest.mark.parametrize("names, message", [
    (["left", "nope"], "unknown camera"),
    (["left", "stimCam"], "stimCam (no hardware (scheme random))"),
    (["left", "off"], "off (disabled)"),
    (["left"], "2 to 6 cameras"),
])
def test_bad_camera_choices_are_refused(names, message):
    with pytest.raises(Calibration3dRefused, match=message.replace("(", r"\(").replace(")", r"\)")):
        choose_cameras(_App(CAMERAS), names)


@pytest.mark.parametrize("app, message", [
    (_App(CAMERAS, status=AppModelStatus.RUNNING, started=True), "System Mode Idle"),
    (_App(CAMERAS, recording=SessionRecordingStatus.RECORDING), "session is recording"),
])
def test_it_needs_an_idle_app(app, message):
    with pytest.raises(Calibration3dRefused, match=message):
        run_3d_calibration(app, make_calibration=pytest.fail)


@pytest.fixture
def produced():
    index = SimpleNamespace(id="a" * 32)

    def report(verdict):
        return SimpleNamespace(verdict=verdict, to_text=lambda: f"verdict {verdict}")
    return index, report


@pytest.fixture
def installs(monkeypatch):
    seen = []

    def install(new_dir, index, report, location, *, ask_override, ask_activate):
        seen.append(dict(override=ask_override(), location=location))
        if report.verdict == "fail" and not seen[-1]["override"]:
            return None
        activate = ask_activate()
        seen[-1]["activate"] = activate
        return Path("/cfg/calibrations") / index.id, report, activate

    monkeypatch.setattr(calibration_3d_run, "install_new_calibration", install)
    return seen


@pytest.mark.parametrize("policy, verdict, active", [
    ("never", "pass", False), ("if-pass", "pass", True), ("if-pass", "warn", False),
    ("always", "warn", True), ("always", "pass", True),
])
def test_the_activation_policy(produced, installs, policy, verdict, active):
    index, report = produced
    app, events, calls = _App(CAMERAS), [], []

    def make(app_model, cameras, **kwargs):
        calls.append(([c.name for c in cameras], kwargs))
        assert app_model.status is AppModelStatus.CALIBRATION_3D
        return Path("/session"), Path("/session/new"), index, report(verdict)

    result = run_3d_calibration(app, cameras=["left", "right"], activate=policy, move_list="scout", rescout=True,
                                make_calibration=make, post_event=lambda kind, *a: events.append(kind))
    assert calls == [(["right", "left"], dict(move_list="scout", confirm_scout=calls[0][1]["confirm_scout"],
                                               capture_references=False, rescout=True))]
    assert result["active"] is active and result["installed"] is True and result["verdict"] == verdict
    assert app.reloaded == ([Path("/cfg/calibrations") / index.id] if active else [])
    assert app.status is AppModelStatus.IDLE
    assert events == [ApiEventKind.calibration3dCompleted]
    assert installs[0]["override"] is False and installs[0]["location"] == Path("/cfg")


def test_a_failed_calibration_is_never_installed_from_here(produced, installs):
    index, report = produced
    result = run_3d_calibration(_App(CAMERAS), activate="always", post_event=lambda *a: None,
                                make_calibration=lambda *a, **k: (None, Path("/n"), index, report("fail")))
    assert result["installed"] is False and result["active"] is False and result["verdict"] == "fail"


def test_scout_advice_is_declined_unless_accepted(produced, installs):
    index, report = produced
    answers = []

    def make(app_model, cameras, *, confirm_scout, **kwargs):
        answers.append(confirm_scout({"left": "saw too little"}))
        return None, Path("/n"), index, report("pass")

    for accept in (False, True):
        result = run_3d_calibration(_App(CAMERAS), accept_scout_advice=accept, post_event=lambda *a: None,
                                    make_calibration=make)
        assert result["scoutAdvice"] == {"left": "saw too little"}
    assert answers == [False, True]


def test_a_failure_gives_the_status_back_then_posts_failed(installs):
    app, events = _App(CAMERAS), []

    def make(*a, **k):
        raise RuntimeError("the board was not seen")

    with pytest.raises(Calibration3dRefused, match="the board was not seen"):
        run_3d_calibration(app, make_calibration=make,
                           post_event=lambda kind, *a: events.append((kind, app.status)))
    assert events == [(ApiEventKind.calibration3dFailed, AppModelStatus.IDLE)]


def test_a_reload_that_fails_completes_but_says_restart(produced, installs):
    # As the GUI: installed is completed, and the operator is told to restart.
    index, report = produced
    app, events = _App(CAMERAS), []

    def reload_fails(folder):
        raise OSError("preset gone")

    app.reload_calib = reload_fails
    with pytest.raises(Calibration3dRefused, match="could not be loaded: preset gone. Restart the app"):
        run_3d_calibration(app, activate="always", post_event=lambda kind, *a: events.append(kind),
                           make_calibration=lambda *a, **k: (None, Path("/n"), index, report("pass")))
    assert events == [ApiEventKind.calibration3dCompleted]
    assert app.status is AppModelStatus.IDLE


# --- operator_actions ------------------------------------------------------------------

def _refresh_app(*, started=False, status=AppModelStatus.IDLE, recording=SessionRecordingStatus.READY):
    return SimpleNamespace(acquisition_started=started, status=status, session_recording_status=recording,
                           retry_failed_subsystems=lambda: "retried", refresh_hardware_bindings=lambda: "rebound")


@pytest.mark.parametrize("app, refusal, message", [
    (_refresh_app(), None, "rebound"),
    (_refresh_app(started=True, status=AppModelStatus.RUNNING), None, "retried"),
    (_refresh_app(started=True, recording=SessionRecordingStatus.RECORDING), "during recording", None),
    (_refresh_app(status=AppModelStatus.CALIBRATION_3D), "System Mode is changing", None),
])
def test_refresh_hardware_refuses_and_runs_as_the_gui_did(app, refusal, message):
    got = operator_actions.hardware_refresh_refusal(app)
    if refusal is None:
        assert got is None and operator_actions.refresh_hardware(app) == message
    else:
        assert refusal in got


def test_one_hardware_refresh_at_a_time():
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return "rebound"

    app = _refresh_app()
    app.refresh_hardware_bindings = slow
    worker = threading.Thread(target=operator_actions.refresh_hardware, args=(app,))
    worker.start()
    try:
        assert started.wait(5)
        assert operator_actions.hardware_refresh_refusal(app) == operator_actions.REFRESH_IN_PROGRESS
        with pytest.raises(RuntimeError, match="already in progress"):
            operator_actions.refresh_hardware(app)
    finally:
        release.set()
        worker.join(5)
    assert operator_actions.hardware_refresh_refusal(app) is None


@pytest.mark.parametrize("estop, expected", [(True, "home_after_estop"), (False, "move_home")])
def test_home_releases_a_stop_only_when_there_is_one(estop, expected):
    calls = []
    app = SimpleNamespace(
        hardware=SimpleNamespace(estop_active=estop, home_after_estop=lambda: calls.append("home_after_estop") or 1),
        behavior=SimpleNamespace(system_machine=SimpleNamespace(pellet=SimpleNamespace(
            move_home=lambda *, force: calls.append("move_home") or force))))
    assert operator_actions.stage_home(app)
    assert calls == [expected]


# --- current frames --------------------------------------------------------------------

@pytest.mark.parametrize("hardware, reason", [
    (dict(pellet_version=""), "not connected"),
    (dict(pellet_ready=False), "still connecting"),
    (dict(pellet_commands_allowed=False), "firmware"),
    (dict(pending_tokens=["t"]), "still running"),
    ({}, None),
])
def test_manual_commands_follow_the_panels_rule(hardware, reason):
    state = dict(pellet_version="2.4.0", pellet_ready=True, pellet_commands_allowed=True, pending_tokens=[])
    state.update(hardware)
    got = operator_actions.manual_command_refusal(SimpleNamespace(hardware=SimpleNamespace(**state)))
    assert (got is None) if reason is None else (reason in got)


def test_a_cancelled_dcs_capture_never_reports_done(app_model, monkeypatch):
    from reachaq.app.model.dcs_calibration import DcsCapture

    monkeypatch.setattr("reachaq.app.model.dcs_calibration.set_delivery_arms", lambda *args: {})
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    done = []
    capture = DcsCapture(app_model, duration=60, timeout=60, on_done=lambda: done.append(1))
    capture.start()
    capture._arms_thread.join(5)
    capture.cancel()
    capture._finish()  # the timeout firing late
    capture.stop()
    capture.restore_status()
    assert done == []


def test_the_model_keeps_each_cameras_newest_frame(app_model):
    camera = app_model.cameras[0]
    assert camera.latest_frame() is None
    frame = np.zeros((4, 6), dtype=np.uint8)
    camera.refresh_image(frame)
    assert camera.latest_frame() is frame
    assert camera.latest_frame(max_age=-1) is None, "an old frame is not a current one"
    assert current_frames(app_model) == {camera.name: frame}



class _Listener:
    def __init__(self):
        self.heard = []

    def on_refresh(self, running):
        self.heard.append(running)


def test_a_refresh_is_heard_starting_and_ending_and_weakly():
    import gc

    listener = _Listener()
    operator_actions.add_refresh_listener(listener.on_refresh)
    try:
        assert operator_actions.refresh_hardware(_refresh_app()) == "rebound"
        assert listener.heard == [True, False]
    finally:
        operator_actions.remove_refresh_listener(listener.on_refresh)
    operator_actions.refresh_hardware(_refresh_app())
    assert listener.heard == [True, False], "removed"
    gone = _Listener()
    operator_actions.add_refresh_listener(gone.on_refresh)
    del gone
    gc.collect()
    operator_actions.refresh_hardware(_refresh_app())  # a listener that is gone is skipped


def test_a_refresh_waits_for_nidaq_discovery():
    app = _refresh_app()
    with operator_actions.nidaq_discovery():
        assert operator_actions.hardware_refresh_refusal(app) == operator_actions.NIDAQ_DISCOVERY_IN_PROGRESS
        with pytest.raises(RuntimeError, match="NI-DAQ discovery"):
            operator_actions.refresh_hardware(app)
    assert operator_actions.hardware_refresh_refusal(app) is None
    assert not operator_actions.refresh_in_progress()



def test_a_discovery_and_a_refresh_never_both_go_ahead():
    assert operator_actions.begin_nidaq_discovery() is None
    try:
        assert operator_actions.begin_nidaq_discovery() == operator_actions.NIDAQ_DISCOVERY_IN_PROGRESS
        assert operator_actions.hardware_refresh_refusal(_refresh_app()) == operator_actions.NIDAQ_DISCOVERY_IN_PROGRESS
    finally:
        operator_actions.end_nidaq_discovery()
    with operator_actions._refresh_lock:
        assert operator_actions.begin_nidaq_discovery() == operator_actions.REFRESH_IN_PROGRESS
    assert not operator_actions.nidaq_discovery_in_progress(), "a refused discovery holds nothing"
