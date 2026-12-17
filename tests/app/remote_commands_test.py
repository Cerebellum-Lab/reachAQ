"""The local API's operator commands (app/model/remote_commands.py) against the app model."""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from reachaq.core.api import ApiCommand, ApiCommandRequest, ApiCommandRequestResult
from reachaq.app.model import remote_commands
from reachaq.app.model.camera_setup_check import CameraSetupCheck
from reachaq.app.model.hardware_model import OPERATOR_STOP_REASON
from reachaq.app.model.remote_commands import COMMANDS, handle_remote_command


def _request(name, data=None, nonce="n1"):
    return ApiCommandRequest(command=ApiCommand.USER_DEFINED, nonce=nonce, custom_command=name, data=data)


def _call(app_model, name, data=None, **kwargs):
    return handle_remote_command(app_model, _request(name, data, **kwargs))


def _motion(**data):
    return {"confirm": ["motion"], **data}


@pytest.fixture
def manual_ok(monkeypatch):
    """Hardware Control's manual commands available (board connected, ready, nothing in flight)."""
    monkeypatch.setattr("reachaq.app.model.operator_actions.manual_command_refusal", lambda app: None)


def test_every_command_that_moves_the_stage_needs_motion_and_stop_needs_nothing():
    moving = {"capture.start", "hardware.refresh", "record.start", "calib.dcs", "calib.make3d", "stage.home", "stage.set",
              "pellet.load", "pellet.send", "pellet.retract", "pellet.release", "pellet.cover"}
    assert {name for name, c in COMMANDS.items() if "motion" in c.confirm} == moving
    assert COMMANDS["stage.stop"].confirm == frozenset()


def test_an_unknown_command_is_unrecognized(app_model):
    rsp = _call(app_model, "stage.fly")
    assert rsp.result is ApiCommandRequestResult.UNRECOGNIZED
    assert "stage.home" in rsp.error_message


def test_data_must_be_an_object(app_model):
    rsp = _call(app_model, "status", data=[1, 2])
    assert rsp.result is ApiCommandRequestResult.FAILED


@pytest.mark.parametrize("name", ["stage.home", "stage.set", "pellet.send", "capture.start", "calib.make3d"])
def test_a_motion_command_without_its_confirmation_is_refused_before_it_runs(app_model, name, monkeypatch):
    ran = []
    monkeypatch.setitem(COMMANDS, name, COMMANDS[name].__class__(
        name, lambda *a: ran.append(1), COMMANDS[name].confirm, COMMANDS[name].long_running))
    rsp = _call(app_model, name, {"confirm": ["laser"]})
    assert rsp.result is ApiCommandRequestResult.FAILED
    assert "needs confirmation: motion" in rsp.error_message and "--confirm-motion" in rsp.error_message
    assert ran == []


def test_the_user_defined_request_reaches_the_registry_through_the_app_model(app_model):
    rsp = app_model._handle_rpc_service_command(_request("status"))
    assert rsp.result is ApiCommandRequestResult.SUCCESS
    assert rsp.nonce == "n1" and rsp.command is ApiCommand.USER_DEFINED


def test_status_reports_calibration_dcs_and_stage(app_model):
    data = _call(app_model, "status").data
    assert data["appStatus"] == app_model.status.value
    assert data["calibration"]["dcsState"] == app_model.dcs_state.value
    assert set(data["stage"]) >= {"connected", "estop", "axesNeedingHome", "position", "setPosition"}
    assert "acquisition_state" in data


def test_stage_stop_is_the_operator_stop(app_model, monkeypatch):
    estop = mock.Mock(return_value=True)
    monkeypatch.setattr(app_model.hardware, "estop", estop)
    rsp = _call(app_model, "stage.stop")
    assert rsp.result is ApiCommandRequestResult.SUCCESS
    estop.assert_called_once_with(OPERATOR_STOP_REASON)


def test_stage_stop_with_no_board_fails_but_says_that_it_holds(app_model):
    # Not a success: if the stage was moving, nothing stopped it.
    assert app_model.hardware.requires_connection and not app_model.hardware.connected
    rsp = _call(app_model, "stage.stop")

    assert rsp.result is ApiCommandRequestResult.FAILED
    assert "recorded and holds" in rsp.error_message and "may still be moving" in rsp.error_message
    assert "Refresh Hardware" in rsp.error_message
    assert rsp.data == {"sent": False, "recorded": True}
    assert app_model.hardware.pellet_estop["kind"] == "operator"


def test_stage_stop_on_a_rig_without_a_pellet_board_says_so(app_model):
    app_model.hardware._pellet_controller_enabled = False
    rsp = _call(app_model, "stage.stop")

    assert rsp.result is ApiCommandRequestResult.FAILED
    assert "not in use" in rsp.error_message and rsp.data == {"sent": False, "recorded": False}


def test_stage_home_releases_an_operator_stop_as_the_gui_home_does(manual_ok, app_model, monkeypatch):
    monkeypatch.setattr(type(app_model.hardware), "estop_active", property(lambda self: True))
    monkeypatch.setattr(app_model.hardware, "home_after_estop", lambda: "tok")
    rsp = _call(app_model, "stage.home", _motion())
    assert rsp.result is ApiCommandRequestResult.SUCCESS and rsp.data["token"] == "tok"


def test_home_runs_the_machines_own_transition(manual_ok, app_model, monkeypatch):
    # The real pellet machine on the fixture's board: the transition's outcome comes back,
    # not the relayed trigger's empty answer (which read a home that went out as refused).
    monkeypatch.setattr(type(app_model.hardware), "estop_active", property(lambda self: False))
    rsp = _call(app_model, "stage.home", _motion())
    assert rsp.result is ApiCommandRequestResult.SUCCESS, rsp.error_message
    assert rsp.data["sent"] is True and "home" in rsp.data["state"]


@pytest.fixture
def sets(app_model, monkeypatch):
    calls = []
    for axis in "xyz":
        monkeypatch.setattr(app_model.hardware, f"set_{axis}",
                            lambda value, *, sender, axis=axis: calls.append((axis, value, sender)) or f"t{axis}")
    return calls


def test_stage_set_sets_all_three_axes(manual_ok, app_model, sets, monkeypatch):
    monkeypatch.setattr(app_model.hardware, "refuse_xyz_outside_travel", lambda xyz: False)
    rsp = _call(app_model, "stage.set", _motion(x=1, y=2.5, z=3))
    assert rsp.result is ApiCommandRequestResult.SUCCESS
    assert sets == [("x", 1.0, "API-Set"), ("y", 2.5, "API-Set"), ("z", 3.0, "API-Set")]


def test_stage_set_outside_the_travel_sets_no_axis(manual_ok, app_model, sets, monkeypatch):
    monkeypatch.setattr(app_model.hardware, "refuse_xyz_outside_travel", lambda xyz: True)
    rsp = _call(app_model, "stage.set", _motion(x=1, y=2, z=3))
    assert rsp.result is ApiCommandRequestResult.FAILED and sets == []


@pytest.mark.parametrize("data", [dict(x=-1, y=0, z=0), dict(x=0, y=36, z=0), dict(x=0, y=0), dict(x="a", y=0, z=0)])
def test_stage_set_refuses_what_hardware_control_cannot_enter(app_model, sets, data):
    rsp = _call(app_model, "stage.set", _motion(**data))
    assert rsp.result is ApiCommandRequestResult.FAILED and sets == []


def test_stage_set_in_dcs_needs_a_current_coordinate_system(app_model, sets, monkeypatch):
    monkeypatch.setattr(app_model.behavior.algorithm, "diamond_triangle_config", None, raising=False)
    rsp = _call(app_model, "stage.set", _motion(x=1, y=2, z=3, dcs=True))
    assert rsp.result is ApiCommandRequestResult.FAILED and "coordinate system" in rsp.error_message
    assert sets == []


@pytest.mark.parametrize("name, attribute", [
    ("load", "load_pellet"), ("retract", "move_retract"), ("release", "release_pellet"), ("cover", "cover_pellet"),
])
def test_pellet_commands_are_the_buttons_forced(manual_ok, app_model, monkeypatch, name, attribute):
    calls = []
    monkeypatch.setattr(remote_commands, "_pellet_transition",
                        lambda app, trigger, **kw: calls.append((trigger, kw)) or {"sent": True})
    rsp = _call(app_model, f"pellet.{name}", _motion())
    assert rsp.result is ApiCommandRequestResult.SUCCESS
    assert calls[0][0] == attribute and calls[0][1]["force"] is True


def test_pellet_send_outside_a_protocol_session_is_the_machines_send(manual_ok, app_model, monkeypatch):
    calls = []
    monkeypatch.setattr(remote_commands, "_pellet_transition",
                        lambda app, trigger, **kw: calls.append(trigger) or {"sent": True})
    monkeypatch.setattr(app_model, "request_pellet_send", pytest.fail)
    assert _call(app_model, "pellet.send", _motion()).result is ApiCommandRequestResult.SUCCESS
    assert calls == ["send_pellet"]


def test_pellet_send_in_a_protocol_session_runs_the_trial(manual_ok, app_model, monkeypatch):
    monkeypatch.setattr(type(app_model), "selected_ordered_protocol", property(lambda self: object()))
    monkeypatch.setattr(type(app_model.behavior.algorithm), "is_in_session", property(lambda self: True))
    monkeypatch.setattr(remote_commands, "_stimulus_rows_enabled", lambda app: False)
    monkeypatch.setattr(app_model, "request_pellet_send", lambda *, force: force)
    rsp = _call(app_model, "pellet.send", _motion())
    assert rsp.result is ApiCommandRequestResult.SUCCESS and rsp.data["protocolTrial"] is True
    monkeypatch.setattr(app_model, "request_pellet_send", lambda *, force: False)
    assert _call(app_model, "pellet.send", _motion()).result is ApiCommandRequestResult.FAILED


class _Event:
    def __init__(self, result):
        self.result, self.calls = result, []

    def trigger(self, model, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _machine_app(monkeypatch, event, *, run=True):
    from reachaq.behavior import BehaviorAlgorithm

    pellet = SimpleNamespace(machine=SimpleNamespace(events={"send_pellet": event}), state="HOME")
    queued = []
    monkeypatch.setattr(BehaviorAlgorithm, "put_func_call",
                        classmethod(lambda cls, func, *a, **k: func() if run else queued.append(func)))
    monkeypatch.setattr(remote_commands, "PELLET_TRANSITION_TIMEOUT_S", 0.2)
    return SimpleNamespace(behavior=SimpleNamespace(system_machine=SimpleNamespace(pellet=pellet)),
                           hardware=SimpleNamespace(last_command_refusal="travel"))


@pytest.mark.parametrize("result, message", [
    (True, None),
    (False, "refused by the pellet machine in state HOME"),
    (RuntimeError("Can't trigger event send_pellet from state SENDING"), "Can't trigger event"),
])
def test_a_pellet_transition_reports_what_the_machine_did(monkeypatch, result, message):
    event = _Event(result)
    app = _machine_app(monkeypatch, event)
    if message is None:
        assert remote_commands._pellet_transition(app, "send_pellet", force=True) == {"sent": True, "state": "HOME"}
    else:
        with pytest.raises(remote_commands.CommandRefused, match=message):
            remote_commands._pellet_transition(app, "send_pellet", force=True)
    assert event.calls == [{"force": True}]


def test_a_pellet_transition_the_behavior_thread_never_runs_is_not_called_sent(monkeypatch):
    app = _machine_app(monkeypatch, _Event(True), run=False)
    with pytest.raises(remote_commands.CommandRefused, match="did not run it"):
        remote_commands._pellet_transition(app, "send_pellet", force=True)


def test_live3d_set_switches_and_reports(app_model):
    rsp = _call(app_model, "live3d.set", {"enabled": False})
    assert rsp.result is ApiCommandRequestResult.SUCCESS and rsp.data["live3d"] is False
    assert app_model.live_3d_enabled is False
    assert _call(app_model, "live3d.set", {}).result is ApiCommandRequestResult.FAILED


def test_calib_activate_gives_the_models_refusal(app_model):
    rsp = _call(app_model, "calib.activate", {"id": "0" * 32})
    assert rsp.result is ApiCommandRequestResult.FAILED and "was not set active" in rsp.error_message


def test_calib_list_lists_the_library(app_model):
    rsp = _call(app_model, "calib.list")
    assert rsp.result is ApiCommandRequestResult.SUCCESS and isinstance(rsp.data["entries"], list)


@pytest.fixture
def setup_check(monkeypatch):
    def use(check):
        monkeypatch.setattr("reachaq.app.model.camera_setup_check.check_camera_setup", lambda app, frames: check)
    return use


def test_record_refuses_a_setup_difference_unless_accepted(app_model, monkeypatch, setup_check):
    setup_check(CameraSetupCheck(True, ["Added, not in the calibration: camera9"]))
    discard, acknowledge = mock.Mock(), mock.Mock()
    start = mock.Mock(return_value=True)
    monkeypatch.setattr(app_model, "discard_reference_check", discard)
    monkeypatch.setattr(app_model, "acknowledge_setup_difference", acknowledge)
    monkeypatch.setattr(app_model, "start_recording", start)

    rsp = _call(app_model, "record.start", _motion())
    assert rsp.result is ApiCommandRequestResult.FAILED and "camera9" in rsp.error_message
    discard.assert_called_once()
    start.assert_not_called()

    rsp = _call(app_model, "record.start", _motion(acceptSetupDifference=True))
    assert rsp.result is ApiCommandRequestResult.SUCCESS
    acknowledge.assert_called_once()
    start.assert_called_once()


def test_record_with_a_matching_setup_starts_without_acknowledging(app_model, monkeypatch, setup_check):
    setup_check(CameraSetupCheck(False, note="2D only: stimCam (not calibrated)"))
    acknowledge = mock.Mock()
    monkeypatch.setattr(app_model, "acknowledge_setup_difference", acknowledge)
    monkeypatch.setattr(app_model, "start_recording", lambda: True)
    rsp = _call(app_model, "record.start", _motion())
    assert rsp.result is ApiCommandRequestResult.SUCCESS and rsp.data["note"].startswith("2D only")
    acknowledge.assert_not_called()


def test_record_with_a_stimulus_protocol_also_needs_the_laser_confirmation(app_model, monkeypatch, setup_check):
    setup_check(CameraSetupCheck(False))
    monkeypatch.setattr(remote_commands, "_stimulus_rows_enabled", lambda app: True)
    monkeypatch.setattr(app_model, "start_recording", lambda: True)
    rsp = _call(app_model, "record.start", _motion())
    assert rsp.result is ApiCommandRequestResult.FAILED and "--confirm-laser" in rsp.error_message
    rsp = _call(app_model, "record.start", {"confirm": ["motion", "laser"]})
    assert rsp.result is ApiCommandRequestResult.SUCCESS


def test_a_refused_record_gives_the_blockers(app_model, monkeypatch, setup_check):
    setup_check(CameraSetupCheck(False))
    monkeypatch.setattr(app_model, "start_recording", lambda: False)
    monkeypatch.setattr(type(app_model), "recording_blockers", property(lambda self: ("No animal selected",)))
    rsp = _call(app_model, "record.start", _motion())
    assert rsp.result is ApiCommandRequestResult.FAILED and "No animal selected" in rsp.error_message


def test_a_long_job_answers_pending_then_sends_its_result(app_model, monkeypatch):
    sent, done = [], threading.Event()
    rpc = SimpleNamespace(send_command_result=lambda rsp: (sent.append(rsp), done.set()),
                          command_request_delegate=None)
    monkeypatch.setattr(app_model, "_rpc_service", rpc)
    monkeypatch.setattr("reachaq.app.model.dcs_calibration.run_dcs",
                        lambda app, **kw: {"path": "/x.yaml", "kw": kw})
    rsp = _call(app_model, "calib.dcs", _motion(duration=5, overwrite=True), nonce="dcs1")
    assert rsp.result is ApiCommandRequestResult.PENDING_WITH_NOTIFICATION
    assert done.wait(5)
    final, = sent
    assert final.nonce == "dcs1" and final.result is ApiCommandRequestResult.SUCCESS
    assert final.data["kw"]["duration"] == 5.0 and final.data["kw"]["overwrite"] is True


def test_a_long_job_that_is_refused_sends_the_reason(app_model, monkeypatch):
    from reachaq.app.model.dcs_calibration import DcsFailure

    sent, done = [], threading.Event()
    monkeypatch.setattr(app_model, "_rpc_service", SimpleNamespace(
        send_command_result=lambda rsp: (sent.append(rsp), done.set())))

    def refuse(app, **kw):
        raise DcsFailure("live 3D is off")

    monkeypatch.setattr("reachaq.app.model.dcs_calibration.run_dcs", refuse)
    _call(app_model, "calib.dcs", _motion())
    assert done.wait(5)
    assert sent[0].result is ApiCommandRequestResult.FAILED and sent[0].error_message == "live 3D is off"


def test_capture_stop_is_refused_during_a_session(app_model, monkeypatch):
    from reachaq.app.model.app_model_status import SessionRecordingStatus

    sent, done = [], threading.Event()
    monkeypatch.setattr(app_model, "_rpc_service", SimpleNamespace(
        send_command_result=lambda rsp: (sent.append(rsp), done.set())))
    monkeypatch.setattr(type(app_model), "session_recording_status",
                        property(lambda self: SessionRecordingStatus.RECORDING))
    stop = mock.Mock()
    monkeypatch.setattr(app_model, "capture_stop", stop)
    _call(app_model, "capture.stop")
    assert done.wait(5)
    assert sent[0].result is ApiCommandRequestResult.FAILED
    stop.assert_not_called()


def test_manual_commands_wait_for_a_command_in_flight(app_model, sets, monkeypatch):
    hardware_type = type(app_model.hardware)
    monkeypatch.setattr(hardware_type, "pending_tokens", property(lambda self: ["t1"]))
    monkeypatch.setattr(hardware_type, "pellet_version", property(lambda self: "2.4.0"))
    monkeypatch.setattr(hardware_type, "pellet_ready", property(lambda self: True))
    monkeypatch.setattr(hardware_type, "pellet_commands_allowed", property(lambda self: True))
    for name, data in (("stage.home", {}), ("stage.set", dict(x=1, y=1, z=1)), ("pellet.load", {})):
        rsp = _call(app_model, name, _motion(**data))
        assert rsp.result is ApiCommandRequestResult.FAILED and "still running" in rsp.error_message
    assert sets == []


def test_manual_commands_need_the_board(app_model):
    rsp = _call(app_model, "stage.home", _motion())
    assert rsp.result is ApiCommandRequestResult.FAILED and "not connected" in rsp.error_message


def test_send_in_a_stimulus_protocol_needs_the_laser_confirmation(manual_ok, app_model, monkeypatch):
    monkeypatch.setattr(remote_commands, "_stimulus_rows_enabled", lambda app: True)
    monkeypatch.setattr(remote_commands, "_pellet_transition", lambda app, trigger, **kw: {"sent": True})
    rsp = _call(app_model, "pellet.send", _motion())
    assert rsp.result is ApiCommandRequestResult.FAILED and "--confirm-laser" in rsp.error_message
    rsp = _call(app_model, "pellet.send", {"confirm": ["motion", "laser"]})
    assert rsp.result is ApiCommandRequestResult.SUCCESS


def test_one_long_job_at_a_time(app_model, monkeypatch):
    release, sent = threading.Event(), []
    monkeypatch.setattr(app_model, "_rpc_service", SimpleNamespace(send_command_result=sent.append))

    def slow(app, **kw):
        release.wait(5)
        return {}

    monkeypatch.setattr("reachaq.app.model.dcs_calibration.run_dcs", slow)
    try:
        assert _call(app_model, "calib.dcs", _motion()).result is ApiCommandRequestResult.PENDING_WITH_NOTIFICATION
        rsp = _call(app_model, "calib.dcs", _motion(), nonce="n2")
        assert rsp.result is ApiCommandRequestResult.FAILED and "calib.dcs is still running" in rsp.error_message
    finally:
        release.set()
    for _ in range(100):
        if not remote_commands._job_lock.locked():
            break
        threading.Event().wait(0.05)
    assert not remote_commands._job_lock.locked()


@pytest.mark.parametrize("duration", [0, -1, 61])
def test_a_dcs_duration_out_of_range_is_refused(app_model, monkeypatch, duration):
    sent, done = [], threading.Event()
    monkeypatch.setattr(app_model, "_rpc_service", SimpleNamespace(
        send_command_result=lambda rsp: (sent.append(rsp), done.set())))
    monkeypatch.setattr("reachaq.app.model.dcs_calibration.run_dcs", pytest.fail)
    _call(app_model, "calib.dcs", _motion(duration=duration))
    assert done.wait(5) and "duration" in sent[0].error_message


@pytest.mark.parametrize("status", ["calibration_3d", "calibration_dcs"])
def test_capture_start_and_stop_follow_the_system_mode_rule(app_model, monkeypatch, status):
    from reachaq.app.model.app_model_status import AppModelStatus

    monkeypatch.setattr(app_model, "_status", AppModelStatus(status))
    monkeypatch.setattr(app_model, "capture_start", pytest.fail)
    monkeypatch.setattr(app_model, "capture_stop", pytest.fail)
    for name, data in (("capture.start", _motion()), ("capture.stop", {})):
        sent, done = [], threading.Event()
        monkeypatch.setattr(app_model, "_rpc_service", SimpleNamespace(
            send_command_result=lambda rsp, sent=sent, done=done: (sent.append(rsp), done.set())))
        _call(app_model, name, data)
        assert done.wait(5) and sent[0].result is ApiCommandRequestResult.FAILED
        assert status in sent[0].error_message


def test_no_capture_start_during_a_hardware_refresh(app_model):
    from reachaq.app.model import operator_actions

    with operator_actions._refresh_lock:
        assert app_model.capture_start() is False


@pytest.mark.parametrize("data", [None, {}, {"confirm": ["laser"]}, [1]])
def test_the_legacy_start_needs_the_motion_confirmation(app_model, monkeypatch, data):
    monkeypatch.setattr(app_model, "capture_start", pytest.fail)
    request = ApiCommandRequest(command=ApiCommand.START_ACQUISITION, nonce="s1", data=data)
    rsp = app_model._handle_rpc_service_command(request)
    assert rsp.result is ApiCommandRequestResult.FAILED and rsp.nonce == "s1"
    assert "needs confirmation: motion" in rsp.error_message


def test_the_legacy_start_with_the_confirmation_starts(app_model, monkeypatch):
    started, done = [], threading.Event()
    monkeypatch.setattr(app_model, "capture_start", lambda: started.append(1) or True)
    monkeypatch.setattr(app_model, "_rpc_service", SimpleNamespace(send_command_result=lambda rsp: done.set()))
    request = ApiCommandRequest(command=ApiCommand.START_ACQUISITION, nonce="s2", data={"confirm": ["motion"]})
    rsp = app_model._handle_rpc_service_command(request)
    assert rsp.result is ApiCommandRequestResult.PENDING_WITH_NOTIFICATION
    assert done.wait(5) and started == [1]



def test_a_pellet_transition_that_timed_out_never_runs_later(monkeypatch):
    # The behavior thread is held past the timeout; when it frees, the queued call must not move
    # the stage, or a retry would make two.
    event = _Event(True)
    app = _machine_app(monkeypatch, event, run=False)
    from reachaq.behavior import BehaviorAlgorithm
    queued = []
    monkeypatch.setattr(BehaviorAlgorithm, "put_func_call",
                        classmethod(lambda cls, func, *a, **k: queued.append(func)))
    with pytest.raises(remote_commands.CommandRefused, match="cancelled and will not run"):
        remote_commands._pellet_transition(app, "send_pellet", force=True)
    queued[0]()  # the behavior thread gets to it now
    assert event.calls == []


def test_a_pellet_transition_already_running_at_the_deadline_is_waited_for(monkeypatch):
    import threading as _threading

    started, release = _threading.Event(), _threading.Event()

    class _Slow(_Event):
        def trigger(self, model, **kwargs):
            started.set()
            release.wait(5)
            return super().trigger(model, **kwargs)

    event = _Slow(True)
    app = _machine_app(monkeypatch, event, run=False)
    from reachaq.behavior import BehaviorAlgorithm
    monkeypatch.setattr(BehaviorAlgorithm, "put_func_call",
                        classmethod(lambda cls, func, *a, **k: _threading.Thread(target=func, daemon=True).start()))
    _threading.Timer(0.4, release.set).start()  # finishes after the 0.2 s deadline
    assert remote_commands._pellet_transition(app, "send_pellet", force=True)["sent"] is True
    assert started.is_set() and event.calls == [{"force": True}]


def test_a_dcs_run_moves_the_arms_so_it_needs_the_motion_confirmation(app_model, monkeypatch):
    monkeypatch.setattr("reachaq.app.model.dcs_calibration.run_dcs", pytest.fail)
    rsp = _call(app_model, "calib.dcs", {"dryRun": True})
    assert rsp.result is ApiCommandRequestResult.FAILED and "--confirm-motion" in rsp.error_message
