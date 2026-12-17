"""Calibrate Coordinate System sets the spoon arm and the cap before it measures.

The Triangle rides the spoon, and the servos are detached after the connect home, so a hand can
push them: on christielab10 (2026-12-17) a pushed spoon arm moved the saved Z offset by about
4 mm with every quality check passing. The servo step runs here on the real HardwareModel over
the emulated board; the GUI and run_dcs both get it from DcsCapture.
"""

import threading
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import pytest

from reachaq.core import SystemMessageHandler
from reachaq.core.message import SystemCommandKind
from reachaq.behavior.pellet import PelletState
from reachaq.device import CompoundMovements, EmulationInterface
from reachaq.device.device_interface import Acknowledge
from reachaq.app.model import dcs_calibration, hardware_model
from reachaq.app.model.app_model_status import AppModelStatus
from reachaq.app.model.dcs_calibration import DcsCapture, DcsFailure, run_dcs, set_delivery_arms
from reachaq.app.model.hardware_model import HardwareModel
from reachaq.app.view import main_window as main_window_module
from reachaq.app.view.main_window import MainWindow
from dcs_calibration_test import _pose
from dcs_staleness_test import dcs_path, stale  # noqa: F401 - fixtures

LOAD = SystemCommandKind.MOVE_LOAD_SERVO
COVER = SystemCommandKind.MOVE_COVER_SERVO


def _steps(*steps):
    return [{"type": kind, "value": value} for kind, value in steps]


def _movements(load=(("barrier_arm", 110), ("load_arm", 5), ("z", 22), ("load_arm", "104,25"), ("barrier_arm", 80)),
               release=(("barrier_arm", 105), ("tone", "6000,0.3"))):
    """christielab10's arm steps: the spoon dips to 5 degrees, then lifts to its delivery angle."""
    return CompoundMovements.from_yaml_dict(
        {"actions": {"load_pellet": _steps(*load), "release_pellet": _steps(*release)}})


def _use(hardware, movements):
    hardware._pellet_sequences = hardware_model._pellet_sequences(movements)


@pytest.fixture
def system_msg_handler():
    """On the real clock, as in can_recovery_refused_home_test."""
    handler = SystemMessageHandler(Queue())
    handler.start()
    try:
        yield handler
    finally:
        handler.request_terminate()
        handler.wait_terminated()


@pytest.fixture
def hardware(system_msg_handler, monkeypatch):
    """A connected HardwareModel over the emulated board; `sent` is every servo move it queued."""
    monkeypatch.setattr(dcs_calibration, "DCS_ARM_SETTLE", 0.05)
    model = HardwareModel(system_msg_handler)
    assert model.connect(system_msg_handler.input_queue) is True
    _use(model, _movements())
    model.sent = []
    send = model._send_with_token

    def spy(device, cmd, data=None, **kwargs):
        if cmd in (LOAD, COVER):
            model.sent.append((cmd, data))
        return send(device, cmd, data, **kwargs)

    monkeypatch.setattr(model, "_send_with_token", spy)
    try:
        yield model
    finally:
        model.disconnect()


def _app(hardware, state=PelletState.monitoring):
    pellet = mock.Mock()
    pellet.state = state
    return SimpleNamespace(hardware=hardware, behavior=SimpleNamespace(system_machine=SimpleNamespace(pellet=pellet)))


def _set(app):
    return set_delivery_arms(app, threading.Event())


# --- the servo step ---------------------------------------------------------------------

def test_the_spoon_arm_goes_to_its_delivery_angle_then_the_cap_opens(hardware):
    app = _app(hardware)
    acked = []
    wait = hardware.wait_pending_command_acked
    hardware.wait_pending_command_acked = lambda token, **kw: (
        wait(token, **kw), acked.append((len(hardware.sent), hardware.command_outcome(token))))

    assert _set(app) == {"loadArm": 104.0, "coverArm": 105.0}

    assert hardware.sent == [(LOAD, (104.0, 25.0)), (COVER, 105)]
    assert acked == [(1, "acknowledged"), (2, "acknowledged")], "each acknowledged before the next"


def test_the_pellet_machine_learns_that_the_cap_was_opened(hardware):
    """Else a later "cover" row finds covered_state True, sends nothing, and presents uncovered."""
    app = _app(hardware)
    _set(app)
    assert app.behavior.system_machine.pellet.cap_moved_externally.call_args_list == [mock.call(None), mock.call(False)]


@pytest.mark.parametrize("movements, problem", [
    (None, "load_arm"),  # no move_config.yaml: the built-in sequences give no angle
    (_movements(load=(("z", 22),)), "load_arm"),
    (_movements(release=(("predefined", "release"),)), "barrier_arm"),
    (_movements(load=(("load_arm", 104), ("predefined", "scoop"))), "load_arm"),  # the arm moves on after it
    (_movements(load=(("load_arm", "high"),)), "load_arm"),
    (_movements(load=(("load_arm", float("nan")),)), "load_arm"),
    (_movements(release=(("barrier_arm", 190),)), "barrier_arm"),
    (_movements(load=(("load_arm", "104,0"),)), "load_arm"),
])
def test_an_angle_that_cannot_be_determined_moves_nothing(hardware, movements, problem):
    _use(hardware, movements)
    with pytest.raises(DcsFailure, match=problem) as raised:
        _set(_app(hardware))
    assert raised.value.reason == "ArmsNotSet" and "move_config.yaml" in str(raised.value)
    assert hardware.sent == []


def test_a_stopped_stage_moves_nothing(hardware):
    hardware.estop("operator STOP")
    with pytest.raises(DcsFailure, match="stopped.*operator STOP") as raised:
        _set(_app(hardware))
    assert raised.value.reason == "ArmsNotSet" and hardware.sent == []


def test_a_stop_while_the_arms_settle_refuses(hardware):
    wait = hardware.wait_pending_command_acked

    def stop_after_the_cap(token, **kwargs):
        wait(token, **kwargs)
        if len(hardware.sent) == 2:
            hardware.estop("operator STOP")

    hardware.wait_pending_command_acked = stop_after_the_cap
    with pytest.raises(DcsFailure, match="stopped.*operator STOP"):
        _set(_app(hardware))


def test_a_disconnected_board_refuses(hardware):
    hardware.disconnect()
    with pytest.raises(DcsFailure, match="not connected and ready"):
        _set(_app(hardware))
    assert hardware.sent == []


def test_a_pellet_not_presented_moves_nothing(hardware):
    with pytest.raises(DcsFailure) as raised:
        _set(_app(hardware, PelletState.home))
    assert raised.value.reason == "NotPresented" and hardware.sent == []


def test_a_servo_move_the_board_refuses_ends_it(hardware, monkeypatch):
    def refuse(self, motor, position):
        self._messages.append(Acknowledge(uuid=EmulationInterface.next_uuid(), error=-5))
        return True

    monkeypatch.setattr(EmulationInterface, "move_servo_motor", refuse)
    with pytest.raises(DcsFailure, match="spoon arm.*refused") as raised:
        _set(_app(hardware))
    assert raised.value.reason == "ArmsNotSet"
    assert [cmd for cmd, _ in hardware.sent] == [LOAD], "the cap is not moved after it"


def test_a_servo_move_the_host_refuses_ends_it(hardware, monkeypatch):
    monkeypatch.setattr(hardware, "_send_with_token", lambda *args, **kwargs: None)
    with pytest.raises(DcsFailure, match="spoon arm.*refused"):
        _set(_app(hardware))


def test_a_servo_move_without_an_acknowledgement_ends_it(hardware, monkeypatch):
    monkeypatch.setattr(dcs_calibration, "DCS_ARM_ACK_TIMEOUT", 0.1)

    def silent(self, motor, position):
        EmulationInterface.next_uuid()
        return True

    monkeypatch.setattr(EmulationInterface, "move_servo_motor", silent)
    with pytest.raises(DcsFailure, match="spoon arm.*timeout") as raised:
        _set(_app(hardware))
    assert raised.value.reason == "ArmsNotSet" and [cmd for cmd, _ in hardware.sent] == [LOAD]


def test_a_cancelled_run_sends_no_further_arm_move(hardware):
    cancelled = threading.Event()
    wait = hardware.wait_pending_command_acked
    hardware.wait_pending_command_acked = lambda token, **kw: (wait(token, **kw), cancelled.set())
    set_delivery_arms(_app(hardware), cancelled)
    assert [cmd for cmd, _ in hardware.sent] == [LOAD]


# --- in the capture, for the GUI and run_dcs --------------------------------------------

@pytest.fixture
def running(app_model, monkeypatch):
    monkeypatch.setattr(app_model, "_status", AppModelStatus.RUNNING)
    monkeypatch.setattr(dcs_calibration, "dcs_run_refusal", lambda _app_model: None)
    return app_model


def test_nothing_is_measured_until_the_arms_are_set(running, monkeypatch):
    algo = running.behavior.algorithm
    algo.pellet_delivery_enabled = True
    release, seen = threading.Event(), []

    def arms(app, _cancelled):
        seen.append((app.status, algo.pellet_delivery_enabled))
        assert release.wait(5)
        return {"loadArm": 104.0, "coverArm": 105.0}

    monkeypatch.setattr(dcs_calibration, "set_delivery_arms", arms)
    capture = DcsCapture(running, duration=60, timeout=60)
    capture.start()
    try:
        capture._record(_pose())
        assert capture.samples.frames == 0
        release.set()
        capture._arms_thread.join(5)
        capture._record(_pose())
        assert capture.samples.frames == 1
        assert capture.samples.arms == {"loadArm": 104.0, "coverArm": 105.0}
    finally:
        release.set()
        capture.stop()
        capture.restore_status()
    assert seen == [(AppModelStatus.CALIBRATION_DCS, False)], "no automatic delivery moves the arms meanwhile"


def test_a_capture_stopped_while_the_arms_move_never_measures(running, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(dcs_calibration, "set_delivery_arms", lambda *args: release.wait(5) and {})
    done = []
    capture = DcsCapture(running, duration=60, timeout=60, on_done=lambda: done.append(1))
    capture.start()
    capture.stop()
    capture.restore_status()
    release.set()
    capture._arms_thread.join(5)
    capture._record(_pose())
    assert capture.samples.frames == 0 and done == []


def _refuse_arms(*_args):
    raise DcsFailure("the pellet stage is stopped", "ArmsNotSet")


@pytest.mark.parametrize("dry_run, events", [(False, [dict(reason="ArmsNotSet")]), (True, [])])
def test_run_dcs_saves_nothing_when_the_arms_are_not_set(running, stale, dcs_path, monkeypatch, dry_run, events):
    before, posted = dcs_path.read_bytes(), []
    monkeypatch.setattr(dcs_calibration, "set_delivery_arms", _refuse_arms)
    monkeypatch.setattr(dcs_calibration, "save_dcs", pytest.fail)
    with pytest.raises(DcsFailure, match="the pellet stage is stopped") as raised:
        run_dcs(running, overwrite=True, dry_run=dry_run, post_event=lambda kind, data=None: posted.append(data))
    assert raised.value.reason == "ArmsNotSet"
    assert posted == events and dcs_path.read_bytes() == before
    assert running.status is AppModelStatus.RUNNING


def test_an_unexpected_error_setting_the_arms_ends_the_run(running, stale, dcs_path, monkeypatch):
    monkeypatch.setattr(dcs_calibration, "set_delivery_arms", mock.Mock(side_effect=KeyError("boom")))
    with pytest.raises(DcsFailure, match="boom"):
        run_dcs(running, dry_run=True)


# --- what the operator is told ----------------------------------------------------------

def _window(app_model):
    return SimpleNamespace(
        _app_model=app_model, _diamond_triangle_calib_run=None, calib_diamond_triangle_action=mock.Mock(),
        _make_diamond_triangle_calib_run=mock.Mock(side_effect=lambda: iter([None, None])))


@pytest.mark.parametrize("answer, starts", [("Ok", True), ("Cancel", False)])
def test_the_gui_says_the_arms_will_move_before_it_starts(running, monkeypatch, answer, starts):
    asked = []
    buttons = main_window_module.QMessageBox.StandardButton
    monkeypatch.setattr(main_window_module, "dcs_run_refusal", lambda _app_model: None)
    monkeypatch.setattr(main_window_module, "QMessageBox", SimpleNamespace(
        StandardButton=buttons, warning=lambda *args: pytest.fail(str(args)),
        question=lambda _parent, _title, text, *args: (asked.append(text), getattr(buttons, answer))[1]))
    window = _window(running)

    MainWindow.on_calibrate_diamond_triangle(window, True)

    text, = asked
    assert "spoon arm" in text and "cap" in text and "move" in text
    assert window._make_diamond_triangle_calib_run.called is starts
    if not starts:
        window.calib_diamond_triangle_action.setChecked.assert_called_once_with(False)


def test_the_gui_says_why_the_arms_were_not_set(running, stale, dcs_path, user_pref, monkeypatch):
    before, warnings = dcs_path.read_bytes(), []
    monkeypatch.setattr(main_window_module, "QMessageBox", SimpleNamespace(
        warning=lambda _parent, _title, text: warnings.append(text)))
    window = SimpleNamespace(_app_model=running, _timer_calibrate_diamond_triangle=mock.Mock(),
                             _post_api_event=mock.Mock())
    samples = dcs_calibration.DcsSamples(failure=("ArmsNotSet", "the pellet stage is stopped"))
    MainWindow._handle_diamond_triangle_calib_run(window, samples)
    assert warnings == ["the pellet stage is stopped"] and dcs_path.read_bytes() == before
