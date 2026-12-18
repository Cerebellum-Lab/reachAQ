"""One STOP makes the stage and the laser safe (audit B7-06), and the manual commands follow
the app's state (B7-04).

System Mode with the NI-DAQ laser on the DAQmx stand-in (reachaq_headless_test's helpers):
STOP closes the laser controller as Stop closes it, through the laser model, never a direct
NI write from the GUI. No hardware.
"""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from reachaq.app.model import operator_actions
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
from reachaq.app.model.hardware_model import OPERATOR_STOP_REASON
from reachaq.app.model.subsystem_status import SubsystemState

from reachaq_headless_test import (  # noqa: E402
    _laser_status, _system_mode_with_the_fake_laser,
)

_AO = "PXI1Slot4/ao0"
_SHUTTER = "PXI1Slot5/port0/line4"


def test_stop_puts_the_laser_out_and_refresh_hardware_reopens_it(app_model, monkeypatch):
    daq = _system_mode_with_the_fake_laser(app_model, monkeypatch)
    try:
        app_model.laser.set_shutter_open(1, True)
        app_model.laser.set_command_voltage(1, 2.0)
        assert daq.level(_AO) == pytest.approx(2.0)
        assert daq.level(_SHUTTER)

        app_model.stop_laser_for_operator_stop()

        assert not app_model.laser.is_connected
        assert daq.level(_AO) == pytest.approx(0.0)
        assert not daq.level(_SHUTTER)
        status = _laser_status(app_model)
        # FAILED, not STOPPED: Refresh Hardware retries only a failed subsystem.
        assert status.state is SubsystemState.FAILED
        assert status.error == "laser closed by STOP; Refresh Hardware reopens it"

        app_model.retry_failed_subsystems()

        assert app_model.laser.is_connected
        assert _laser_status(app_model).state is SubsystemState.READY
    finally:
        app_model.capture_stop()


def test_stop_with_the_laser_closed_does_nothing_to_it(app_model):
    assert app_model.load_configuration() is True
    assert not app_model.laser.is_connected

    app_model.stop_laser_for_operator_stop()

    assert not app_model.laser.is_connected


def test_operator_stop_stops_the_stage_first_then_the_laser_off_the_callers_thread():
    calls = []
    laser_done = threading.Event()
    app_model = mock.MagicMock()
    app_model.hardware.estop.side_effect = lambda reason: calls.append(
        ("estop", reason, threading.current_thread().name)) or True

    def stop_laser():
        calls.append(("laser", None, threading.current_thread().name))
        laser_done.set()

    app_model.stop_laser_for_operator_stop.side_effect = stop_laser

    assert operator_actions.operator_stop(app_model) is True

    assert laser_done.wait(5.0)
    assert calls[0] == ("estop", OPERATOR_STOP_REASON, threading.current_thread().name)
    assert calls[1][0] == "laser"
    assert calls[1][2] != threading.current_thread().name


def test_operator_stop_still_stops_the_laser_when_the_stage_stop_raises():
    laser_done = threading.Event()
    app_model = mock.MagicMock()
    app_model.hardware.estop.side_effect = RuntimeError("bus gone")
    app_model.stop_laser_for_operator_stop.side_effect = lambda: laser_done.set()

    assert operator_actions.operator_stop(app_model) is False
    assert laser_done.wait(5.0)


def _states(status=AppModelStatus.RUNNING, session=SessionRecordingStatus.READY):
    return SimpleNamespace(status=status, session_recording_status=session)


@pytest.mark.parametrize("status, session, refused", [
    (AppModelStatus.IDLE, SessionRecordingStatus.READY, False),
    (AppModelStatus.RUNNING, SessionRecordingStatus.READY, False),
    # A recording keeps them: Send delivers the protocol's trial.
    (AppModelStatus.RUNNING, SessionRecordingStatus.RECORDING, False),
    (AppModelStatus.RUNNING, SessionRecordingStatus.ANALYZING, False),
    (AppModelStatus.CALIBRATION_3D, SessionRecordingStatus.READY, True),
    (AppModelStatus.CALIBRATION_DCS, SessionRecordingStatus.READY, True),
    (AppModelStatus.RUNNING, SessionRecordingStatus.ARMING, True),
    (AppModelStatus.RUNNING, SessionRecordingStatus.STOPPING, True),
    (AppModelStatus.RUNNING, SessionRecordingStatus.ABORTING, True),
])
def test_manual_commands_are_refused_while_the_app_moves_the_stage_itself(status, session, refused):
    refusal = operator_actions.manual_command_state_refusal(_states(status, session))

    assert (refusal is not None) is refused


def test_the_local_api_refuses_the_manual_commands_in_those_states_too():
    hardware = SimpleNamespace(pellet_version="2.4.0", pellet_ready=True,
                               pellet_commands_allowed=True, pending_tokens=[])
    app_model = SimpleNamespace(hardware=hardware, status=AppModelStatus.CALIBRATION_DCS,
                                session_recording_status=SessionRecordingStatus.READY)

    assert operator_actions.manual_command_refusal(app_model) == (
        "the DCS calibration is moving the stage; wait for it to finish")
    app_model.status = AppModelStatus.RUNNING
    assert operator_actions.manual_command_refusal(app_model) is None


def test_stop_cancels_a_laser_calibration_ramp_in_idle(app_model):
    # The ramp's own controller is closed as reachAQ's close closes it.
    controller = mock.MagicMock()
    app_model._laser_calibration_controller = controller

    app_model.stop_laser_for_operator_stop()

    controller.close.assert_called_once_with()
    assert app_model._laser_calibration_controller is None

