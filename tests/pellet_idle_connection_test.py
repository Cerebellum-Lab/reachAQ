"""The pellet board stays connected in Idle; only closing the application lets it go.

System Mode Stop used to close the CAN connection, so the board read as disconnected
until the next Start or Refresh Hardware, while Idle after start-up was connected.
Stopping now keeps the connection, and closing disconnects it explicitly, from Idle
as well as from a running acquisition.
"""

import os
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from reachaq.app.model.subsystem_status import SubsystemId, SubsystemState


def _connected_hardware():
    hardware = mock.Mock()
    hardware.requires_connection = True
    hardware.connected = True
    hardware.pending_tokens = ()
    return hardware


def test_stopping_system_mode_keeps_the_pellet_board_connected(app_model):
    hardware = _connected_hardware()
    app_model._hardware = hardware
    app_model._set_subsystem_status(SubsystemId.CAN_PELLET, SubsystemState.READY)

    app_model._capture_stop()

    hardware.disconnect.assert_not_called()
    hardware.safety_shutdown.assert_not_called()
    status = app_model._acquisition.subsystems.get(SubsystemId.CAN_PELLET)
    assert status.state is SubsystemState.STOPPED
    assert "connected" in status.reason


class _Stop(Exception):
    pass


def test_closing_from_idle_disconnects_the_pellet_board(app_model):
    """capture_stop does nothing when acquisition is not running, so the close
    disconnects the board itself, after the stop and before the laser closes."""
    hardware = _connected_hardware()
    app_model._hardware = hardware
    order = []
    hardware.disconnect.side_effect = lambda: order.append("disconnect")
    hardware.estop_if_moving.side_effect = lambda reason: order.append(("estop_if_moving", reason))

    def laser_close(_reason):
        order.append("laser")
        raise _Stop  # the rest of the close is not this test's

    with mock.patch.object(app_model, "_prepare_application_shutdown"), \
            mock.patch.object(app_model, "_finish_laser_calibration_for_close"), \
            mock.patch.object(app_model, "_flush_stopped_session_notes_now"), \
            mock.patch.object(app_model, "capture_stop",
                              side_effect=lambda **kwargs: order.append("capture_stop")), \
            mock.patch.object(app_model, "_close_laser_within_bound", side_effect=laser_close):
        with pytest.raises(_Stop):
            app_model.on_close()

    assert order == [
        ("estop_if_moving", "reachAQ is closing"),
        "capture_stop",
        "disconnect",
        "laser",
    ]


def test_closing_goes_on_when_the_pellet_disconnect_fails(app_model):
    hardware = _connected_hardware()
    hardware.disconnect.side_effect = RuntimeError("failed CAN reader is still alive")
    app_model._hardware = hardware
    reached = []

    def laser_close(_reason):
        reached.append("laser")
        raise _Stop

    with mock.patch.object(app_model, "_prepare_application_shutdown"), \
            mock.patch.object(app_model, "_finish_laser_calibration_for_close"), \
            mock.patch.object(app_model, "_flush_stopped_session_notes_now"), \
            mock.patch.object(app_model, "capture_stop"), \
            mock.patch.object(app_model, "_close_laser_within_bound", side_effect=laser_close):
        with pytest.raises(_Stop):
            app_model.on_close()

    assert reached == ["laser"]


def _refreshable_hardware(*, pending=()):
    hardware = _connected_hardware()
    hardware.can_enabled = True
    hardware.pellet_controller_enabled = True
    hardware.pending_tokens = list(pending)
    hardware.pellet_version = "2.4.0"
    calls = []

    def disconnect():
        calls.append("disconnect")
        hardware.connected = False

    def connect(_queue):
        calls.append("connect")
        hardware.connected = True

    hardware.disconnect.side_effect = disconnect
    hardware.connect.side_effect = connect
    return hardware, calls


def test_refresh_hardware_reconnects_a_board_kept_connected_in_idle(app_model):
    """The reconnect reads motor_config.yaml and move_config.yaml again and homes, which
    a Stop then a Refresh did while Stop disconnected (review I-1)."""
    hardware, calls = _refreshable_hardware()
    app_model._hardware = hardware

    entry = app_model._initialize_pellet_controller_for_refresh()

    assert calls == ["disconnect", "connect"]
    assert entry.state == "ok"


def test_refresh_hardware_does_not_reconnect_over_a_running_manual_command(app_model):
    hardware, calls = _refreshable_hardware(pending=["move"])
    app_model._hardware = hardware

    entry = app_model._initialize_pellet_controller_for_refresh()

    assert calls == []
    assert entry.state == "error"
    assert "still running" in entry.info
    hardware.safety_shutdown.assert_not_called()


def test_start_does_not_fail_on_a_manual_command_sent_in_idle(app_model):
    """Run pressed while an Idle Load is still moving: the start leaves it to its own
    deadline instead of timing it out, which would stop the stage and reset CAN (review I-2)."""
    hardware = _connected_hardware()
    hardware.pending_tokens = ["load"]
    app_model._hardware = hardware

    assert app_model._start_can_domain(wait_connected=True) is True

    hardware.wait_pending_command_acked.assert_not_called()
    hardware.safety_shutdown.assert_not_called()
    hardware.connect.assert_not_called()
    hardware.reload_motion_configuration.assert_called_once_with()
    assert app_model._acquisition.subsystems.get(SubsystemId.CAN_PELLET).state is SubsystemState.READY


def test_closing_disconnects_the_board_when_the_stop_fails(app_model):
    hardware = _connected_hardware()
    app_model._hardware = hardware

    with mock.patch.object(app_model, "_prepare_application_shutdown"), \
            mock.patch.object(app_model, "_finish_laser_calibration_for_close"), \
            mock.patch.object(app_model, "_flush_stopped_session_notes_now"), \
            mock.patch.object(app_model, "capture_stop", side_effect=RuntimeError("camera stop failed")):
        with pytest.raises(RuntimeError, match="camera stop failed"):
            app_model.on_close()

    hardware.disconnect.assert_called_once_with()


def test_a_start_that_connects_the_board_does_not_reload_its_configuration(app_model):
    """The connect has just read both configurations; only a board kept connected since
    Idle has them re-read at the start."""
    hardware = _connected_hardware()
    hardware.connected = False

    def connect(_queue):
        hardware.connected = True

    hardware.connect.side_effect = connect
    app_model._hardware = hardware

    assert app_model._start_can_domain(wait_connected=True) is True

    hardware.connect.assert_called_once()
    hardware.reload_motion_configuration.assert_not_called()


def test_a_start_whose_configuration_reload_fails_shuts_the_can_domain_down(app_model):
    hardware = _connected_hardware()
    hardware.reload_motion_configuration.side_effect = ValueError("motor_config.yaml: bad max_pos")
    app_model._hardware = hardware

    assert app_model._start_can_domain(wait_connected=True) is False

    hardware.safety_shutdown.assert_called_once()
    assert app_model._acquisition.subsystems.get(SubsystemId.CAN_PELLET).state is SubsystemState.FAILED
