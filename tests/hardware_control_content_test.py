import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from reachaq.core import Offset3DTuple  # noqa: E402
from reachaq.app.model.hardware_model import HardwareModel  # noqa: E402
from reachaq.app.view.hardware_control_content import (  # noqa: E402
    HardwareControlContent,
    _format_motor_feedback,
    _motor_to_ui_position,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_hardware_control_uses_home_relative_zero_to_35_range(
    qapp,
    app_model,
):
    content = HardwareControlContent(app_model)
    try:
        for spinbox in (content._x_pos, content._y_pos, content._z_pos):
            assert spinbox.minimum() == pytest.approx(0)
            assert spinbox.maximum() == pytest.approx(35)
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_motor_feedback_line_uses_requested_compact_format():
    text = _format_motor_feedback("LIVE", Offset3DTuple(2.3, 25.1, -0.7))

    assert text == "• LIVE •   X 2.3 | Y 25.1 | Z −0.7 mm"


def test_home_relative_mapping_uses_board_coordinates_and_clamps_feedback():
    position = _motor_to_ui_position(Offset3DTuple(2.3, 9.9, 40.0))

    assert position == Offset3DTuple(2.3, 9.9, 35.0)


def test_motor_feedback_line_tracks_board_position_and_connection_state(
    qapp,
    app_model,
):
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    try:
        assert content._motor_feedback_label.text() == (
            "• DISCONNECTED •   X — | Y — | Z — mm"
        )
        assert content._motor_set_feedback_label.text() == (
            "• SET •   X — | Y — | Z — mm"
        )

        motor_position = Offset3DTuple(2.3, 25.1, 0.7)
        hardware._last_motor_coordinates = motor_position
        hardware._last_motor_send_coordinates = Offset3DTuple(4.0, 15.0, 6.0)
        hardware._pellet_version = "1.2.5"
        content._on_hardware_model_property_changed(
            HardwareModel.POS_XYZ,
            motor_position,
            Offset3DTuple(math.nan, math.nan, math.nan),
        )

        expected_position = motor_position
        assert content._motor_feedback_label.text() == _format_motor_feedback(
            "LIVE",
            expected_position,
        )
        assert content._motor_set_feedback_label.text() == (
            "• SET •   X 4.0 | Y 15.0 | Z 6.0 mm"
        )

        hardware._device_pellet_status_timeout_engaged = True
        content._on_hardware_model_property_changed(
            HardwareModel.DEVICE_PELLET_STATUS_TIMEOUT_ENGAGED,
            True,
            False,
        )
        assert content._motor_feedback_label.text() == _format_motor_feedback(
            "STALE",
            expected_position,
        )

        hardware._pellet_version = ""
        content._on_hardware_model_property_changed(
            HardwareModel.PELLET_VERSION_PROPERTY,
            "",
            "1.2.5",
        )
        assert content._motor_feedback_label.text() == _format_motor_feedback(
            "DISCONNECTED",
            expected_position,
        )
    finally:
        hardware._last_motor_coordinates = Offset3DTuple(
            math.nan, math.nan, math.nan
        )
        hardware._last_motor_send_coordinates = Offset3DTuple(
            math.nan, math.nan, math.nan
        )
        hardware._device_pellet_status_timeout_engaged = False
        hardware._pellet_version = ""
        content.deleteLater()
        qapp.processEvents()


def test_set_button_sends_home_relative_board_coordinate_unchanged(
    qapp,
    app_model,
    monkeypatch,
):
    hardware = app_model.hardware
    received = []
    monkeypatch.setattr(
        hardware,
        "set_y",
        lambda value, sender: received.append((value, sender)),
    )
    content = HardwareControlContent(app_model)
    try:
        content.set_commands_enabled(True)
        content._y_pos.setValue(5.0)
        content._y_set_button.click()

        assert received == [(5.0, "UI-Set-Button")]
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_no_selected_animal_displays_ui_home(
    qapp,
    app_model,
):
    content = HardwareControlContent(app_model)
    try:
        content.set_selected_animal(None)

        assert content._x_pos.value() == pytest.approx(0)
        assert content._y_pos.value() == pytest.approx(0)
        assert content._z_pos.value() == pytest.approx(0)
    finally:
        content.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("coord", "xyz")
def test_position_spinboxes_accept_typed_values(
    qapp,
    app_model,
    coord,
):
    content = HardwareControlContent(app_model)
    try:
        content.set_commands_enabled(True)
        content.show()
        spinbox = getattr(content, f"_{coord}_pos")
        spinbox.setValue(2.3)

        QTest.mouseClick(spinbox.lineEdit(), Qt.MouseButton.LeftButton)
        qapp.processEvents()
        QTest.keyClicks(spinbox, "25")
        QTest.keyClick(spinbox, Qt.Key.Key_Enter)

        assert spinbox.value() == pytest.approx(25.0)
    finally:
        content.close()
        content.deleteLater()
        qapp.processEvents()


def test_pending_command_and_connection_share_one_availability_rule(
    qapp,
    app_model,
):
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    try:
        hardware._pellet_version = "test"
        hardware._device_initialization_complete = True
        hardware._firmware_compatibility = hardware._firmware_policy.evaluate("2.0.0")
        hardware._pending_tokens.clear()

        content._refresh_enabled_state()
        assert content.isEnabled()
        assert content._x_set_button.isEnabled()

        hardware._pending_tokens["operation"] = ("moving", 0.0)
        content._refresh_enabled_state()
        assert content.isEnabled()
        assert not content._x_set_button.isEnabled()

        hardware._pellet_version = ""
        hardware._pending_tokens.clear()
        content._refresh_enabled_state()
        assert not any(widget.isEnabled() for widget in content._commands_widgets)
    finally:
        hardware._pending_tokens.clear()
        hardware._pellet_version = ""
        hardware._device_initialization_complete = False
        content.deleteLater()
        qapp.processEvents()


def _connected(content, hardware):
    hardware._pellet_version = "test"
    hardware._device_initialization_complete = True
    hardware._firmware_compatibility = hardware._firmware_policy.evaluate("2.0.0")


def _released(content, hardware, qapp):
    hardware._pending_tokens.clear()
    hardware._pellet_version = ""
    hardware._device_initialization_complete = False
    hardware._estop_record = None
    content.deleteLater()
    qapp.processEvents()


def test_stop_stays_enabled_while_a_command_is_running(qapp, app_model):
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    try:
        _connected(content, hardware)
        hardware._pending_tokens["operation"] = ("moving", 0.0)
        content._refresh_enabled_state()

        assert not content._x_set_button.isEnabled()
        assert content._stop_button.isEnabled()
        assert content._stop_button not in content._commands_widgets
    finally:
        _released(content, hardware, qapp)


@pytest.mark.parametrize("status", ["idle", "running"])
def test_manual_pellet_commands_follow_the_connection_in_idle_and_running(qapp, app_model, status):
    """Idle is no longer a reason to refuse jog, Set and Home: the board stays connected
    across a System Mode Stop. The ESTOP, travel and needs-home gates are the hardware
    model's and do not depend on the mode."""
    from reachaq.app.model.app_model_status import AppModelStatus

    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    try:
        _connected(content, hardware)
        content._on_app_model_property_changed(
            app_model.Props.STATUS, AppModelStatus(status), AppModelStatus.IDLE)
        content.set_is_capture_active(status != "idle")
        qapp.processEvents()

        assert content.isEnabled()
        assert content._stop_button.isEnabled()
        assert content._x_set_button.isEnabled()
        assert _home_button(content).isEnabled()

        hardware._firmware_compatibility = hardware._firmware_policy.evaluate("1.2.5")
        content._refresh_enabled_state()
        assert not content._x_set_button.isEnabled()  # an incompatible firmware still refuses
        assert content._stop_button.isEnabled()
    finally:
        _released(content, hardware, qapp)


def test_stop_calls_the_hardware_models_estop_directly(qapp, app_model, monkeypatch):
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    calls = []
    monkeypatch.setattr(hardware, "estop", lambda reason: calls.append(reason) or True)
    pellet_machine = app_model.behavior.system_machine.pellet
    monkeypatch.setattr(pellet_machine, "move_home", lambda **kwargs: calls.append(("move_home", kwargs)))
    try:
        _connected(content, hardware)
        hardware._pending_tokens["operation"] = ("moving", 0.0)
        content._refresh_enabled_state()

        QTest.mouseClick(content._stop_button, Qt.MouseButton.LeftButton)

        assert calls == ["operator STOP"]
    finally:
        _released(content, hardware, qapp)


def _home_button(content):
    from PySide6.QtWidgets import QPushButton

    return next(b for b in content.findChildren(QPushButton) if b.text() == "Home")


def test_home_after_a_stop_releases_the_latch_through_the_hardware_model(qapp, app_model, monkeypatch):
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    calls = []
    monkeypatch.setattr(hardware, "home_after_estop", lambda: calls.append("home_after_estop"))
    pellet_machine = app_model.behavior.system_machine.pellet
    monkeypatch.setattr(pellet_machine, "move_home", lambda **kwargs: calls.append("move_home"))
    try:
        _connected(content, hardware)
        content._refresh_enabled_state()
        QTest.mouseClick(_home_button(content), Qt.MouseButton.LeftButton)
        hardware._estop_record = {"reason": "operator STOP"}
        # The first click holds the commands until its command shows up or the hold ends
        # (B7-05); move_home is stubbed here, so nothing shows up.
        content._end_click_hold()
        QTest.mouseClick(_home_button(content), Qt.MouseButton.LeftButton)

        assert calls == ["move_home", "home_after_estop"]
    finally:
        _released(content, hardware, qapp)


def test_manual_commands_wait_until_the_connect_has_configured_and_homed(qapp, app_model):
    """The version and compatibility are known before the connect writes the motion
    configuration and homes: the panel shows the board, STOP works, but no command can
    be clicked until pellet_ready, and the panel follows that property."""
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    try:
        _connected(content, hardware)
        hardware._device_initialization_complete = False  # connecting: configuring and homing
        content._refresh_enabled_state()

        assert content.isEnabled()
        assert content._stop_button.isEnabled()
        assert not content._x_set_button.isEnabled()
        assert not _home_button(content).isEnabled()

        hardware._set_pellet_ready(True)  # the connect HOME was acknowledged: published,
        qapp.processEvents()               # and the panel's subscription re-enables it
        assert content._x_set_button.isEnabled()
        assert _home_button(content).isEnabled()
    finally:
        _released(content, hardware, qapp)


# --- audit B7-04, B7-05: the manual commands follow the app's state, and a click holds them ---

def _mock_panel(monkeypatch=None, *, status=None, session=None):
    from unittest import mock

    from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus

    app_model = mock.MagicMock()
    app_model.status = status or AppModelStatus.RUNNING
    app_model.session_recording_status = session or SessionRecordingStatus.READY
    hardware = app_model.hardware
    hardware.pellet_version = "2.4.0"
    hardware.pellet_ready = True
    hardware.pellet_commands_allowed = True
    hardware.requires_connection = True
    hardware.pending_tokens = []
    hardware.last_position = None
    hardware.motor_send_coordinates = Offset3DTuple(0.0, 0.0, 0.0)
    hardware.pellet_status_timeout_engaged = False
    hardware.pellet_estop = None
    hardware.pellet_axes_needing_home = ()
    return app_model, HardwareControlContent(app_model)


def _button(content, text):
    from PySide6.QtWidgets import QPushButton

    return next(b for b in content.findChildren(QPushButton) if b.text() == text)


_COMMANDS = ("Home", "Load", "Send", "Retract", "Release", "Cover")


@pytest.mark.parametrize("prop, value, refused", [
    ("STATUS", "calibration_3d", True),
    ("STATUS", "calibration_dcs", True),
    ("SESSION_RECORDING_STATUS", "arming", True),
    ("SESSION_RECORDING_STATUS", "stopping", True),
    ("SESSION_RECORDING_STATUS", "aborting", True),
    ("SESSION_RECORDING_STATUS", "recording", False),
])
def test_manual_commands_follow_the_states_the_model_refuses_them_in(qapp, prop, value, refused):
    from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus

    app_model, content = _mock_panel()
    try:
        assert all(_button(content, text).isEnabled() for text in _COMMANDS)
        if prop == "STATUS":
            app_model.status = AppModelStatus(value)
        else:
            app_model.session_recording_status = SessionRecordingStatus(value)
        content._on_app_model_property_changed(getattr(app_model.Props, prop), value, None)

        for text in _COMMANDS:
            assert _button(content, text).isEnabled() is not refused, text
        assert content._x_set_button.isEnabled() is not refused
        # STOP never follows them.
        assert content._stop_button.isEnabled()
        if refused:
            assert "wait for it to finish" in _button(content, "Send").toolTip()
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_a_double_click_on_send_asks_for_one_send(qapp):
    app_model, content = _mock_panel()
    send = _button(content, "Send")
    try:
        QTest.mouseDClick(send, Qt.MouseButton.LeftButton)
        QTest.mouseClick(send, Qt.MouseButton.LeftButton)
        qapp.processEvents()

        assert app_model.request_pellet_send.call_count == 1
        assert not send.isEnabled()
        assert content._stop_button.isEnabled()
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_the_click_hold_ends_when_the_command_shows_up(qapp):
    app_model, content = _mock_panel()
    send = _button(content, "Send")
    hardware = app_model.hardware
    try:
        QTest.mouseClick(send, Qt.MouseButton.LeftButton)
        assert not send.isEnabled()

        # The behaviour thread made the token: pending_tokens holds the commands now.
        hardware.pending_tokens = ["token"]
        content._on_hardware_model_property_changed(HardwareModel.PENDING_COMMAND_PROPERTY, "SEND", None)
        assert not send.isEnabled()
        hardware.pending_tokens = []
        content._on_hardware_model_property_changed(HardwareModel.PENDING_COMMAND_PROPERTY, None, "SEND")

        assert send.isEnabled()
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_a_refused_click_releases_the_commands_after_the_hold(qapp, monkeypatch):
    from reachaq.app.view import hardware_control_content as module

    monkeypatch.setattr(module, "COMMAND_CLICK_HOLD_MS", 50)
    app_model, content = _mock_panel()
    send = _button(content, "Send")
    try:
        QTest.mouseClick(send, Qt.MouseButton.LeftButton)  # refused: no command shows up
        assert not send.isEnabled()

        QTest.qWait(300)

        assert send.isEnabled()
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_stop_stops_the_stage_and_the_laser(qapp):
    import threading

    from reachaq.app.model.hardware_model import OPERATOR_STOP_REASON

    app_model, content = _mock_panel()
    laser = threading.Event()
    app_model.stop_laser_for_operator_stop.side_effect = laser.set
    try:
        QTest.mouseClick(content._stop_button, Qt.MouseButton.LeftButton)

        app_model.hardware.estop.assert_called_once_with(OPERATOR_STOP_REASON)
        assert laser.wait(5.0)
    finally:
        content.deleteLater()
        qapp.processEvents()


_MOTION = ("Load", "Send", "Retract", "Release", "Cover")


@pytest.mark.parametrize("estop, axes", [
    ({"reason": "operator STOP"}, ()),
    (None, ("Z",)),
])
def test_after_a_stop_or_with_an_axis_needing_home_only_the_motion_buttons_disable(qapp, estop, axes):
    # B7-07: Set and Send stayed enabled after STOP (the model refused them). Home, STOP and
    # the position readout stay usable: Home is how the operator clears either state.
    app_model, content = _mock_panel()
    hardware = app_model.hardware
    prop = HardwareModel.PELLET_ESTOP_PROPERTY if estop else HardwareModel.PELLET_NEEDS_HOME_PROPERTY
    try:
        hardware.pellet_estop = estop
        hardware.pellet_axes_needing_home = axes
        content._on_hardware_model_property_changed(prop, None, None)

        for text in _MOTION:
            assert not _button(content, text).isEnabled(), text
            assert "Home" in _button(content, text).toolTip(), text
        for button in (content._x_set_button, content._y_set_button, content._z_set_button):
            assert not button.isEnabled()
        assert _button(content, "Home").isEnabled()
        assert content._stop_button.isEnabled()
        assert content._x_pos.isEnabled()

        hardware.pellet_estop = None
        hardware.pellet_axes_needing_home = ()
        content._on_hardware_model_property_changed(prop, None, None)
        assert all(_button(content, text).isEnabled() for text in _MOTION)
        assert content._x_set_button.isEnabled()
        assert _button(content, "Send").toolTip() == ""
    finally:
        content.deleteLater()
        qapp.processEvents()


def test_motor_feedback_says_stopped_or_needs_home_and_shows_the_real_position(qapp, app_model):
    # B7-08: it read green LIVE after a STOP and showed a position past travel as 35.
    hardware = app_model.hardware
    content = HardwareControlContent(app_model)
    try:
        position = Offset3DTuple(2.0, 36.5, -0.5)
        hardware._last_motor_coordinates = position
        hardware._pellet_version = "2.4.0"
        hardware._estop_record = {"reason": "operator STOP"}
        content._on_hardware_model_property_changed(HardwareModel.PELLET_ESTOP_PROPERTY, None, None)
        assert content._motor_feedback_label.text() == _format_motor_feedback("STOPPED", position)
        hardware._estop_record = None
        hardware._axes_needing_home = ("Y",)
        content._on_hardware_model_property_changed(HardwareModel.PELLET_NEEDS_HOME_PROPERTY, None, None)
        assert content._motor_feedback_label.text() == _format_motor_feedback("NEEDS HOME", position)
        hardware._axes_needing_home = ()
        content._on_hardware_model_property_changed(HardwareModel.POS_XYZ, position, None)
        assert content._motor_feedback_label.text() == "• LIVE •   X 2.0 | Y 36.5 | Z −0.5 mm"
    finally:
        hardware._estop_record = None
        hardware._axes_needing_home = ()
        hardware._pellet_version = ""
        hardware._last_motor_coordinates = Offset3DTuple(math.nan, math.nan, math.nan)
