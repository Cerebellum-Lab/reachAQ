"""The STOP button works whether the pellet board is connected or not.

A lost connection can be followed by a home nobody asked for (Re-home After CAN Failure), so
STOP must be there while the app reconnects. The real button, hardware model, connect and
recovery, over the emulated 2.4.0 board of hardware_model_stop_holds_test.
"""

import os
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from reachaq.app.model.hardware_model import HardwareModel, OPERATOR_STOP_REASON  # noqa: E402
from reachaq.app.model.operator_alerts import alert_for_pellet_estop  # noqa: E402
from reachaq.app.view.hardware_control_content import HardwareControlContent  # noqa: E402
from reachaq.core import HardwareConfiguration  # noqa: E402

from hardware_model_stop_holds_test import (  # noqa: E402, F401  (board_240 and queue_ are fixtures)
    _connect, _lose_connection, _move, _network_down, _recover, _until, board_240, queue_,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def hardware(board_240, queue_):  # noqa: F811
    model = HardwareModel(queue_)
    try:
        yield model
    finally:
        board_240.stops_fail = False
        model.disconnect()


@pytest.fixture
def panel(qapp, hardware):
    app_model = mock.MagicMock()
    app_model.hardware = hardware
    window = QMainWindow()
    content = HardwareControlContent(app_model)
    window.setCentralWidget(content)
    window.show()
    qapp.processEvents()
    try:
        yield content
    finally:
        hardware.property_changed -= content._on_hardware_model_property_changed
        window.close()
        window.deleteLater()
        qapp.processEvents()


def _usable(panel):
    """STOP can be clicked, and no command can."""
    QApplication.processEvents()
    button = panel._stop_button
    return (button.isEnabled() and button.isVisible()
            and not any(widget.isEnabled() for widget in panel._commands_widgets))


def _click(panel):
    QTest.mouseClick(panel._stop_button, Qt.MouseButton.LeftButton)


def test_stop_is_enabled_before_during_and_after_a_connect(panel, hardware, queue_, board_240):  # noqa: F811
    assert _usable(panel), "never connected"
    seen = []
    board_240.on_home["Y"] = lambda: seen.append(panel._stop_button.isEnabled())

    _connect(hardware, queue_, board_240)
    QApplication.processEvents()

    assert seen == [True]
    assert panel._stop_button.isEnabled() and panel._x_set_button.isEnabled()
    hardware.disconnect()
    assert _usable(panel), "disconnected"


def _state_at_each_attempt(panel, hardware, *, fail):
    """Run the GUI while a recovery runs; STOP's state in each attempt, and between them."""
    states = []
    real = hardware._connect_locked
    reached, go_on = threading.Event(), threading.Event()

    def connect_locked(*args, **kwargs):
        reached.set()
        assert go_on.wait(10)
        go_on.clear()
        if fail:
            raise RuntimeError("no bus (test)")
        return real(*args, **kwargs)

    hardware._connect_locked = connect_locked
    worker = threading.Thread(target=_recover, args=(hardware,))
    worker.start()
    while worker.is_alive():
        if reached.wait(0.02):
            reached.clear()
            states.append(_usable(panel))
            go_on.set()
        states.append(_usable(panel) or hardware.pellet_ready)
    worker.join()
    return states


@pytest.mark.parametrize("fail", [False, True], ids=["recovered", "exhausted"])
def test_stop_is_enabled_throughout_a_recovery(panel, hardware, queue_, board_240, fail):  # noqa: F811
    _connect(hardware, queue_, board_240)

    states = _state_at_each_attempt(panel, hardware, fail=fail)

    assert states and all(states)
    QApplication.processEvents()
    assert panel._stop_button.isEnabled()
    if fail:
        assert hardware._can_connection_state["error"].startswith("CAN recovery exhausted")
        assert _usable(panel)


def test_stop_follows_whether_the_pellet_board_is_in_use(panel, hardware):
    hardware.load_config(HardwareConfiguration(pellet_controller_enabled=False))
    QApplication.processEvents()
    assert not panel._stop_button.isEnabled()

    hardware.load_config(HardwareConfiguration())
    assert _usable(panel)

    hardware.load_config(HardwareConfiguration(can_enabled=False))
    QApplication.processEvents()
    assert not panel._stop_button.isEnabled()


@pytest.mark.parametrize("where", ["connecting", "between attempts"])
def test_a_click_during_a_recovery_that_may_rehome_ends_with_no_home(
    panel, hardware, queue_, board_240, where,  # noqa: F811
):
    _connect(hardware, queue_, board_240)
    _move(hardware, board_240)
    real = hardware._connect_locked
    waiting, clicked = threading.Event(), threading.Event()
    attempts = []

    def connect_locked(*args, **kwargs):
        attempts.append(hardware._can_device)
        if len(attempts) == 1:
            waiting.set()
            if where == "between attempts":
                raise RuntimeError("the first attempt fails (test)")
            assert clicked.wait(10)
        return real(*args, **kwargs)

    hardware._connect_locked = connect_locked
    worker = threading.Thread(target=_lose_connection, args=(hardware, board_240))
    worker.start()
    assert waiting.wait(10)
    assert _usable(panel) and hardware._can_device is None, "no board is connected here"

    _click(panel)

    clicked.set()
    while worker.is_alive():
        QApplication.processEvents()
        worker.join(0.02)
    assert board_240.homes() == []
    assert hardware.pellet_estop["reason"] == OPERATOR_STOP_REASON
    assert OPERATOR_STOP_REASON in hardware._can_connection_state["error"]
    assert not hardware.connected and _usable(panel)


def test_without_the_click_the_same_recovery_homes(panel, hardware, queue_, board_240):  # noqa: F811
    _connect(hardware, queue_, board_240)
    _move(hardware, board_240)

    assert _lose_connection(hardware, board_240)["state"] == "ready"

    assert board_240.homes() == ["HOME Y", "HOME Z", "HOME X"]


def test_a_stop_with_no_board_and_nothing_wrong_is_cleared_by_a_refresh(
    panel, hardware, queue_, board_240,  # noqa: F811
):
    _click(panel)
    assert hardware.estop_active and alert_for_pellet_estop(hardware.pellet_estop)

    with hardware.operator_start():  # what Refresh Hardware runs under
        assert hardware.connect(queue_.input_queue) is True

    assert not hardware.estop_active and hardware.pellet_ready
    assert alert_for_pellet_estop(hardware.pellet_estop) is None
    assert hardware.move_x(1.0) is not None


def test_the_alert_dialog_of_a_lost_connection_does_not_block_the_stop_button(qapp):
    # The connection lost during a move raises it just when STOP may be needed.
    from reachaq.app.model.operator_alerts import OperatorAlertCenter
    from reachaq.app.view.operator_alerts_view import OperatorAlertsUi

    window = QMainWindow()
    window.show()
    ui = SimpleNamespace(window=window, center=OperatorAlertCenter(), _alert_box=None, export_bundle=lambda: None)
    alert = alert_for_pellet_estop({"reason": "the CAN connection was closed during a move", "sent": True})
    assert alert.needs_dialog
    try:
        OperatorAlertsUi._show_dialog(ui, alert)
        qapp.processEvents()

        assert ui._alert_box.isVisible()
        assert not ui._alert_box.isModal() and QApplication.activeModalWidget() is None
    finally:
        ui._alert_box.close()
        window.close()
        window.deleteLater()
        qapp.processEvents()
