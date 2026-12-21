"""The STOP window takes clicks while a modal dialog is open, and cannot be closed by accident.

Audit B7-02: Qt drops input to every window an application-modal dialog blocks, so the panel's
STOP was dead while any prompt was open. Clicks here go through the window's QWindow
(QTest.mouseClick(windowHandle, ...)), where QGuiApplication applies modal blocking; a click
sent to the widget itself skips that check and proves nothing. Offscreen Qt, no hardware.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QSettings, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QMessageBox, QPushButton  # noqa: E402

from reachaq.app.model.user_preferences import UserPreferences  # noqa: E402
from reachaq.app.view.stop_window import StopWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _Prefs:
    def __init__(self, position=None):
        self.stop_window_position = position


@pytest.fixture
def main_window(qapp):
    window = QMainWindow()
    button = QPushButton("in-window STOP")
    window.setCentralWidget(button)
    window.setGeometry(0, 0, 800, 600)
    window.show()
    qapp.processEvents()
    window.presses = 0
    button.clicked.connect(lambda: setattr(window, "presses", window.presses + 1))
    yield window
    window.close()
    window.deleteLater()


@pytest.fixture
def stop_window(qapp, main_window):
    presses = []
    window = StopWindow(lambda: presses.append(1), _Prefs())
    window.presses = presses
    window.place(main_window)
    window.show()
    qapp.processEvents()
    yield window
    window.close_for_exit()
    window.deleteLater()
    qapp.processEvents()


def _click(window, widget):
    QTest.mouseClick(window.windowHandle(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier(0), widget.mapTo(window, widget.rect().center()))


def _while_modal(qapp, dialog, during):
    """exec() `dialog`, run `during(dialog)` once it is up, then close it; what `during` returned."""
    result = {}

    def run():
        result["modal"] = QApplication.activeModalWidget() is dialog
        qapp.processEvents()
        result["value"] = during(dialog)
        dialog.done(0)

    QTimer.singleShot(100, run)
    dialog.exec()
    assert result["modal"]
    return result["value"]


def test_a_click_reaches_stop(qapp, stop_window):
    _click(stop_window, stop_window.button)
    qapp.processEvents()

    assert stop_window.presses == [1]


def test_stop_takes_clicks_while_a_message_box_is_open(qapp, main_window, stop_window):
    def click_both(_dialog):
        _click(main_window, main_window.centralWidget())
        _click(stop_window, stop_window.button)
        qapp.processEvents()
        return main_window.presses, len(stop_window.presses)

    box = QMessageBox(main_window)
    box.setText("Session in progress")

    main_presses, stop_presses = _while_modal(qapp, box, click_both)

    # The main window's own button is blocked, as the audit showed; the STOP window is not.
    assert main_presses == 0
    assert stop_presses == 1


def test_stop_takes_clicks_under_nested_modal_dialogs(qapp, main_window, stop_window):
    outer = QDialog(main_window)
    outer.setModal(True)

    def open_inner(_outer):
        inner = QMessageBox(outer)
        inner.setText("RFID first scan")

        def click(_inner):
            _click(stop_window, stop_window.button)
            qapp.processEvents()
            return len(stop_window.presses)

        during_inner = _while_modal(qapp, inner, click)
        qapp.processEvents()
        # Back under the outer dialog only.
        _click(stop_window, stop_window.button)
        qapp.processEvents()
        return during_inner, len(stop_window.presses)

    during_inner, after_inner = _while_modal(qapp, outer, open_inner)

    assert during_inner == 1
    assert after_inner == 2


def test_stop_lets_go_of_the_dialog_once_it_is_gone(qapp, main_window, stop_window):
    box = QMessageBox(main_window)
    box.setText("x")
    followed = _while_modal(qapp, box, lambda _d: stop_window.windowHandle().transientParent())
    qapp.processEvents()

    assert followed is box.windowHandle()
    assert stop_window.windowHandle().transientParent() is None
    _click(stop_window, stop_window.button)
    qapp.processEvents()
    assert stop_window.presses == [1]


def test_a_modal_open_before_it_shows_does_not_block_it(qapp, main_window):
    presses = []
    window = StopWindow(lambda: presses.append(1), _Prefs())
    box = QMessageBox(main_window)
    box.setText("x")

    def show_and_click(_dialog):
        window.place(main_window)
        window.show()
        qapp.processEvents()
        qapp.processEvents()
        _click(window, window.button)
        qapp.processEvents()
        return len(presses)

    try:
        assert _while_modal(qapp, box, show_and_click) == 1
    finally:
        window.close_for_exit()
        window.deleteLater()


def test_the_operator_cannot_close_it(qapp, stop_window):
    assert not stop_window.windowFlags() & Qt.WindowType.WindowCloseButtonHint
    assert stop_window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint

    stop_window.close()  # Alt+F4 or a window manager's close
    qapp.processEvents()

    assert stop_window.isVisible()


def test_close_for_exit_closes_it(qapp, main_window):
    window = StopWindow(lambda: None, _Prefs())
    window.place(main_window)
    window.show()
    qapp.processEvents()

    window.close_for_exit()
    qapp.processEvents()

    assert not window.isVisible()
    window.deleteLater()


def test_it_never_keeps_the_application_running(qapp):
    window = StopWindow(lambda: None, _Prefs())
    try:
        assert not window.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose)
    finally:
        window.deleteLater()


def test_the_button_never_takes_keyboard_focus(qapp, stop_window):
    assert stop_window.button.focusPolicy() == Qt.FocusPolicy.NoFocus


def test_it_opens_where_the_operator_left_it(qapp, main_window):
    window = StopWindow(lambda: None, _Prefs(QPoint(40, 50)))
    try:
        window.place(main_window)

        assert window.pos() == QPoint(40, 50)
    finally:
        window.deleteLater()


def test_a_saved_place_off_every_screen_falls_back_to_the_default(qapp, main_window):
    window = StopWindow(lambda: None, _Prefs(QPoint(-90000, -90000)))
    try:
        window.place(main_window)

        assert window.pos() == window.default_position(main_window)
    finally:
        window.deleteLater()


def test_only_the_operators_move_is_saved(qapp, main_window):
    prefs = _Prefs()
    window = StopWindow(lambda: None, prefs)
    try:
        window.place(main_window)
        window.show()
        qapp.processEvents()
        assert prefs.stop_window_position is None  # placing it saves nothing

        window.move(window.pos() - QPoint(200, 150))
        qapp.processEvents()

        assert prefs.stop_window_position == window.pos()
    finally:
        window.close_for_exit()
        window.deleteLater()


def test_the_preference_is_absent_until_it_is_moved(tmp_path):
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    prefs = UserPreferences.__new__(UserPreferences)
    prefs._settings = settings

    assert prefs.stop_window_position is None
    assert "ui/stop_window_position" not in settings.allKeys()

    prefs.stop_window_position = QPoint(12, 34)

    assert prefs.stop_window_position == QPoint(12, 34)
