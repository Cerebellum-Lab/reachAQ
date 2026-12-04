"""The close thread never touches a widget.

_on_capture_start_stop(False) enables and disables the window's actions and the
System Mode combo and refreshes the UI. The close thread called it directly, so
those widgets were changed off the GUI thread while the GUI thread was also
running, and a close could freeze.
"""

import os
import threading
import time
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from reachaq.app.view.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _window(calls):
    window = SimpleNamespace()
    window._app_model = SimpleNamespace(
        hardware=SimpleNamespace(estop_if_moving=lambda reason: calls.append(("estop", threading.current_thread()))),
        on_close=lambda: calls.append(("on_close", threading.current_thread())),
    )

    def start_stop(is_toggled, **_kwargs):
        calls.append(("start_stop", threading.current_thread()))
        assert is_toggled is False
        # What the GUI-thread part leaves behind: the StopAcquisition thread to join.
        stopper = threading.Thread(target=lambda: calls.append(("capture_stop", threading.current_thread())))
        window._stop_capture_thread = stopper
        stopper.start()

    window._on_capture_start_stop = start_stop
    window._stop_capture_thread = None
    window._timer_calibrate_diamond_triangle = mock.Mock()
    window._on_any_hardware_refresh = lambda running: None
    window._finish_close = lambda: calls.append(("finish", threading.current_thread()))
    window._start_capture_stop_on_gui_thread = (
        lambda **kwargs: MainWindow._start_capture_stop_on_gui_thread(window, **kwargs))
    return window


def _run_close_thread(qapp, window):
    closer = threading.Thread(target=MainWindow._execute_close, args=(window,), name="close")
    closer.start()
    deadline = time.monotonic() + 10
    while closer.is_alive() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.001)
    assert not closer.is_alive(), "the close thread finished"
    qapp.processEvents()


def test_the_capture_stop_is_started_on_the_gui_thread(qapp):
    calls = []
    _run_close_thread(qapp, _window(calls))

    names = [name for name, _thread in calls]
    # In order: ESTOP first, the stop begun and joined before the model closes.
    assert names == ["estop", "start_stop", "capture_stop", "on_close", "finish"]
    threads = dict(calls)
    assert threads["start_stop"] is threading.main_thread()
    assert threads["finish"] is threading.main_thread()
    assert threads["estop"].name == "close" and threads["on_close"].name == "close"


def test_a_gui_thread_that_does_not_answer_does_not_hold_the_close(qapp):
    calls = []
    window = _window(calls)
    closer = threading.Thread(
        target=lambda: calls.append(("result", MainWindow._start_capture_stop_on_gui_thread(window, timeout=0.05))))
    closer.start()
    closer.join(5)  # no processEvents: the GUI thread is busy
    assert not closer.is_alive()
    assert calls == [("result", False)]

    # Run late, it does nothing: the close has carried on without it.
    qapp.processEvents()
    assert calls == [("result", False)]
