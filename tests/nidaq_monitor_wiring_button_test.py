"""A wiring test the monitor refuses to start leaves its button usable (B11-08)."""

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from reachaq.app.view.nidaq_monitor_window import NidaqMonitorWindow  # noqa: E402


class _Flag:
    def __init__(self, value):
        self.value = value

    def setEnabled(self, value):  # noqa: N802 - mirrors Qt
        self.value = value

    def isChecked(self):  # noqa: N802 - mirrors Qt
        return False


class _Text:
    def __init__(self):
        self.text = ""

    def setText(self, text):  # noqa: N802 - mirrors Qt
        self.text = text

    setPlainText = setText


def _tab(worker_running):
    tab = SimpleNamespace(
        _worker=SimpleNamespace(isRunning=lambda: worker_running),
        _status=_Text(), _test_output=_Text(), _run_test=_Flag(True),
        _test_shutters=_Flag(False), _wiring_test_finished=lambda ok, output: None,
        _session=SimpleNamespace(wiring_test_command=lambda open_shutters: ["verify"],
                                 run_wiring_test=lambda open_shutters: (True, "")),
    )
    tab._run_in_background = lambda work, done: NidaqMonitorWindow._run_in_background(tab, work, done)
    return tab


def test_a_refused_wiring_test_leaves_the_button_enabled():
    tab = _tab(worker_running=True)

    NidaqMonitorWindow._run_wiring_test(tab)

    assert tab._status.text == "another action is still running"
    assert tab._run_test.value is True
    assert tab._test_output.text == ""
