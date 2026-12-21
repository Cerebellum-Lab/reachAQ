"""B11-15, Ben's call: starting System Mode closes the DAQ monitor.

The monitor opens only in Idle, but nothing closed it when System Mode started
afterwards: it kept the NI input stream paused (BLOCKED, and Record refused when
the stream is required) and its tone, STIM and laser buttons stayed one click away.
"""

import os
from functools import partial
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from reachaq.app.view.main_window import MainWindow


def _window(order, monitor):
    window = mock.MagicMock()
    window._start_capture_thread = None
    window._daq_monitor_window = monitor
    window._app_model.capture_start = lambda **_kwargs: order.append("capture_start") or True
    window._close_daq_monitor = partial(MainWindow._close_daq_monitor, window)
    return window


def _monitor(order, visible=True):
    return SimpleNamespace(isVisible=lambda: visible, close=lambda: order.append("monitor closed"))


def test_starting_system_mode_closes_the_monitor_before_the_acquisition_starts():
    order = []
    window = _window(order, _monitor(order))

    MainWindow._on_capture_start_stop(window, True)
    window._start_capture_thread.join(5)

    assert order == ["monitor closed", "capture_start"]


def test_a_monitor_already_closed_or_never_opened_is_left_alone():
    order = []
    MainWindow._close_daq_monitor(_window(order, _monitor(order, visible=False)))
    MainWindow._close_daq_monitor(_window(order, None))
    assert order == []
