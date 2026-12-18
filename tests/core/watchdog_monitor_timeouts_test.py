"""Every watchdog timeout is handed to the app, not only the first.

The monitor published only is_engaged, "some watchdog has timed out", and the
app acted on its False->True edge. With one watchdog handled and unregistered,
a second one timing out by the next check left the flag True->True: no event,
and that watchdog - and every later one, the CAN reader's included - was never
handled (audit B6-02).
"""

import time
from types import SimpleNamespace

import pytest

from reachaq.app.model.app_model import AppModel
from reachaq.core.analysis.watchdog_monitor import WatchdogMonitor


class _Monitor:
    """A monitor driven by hand, with the app's handler: handle, then unregister."""

    def __init__(self, keys, *, unregister=True):
        self.monitor = WatchdogMonitor()
        self.monitor._running = True  # check_state by hand, no daemon thread
        self.handled = []
        self._stale = set()
        self._unregister = unregister
        for key in keys:
            self.monitor.register_watchdog(key, lambda key=key: self._stamp(key))
        self.monitor.property_changed += self._on_changed

    def _stamp(self, key):
        return time.perf_counter() - (60 if key in self._stale else 0)

    def _on_changed(self, name, value, _old):
        if name == self.monitor.TIMED_OUT_PROPERTY:
            for key in value:
                self.handled.append(key)
                if self._unregister:
                    self.monitor.unregister_watchdog(key)

    def stall(self, key):
        self._stale.add(key)

    def resume(self, key):
        self._stale.discard(key)

    def check(self):
        self.monitor.check_state()


@pytest.fixture
def rig():
    made = _Monitor(["camera.camera3", "camera.camera4", "device_reader"])
    yield made
    made.monitor._cur_timer.cancel()


def test_a_second_timeout_one_check_later_is_handled(rig):
    rig.stall("camera.camera3")
    rig.check()
    rig.stall("camera.camera4")
    rig.check()

    assert rig.handled == ["camera.camera3", "camera.camera4"]


def test_a_later_can_reader_timeout_is_handled(rig):
    rig.stall("camera.camera3")
    rig.check()
    rig.stall("camera.camera4")
    rig.check()
    rig.stall("device_reader")
    for _ in range(3):
        rig.check()

    assert rig.handled == ["camera.camera3", "camera.camera4", "device_reader"]


def test_two_timeouts_in_one_check_are_both_handled(rig):
    rig.stall("camera.camera3")
    rig.stall("device_reader")
    rig.check()

    assert sorted(rig.handled) == ["camera.camera3", "device_reader"]


def test_a_timeout_is_handed_over_once_while_it_lasts():
    made = _Monitor(["camera.camera3"], unregister=False)
    made.stall("camera.camera3")
    for _ in range(3):
        made.check()
    made.resume("camera.camera3")
    made.check()
    made.stall("camera.camera3")
    made.check()

    assert made.handled == ["camera.camera3", "camera.camera3"]
    made.monitor._cur_timer.cancel()


def test_a_restarted_monitor_hands_over_a_timeout_still_out():
    """start() clears is_engaged, so the edge always handled such a watchdog again."""
    made = _Monitor(["camera.camera3"], unregister=False)
    made.monitor.use_daemon = False  # restart without a check thread
    made.stall("camera.camera3")
    made.check()
    made.monitor.stop()
    made.monitor.start()
    made.check()

    assert made.handled == ["camera.camera3", "camera.camera3"]
    made.monitor.stop()


def test_the_app_handles_each_timed_out_watchdog_once():
    handled = []
    app = SimpleNamespace(
        _analysis=SimpleNamespace(watchdog_monitor=WatchdogMonitor),
        _handle_watchdog_timeout=handled.append,
    )

    AppModel._on_watchdog_property_changed(app, WatchdogMonitor.IS_ENGAGED, True, False)
    AppModel._on_watchdog_property_changed(
        app, WatchdogMonitor.TIMED_OUT_PROPERTY, ["camera.camera4", "device_reader"], None)

    assert handled == ["camera.camera4", "device_reader"]
