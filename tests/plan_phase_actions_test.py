"""A stale Next/Previous phase action at the plan's end does nothing (B7-10)."""
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from reachaq.app.view.main_window import MainWindow  # noqa: E402


class _Plan:
    plan_id = "p"

    def __init__(self, index):
        self.phases = ["p1", "p2"]
        self.current_phase = self.phases[index]
        self.can_advance = index < 1
        self.can_fallback = index > 0

    def advance(self):
        raise RuntimeError("already at the last phase")

    def fallback(self):
        raise RuntimeError("already at the first phase")


def _window(plan):
    return SimpleNamespace(_app_model=SimpleNamespace(attached_plan=plan))


def test_next_at_the_last_phase_does_nothing():
    MainWindow.on_next_plan_phase(_window(_Plan(1)))


def test_previous_at_the_first_phase_does_nothing():
    MainWindow.on_previous_plan_phase(_window(_Plan(0)))
