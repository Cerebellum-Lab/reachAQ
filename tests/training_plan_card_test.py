"""A plan reloaded under the same id with other phases gets a new card (B12-09)."""

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from reachaq.app.view.training_plan_content import TrainingPlanContent  # noqa: E402


def _plan(*phase_ids, current):
    phases = [SimpleNamespace(phase_id=pid, name=pid.upper(), description="") for pid in phase_ids]
    return SimpleNamespace(plan_id="plan", name="Plan", description="", phases=phases,
                           current_phase=next(p for p in phases if p.phase_id == current))


def _phase_labels(content):
    card = content.currentWidget()
    return sorted(label.text() for label in card.findChildren(QLabel) if label.text()[:1].isdigit())


def test_a_reloaded_plan_with_new_phases_shows_them():
    QApplication.instance() or QApplication([])
    content = TrainingPlanContent()
    # The setter runs on the GUI thread through invoke_method; call it directly.
    set_plan = getattr(TrainingPlanContent.set_training_plan, "__wrapped__",
                       TrainingPlanContent.set_training_plan)

    set_plan(content, _plan("p1", "p2", current="p1"))
    assert _phase_labels(content) == ["1. P1", "2. P2"]

    set_plan(content, _plan("p1", "p2", "p3", current="p3"))
    assert _phase_labels(content) == ["1. P1", "2. P2", "3. P3"]

    # The same plan again keeps its card.
    card = content.currentWidget()
    set_plan(content, _plan("p1", "p2", "p3", current="p2"))
    assert content.currentWidget() is card
