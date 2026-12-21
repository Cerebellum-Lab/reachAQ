import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from reachaq.pyside.content_widget import ContentWidget
from reachaq.app.view import main_content as main_content_module
from reachaq.app.view.detachable_panel import PanelState
from reachaq.app.view.main_content import MainContent


@pytest.fixture
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def main_content(qapp, app_model, monkeypatch):
    class _BehaviorPanelStub(ContentWidget):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

    monkeypatch.setattr(main_content_module, "BehaviorContent", _BehaviorPanelStub)
    assert app_model.load_configuration() is True
    content = MainContent(app_model)
    content.resize(1500, 900)
    content.show()
    qapp.processEvents()
    yield content
    content.right_panel_host.collapse()
    content.close()


def test_the_right_side_tabs_start_docked(main_content):
    assert main_content.right_panel_host.state is PanelState.DOCKED
    assert main_content._main_splitter.widget(1) is main_content._right_side_tabs


def test_expanding_takes_the_tabs_out_of_the_splitter(main_content):
    host = main_content.right_panel_host
    panel = main_content._right_side_tabs

    host.expand()

    assert host.state is PanelState.EXPANDED
    assert main_content._main_splitter.widget(1) is not panel
    assert panel.window() is host.window


def test_collapsing_puts_the_tabs_back_in_their_slot(main_content):
    host = main_content.right_panel_host
    panel = main_content._right_side_tabs
    host.expand()

    host.collapse()

    assert host.state is PanelState.DOCKED
    assert main_content._main_splitter.widget(1) is panel


def test_the_expanded_panel_is_wider_than_its_docked_slot(main_content, qapp):
    host = main_content.right_panel_host
    docked_width = main_content._main_splitter.sizes()[1]

    main_content.update_right_panel_tracking()
    host.expand()
    qapp.processEvents()

    assert host.window.width() > docked_width


def test_detaching_and_reattaching_restores_the_slot(main_content):
    host = main_content.right_panel_host
    panel = main_content._right_side_tabs

    host.detach()
    assert host.state is PanelState.DETACHED

    host.reattach()

    assert host.state is PanelState.DOCKED
    assert main_content._main_splitter.widget(1) is panel


def test_closing_the_detached_window_docks_the_panel_and_remembers_it(
        main_content, app_model, qapp):
    # B11-02: closing the detached window with its X left the panel hidden,
    # its Expand and Detach buttons with it, and reopened it detached.
    host = main_content.right_panel_host
    main_content._detach_panel_button.click()
    assert app_model.preferences.right_panel_state == "detached"

    host.window.close()
    qapp.processEvents()

    assert host.state is PanelState.DOCKED
    assert main_content._main_splitter.widget(1) is main_content._right_side_tabs
    assert main_content._right_side_tabs.isVisible()
    assert main_content._detach_panel_button.isVisible()
    assert app_model.preferences.right_panel_state == "docked"


def test_the_placement_is_written_to_preferences(main_content, app_model):
    host = main_content.right_panel_host

    host.expand()

    assert app_model.preferences.right_panel_state == "expanded"


def test_the_toggle_buttons_expand_and_restore(main_content):
    host = main_content.right_panel_host

    main_content._expand_panel_button.click()
    assert host.state is PanelState.EXPANDED

    main_content._expand_panel_button.click()
    assert host.state is PanelState.DOCKED


def test_closing_does_not_overwrite_the_remembered_placement(main_content, app_model):
    # close() brings the panel home so it is destroyed with its parent, but
    # that must not be recorded as the operator choosing docked: it would mean
    # an expanded or detached panel never survived a restart.
    host = main_content.right_panel_host
    host.expand()
    assert app_model.preferences.right_panel_state == "expanded"

    main_content.close()

    assert app_model.preferences.right_panel_state == "expanded"


# --- audit B7-01, B7-03: STOP and the hardware status stay on screen -----------------------

def _plan():
    import json
    from pathlib import Path

    from reachaq.behavior.training.plan import TrainingPlan
    from reachaq.behavior.training.schema import parse_plan

    path = Path(__file__).parent / "behavior" / "fixtures" / "training_plans" / "reach-shaping.json"
    return TrainingPlan(parse_plan(json.loads(path.read_text())))


def test_stop_and_the_hardware_status_stay_visible_with_a_training_plan(main_content, qapp):
    from reachaq.app.model.app_model import AppModel

    stop = main_content._hardware_control_content._stop_button
    status = main_content._hardware_status_content
    assert stop.isVisible() and status.isVisible()
    plan = _plan()

    main_content._model_property_changed(AppModel.Props.TRAINING_PLAN, plan, None)
    qapp.processEvents()

    assert main_content._end_stacked_layout.currentWidget() is main_content._protocol_phase_end_widget
    assert main_content._training_plan_content.isVisible()
    assert stop.isVisible()
    assert status.isVisible()

    main_content._model_property_changed(AppModel.Props.TRAINING_PLAN, None, plan)
    qapp.processEvents()

    assert main_content._end_stacked_layout.currentWidget() is main_content._end_widget_manual
    assert stop.isVisible() and status.isVisible()


def test_the_expanded_panel_leaves_stop_and_the_hardware_row_uncovered(main_content, qapp):
    from PySide6.QtCore import QPoint, QRect

    host = main_content.right_panel_host
    main_content.update_right_panel_tracking()
    host.expand()
    qapp.processEvents()

    covered = host.window.geometry()
    for widget in (main_content._hardware_control_content._stop_button,
                   main_content._end_stacked_widget):
        rect = QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size())
        assert not covered.intersects(rect), (covered, rect)
    # Still the full width it was given, over the rows above.
    assert covered.width() > main_content._main_splitter.sizes()[0] // 2


def test_the_expanded_panel_follows_the_hardware_row_when_it_is_dragged(main_content, qapp):
    host = main_content.right_panel_host
    main_content.update_right_panel_tracking()
    host.expand()
    qapp.processEvents()
    before = host.window.geometry().height()
    sizes = main_content._section_splitter.sizes()

    sizes[2] += 100
    sizes[1] -= 100
    main_content._section_splitter.setSizes(sizes)
    main_content._section_splitter.splitterMoved.emit(0, 2)
    qapp.processEvents()

    assert host.window.geometry().height() < before
