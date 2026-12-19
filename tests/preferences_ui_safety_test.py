import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from reachaq.app.model.app_model_status import SessionRecordingStatus
from reachaq.app.view import preferences_content as preferences_module
from reachaq.app.view.preferences_content import PreferencesContent


def _qapp():
    return QApplication.instance() or QApplication([])


def test_open_preferences_disable_when_session_leaves_ready(app_model):
    app = _qapp()
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=False, model_location="")
    content = PreferencesContent(app_model.preferences, app_model)
    try:
        assert content._tabs.isEnabled()

        app_model._set_session_recording_status(SessionRecordingStatus.RECORDING)
        app.processEvents()
        assert not content._tabs.isEnabled()

        app_model._set_session_recording_status(SessionRecordingStatus.READY)
        app.processEvents()
        assert content._tabs.isEnabled()
    finally:
        content.close()
        app_model._inference = previous_inference


def test_a_closed_preferences_window_does_not_stop_a_session_starting(app_model):
    # christielab10, 2026-10-02: Preferences was opened and closed, then
    # Record stuck at "arming". The closed window's handler was still
    # subscribed, so ready -> arming called setEnabled on its deleted tabs
    # ("Internal C++ object (PySide6.QtWidgets.QTabWidget) already deleted"),
    # and the error left start_recording after ARMING.
    import shiboken6
    from reachaq.app.view.preferences_dialog import PreferencesDialog

    app = _qapp()
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=False, model_location="")
    try:
        # As MainWindow opens it: a local dialog that is freed after exec().
        dialog = PreferencesDialog(app_model.preferences, app_model)
        content = dialog.findChild(PreferencesContent)
        assert content is not None
        shiboken6.delete(dialog)
        app.processEvents()
        assert not shiboken6.isValid(content)

        app_model._set_session_recording_status(SessionRecordingStatus.ARMING)
        app.processEvents()
        app_model._set_session_recording_status(SessionRecordingStatus.READY)
        app.processEvents()
    finally:
        app_model._inference = previous_inference


def test_data_browser_starts_from_data_location(app_model, monkeypatch, tmp_path):
    _qapp()
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=False, model_location="")
    content = PreferencesContent(app_model.preferences, app_model)
    selected = tmp_path / "selected"
    initial_output_location = app_model.output_location
    calls = []

    def choose_directory(_parent, _title, initial_location):
        calls.append(initial_location)
        return selected.as_posix()

    monkeypatch.setattr(
        preferences_module.QFileDialog,
        "getExistingDirectory",
        choose_directory,
    )
    try:
        content._browse_for_location("data")
        assert calls == [initial_output_location]
        assert content._data_location_edit.text() == selected.as_posix()
    finally:
        content.close()
        app_model._inference = previous_inference


def _record_preference_applies(app_model, monkeypatch):
    from reachaq.app.model.app_model import AppModel

    applied = []
    monkeypatch.setattr(
        AppModel, "output_location",
        property(
            lambda model: model._output_location,
            lambda _model, value: applied.append(("data", value)),
        ),
    )
    monkeypatch.setattr(
        app_model, "update_user_preference",
        lambda name, value: applied.append((name, value)),
    )
    monkeypatch.setattr(
        app_model, "set_inference_model_location",
        lambda value: applied.append(("inference_model", value)),
    )
    return applied


def test_path_and_id_fields_apply_when_editing_finishes_not_per_keystroke(
        app_model, monkeypatch):
    # B11-01: each keystroke in the data location made a project folder, a
    # log file and a configuration save for every prefix of the path.
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    _qapp()
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=True, model_location="")
    content = PreferencesContent(app_model.preferences, app_model)
    applied = _record_preference_applies(app_model, monkeypatch)
    fields = (
        (content._data_location_edit, "data"),
        (content._device_id_edit, "serial_number"),
        (content._animal_location_edit, "animal_location"),
        (content._inference_model_edit, "inference_model"),
        (content._log_location_edit, "log_location"),
    )
    try:
        for edit, name in fields:
            edit.setEnabled(True)
            edit.clear()
            QTest.keyClicks(edit, "newdata")
            assert applied == [], name
            QTest.keyClick(edit, Qt.Key.Key_Return)
            assert applied == [(name, "newdata")], name
            applied.clear()
    finally:
        content.close()
        app_model._inference = previous_inference


def test_a_browsed_data_location_is_applied_once(app_model, monkeypatch, tmp_path):
    _qapp()
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=False, model_location="")
    content = PreferencesContent(app_model.preferences, app_model)
    applied = _record_preference_applies(app_model, monkeypatch)
    selected = (tmp_path / "selected").as_posix()
    monkeypatch.setattr(
        preferences_module.QFileDialog, "getExistingDirectory",
        lambda *_args: selected,
    )
    try:
        content._browse_for_location("data")
        assert applied == [("data", selected)]
    finally:
        content.close()
        app_model._inference = previous_inference


def test_spin_boxes_show_configured_values_outside_their_default_range(app_model):
    # B11-10: each value was set before its range, so Qt clamped it to the
    # default range: -5 showed as 0, 7 as 5 and 150 as 99.99.
    from PySide6.QtWidgets import QDoubleSpinBox

    _qapp()
    algo = app_model.behavior.algorithm
    algo.pellet_uncover_y_dcs = -5.0
    algo.pellet_uncover_delay = 7.0
    algo.pellet_missing_time = 150.0
    previous_inference = app_model._inference
    app_model._inference = SimpleNamespace(is_enabled=False, model_location="")
    content = PreferencesContent(app_model.preferences, app_model)
    try:
        boxes = {box.toolTip(): box for box in content.findChildren(QDoubleSpinBox)}
        assert boxes["Min Y DCS for all hand parts"].value() == -5.0
        assert boxes["Duration with min Y DCS valid before trigger uncover"].value() == 7.0
        assert boxes["Delay pellet missing after which load pellet can be executed"].value() == 150.0
    finally:
        content.close()
        app_model._inference = previous_inference
