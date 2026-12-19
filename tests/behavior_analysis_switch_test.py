"""The Live trial analysis switch follows the session state (B11-09).

The model changes intertrial analysis only while READY. The switch used to
stay clickable while recording, and a refused click left it showing the state
the operator clicked rather than the one in force.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from reachaq.app.model.app_model_status import SessionRecordingStatus  # noqa: E402


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


class _Event:
    def __iadd__(self, _callback):
        return self


def _content(app_model):
    from reachaq.app.view.behavior_content import BehaviorContent

    inference = SimpleNamespace(
        IS_ENABLED="is_enabled", STATUS="status", MODEL_LOCATION="model_location",
        status="disabled", model_location="", property_changed=_Event())
    return BehaviorContent(app_model, app_model.behavior, inference)


def _stored(app_model):
    return app_model.behavior.algorithm.active_config.session_control.intertrial_analysis_enabled


def test_the_switch_is_usable_only_while_ready(qapp, app_model):
    content = _content(app_model)

    content._update_recording_controls(SessionRecordingStatus.RECORDING)
    assert not content._intersession_toggle.isEnabled()
    content._update_recording_controls(SessionRecordingStatus.READY)
    assert content._intersession_toggle.isEnabled()


def test_a_refused_change_puts_the_switch_back(qapp, app_model, monkeypatch):
    content = _content(app_model)
    before = _stored(app_model)

    def refuse(enabled):
        raise RuntimeError("Changing intertrial analysis is unavailable while session state is recording")

    monkeypatch.setattr(app_model, "set_intertrial_analysis_enabled", refuse)
    content._intersession_toggle.setChecked(not before)

    assert content._intersession_toggle.isChecked() == before
    assert _stored(app_model) == before
