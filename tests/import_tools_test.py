

import inspect
import re
from types import SimpleNamespace

import pytest

import reachaq.app


def test_we_can_import_acquisition_main_window():
    from reachaq.app.view import main_window


def test_main_window_subscribes_only_existing_callbacks():
    from reachaq.app.view.main_window import MainWindow

    source = inspect.getsource(MainWindow.__init__)
    callback_names = set(re.findall(r"\+= self\.(\w+)", source))

    assert callback_names
    assert not [name for name in callback_names if not hasattr(MainWindow, name)]


def test_hardware_switches_use_persistent_file_submenu_and_deferred_refresh():
    from reachaq.app.view.hardware_status_content import HardwareStatusContent
    from reachaq.app.view.main_window import MainWindow

    menu_source = inspect.getsource(MainWindow._configure_menubar)
    apply_source = inspect.getsource(MainWindow._apply_hardware_menu_values)
    status_source = inspect.getsource(HardwareStatusContent)

    assert 'MultiSelectionMenu("Hardware", file_menu)' in menu_source
    assert "aboutToHide.connect(self._flush_pending_hardware_refresh)" in menu_source
    assert "update_hardware_configuration" in apply_source
    assert "_hardware_refresh_pending" in apply_source
    assert "Hardware Configuration" not in status_source


def test_hardware_menu_checkmarks_follow_loaded_configuration():
    from reachaq.app.view.main_window import MainWindow

    class ActionStub:
        def __init__(self):
            self.checked = None
            self.tooltip = None

        def blockSignals(self, _blocked):
            pass

        def setChecked(self, checked):
            self.checked = checked

        def setText(self, _text):
            pass

        def setToolTip(self, tooltip):
            self.tooltip = tooltip

    hardware = SimpleNamespace(
        can_enabled=True,
        pellet_controller_enabled=False,
        nidaq_enabled=True,
        rfid_reader_enabled=True,
        rfid_device="/dev/serial/by-id/test-rfid",
    )
    actions = {
        name: ActionStub()
        for name in (
            "can_enabled",
            "pellet_controller_enabled",
            "nidaq_enabled",
            "rfid_reader_enabled",
        )
    }
    window = SimpleNamespace(
        _app_model=SimpleNamespace(
            loaded_configuration=SimpleNamespace(hardware=hardware)
        ),
        hardware_enable_actions=actions,
        rfid_device_action=ActionStub(),
    )

    MainWindow._sync_hardware_menu_actions(window)

    assert actions["can_enabled"].checked is True
    assert actions["pellet_controller_enabled"].checked is False
    assert actions["nidaq_enabled"].checked is True
    assert actions["rfid_reader_enabled"].checked is True
    assert window.rfid_device_action.tooltip == hardware.rfid_device


@pytest.mark.parametrize("enabled", [True, False])
def test_the_rehome_setting_is_saved_from_the_menu_without_a_hardware_refresh(enabled):
    # A refresh would connect and home the stage.
    from reachaq.app.view.main_window import MainWindow
    from reachaq.core import HardwareConfiguration

    applied = []
    window = SimpleNamespace(_app_model=SimpleNamespace(loaded_configuration=SimpleNamespace(
        hardware=HardwareConfiguration(rehome_after_can_failure=not enabled))))
    window._hardware_menu_values = lambda **values: MainWindow._hardware_menu_values(window, **values)
    window._apply_hardware_menu_values = lambda values, *, refresh_if_enabled: applied.append(
        (values["rehome_after_can_failure"], refresh_if_enabled))

    MainWindow._set_hardware_enabled_from_menu(window, "rehome_after_can_failure", enabled)

    assert applied == [(enabled, False)]
    assert '"rehome_after_can_failure"' in inspect.getsource(MainWindow._create_actions)


def test_we_can_import_headless():
    from reachaq.app import headless


def test_we_can_import_pellet_delivery_window():
    from reachaq.pellet_delivery.view import main_window


class _EnableRecorder:
    def __init__(self):
        self.enabled = None

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)


def test_the_daq_monitor_is_offered_only_while_idle():
    # It pauses the application's NI-DAQ stream, which in System Mode is the
    # acquisition's. The action was enabled only once, after a DAQ ports
    # discovery, and otherwise stayed enabled in every state.
    from reachaq.app.model.app_model_status import (
        AppModelStatus,
        SessionRecordingStatus,
    )
    from reachaq.app.view.main_window import MainWindow

    controls = (
        "_app_model_status_combo", "run_action", "preferences_action",
        "edit_camera_settings_action", "edit_daq_ports_action",
        "make_3d_calib_action", "refresh_hardware_action",
        "_animal_dropdown_combo", "_rfid_entry", "animal_metadata_action",
        "_training_plan_combo", "_notes", "calib_diamond_triangle_action",
        "daq_monitor_action", "calibration_library_action",
    )
    offered = {}
    run_offered = {}
    for label, status, recording, started, calibrating in (
        ("idle", AppModelStatus.IDLE, SessionRecordingStatus.READY, False, False),
        ("running", AppModelStatus.RUNNING, SessionRecordingStatus.READY, True, False),
        ("recording", AppModelStatus.RUNNING, SessionRecordingStatus.RECORDING, True, False),
        # A laser calibration ramp holds the NI-DAQ lines in Idle.
        ("calibrating", AppModelStatus.IDLE, SessionRecordingStatus.READY, False, True),
    ):
        window = SimpleNamespace(
            _start_capture_thread=None,
            _stop_capture_thread=None,
            _hardware_refresh_thread=None,
            _nidaq_discovery_thread=None,
            has_loaded_valid_dcs=False,
            _app_model=SimpleNamespace(
                status=status,
                session_recording_status=recording,
                acquisition_started=started,
                laser_calibration_active=calibrating,
            ),
            _set_hardware_menu_actions_enabled=lambda _enabled: None,
            _set_capture_binning_actions_enabled=lambda _enabled: None,
            **{name: _EnableRecorder() for name in controls},
        )
        MainWindow._refresh_ui_availability(window)
        offered[label] = window.daq_monitor_action.enabled
        run_offered[label] = window.run_action.enabled

    assert offered == {
        "idle": True, "running": False, "recording": False, "calibrating": False}
    assert run_offered["idle"] and not run_offered["calibrating"]
