import logging
import os
from types import SimpleNamespace
from unittest import mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from reachaq.core import CameraId, HardwareConfiguration, ObservableObject  # noqa: E402
from reachaq.core.capture import CaptureProcessStatus  # noqa: E402
from reachaq.video import CaptureCameraAttrs  # noqa: E402
from reachaq.app.model.hardware_scan import HardwareScanEntry, scan_can_adapters, scan_gpus  # noqa: E402
from reachaq.app.model.nidaq_discovery import NidaqDevicePorts  # noqa: E402
from reachaq.app.model.app_model import AppModel  # noqa: E402
from reachaq.app.model.subsystem_status import (  # noqa: E402
    SubsystemId,
    SubsystemState,
    SubsystemStatus,
)
from reachaq.app.view.hardware_status_content import HardwareStatusContent  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _ObservableStub(ObservableObject):
    def __init__(self, **values):
        super().__init__()
        for name, value in values.items():
            setattr(self, name, value)


class _AppModelStub(ObservableObject):
    def __init__(self):
        super().__init__(("configuration_loaded_event",))
        self.message_handler = _ObservableStub()
        self.cameras = (
            _ObservableStub(
                name="left",
                camera_id=CameraId.Left,
                is_enabled=True,
                camera_source=CaptureCameraAttrs("Spinnaker 111", "spinnaker://111"),
                capture_process_status=CaptureProcessStatus.UNKNOWN,
            ),
            _ObservableStub(
                name="right",
                camera_id=CameraId.Right,
                is_enabled=False,
                camera_source=CaptureCameraAttrs("Spinnaker 222", "spinnaker://222"),
                capture_process_status=CaptureProcessStatus.UNKNOWN,
            ),
            _ObservableStub(
                name="stimCam",
                camera_id=CameraId.Camera3,
                is_enabled=False,
                camera_source=CaptureCameraAttrs("stimCam", "spinnaker://333"),
                capture_process_status=CaptureProcessStatus.UNKNOWN,
            ),
        )
        self.hardware = _ObservableStub(
            nidaq_enabled=False,
            can_enabled=False,
            pellet_controller_enabled=False,
            connected=False,
            pellet_version="",
            pellet_status_timeout_engaged=False,
            io_module_enabled=False,
        )
        self.loaded_configuration = SimpleNamespace(
            hardware=HardwareConfiguration(
                can_enabled=False,
                pellet_controller_enabled=False,
                nidaq_enabled=False,
                rfid_reader_enabled=False,
                rfid_device="/dev/serial/by-id/test-rfid",
            )
        )
        self.nidaq_signal_monitor = _ObservableStub(
            configuration=SimpleNamespace(
                channels=(
                    SimpleNamespace(
                        name="cam_frames",
                        physical_channel="DevInputs/port0/line2",
                        kind="digital",
                    ),
                )
            ),
            is_starting=False,
            is_running=False,
        )
        self.laser = _ObservableStub(
            configuration=SimpleNamespace(backend="disabled", channels=tuple()),
            is_connected=False,
        )
        self.nidaq_ports = SimpleNamespace(
            device_name="DevOutputs",
            tone1="DevOutputs/port0/line0",
        )
        self.configured_nidaq_device_names = ("DevOutputs", "DevInputs")
        self.rfid_reader_status = None
        self.rfid_scan_result = None
        self.subsystem_statuses = {
            SubsystemId.RFID_READER.value: SubsystemStatus(
                SubsystemId.RFID_READER.value,
                SubsystemState.DISABLED,
                reason="RFID reader disabled",
            )
        }
        self.hardware_scan_results = {
            "cameras": HardwareScanEntry(
                "✓ 4 camera source(s)\n"
                "→ Spinnaker 111\n"
                "→ Spinnaker 222\n"
                "→ Spinnaker 333\n"
                "→ Random Image",
                "ok",
            ),
            "nidaq": HardwareScanEntry(
                "✓ 2 NI-DAQ card(s)\n"
                "→ DevInputs · PXI-6221 · #28853\n"
                "→ DevOutputs · PXI-6713 · #11136",
                "ok",
            ),
            "can": HardwareScanEntry(
                "✓ PEAK PCIe adapter · peak_pciefd\n"
                "→ can0 ↑ · selected\n"
                "  ↳ app: socketcan → can0",
                "ok",
            ),
            "pellet": HardwareScanEntry("Pellet controller not in use", "disabled"),
            "gpu": HardwareScanEntry("✓ 1 NVIDIA GPU\n→ GPU0 Test GPU · 4096 MiB · drv 1.0", "ok"),
            "laser": HardwareScanEntry("not probed; backend disabled", "disabled"),
        }


def test_status_panel_columns_and_scan_results(qapp):
    content = HardwareStatusContent(_AppModelStub())
    try:
        content.resize(480, 420)
        content.show()
        qapp.processEvents()
        assert tuple(content._category_panels) == (
            "cameras",
            "nidaq",
            "can",
            "pellet",
            "rfid",
            "gpu",
            "laser",
            "calibration",
            "history",
        )
        assert all(not panel.is_expanded for panel in content._category_panels.values())
        assert all(label.isHidden() for label in content._info_labels.values())
        assert all(panel.details_scroll.isHidden() for panel in content._category_panels.values())
        assert content._enabled_labels["nidaq"].text() == "Disabled"
        assert content._device_labels["nidaq"].text() == "NI-DAQ"
        assert content._device_labels["can"].text() == "CAN Adapter"
        can_info = content._category_panels["can"].details_text
        assert "PEAK PCIe adapter | peak_pciefd" in can_info
        assert "| connected" in can_info
        assert "can0" in can_info and "| selected" in can_info and "| up" in can_info
        assert "#f0f2f4" in content._category_panels["can"].header.styleSheet()
        assert "#e8f5ec" in content._category_panels["cameras"].header.styleSheet()

        nidaq_panel = content._category_panels["nidaq"]
        nidaq_info = nidaq_panel.details_text
        nidaq_lines = nidaq_info.splitlines()
        pipe_positions = tuple(index for index, char in enumerate(nidaq_lines[0]) if char == "|")
        assert pipe_positions
        assert all(
            tuple(index for index, char in enumerate(line) if char == "|") == pipe_positions
            for line in nidaq_lines[1:]
            if not line.startswith("!")
        )
        assert "<b><u>" in content._info_labels["nidaq"].text()
        assert "DevInputs" in nidaq_info and "PXI-6221 · #28853" in nidaq_info
        assert "DevOutputs" in nidaq_info and "PXI-6713 · #11136" in nidaq_info
        assert "input stream" in nidaq_info and "DevOutputs, DevInputs" in nidaq_info
        assert "tone1" in nidaq_info and "DevOutputs/port0/line0" in nidaq_info
        assert "cam_frames" in nidaq_info and "digital stream" in nidaq_info

        camera_info = content._category_panels["cameras"].details_text
        assert "left" in camera_info and "111" in camera_info and "idle" in camera_info
        assert "right" in camera_info and "222" in camera_info and "disabled" in camera_info
        assert "stimCam" in camera_info and "333" in camera_info
        assert "web" not in camera_info
        assert "Random Image" not in camera_info
        gpu_info = content._category_panels["gpu"].details_text
        assert "GPU0" in gpu_info and "Test GPU · 4096 MiB · drv 1.0" in gpu_info
        pellet_info = content._category_panels["pellet"].details_text
        assert "firmware" in pellet_info and "unknown" in pellet_info
        rfid_info = content._category_panels["rfid"].details_text
        assert "RFID reader disabled" in rfid_info
        assert content._enabled_labels["rfid"].text() == "Disabled"

        content._device_labels["can"].click()
        qapp.processEvents()
        assert content._category_panels["can"].is_expanded
        assert not content._info_labels["can"].isHidden()
        assert not content._category_panels["can"].details_scroll.isHidden()
        assert content._category_panels["can"].details_scroll.maximumHeight() == 170

        nidaq_panel.toggle_button.click()
        nidaq_panel.details_scroll.setFixedSize(240, 72)
        qapp.processEvents()
        assert nidaq_panel.details_scroll.horizontalScrollBar().maximum() > 0
        assert nidaq_panel.details_scroll.verticalScrollBar().maximum() > 0

        content._device_labels["can"].click()
        assert content._info_labels["can"].isHidden()
        assert content._category_panels["can"].details_scroll.isHidden()
    finally:
        content.deleteLater()


def test_rfid_runtime_and_last_scan_update_hardware_status(qapp):
    app_model = _AppModelStub()
    app_model.rfid_reader_status = SimpleNamespace(
        device="/dev/serial/by-id/test-rfid",
        state=SimpleNamespace(value="ready"),
        reason="reader connected",
    )
    app_model.rfid_scan_result = SimpleNamespace(
        kind=SimpleNamespace(value="selected"),
        rfid="A" * 26,
        animal=SimpleNamespace(name="Mouse 17"),
    )
    app_model.subsystem_statuses[SubsystemId.RFID_READER.value] = SubsystemStatus(
        SubsystemId.RFID_READER.value,
        SubsystemState.READY,
        reason="reader connected",
    )
    content = HardwareStatusContent(app_model)
    try:
        panel = content._category_panels["rfid"]
        assert content._enabled_labels["rfid"].text() == "Enabled"
        assert "/dev/serial/by-id/test-rfid" in panel.details_text
        assert "reader connected" in panel.details_text
        assert "Mouse 17" in panel.details_text
        assert "#e8f5ec" in panel.header.styleSheet()
    finally:
        content.deleteLater()


def test_io_module_row_appears_only_when_enabled(qapp):
    app_model = _AppModelStub()
    app_model.subsystem_statuses[SubsystemId.CAN_IO_MODULE.value] = SubsystemStatus(
        SubsystemId.CAN_IO_MODULE.value,
        SubsystemState.FAILED,
        error="Module 8 has sent nothing for over a second.",
    )
    content = HardwareStatusContent(app_model)
    try:
        assert "io module" not in content._category_panels["can"].details_text

        app_model.hardware.io_module_enabled = True
        app_model.hardware.property_changed("io_module_enabled", True, False)
        qapp.processEvents()

        can_info = content._category_panels["can"].details_text
        assert "io module" in can_info
        assert "Module 8 has sent nothing for over a second." in can_info
        assert "| failed" in can_info
    finally:
        content.deleteLater()


def test_io_module_row_follows_the_status(qapp):
    app_model = _AppModelStub()
    app_model.hardware.io_module_enabled = True
    content = HardwareStatusContent(app_model)
    try:
        assert "status unavailable" in content._category_panels["can"].details_text

        app_model.subsystem_statuses[SubsystemId.CAN_IO_MODULE.value] = SubsystemStatus(
            SubsystemId.CAN_IO_MODULE.value,
            SubsystemState.BLOCKED,
            reason="IO module not on the bus",
        )
        app_model.property_changed("subsystem_statuses", app_model.subsystem_statuses, None)
        qapp.processEvents()

        can_info = content._category_panels["can"].details_text
        assert "IO module not on the bus" in can_info
        assert "| blocked" in can_info
    finally:
        content.deleteLater()


def test_pellet_firmware_version_updates_hardware_status(qapp):
    app_model = _AppModelStub()
    app_model.hardware.pellet_controller_enabled = True
    content = HardwareStatusContent(app_model)
    try:
        app_model.hardware.pellet_version = "1.2.5"
        app_model.hardware.property_changed("pellet_version", "1.2.5", "")
        qapp.processEvents()

        pellet_info = content._category_panels["pellet"].details_text
        assert "firmware" in pellet_info
        assert "Pellet: 1.2.5" in pellet_info
        assert "reported" in pellet_info
    finally:
        content.deleteLater()


@pytest.mark.parametrize(
    "connected,scan_entry,expected_color,expected_status",
    (
        (
            True,
            HardwareScanEntry("✓ controller session connected", "ok"),
            "#e8f5ec",
            "connected",
        ),
        (
            False,
            HardwareScanEntry(
                "! controller connection failed\n→ connection timeout",
                "error",
            ),
            "#fdebec",
            "connection failed",
        ),
    ),
)
def test_pellet_connection_outcome_controls_status_color(
    qapp,
    connected,
    scan_entry,
    expected_color,
    expected_status,
):
    app_model = _AppModelStub()
    app_model.hardware.can_enabled = True
    app_model.hardware.pellet_controller_enabled = True
    app_model.hardware.connected = connected
    app_model.hardware_scan_results["pellet"] = scan_entry
    content = HardwareStatusContent(app_model)
    try:
        panel = content._category_panels["pellet"]
        assert expected_color in panel.header.styleSheet()
        assert expected_status in panel.details_text
    finally:
        content.deleteLater()


def test_hardware_model_persists_reported_pellet_version(app_model):
    hardware = app_model.hardware

    hardware._message_handler_property_changed(
        app_model.message_handler.FIRMWARE_VERSION_PROPERTY,
        "Pellet: 1.2.5",
        None,
    )

    assert hardware.pellet_version == "1.2.5"


def test_enabled_category_uses_warning_color_from_scan(qapp):
    app_model = _AppModelStub()
    app_model.hardware.nidaq_enabled = True
    app_model.hardware_scan_results["nidaq"] = HardwareScanEntry("DAQ partially ready", "warning")
    content = HardwareStatusContent(app_model)
    try:
        assert content._enabled_labels["nidaq"].text() == "Enabled"
        assert "#fff4d6" in content._category_panels["nidaq"].header.styleSheet()
        assert content._info_labels["nidaq"].isHidden()
    finally:
        content.deleteLater()


def _patch_hardware_scans(app_model, monkeypatch):
    from reachaq.app.model import app_model as app_model_module

    camera_sources = (
        CaptureCameraAttrs("Random Image", "random://0?width=300&height=200"),
        CaptureCameraAttrs("Spinnaker 111", "spinnaker://111"),
    )
    nidaq_devices = (
        NidaqDevicePorts(
            name="DevOutputs",
            product_type="PXI-6713",
            product_number=11136,
            analog_outputs=("DevOutputs/ao0",),
        ),
        NidaqDevicePorts(
            name="DevInputs",
            product_type="PXI-6221",
            product_number=28853,
            analog_inputs=("DevInputs/ai0",),
        ),
    )
    monkeypatch.setattr(app_model_module, "create_camera_list", lambda **_kwargs: camera_sources)
    monkeypatch.setattr(app_model_module, "discover_nidaq_devices", lambda: (nidaq_devices, None))
    monkeypatch.setattr(
        app_model_module,
        "scan_can_adapters",
        lambda **_kwargs: HardwareScanEntry(
            "✓ PEAK PCIe adapter\n→ can0 ↑ · selected\n  ↳ app: socketcan → can0",
            "ok",
        ),
    )
    monkeypatch.setattr(
        app_model_module,
        "scan_gpus",
        lambda: HardwareScanEntry("✓ 1 NVIDIA GPU\n→ GPU0 Test GPU", "ok"),
    )
    initialize_pellet = mock.Mock(
        return_value=HardwareScanEntry(
            "✓ controller session connected · firmware 1.2.5",
            "ok",
        )
    )
    monkeypatch.setattr(
        app_model,
        "_initialize_pellet_controller_for_refresh",
        initialize_pellet,
    )
    return initialize_pellet


def test_hardware_refresh_publishes_discovered_devices(app_model, monkeypatch):
    initialize_pellet = _patch_hardware_scans(app_model, monkeypatch)

    app_model.refresh_hardware_bindings()

    initialize_pellet.assert_called_once_with()
    results = app_model.hardware_scan_results
    assert set(results) == {"cameras", "nidaq", "can", "pellet", "gpu", "laser"}
    assert "Spinnaker 111" in results["cameras"].info
    assert results["cameras"].state == "ok"
    assert "DevInputs" in results["nidaq"].info
    assert "DevOutputs" in results["nidaq"].info
    assert "DevOutputs · PXI-6713 · #11136" in results["nidaq"].info
    assert "DevInputs · PXI-6221 · #28853" in results["nidaq"].info
    assert results["nidaq"].state == "ok"
    assert "can0 ↑ · selected" in results["can"].info
    assert "controller session connected" in results["pellet"].info
    assert results["pellet"].state == "ok"
    assert results["gpu"].state == "ok"


def test_hardware_refresh_reports_wiring_once_configured(app_model, monkeypatch, caplog):
    # From 2026-09-22 this block named a variable that did not exist, raised
    # on every refresh, and the wiring summary never appeared. The fixture's
    # configuration asserts no wiring points, so the summary is 0 of 0.
    _patch_hardware_scans(app_model, monkeypatch)
    assert app_model.load_configuration() is True

    with caplog.at_level(logging.ERROR):
        app_model.refresh_hardware_bindings()

    wiring = app_model.hardware_scan_results["nidaq_wiring"]
    assert wiring.info == "NI-DAQ wiring 0/0 confirmed"
    assert wiring.state == "ok"
    assert not [r for r in caplog.records if "wiring verification could not be read" in r.getMessage()]


def test_startup_refresh_initializes_pellet_controller():
    command_queue = object()
    hardware = SimpleNamespace(
        can_enabled=True,
        pellet_controller_enabled=True,
        connected=False,
        pellet_version="",
        safety_shutdown=mock.Mock(),
    )

    def connect(received_queue):
        assert received_queue is command_queue
        hardware.connected = True
        hardware.pellet_version = "1.2.5"

    hardware.connect = mock.Mock(side_effect=connect)
    app_model = object.__new__(AppModel)
    app_model._hardware = hardware
    app_model._system_message_handler = SimpleNamespace(input_queue=command_queue)

    result = app_model._initialize_pellet_controller_for_refresh()
    app_model._ensure_pellet_controller_connected()

    hardware.connect.assert_called_once_with(command_queue)
    hardware.safety_shutdown.assert_not_called()
    assert result.state == "ok"
    assert "firmware 1.2.5" in result.info


def test_startup_refresh_reports_and_cleans_up_pellet_connection_failure():
    hardware = SimpleNamespace(
        can_enabled=True,
        pellet_controller_enabled=True,
        connected=False,
        pellet_version="",
        connect=mock.Mock(side_effect=TimeoutError("connection timeout")),
        safety_shutdown=mock.Mock(),
    )
    app_model = object.__new__(AppModel)
    app_model._hardware = hardware
    app_model._system_message_handler = SimpleNamespace(input_queue=object())

    result = app_model._initialize_pellet_controller_for_refresh()

    assert result.state == "error"
    assert "connection failed" in result.info
    assert "connection timeout" in result.info
    hardware.safety_shutdown.assert_called_once_with(
        "startup hardware refresh failure: connection timeout",
        wait=True,
    )


def test_acquisition_state_changes_do_not_replace_scan_snapshot(qapp):
    app_model = _AppModelStub()
    app_model.hardware.can_enabled = True
    content = HardwareStatusContent(app_model)
    try:
        original = content._info_labels["can"].text()
        app_model.hardware.connected = True
        app_model.hardware.property_changed("connected", True, False)
        qapp.processEvents()
        assert content._info_labels["can"].text() == original
    finally:
        content.deleteLater()


def test_can_adapter_scan_reports_peak_driver_and_interface(tmp_path):
    net_root = tmp_path / "net"
    pci_root = tmp_path / "pci"
    can0 = net_root / "can0"
    pci_device = pci_root / "0000:03:00.0"
    driver = tmp_path / "drivers" / "peak_pciefd"
    can0.mkdir(parents=True)
    pci_device.mkdir(parents=True)
    driver.mkdir(parents=True)
    (can0 / "flags").write_text("0x10043\n")
    (pci_device / "vendor").write_text("0x001c\n")
    (can0 / "device").symlink_to(pci_device, target_is_directory=True)
    (pci_device / "driver").symlink_to(driver, target_is_directory=True)

    result = scan_can_adapters(
        selected_interface="can0",
        selected_backend="socketcan",
        net_root=net_root,
        pci_root=pci_root,
    )

    assert result.state == "ok"
    assert "PEAK PCIe adapter" in result.info
    assert "peak_pciefd" in result.info
    assert "can0 ↑ · selected" in result.info
    assert "app: socketcan → can0" in result.info


def test_gpu_scan_formats_compact_identity(monkeypatch):
    from reachaq.app.model import hardware_scan

    monkeypatch.setattr(
        hardware_scan.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="0, NVIDIA T1000, 595.71.05, 4096\n",
            stderr="",
        ),
    )

    result = scan_gpus()

    assert result.state == "ok"
    assert result.info == "✓ 1 NVIDIA GPU\n→ GPU0 NVIDIA T1000 · 4096 MiB · drv 595.71.05"


def test_pellet_status_shows_needs_home_and_the_last_refusal(qapp):
    app_model = _AppModelStub()
    app_model.hardware.can_enabled = True
    app_model.hardware.pellet_controller_enabled = True
    app_model.hardware.connected = True
    app_model.hardware_scan_results["pellet"] = HardwareScanEntry(
        "✓ controller session connected", "ok")
    content = HardwareStatusContent(app_model)
    try:
        panel = content._category_panels["pellet"]
        assert "motors" in panel.details_text
        assert "no refusal" in panel.details_text
        assert "#e8f5ec" in panel.header.styleSheet()

        app_model.hardware.pellet_axes_needing_home = ("X", "Y")
        app_model.hardware.last_command_refusal = (
            "Pellet axis X needs homing after a stop. Home the pellet axes. (MOVE_X: EBUSY -16)")
        app_model.hardware.property_changed("pellet_needs_home", ("X", "Y"), ())
        qapp.processEvents()

        assert "needs home: X, Y" in panel.details_text
        assert "EBUSY -16" in panel.details_text
        assert "#fff4d6" in panel.header.styleSheet(), "a needs-home axis is a warning"
    finally:
        content.deleteLater()


def test_pellet_status_shows_driver_fault_and_needs_home(qapp):
    app_model = _AppModelStub()
    app_model.hardware.can_enabled = True
    app_model.hardware.pellet_controller_enabled = True
    app_model.hardware.connected = True
    app_model.hardware_scan_results["pellet"] = HardwareScanEntry(
        "✓ controller session connected", "ok")
    app_model.hardware.pellet_axes_with_driver_fault = ()
    content = HardwareStatusContent(app_model)
    try:
        panel = content._category_panels["pellet"]
        assert "no fault reported" in panel.details_text
        assert "none reported" in panel.details_text

        app_model.hardware.pellet_axes_needing_home = ("X", "Y", "Z")
        app_model.hardware.last_command_refusal = ""
        app_model.hardware.pellet_axes_with_driver_fault = ("Y",)
        app_model.hardware.property_changed("pellet_driver_fault", ("Y",), ())
        qapp.processEvents()

        assert "fault on Y" in panel.details_text
        assert "needs home: X, Y, Z" in panel.details_text
        assert "reboot the pellet board and check the 12 V supply" in panel.details_text
        assert "#fdebec" in panel.header.styleSheet(), "a driver fault is an error"
    finally:
        content.deleteLater()


def test_pellet_status_driver_fault_alone_turns_the_header_to_error(qapp):
    app_model = _AppModelStub()
    app_model.hardware.can_enabled = True
    app_model.hardware.pellet_controller_enabled = True
    app_model.hardware.connected = True
    app_model.hardware.pellet_axes_needing_home = ()
    app_model.hardware.last_command_refusal = ""
    app_model.hardware.pellet_axes_with_driver_fault = ()
    app_model.hardware_scan_results["pellet"] = HardwareScanEntry(
        "controller session connected", "ok")
    content = HardwareStatusContent(app_model)
    try:
        panel = content._category_panels["pellet"]
        assert "no axis flagged" in panel.details_text
        assert "#e8f5ec" in panel.header.styleSheet()

        app_model.hardware.pellet_axes_with_driver_fault = ("Y",)
        app_model.hardware.property_changed("pellet_driver_fault", ("Y",), ())
        qapp.processEvents()

        assert "fault on Y" in panel.details_text
        assert "no axis flagged" in panel.details_text, "no axis needs a home and none was refused"
        assert "no refusal" in panel.details_text
        assert "#fdebec" in panel.header.styleSheet(), "a driver fault alone is an error"
    finally:
        content.deleteLater()


def _six_camera_stub():
    from reachaq.app.model.hardware_tracking import HardwareEventKind, HardwareEventLog

    app_model = _AppModelStub()
    app_model.cameras = tuple(
        _ObservableStub(
            name=f"camera{index}",
            nickname="stimCam" if index == 1 else "",
            camera_id=CameraId.reach_camera_ids()[index - 1],
            is_enabled=True,
            is_primary=index == 2,
            effective_capture_binning=2 if index == 1 else None,
            capture_shape=(540, 720) if index == 1 else (1080, 1440),
            active_config=SimpleNamespace(
                scheme="spinnaker",
                host=f"2415250{index}",
                params={"stim_mode": "stimulation", "fps": 900} if index == 1 else {},
            ),
            camera_source=CaptureCameraAttrs(f"Spinnaker 2415250{index}", f"spinnaker://2415250{index}"),
            capture_process_status=CaptureProcessStatus.RUNNING,
        )
        for index in range(1, 7)
    )
    log = HardwareEventLog(wall_clock=lambda: 1764600000.0, perf_clock=lambda: 1.0)
    log.record("camera5", HardwareEventKind.CONNECT, "ready")
    log.record("can", HardwareEventKind.DISCONNECT, "recovering: bus off")
    app_model.hardware_events = log.events()
    app_model.active_calibration_index = SimpleNamespace(
        id="758099ae", created=None, format=3, verdict="accepted", motor_scale=1.0,
        cameras=[{"name": "camera2", "serial": "24152502", "calibrated": True}],
    )
    app_model.dcs_state = SimpleNamespace(value="valid")
    app_model.uncalibrated_reasons = {"camera6": "not in the active calibration"}
    return app_model


def test_status_panel_lists_every_camera_history_and_calibration(qapp):
    content = HardwareStatusContent(_six_camera_stub())
    try:
        camera_info = content._category_panels["cameras"].details_text
        for index in range(1, 7):
            assert f"camera{index}" in camera_info and f"SN 2415250{index}" in camera_info
        assert "camera1 (stimCam)" in camera_info and "stim mode 900 fps" in camera_info
        assert "bin2 720x540" in camera_info
        assert "SN 24152502 · primary" in camera_info
        history = content._category_panels["history"]
        assert history.enabled_label.text() == "2 event(s)"
        lines = history.details_text.splitlines()
        assert lines[0].startswith("time")
        assert "can" in lines[1] and "disconnect: recovering: bus off" in lines[1]  # newest first
        assert "#fff4d6" in history.header.styleSheet()  # last event a disconnect: warning
        calibration = content._category_panels["calibration"].details_text
        assert "758099ae" in calibration and "camera6" in calibration and "2D only" in calibration
        gpu = content._category_panels["gpu"].details_text
        assert "GPU read" in gpu and "not refreshed yet" in gpu and "pose model" in gpu
    finally:
        content.deleteLater()


def test_position_updates_are_coalesced(qapp, monkeypatch):
    content = HardwareStatusContent(_AppModelStub())
    try:
        calls = []
        monkeypatch.setattr(content, "_refresh_status", lambda: calls.append("all"))
        monkeypatch.setattr(content, "_refresh_pellet_status", lambda: calls.append("pellet"))
        monkeypatch.setattr(content, "_refresh_history", lambda: calls.append("history"))
        for _ in range(20):
            content._on_hardware_model_property_changed("pos_xyz", None, None)
        qapp.processEvents()
        assert calls == [] and content._coalesce_timer.isActive()
        content._coalesce_timer.timeout.emit()
        assert calls == ["pellet"]  # only the pellet section, once
    finally:
        content.deleteLater()


def test_offscreen_render_at_the_rig_font(qapp, tmp_path):
    """Rendered at the rig's Ubuntu 11 pt (offscreen defaults to DejaVu 9 pt): the expanded
    sections fit their scroll areas and the header labels are not clipped."""
    from PySide6.QtGui import QFont, QFontMetrics

    previous_font = qapp.font()
    qapp.setFont(QFont("Ubuntu", 11))
    content = HardwareStatusContent(_six_camera_stub())
    try:
        content.resize(520, 1100)
        for key in ("cameras", "pellet", "calibration", "history"):
            content._category_panels[key].toggle_button.click()
        content.show()
        qapp.processEvents()
        for panel in content._category_panels.values():
            metrics = QFontMetrics(panel.toggle_button.font())
            assert panel.toggle_button.width() >= metrics.horizontalAdvance(panel.toggle_button.text())
        image = content.grab()
        out = os.environ.get("HARDWARE_PANEL_SNAPSHOT") or str(tmp_path / "hardware_status.png")
        assert image.save(out)
    finally:
        content.deleteLater()
        qapp.setFont(previous_font)



def test_a_gpu_query_that_cannot_start_is_an_error_entry(monkeypatch):
    # B4-17: only FileNotFoundError and a timeout were caught.
    from reachaq.app.model import hardware_scan

    def cannot_start(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(hardware_scan.subprocess, "run", cannot_start)

    result = scan_gpus()

    assert result.state == "error"
    assert "Permission denied" in result.info


def test_a_card_header_replaces_a_right_layout_with_a_widget(qapp):
    # B4-17: setRightContent failed when the content it replaced was a layout.
    from PySide6.QtWidgets import QHBoxLayout, QLabel
    from reachaq.pyside.CardHeader import CardHeader

    header = CardHeader("title")
    right = QHBoxLayout()
    right.addWidget(QLabel("old"))
    header.setRightContent(right)

    label = QLabel("new")
    header.setRightContent(label)

    assert header._right_content is label
    assert header._layout.indexOf(right) == -1
    header.setRightContent(None)
    assert header._right_content is None
