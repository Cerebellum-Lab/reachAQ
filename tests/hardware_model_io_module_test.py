"""The IO module as the application sees it: its settings, the output API, and what the operator is told.

The modules here are real ``IoModuleBank``s on a fake transport, in a stand-in for a connected
``CanDevice``. What the supervisor would post is posted by hand, except where the words the device
layer uses matter: those tests run the real supervisor, so that the two cannot drift apart.
"""

import json
import logging
import os
import threading
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from reachaq.core import HardwareConfiguration, SystemConfiguration, SystemStatusMessageKind  # noqa: E402
from reachaq.core.interfaces import RecordingEndingReason  # noqa: E402
from reachaq.device import (  # noqa: E402
    CanDevice,
    CanFailure,
    CanFailureKind,
    CanTransportConfiguration,
    DeviceApi,
    IoModuleBank,
    IoModuleState,
    IoModuleUnavailable,
    Target,
)
from reachaq.device.io_module_control import BOARD_FAULT_DETAIL  # noqa: E402
from reachaq.device.io_module_supervisor import IoModuleSupervisor  # noqa: E402
from reachaq.app.model import hardware_model as hardware_model_module  # noqa: E402
from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus  # noqa: E402
from reachaq.app.model.hardware_model import HardwareModel  # noqa: E402
from reachaq.app.model.subsystem_status import SubsystemId, SubsystemState  # noqa: E402
from reachaq.app.view.hardware_status_content import HardwareStatusContent  # noqa: E402
from reachaq.app.view.main_window import MainWindow  # noqa: E402

STATE = SystemStatusMessageKind.IO_MODULE_STATE
NOT_ON_THE_BUS = "IO module not on the bus"

# What the operator reads, in the plan's words.
_NOT_QUALIFIED_REASON = (
    "Capabilities 0x17 differ from the exact mask 0x37 for the timekeeper (node 8); lacks bits 0x20"
)
FAILURES = {
    "analog stopped": (
        dict(analog_state="stopped", analog_stop_reason="adc_overrun"),
        "IO module analog stopped",
        "Module 8: analog stream stopped (adc_overrun). The session keeps recording without analog "
        "data. It restarts only after the board is reset by hand.",
    ),
    "board fault": (
        dict(board_fault=True, detail=BOARD_FAULT_DETAIL),  # the supervisor says it in the detail too: one row
        "IO module board fault",
        "Module 8 refused a power output with -EIO: its watchdog did not start. Outputs stay off "
        "until the board is reset.",
    ),
    "in ESTOP": (
        dict(estop_latched=True),
        "IO module in ESTOP",
        "Module 8 is in ESTOP. Power outputs stay off until the ESTOP is released. "
        "If the pellet stage was stopped, homing it releases the module too.",
    ),
    "outputs may be off": (
        dict(detail="outputs may be off: 2.50 s between the board's heartbeat answers"),
        "IO module outputs may be off",
        "Module 8 missed its heartbeat (outputs may be off: 2.50 s between the board's heartbeat "
        "answers). Every power output is treated as off and will not be turned back on automatically.",
    ),
    "module silent": (
        dict(silent=True),
        "IO module silent",
        "Module 8 has sent nothing for over a second. Its power outputs go off by themselves.",
    ),
    "not qualified": (
        dict(capabilities=0x17),
        "IO module not qualified",
        f"Module 8: {_NOT_QUALIFIED_REASON}. Inputs are recorded; outputs are refused.",
    ),
    "anything else that cost it its heartbeat": (
        dict(detail="the CAN reader thread is stale"),
        "IO module failed",
        "Module 8: the CAN reader thread is stale. Its heartbeat is stopped, and no output is "
        "turned back on automatically.",
    ),
}


def _state(address=8, **fields):
    """What the supervisor posts of a module that is qualified and healthy, with ``fields`` changed."""
    values = dict(
        board_address=address, boot_id=1, capabilities=0x37 if address == 8 else 0x17,
        wire_schema_version=1, analog_state="running",
    )
    values.update(fields)
    return IoModuleState(**values)


class _Device:
    """What the hardware model reads of a connected ``CanDevice``, with a real bank on a fake transport."""

    def __init__(self, *addresses, kind="socketcan"):
        self.connected = True
        self.io_supervisor_running = True
        self.can_transport_configuration = CanTransportConfiguration(kind=kind)
        self.property_changed = mock.MagicMock()
        self.jc = mock.Mock()
        for command in ("EStop", "PwmSet", "GPIOWrite", "GPIOPulse"):
            getattr(self.jc, command).return_value = 0
        self.io_modules = IoModuleBank(self.jc) if kind == "socketcan" else None
        for address in addresses:
            self.io_modules.board(address)

    def board(self, address=8):
        return next(board for board in self.io_modules.boards() if board.address == address)

    @property
    def offs(self):
        """(address, ``PWM_SET`` channel) of each duty 0 sent."""
        return [call.args[:2] for call in self.jc.PwmSet.call_args_list if call.args[2] == 0]

    @property
    def ttl_writes(self):
        """(address, GPIO index, level) of each ``GPIO_WRITE`` sent."""
        return [(call.args[0], call.args[2], call.args[3]) for call in self.jc.GPIOWrite.call_args_list]


def _estop_frames_done():
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2)


@pytest.fixture
def hardware(hardware_model):
    """Enabled, and connected to a bus with module 8 on it."""
    hardware_model.load_config(HardwareConfiguration(io_module_enabled=True))
    hardware_model._can_device = _Device(8)
    return hardware_model


def _post(hardware, state):
    hardware._decoded_device_message(STATE, state, 1.0, 1.0)


@pytest.fixture
def rig(app_model, system_config, trainer_config_dir, fake_system_msg_handler, monkeypatch):
    """System Mode running from a configuration that enables the IO module, on a SocketCAN bus
    with no module seen yet. ``post`` is the message handler's own event, so everything that reads
    the device's messages sees it, as it does in the application."""
    monkeypatch.setenv("REACHAQ_CAN_TRANSPORT", "socketcan")
    system_config.hardware.io_module_enabled = True
    system_config.save_default(trainer_config_dir)
    assert app_model.load_configuration() is True
    app_model._acquisition.started = True
    device = _Device()
    app_model.hardware._can_device = device
    told = []
    app_model.on_error += lambda title, message: told.append((title, message))
    app_model._refresh_io_module_status()

    def post(state):
        device.io_modules.board(state.board_address)
        fake_system_msg_handler.decoded_message_received(STATE, state, 1.0, 1.0)

    return SimpleNamespace(
        app=app_model, hardware=app_model.hardware, device=device, told=told, post=post,
        status=lambda: app_model.subsystem_statuses[SubsystemId.CAN_IO_MODULE.value],
    )


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


# --- The settings --------------------------------------------------------------------------------

def test_the_configuration_reaches_the_can_device_and_the_reader_stamp_is_wired(hardware_model, monkeypatch):
    hardware_model.load_config(HardwareConfiguration(io_module_enabled=True, io_module_power_max_on_seconds=4.5))
    calls = mock.MagicMock()
    device = calls.device
    connection = calls.connection
    connection.wait_connected.side_effect = TimeoutError("far enough")
    connection.watchdog_reader_perf_c = 123.0
    build_device = mock.Mock(return_value=device)
    monkeypatch.setattr(hardware_model_module, "CanDevice", build_device)
    monkeypatch.setattr(hardware_model_module, "DeviceConnection", lambda *_args, **_kwargs: connection)

    with pytest.raises(TimeoutError):
        hardware_model.connect(Queue())

    assert hardware_model.io_module_enabled is True
    assert build_device.call_args.kwargs["io_module_enabled"] is True
    assert build_device.call_args.kwargs["io_module_max_on_cap_s"] == 4.5
    names = [call[0] for call in calls.mock_calls]
    assert names.index("device.set_reader_watchdog") < names.index("connection.request_connect")
    assert device.set_reader_watchdog.call_args.args[0]() == 123.0
    # A recovery makes a new device: a pellet ESTOP still in force must reach its modules.
    assert device.io_modules.broadcast_estop is hardware_model._io_broadcast_estop


def test_a_pellet_only_configuration_builds_no_io_modules(hardware_model, monkeypatch):
    hardware_model.load_config(HardwareConfiguration())
    build_device = mock.Mock(return_value=mock.MagicMock())
    connection = mock.MagicMock()
    connection.wait_connected.side_effect = TimeoutError("far enough")
    monkeypatch.setattr(hardware_model_module, "CanDevice", build_device)
    monkeypatch.setattr(hardware_model_module, "DeviceConnection", lambda *_args, **_kwargs: connection)

    with pytest.raises(TimeoutError):
        hardware_model.connect(Queue())

    assert hardware_model.io_module_enabled is False
    assert build_device.call_args.kwargs["io_module_enabled"] is False


def test_the_example_configuration_lists_the_settings_and_leaves_the_module_off():
    example = Path(__file__).parents[1] / "src/reachaq/hardware/reachaq_system_configuration.example.yaml"

    hardware = SystemConfiguration.load_yaml_file(example).hardware

    assert "ioModuleAnalogModes" in example.read_text()
    assert hardware.io_module_enabled is False
    assert hardware.io_module_power_max_on_seconds == 10.0
    assert hardware.io_module_analog_divider_ratio == 1.0
    assert hardware.io_module_analog_modes == ()


def test_saving_the_configuration_keeps_the_io_module_settings(rig):
    rig.app._loaded_configuration.hardware = HardwareConfiguration(
        io_module_enabled=True, io_module_power_max_on_seconds=4.5,
        io_module_analog_divider_ratio=0.5952, io_module_analog_modes=("volts", "fsr"),
    )

    saved = rig.app._create_configuration().hardware

    assert saved.io_module_enabled is True
    assert saved.io_module_power_max_on_seconds == 4.5
    assert saved.io_module_analog_divider_ratio == 0.5952
    assert saved.io_module_analog_modes == ("volts", "fsr")


# --- Qualification -------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "address,capabilities,allowed",
    [(8, 0x37, True), (8, 0x17, False), (9, 0x17, True), (9, 0x37, False)],
)
def test_policy_decides_commands_allowed_on_capabilities(hardware, address, capabilities, allowed):
    hardware._can_device.io_modules.board(address)
    control = hardware._can_device.board(address).control

    _post(hardware, _state(address, capabilities=capabilities))

    assert control.commands_allowed is allowed
    assert ("Capabilities" in control.commands_reason) is not allowed


def test_a_later_state_takes_the_qualification_back(hardware):
    control = hardware._can_device.board().control
    _post(hardware, _state(capabilities=0x37))
    assert control.commands_allowed

    _post(hardware, _state(capabilities=0x17))

    assert not control.commands_allowed


@pytest.mark.parametrize("schema", [None, 2])
def test_the_wire_schema_is_judged_from_the_same_state(hardware, schema):
    control = hardware._can_device.board().control

    _post(hardware, _state(capabilities=0x37, wire_schema_version=schema))

    assert not control.commands_allowed
    assert "schema" in control.commands_reason.lower()


def test_a_policy_that_cannot_be_read_refuses_the_module(hardware, monkeypatch, caplog):
    monkeypatch.setattr(
        hardware_model_module.IoModuleCompatibilityPolicy, "load",
        mock.Mock(side_effect=OSError("no such file")),
    )

    with caplog.at_level(logging.ERROR):
        _post(hardware, _state())

    control = hardware._can_device.board().control
    assert not control.commands_allowed
    assert "no such file" in control.commands_reason
    assert [fault.kind for fault in hardware.io_module_faults] == ["not_qualified"]
    assert "firmware policy" in caplog.text


def _policy_reads_logged(caplog):
    return [record for record in caplog.records if "firmware policy" in record.getMessage()]


def test_a_policy_that_cannot_be_read_is_logged_once_not_once_per_state(hardware, monkeypatch, caplog):
    # A module's state changes with every duty, and the file does not get any more readable.
    load = mock.Mock(side_effect=OSError("no such file"))
    monkeypatch.setattr(hardware_model_module.IoModuleCompatibilityPolicy, "load", load)
    control = hardware._can_device.board().control

    with caplog.at_level(logging.ERROR):
        for boot_id in (1, 2, 3):
            _post(hardware, _state(boot_id=boot_id))

    assert load.call_count == 1
    assert len(_policy_reads_logged(caplog)) == 1
    assert not control.commands_allowed
    assert "no such file" in control.commands_reason


def _connect_far_enough(hardware_model, monkeypatch, calls):
    """A connect that builds the CAN device and stops at the connection. ``calls`` sees both."""
    connection = calls.connection
    connection.wait_connected.side_effect = TimeoutError("far enough")
    monkeypatch.setattr(hardware_model_module, "CanDevice", calls.CanDevice)
    monkeypatch.setattr(hardware_model_module, "DeviceConnection", lambda *_args, **_kwargs: connection)

    with pytest.raises(TimeoutError):
        hardware_model.connect(Queue())


@pytest.mark.parametrize("enabled", [True, False])
def test_the_policy_is_read_at_connect_when_the_module_is_enabled_and_not_otherwise(
        hardware_model, monkeypatch, enabled):
    # On the connecting thread: a state read on the message thread must not wait on a file.
    hardware_model.load_config(HardwareConfiguration(io_module_enabled=enabled))
    calls = mock.MagicMock()
    monkeypatch.setattr(hardware_model_module.IoModuleCompatibilityPolicy, "load", calls.load_policy)

    _connect_far_enough(hardware_model, monkeypatch, calls)

    names = [call[0] for call in calls.mock_calls]
    if enabled:
        assert names.index("load_policy") < names.index("CanDevice")
        assert hardware_model._io_module_policy is calls.load_policy.return_value
    else:
        assert "load_policy" not in names
        assert hardware_model._io_module_policy is None


def test_a_policy_that_failed_at_connect_is_not_read_again_for_each_state(hardware_model, monkeypatch, caplog):
    hardware_model.load_config(HardwareConfiguration(io_module_enabled=True))
    load = mock.Mock(side_effect=OSError("no such file"))
    monkeypatch.setattr(hardware_model_module.IoModuleCompatibilityPolicy, "load", load)

    with caplog.at_level(logging.ERROR):
        _connect_far_enough(hardware_model, monkeypatch, mock.MagicMock())
        hardware_model._can_device = _Device(8)
        for boot_id in (1, 2, 3):
            _post(hardware_model, _state(boot_id=boot_id))

    assert load.call_count == 1
    assert len(_policy_reads_logged(caplog)) == 1
    control = hardware_model._can_device.board().control
    assert not control.commands_allowed
    assert "no such file" in control.commands_reason


def test_a_rig_with_no_module_never_reads_the_policy(hardware_model, monkeypatch):
    load = mock.Mock()
    monkeypatch.setattr(hardware_model_module.IoModuleCompatibilityPolicy, "load", load)

    HardwareModel(mock.MagicMock())

    load.assert_not_called()


def test_capabilities_not_known_are_no_verdict(hardware):
    # A new boot clears them, and the board is asked again: until it answers nothing is decided,
    # and what its last boot was allowed says nothing of this one.
    control = hardware._can_device.board().control
    _post(hardware, _state())
    assert control.commands_allowed

    _post(hardware, _state(capabilities=None, wire_schema_version=None))

    assert not control.commands_allowed
    assert hardware.io_module_faults == ()
    assert hardware.io_modules_awaiting_capabilities == (8,)


def test_a_refused_module_that_resets_is_not_refused_until_it_answers(rig):
    # The verdict was on the last boot's capabilities, so it goes with them.
    rig.post(_state(capabilities=0x17))
    assert rig.status().state is SubsystemState.FAILED

    rig.post(_state(boot_id=2, capabilities=None, wire_schema_version=None))

    assert rig.hardware.io_module_faults == ()
    assert rig.status().state is SubsystemState.STARTING

    rig.post(_state(boot_id=2, capabilities=0x17))

    assert rig.status().state is SubsystemState.FAILED
    assert [title for title, _message in rig.told] == ["IO module not qualified"] * 2


def test_capabilities_not_known_refuse_commands_and_keep_status_from_ready_with_no_alarm(rig):
    rig.post(_state(capabilities=None, wire_schema_version=None))

    assert rig.status().state is SubsystemState.STARTING
    assert rig.status().reason == "Module 8: waiting for its capabilities"
    assert rig.told == []
    assert "can_io_module: Module 8: waiting for its capabilities" in rig.app.recording_blockers
    assert not rig.device.board().control.commands_allowed


def test_io_capabilities_never_touch_the_pellet_compatibility(hardware):
    before = hardware.firmware_compatibility
    published = []
    hardware.property_changed += lambda name, value, _prev: published.append(name)

    _post(hardware, _state())
    _post(hardware, _state(capabilities=0x17))

    assert hardware.firmware_compatibility == before
    assert hardware._board_capabilities == 0
    assert hardware._board_wire_schema_version is None
    assert not hardware._board_capabilities_received.is_set()
    assert HardwareModel.FIRMWARE_COMPATIBILITY_PROPERTY not in published
    assert HardwareModel.IO_MODULE_STATE_PROPERTY in published


def test_the_pellets_capabilities_are_still_the_pellets(hardware):
    _post(hardware, _state())

    hardware._decoded_device_message(
        SystemStatusMessageKind.BOARD_CAPABILITIES,
        SimpleNamespace(wire_schema_version=1, capabilities=0x3),
        1.0, 1.0,
    )

    assert hardware._board_capabilities == 0x3
    assert hardware.io_module_states[8] == _state()


# --- The state the model keeps -------------------------------------------------------------------

def test_io_module_states_are_by_address_and_a_copy(hardware):
    hardware._can_device.io_modules.board(9)
    _post(hardware, _state(8))
    _post(hardware, _state(9))

    states = hardware.io_module_states
    states.clear()

    assert set(hardware.io_module_states) == {8, 9}
    assert hardware.io_module_states[9].board_address == 9


def test_the_channel_map_is_the_one_the_bank_names_outputs_by(hardware):
    assert hardware.io_channel_map is hardware._can_device.io_modules.channel_map
    assert hardware.io_channel_map.name == "nucleo-h1"


def test_without_a_bank_there_is_no_channel_map(hardware_model):
    assert hardware_model.io_channel_map is None  # not connected

    hardware_model._can_device = _Device(kind="pcan_basic")  # a transport the modules cannot use

    assert hardware_model.io_channel_map is None


def test_the_analog_stops_are_a_copy_of_each_modules_monitors(hardware):
    bank = hardware._can_device.io_modules
    bank.board(9)
    bank.board(8).analog.on_block(7, 2_000)
    bank.board(8).analog.on_other_frame(7, 302_000)
    bank.board(8).analog.on_block(7, 304_000)
    bank.board(9).analog.on_stopped_flag(3, 500, 1, "adc_overrun")

    stops = hardware.io_analog_stops()

    assert set(stops) == {8, 9}
    assert stops[8] == bank.board(8).analog.stops
    assert [(stop.boot_id, stop.board_us, stop.detected_by, stop.resumed_board_us) for stop in stops[8]] == [
        (7, 302_000, "silence", 304_000)]
    assert [(stop.boot_id, stop.reason, stop.resumed_board_us) for stop in stops[9]] == [(3, "adc_overrun", None)]
    stops.clear()
    assert set(hardware.io_analog_stops()) == {8, 9}


def test_a_module_with_no_stop_has_an_empty_entry(hardware):
    assert hardware.io_analog_stops() == {8: ()}


def test_without_a_bank_there_are_no_analog_stops(hardware_model):
    assert hardware_model.io_analog_stops() == {}  # not connected

    hardware_model._can_device = _Device(kind="pcan_basic")  # a transport the modules cannot use

    assert hardware_model.io_analog_stops() == {}


def test_the_analog_settings_are_the_configurations_and_default_to_a_ratio_of_one_in_volts(hardware_model):
    assert hardware_model.io_module_analog_divider_ratio == 1.0
    assert hardware_model.io_module_analog_modes == ()

    hardware_model.load_config(HardwareConfiguration(
        io_module_enabled=True, io_module_analog_divider_ratio=0.5952, io_module_analog_modes=("volts", "fsr")))

    assert hardware_model.io_module_analog_divider_ratio == 0.5952
    assert hardware_model.io_module_analog_modes == ("volts", "fsr")


def test_a_last_report_from_a_closed_connection_is_not_taken_for_this_one(hardware):
    # supervisor.stop posts a last state, and the queue can deliver it after the next connection
    # has begun. That connection has not seen the module: it must not look as if it had.
    hardware._can_device = _Device()

    _post(hardware, _state())

    assert hardware.io_module_states == {}


def test_closing_the_connection_forgets_the_modules(rig):
    rig.post(_state())
    assert rig.status().state is SubsystemState.READY

    rig.hardware._disconnect_transport()

    assert rig.hardware.io_module_states == {}
    assert rig.status().state is SubsystemState.BLOCKED
    assert rig.status().reason == NOT_ON_THE_BUS


def test_a_listener_that_raises_cannot_skip_the_readers_after_it(hardware, fake_system_msg_handler, caplog):
    # The session recorder reads the same message after the model has. What a listener of the model's
    # property does must not cost it that.
    recorded = []
    hardware.property_changed += mock.Mock(side_effect=ZeroDivisionError("a listener"))
    fake_system_msg_handler.decoded_message_received += lambda *args: recorded.append(args[:2])

    with caplog.at_level(logging.ERROR):
        fake_system_msg_handler.decoded_message_received(STATE, _state(), 1.0, 1.0)

    assert recorded == [(STATE, _state())]
    assert "a listener" in caplog.text
    assert hardware.io_module_states[8] == _state()


def test_a_report_to_the_operator_that_raises_cannot_skip_the_recorder(rig, fake_system_msg_handler, caplog):
    recorded = []
    rig.app.on_error += mock.Mock(side_effect=ZeroDivisionError("an error listener"))
    fake_system_msg_handler.decoded_message_received += lambda *args: recorded.append(args[:2])
    failed = _state(board_fault=True)

    with caplog.at_level(logging.ERROR):
        rig.post(failed)

    assert recorded == [(STATE, failed)]
    assert "an error listener" in caplog.text
    assert rig.status().state is SubsystemState.FAILED


# --- The output API ------------------------------------------------------------------------------

def test_io_outputs_gives_the_control_of_a_seen_module(hardware):
    assert hardware.io_outputs() is hardware._can_device.board(8).control


def test_io_outputs_refuses_a_disabled_module(hardware):
    hardware.load_config(HardwareConfiguration(io_module_enabled=False))

    with pytest.raises(IoModuleUnavailable, match="disabled"):
        hardware.io_outputs()


def test_io_outputs_refuses_with_no_device(hardware):
    hardware._can_device = None

    with pytest.raises(IoModuleUnavailable, match="not connected"):
        hardware.io_outputs()


def test_io_outputs_refuses_a_device_not_connected(hardware):
    hardware._can_device.connected = False

    with pytest.raises(IoModuleUnavailable, match="not connected"):
        hardware.io_outputs()


def test_io_outputs_refuses_a_transport_with_no_modules(hardware):
    hardware._can_device = _Device(kind="pcan_basic")

    with pytest.raises(IoModuleUnavailable, match="SocketCAN"):
        hardware.io_outputs()


def test_io_outputs_refuses_with_no_supervisor(hardware):
    # A non-zero duty would wait for an echo that nothing services, and its Future would hang.
    hardware._can_device.io_supervisor_running = False

    with pytest.raises(IoModuleUnavailable, match="supervisor"):
        hardware.io_outputs()


def test_io_outputs_refuses_an_address_not_seen_and_does_not_make_it(hardware):
    with pytest.raises(IoModuleUnavailable, match="9"):
        hardware.io_outputs(9)

    assert [board.address for board in hardware._can_device.io_modules.boards()] == [8]


def test_io_all_power_off_sends_every_off_on_every_module_and_writes_every_ttl_low(hardware):
    device = hardware._can_device
    device.io_modules.board(9)

    hardware.io_all_power_off("test")

    assert sorted(device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3), (9, 0), (9, 1), (9, 2), (9, 3)]
    assert sorted(device.ttl_writes) == [(address, index, False) for address in (8, 9) for index in range(14, 22)]
    device.jc.GPIOPulse.assert_not_called()


def test_io_all_power_off_does_nothing_and_raises_nothing_with_no_modules(hardware_model):
    hardware_model.io_all_power_off("no device")

    hardware_model._can_device = _Device(kind="pcan_basic")
    hardware_model.io_all_power_off("no modules")


def test_io_all_power_off_never_raises(hardware, caplog):
    hardware._can_device.io_modules.stop_all = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        hardware.io_all_power_off("test")

    assert "a bug" in caplog.text


def test_estop_acts_on_every_seen_module(hardware):
    device = hardware._can_device
    device.io_modules.board(9)
    for board in device.io_modules.boards():
        board.control.lease = mock.Mock()

    hardware.io_estop("operator")
    _estop_frames_done()

    for board in device.io_modules.boards():
        assert board.control.estop_latched
        board.control.lease.stop.assert_called()
    # Two threads send, so in no set order.
    assert sorted(call.args for call in device.jc.EStop.call_args_list) == [(True, 8)] * 3 + [(True, 9)] * 3
    device.jc.PwmSet.assert_not_called()


def test_estop_with_no_module_seen_goes_to_each_module_address_and_never_to_the_pellet(hardware):
    hardware._can_device = _Device()

    hardware.io_estop("operator")

    assert hardware._can_device.jc.EStop.call_args_list == [mock.call(True, address) for address in range(8, 12)]


def test_estop_with_no_bus_never_raises_and_is_remembered(hardware_model):
    hardware_model.load_config(HardwareConfiguration(io_module_enabled=True))

    hardware_model.io_estop("operator")

    device = hardware_model._can_device = _Device(8)
    assert hardware_model.io_outputs().estop_latched
    _estop_frames_done()
    device.jc.EStop.assert_called_with(True, 8)


def test_estop_never_raises(hardware, caplog):
    hardware._can_device.io_modules.estop_all = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        hardware.io_estop("operator")

    assert "a bug" in caplog.text
    assert hardware.io_outputs().estop_latched
    _estop_frames_done()


def test_a_module_first_seen_after_an_estop_starts_latched(hardware):
    hardware.io_estop("operator")
    _estop_frames_done()
    hardware._can_device.io_modules.board(9)

    control = hardware.io_outputs(9)

    assert control.estop_latched
    control.set_commands_allowed(True, "test")
    assert control.set_power("PWR1", 2500, max_on_s=1.0).result(timeout=0).refusal == "estop_latched"
    _estop_frames_done()


def test_the_hosts_estop_is_applied_to_a_module_a_pellet_stop_has_latched(hardware):
    # Its latch is the pellet's, which the pellet's release takes off: the host's own must be there too.
    hardware.io_estop("operator")
    _estop_frames_done()
    hardware._can_device.io_modules.board(9)
    control = hardware._seen_io_module(9).control
    control.note_pellet_stop()
    _estop_frames_done()
    assert control.estop_latched and not control.estop_ordered

    assert hardware.io_outputs(9).estop_ordered
    _estop_frames_done()
    control.note_broadcast_release()
    assert control.estop_latched
    _estop_frames_done()


def test_a_new_connection_after_an_estop_starts_latched(hardware):
    hardware.io_estop("operator")
    _estop_frames_done()
    hardware._can_device = _Device(8)

    assert hardware.io_outputs().estop_latched
    _estop_frames_done()


def test_release_acts_on_every_module_and_turns_nothing_on(hardware):
    device = hardware._can_device
    device.io_modules.board(9)
    hardware.io_estop("operator")
    _estop_frames_done()
    device.jc.EStop.reset_mock()

    hardware.io_release_estop()

    assert device.jc.EStop.call_args_list == [mock.call(False, 8), mock.call(False, 9)]
    assert not hardware.io_outputs(8).estop_latched
    assert not hardware.io_outputs(9).estop_latched
    device.jc.PwmSet.assert_not_called()
    device.io_modules.board(10)
    assert not hardware.io_outputs(10).estop_latched


def test_release_during_a_pellet_stop_ends_the_hosts_estop_and_keeps_the_pellets(hardware):
    # B13-01: the pellet stop's hold on the modules is the pellet's, and outlives io_release_estop.
    device = hardware._can_device
    device.io_modules.broadcast_estop = hardware._io_broadcast_estop
    hardware.io_estop("operator")
    device.io_modules.follow_pellet_stop("operator STOP")
    _estop_frames_done()
    device.jc.EStop.reset_mock()

    hardware.io_release_estop()

    control = hardware.io_outputs(8)
    assert control.estop_latched and not control.estop_ordered
    assert hardware._io_broadcast_estop.is_set()
    assert not hardware._io_estop_latched  # the host's own is over
    device.jc.EStop.assert_not_called()
    control.set_commands_allowed(True, "test")
    assert control.set_power("PWR1", 5000, max_on_s=5.0).result(timeout=0).refusal == "estop_latched"
    device.io_modules.board(9)
    assert hardware.io_outputs(9).estop_latched and not hardware.io_outputs(9).estop_ordered

    device.io_modules.note_pellet_release()
    assert not hardware.io_outputs(8).estop_latched and not hardware.io_outputs(9).estop_latched
    _estop_frames_done()


def test_release_with_no_module_seen_goes_to_each_module_address_and_never_to_the_pellet(hardware):
    hardware._can_device = _Device()
    hardware.io_estop("operator")
    hardware._can_device.jc.EStop.reset_mock()

    hardware.io_release_estop()

    assert hardware._can_device.jc.EStop.call_args_list == [mock.call(False, address) for address in range(8, 12)]
    hardware._can_device.io_modules.board(8)
    assert not hardware.io_outputs().estop_latched


def test_release_that_cannot_go_keeps_the_latch(hardware):
    device = hardware._can_device
    hardware.io_estop("operator")
    _estop_frames_done()
    device.jc.EStop.return_value = -105

    hardware.io_release_estop()

    assert hardware.io_outputs().estop_latched
    device.io_modules.board(9)
    assert hardware.io_outputs(9).estop_latched
    device.jc.EStop.return_value = 0
    _estop_frames_done()


@pytest.mark.parametrize("modules", [None, "pcan_basic"])
def test_release_with_no_bank_to_carry_it_stays_latched(hardware_model, modules):
    hardware_model.load_config(HardwareConfiguration(io_module_enabled=True))
    hardware_model.io_estop("operator")
    if modules:
        hardware_model._can_device = _Device(kind=modules)

    hardware_model.io_release_estop()

    device = hardware_model._can_device = _Device(8)
    assert hardware_model.io_outputs().estop_latched
    _estop_frames_done()
    device.jc.EStop.assert_called_with(True, 8)


def test_release_with_no_module_seen_stays_latched_if_its_frame_cannot_go(hardware):
    device = hardware._can_device = _Device()
    hardware.io_estop("operator")
    device.jc.EStop.return_value = -105

    hardware.io_release_estop()

    device.io_modules.board(8)
    assert hardware.io_outputs().estop_latched
    device.jc.EStop.return_value = 0
    _estop_frames_done()


# --- What turns the outputs off ------------------------------------------------------------------

@pytest.mark.parametrize("path", ["failure", "shutdown"])
def test_a_failure_does_not_wait_for_blocked_offs_and_makes_no_pellet_stop_of_its_own(hardware, monkeypatch, path):
    # The teardown that follows stops a moving stage, with the reason a recovery reads.
    unblock = threading.Event()
    stops = []
    torn_down = mock.Mock()
    hardware._run_can_recovery = torn_down
    hardware._disconnect_transport = torn_down
    hardware._reset_socketcan = mock.Mock()
    monkeypatch.setattr(hardware_model_module, "capture_can_diagnostics", lambda _channel: {})
    monkeypatch.setattr(hardware, "estop", stops.append)
    monkeypatch.setattr(hardware._can_device.io_modules, "stop_all", lambda reason: unblock.wait(30))

    try:
        if path == "failure":
            hardware._on_can_failure(CanFailure(CanFailureKind.TRANSPORT, "adapter removed"))
            hardware._can_recovery_thread.join(5)
        else:
            hardware._run_safety_shutdown("test")
        torn_down.assert_called_once()
        assert stops == []
    finally:
        unblock.set()


def test_without_io_modules_a_failure_starts_nothing(hardware_model, monkeypatch):
    off = mock.Mock()
    monkeypatch.setattr(hardware_model, "io_all_power_off", off)

    hardware_model._io_power_off_on_failure("test")

    off.assert_not_called()


def test_can_failure_turns_outputs_off(hardware, monkeypatch):
    device = hardware._can_device
    hardware._run_can_recovery = mock.Mock()
    off_before_diagnostics = []
    monkeypatch.setattr(
        hardware_model_module, "capture_can_diagnostics",
        lambda _channel: off_before_diagnostics.append(list(device.offs)) or {},
    )

    hardware._on_can_failure(CanFailure(CanFailureKind.TRANSPORT, "adapter removed"))
    hardware._can_recovery_thread.join(1)

    assert sorted(device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    # The diagnostics run a subprocess, so the outputs do not wait for them.
    assert sorted(off_before_diagnostics[0]) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    assert not device.board().control.lease.active


def test_a_command_failure_turns_outputs_off_too(hardware):
    # The failure the device layer reports as COMMAND is its command handler dying. The device builds
    # it, so the test runs that code and gives the model what comes out.
    reported = []
    can_device = CanDevice(
        api=DeviceApi(message_callback=lambda *_args: None), force_emulation=True,
        required_targets=(Target.PELLET_DEVICE,),
        failure_callback=lambda failure: (reported.append(failure), hardware._on_can_failure(failure)),
    )
    can_device._CanDevice__command_handler = mock.Mock(side_effect=RuntimeError("ack exhausted"))

    with pytest.raises(RuntimeError, match="ack exhausted"):
        can_device._command_handler()

    assert [(failure.kind, failure.error) for failure in reported] == [(CanFailureKind.COMMAND, "ack exhausted")]
    assert sorted(hardware._can_device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3)]


def test_can_failure_that_cannot_turn_outputs_off_still_recovers(hardware, monkeypatch):
    hardware._can_device.io_modules.stop_all = mock.Mock(side_effect=ZeroDivisionError("a bug"))
    hardware._run_can_recovery = mock.Mock()
    monkeypatch.setattr(hardware_model_module, "capture_can_diagnostics", lambda _channel: {})

    hardware._on_can_failure(CanFailure(CanFailureKind.TRANSPORT, "adapter removed"))
    hardware._can_recovery_thread.join(1)

    hardware._run_can_recovery.assert_called_once()


def test_safety_shutdown_turns_outputs_off(hardware):
    device = hardware._can_device
    offs_at_disconnect = []
    hardware._disconnect_transport = mock.Mock(side_effect=lambda: offs_at_disconnect.append(list(device.offs)))
    hardware._reset_socketcan = mock.Mock()

    hardware.safety_shutdown("test")

    # First: taking the transport down waits for the lifecycle lock, and a connect can hold that for seconds.
    assert sorted(offs_at_disconnect[0]) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    assert not device.board().control.lease.active


def test_safety_shutdown_that_cannot_turn_outputs_off_still_shuts_down(hardware):
    hardware._can_device.io_modules.stop_all = mock.Mock(side_effect=ZeroDivisionError("a bug"))
    hardware._disconnect_transport = mock.Mock()
    hardware._reset_socketcan = mock.Mock()

    hardware.safety_shutdown("test")

    hardware._disconnect_transport.assert_called_once_with()
    hardware._reset_socketcan.assert_called_once()


def _capture_ends(rig, reason=RecordingEndingReason.MANUAL_STOP):
    """What the behavior algorithm does when a session really ends: it tells the application's handlers,
    through ``session_capture_ending``, and the application turns the outputs off from there."""
    rig.app._behavior.algorithm.session_capture_ending(reason)


def _ends_the_session(rig, then=None):
    """``end_capture_session`` as the algorithm runs it when the session ends: the event, then ``then``
    (a return, or a raise), and True unless ``then`` says otherwise."""
    def end(*, reason):
        _capture_ends(rig, reason)
        return then() if then else True
    return mock.Mock(side_effect=end)


def _stop_recording(rig, monkeypatch, end_capture_session=None):
    """A Stop, as far as the outputs are concerned: what comes after them is not this test's.
    ``end_capture_session`` is the behavior algorithm's answer to being told to end the session: it ends
    it, as when it does, unless the test gives its own."""
    end_capture_session = end_capture_session or _ends_the_session(rig)
    monkeypatch.setattr(rig.app._behavior.algorithm, "end_capture_session", end_capture_session)
    rig.app._set_session_recording_status(SessionRecordingStatus.RECORDING)
    rig.app._stop_recording(RecordingEndingReason.MANUAL_STOP)
    rig.app._writer_close_timer.cancel()
    return end_capture_session


def test_session_end_turns_outputs_off(rig, monkeypatch):
    rig.post(_state())
    spy = mock.Mock(wraps=rig.hardware.io_all_power_off)
    monkeypatch.setattr(rig.hardware, "io_all_power_off", spy)

    end_capture_session = _stop_recording(rig, monkeypatch)

    spy.assert_called_once_with("session ended")
    assert sorted(rig.device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    assert rig.device.ttl_writes == [(8, index, False) for index in range(14, 22)]
    rig.device.jc.GPIOPulse.assert_not_called()
    end_capture_session.assert_called_once()
    assert rig.app._recording_session.status is SessionRecordingStatus.STOPPING
    rig.app._set_session_recording_status(SessionRecordingStatus.READY)


def test_a_delayed_end_turns_outputs_off_when_the_session_ends(rig, monkeypatch):
    # A stop within 1.5 s of Record returns False and ends later, on the algorithm's timer.
    rig.post(_state())
    spy = mock.Mock(wraps=rig.hardware.io_all_power_off)
    monkeypatch.setattr(rig.hardware, "io_all_power_off", spy)
    _stop_recording(rig, monkeypatch, mock.Mock(return_value=False))
    spy.assert_not_called()

    _capture_ends(rig)

    spy.assert_called_once_with("session ended")
    assert sorted(rig.device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    rig.app._set_session_recording_status(SessionRecordingStatus.READY)


def test_a_stop_that_raises_after_the_session_ended_still_turns_outputs_off(rig, monkeypatch):
    spy = mock.Mock(wraps=rig.hardware.io_all_power_off)
    monkeypatch.setattr(rig.hardware, "io_all_power_off", spy)
    rig.post(_state())
    raises = mock.Mock(side_effect=ZeroDivisionError("after the end"))

    with pytest.raises(ZeroDivisionError, match="after the end"):
        _stop_recording(rig, monkeypatch, _ends_the_session(rig, raises))

    spy.assert_called_once_with("session ended")
    assert sorted(rig.device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    rig.app._set_session_recording_status(SessionRecordingStatus.READY)


def test_a_session_that_will_not_end_keeps_its_outputs(rig, monkeypatch):
    rig.post(_state())
    spy = mock.Mock(wraps=rig.hardware.io_all_power_off)
    monkeypatch.setattr(rig.hardware, "io_all_power_off", spy)

    end_capture_session = _stop_recording(rig, monkeypatch, mock.Mock(return_value=False))

    end_capture_session.assert_called_once()
    assert rig.app._recording_session.status is SessionRecordingStatus.RECORDING
    spy.assert_not_called()
    assert rig.device.offs == []
    rig.app._set_session_recording_status(SessionRecordingStatus.READY)


def test_session_end_is_not_stopped_by_outputs_that_will_not_go_off(rig, monkeypatch, caplog):
    monkeypatch.setattr(rig.hardware, "io_all_power_off", mock.Mock(side_effect=ZeroDivisionError("a bug")))

    with caplog.at_level(logging.ERROR):
        end_capture_session = _stop_recording(rig, monkeypatch)

    end_capture_session.assert_called_once()
    assert rig.app._recording_session.status is SessionRecordingStatus.STOPPING
    assert "a bug" in caplog.text
    rig.app._set_session_recording_status(SessionRecordingStatus.READY)


def test_a_stop_refused_turns_nothing_off(rig, monkeypatch):
    # It ends no session: this one is not recording.
    spy = mock.Mock()
    monkeypatch.setattr(rig.hardware, "io_all_power_off", spy)

    assert rig.app._stop_recording(RecordingEndingReason.MANUAL_STOP) is False

    spy.assert_not_called()


def test_an_abort_turns_outputs_off(rig, monkeypatch):
    rig.post(_state())
    app = rig.app
    app._project_info = mock.MagicMock()
    monkeypatch.setattr(app, "_finish_abort_recording", mock.Mock())
    app._set_session_recording_status(SessionRecordingStatus.ANALYZING)

    assert app.abort_recording() is True

    assert sorted(rig.device.offs) == [(8, 0), (8, 1), (8, 2), (8, 3)]
    assert rig.device.ttl_writes == [(8, index, False) for index in range(14, 22)]
    app._set_session_recording_status(SessionRecordingStatus.READY)


# --- What the operator is told -------------------------------------------------------------------

@pytest.mark.parametrize("failure", FAILURES)
def test_each_failure_reaches_the_operator_once(rig, failure, caplog):
    fields, title, message = FAILURES[failure]
    rig.post(_state())
    assert rig.status().state is SubsystemState.READY

    with caplog.at_level(logging.ERROR):
        rig.post(_state(**fields))
        # The module goes on reporting, and whatever else changes is not a new failure.
        rig.post(_state(**fields, heartbeat_active=True))
        rig.post(_state(**fields, duties=(2500, 0, 0, 0)))

    assert rig.status().state is SubsystemState.FAILED
    assert rig.status().error == message
    assert rig.told == [(title, message)]
    assert [record.getMessage() for record in caplog.records
            if record.levelno >= logging.ERROR and message in record.getMessage()] == [f"{title}: {message}"]


def test_a_state_that_changes_nothing_of_the_status_publishes_nothing(rig):
    # A module's state changes with every duty, and this runs on the thread that reads the messages.
    rig.post(_state())
    published = []
    rig.app.property_changed += lambda name, _value, _previous: published.append(name)

    rig.post(_state(duties=(2500, 0, 0, 0), heartbeat_active=True))

    assert published == []


def test_a_status_change_does_not_run_the_protocol_check(rig, monkeypatch):
    # The check reads nothing of the IO module, and can wait on a lock held across file loads: on the
    # thread that reads the messages, and the recorder depends on it.
    rig.post(_state())
    refresh = mock.Mock()
    monkeypatch.setattr(rig.app, "_refresh_protocol_readiness", refresh)

    rig.post(_state(board_fault=True))

    assert rig.status().state is SubsystemState.FAILED
    refresh.assert_not_called()


def test_a_reset_storm_is_told_once_though_its_count_goes_up(rig):
    rig.post(_state(detail="module reset 2 times in 10 s"))
    rig.post(_state(detail="module reset 3 times in 10 s"))

    assert [title for title, _message in rig.told] == ["IO module failed"]
    assert "module reset 3 times in 10 s" in rig.status().error


def test_a_stopped_stream_with_no_reason_read_yet_says_so(rig):
    rig.post(_state(analog_state="stopped", analog_stop_reason=None))

    assert "analog stream stopped (unknown)" in rig.status().error


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failure_that_comes_back_is_told_again(rig, failure):
    fields, title, message = FAILURES[failure]
    rig.post(_state(**fields))
    rig.post(_state())
    assert rig.status().state is SubsystemState.READY

    rig.post(_state(**fields))

    assert rig.told == [(title, message)] * 2


def test_each_kind_on_one_board_is_told_on_its_own(rig):
    board_fault = FAILURES["board fault"]
    silent = FAILURES["module silent"]
    rig.post(_state(board_fault=True))

    rig.post(_state(board_fault=True, silent=True))

    assert rig.told == [board_fault[1:], silent[1:]]
    assert rig.status().error == f"{board_fault[2]} {silent[2]}"


def test_status_clears_when_the_board_recovers(rig, caplog):
    stopped = _state(analog_state="stopped", analog_stop_reason="adc_overrun")
    title, message = FAILURES["analog stopped"][1:]
    rig.post(_state())
    with caplog.at_level(logging.ERROR):
        rig.post(stopped)
    assert rig.status().state is SubsystemState.FAILED

    rig.post(_state(boot_id=2, capabilities=None, wire_schema_version=None, analog_state="waiting"))
    assert rig.status().state is SubsystemState.STARTING
    rig.post(_state(boot_id=2, analog_state="running"))

    assert rig.status().state is SubsystemState.READY
    assert rig.status().error == ""
    assert not [blocker for blocker in rig.app.recording_blockers if "can_io_module" in blocker]
    # The status has moved on; what happened has not gone anywhere.
    assert rig.told == [(title, message)]
    assert f"{title}: {message}" in caplog.text
    rows = [json.loads(row[8]) for row in rig.app._session_data_recorder._device_rows if row[3] == STATE.name]
    assert any(row["analog_state"] == "stopped" and row["boot_id"] == 1 for row in rows)


def test_a_silent_module_that_returns_still_says_what_it_cost(rig):
    # With a lease running, silence is also a failure, which stays until a caller goes on.
    fields = dict(silent=True, detail="module silent")
    rig.post(_state(**fields))
    assert rig.told == [FAILURES["module silent"][1:]]

    rig.post(_state(detail="module silent"))

    assert rig.status().state is SubsystemState.FAILED
    assert rig.told[1:] == [(
        "IO module failed",
        "Module 8: module silent. Its heartbeat is stopped, and no output is turned back on automatically.",
    )]


def test_the_worst_module_wins_and_the_text_names_its_address(rig):
    rig.post(_state(8))
    rig.post(_state(9, capabilities=None, wire_schema_version=None))
    assert rig.status().state is SubsystemState.STARTING
    assert "Module 9" in rig.status().reason

    rig.post(_state(9, silent=True))

    assert rig.status().state is SubsystemState.FAILED
    assert rig.status().error == (
        "Module 9 has sent nothing for over a second. Its power outputs go off by themselves."
    )
    assert [title for title, _message in rig.told] == ["IO module silent"]

    rig.post(_state(8, board_fault=True))

    assert "Module 8" in rig.status().error and "Module 9" in rig.status().error
    assert [title for title, _message in rig.told] == ["IO module silent", "IO module board fault"]

    rig.post(_state(9))

    assert "Module 9" not in rig.status().error


def test_the_same_kind_on_two_boards_is_told_for_each(rig):
    rig.post(_state(8, silent=True))
    rig.post(_state(9, silent=True))

    assert [message.split()[1] for _title, message in rig.told] == ["8", "9"]


def test_absent_enabled_module_blocks_record(rig):
    assert rig.status().required_for_recording is True
    assert rig.status().state is SubsystemState.BLOCKED
    assert rig.status().reason == NOT_ON_THE_BUS
    assert f"can_io_module: {NOT_ON_THE_BUS}" in rig.app.recording_blockers
    assert rig.told == []


def test_record_reads_the_blockers_as_it_is_taken(rig, monkeypatch):
    app = rig.app
    app._status = AppModelStatus.RUNNING
    monkeypatch.setattr(app, "_selected_animal", SimpleNamespace(id="m1", name="m1"))
    monkeypatch.setattr(app, "_get_monitored_cams", lambda: (SimpleNamespace(is_recording_enabled=True),))

    assert app.start_recording() is False

    assert rig.told[-1][0] == "Recording unavailable"
    assert f"can_io_module: {NOT_ON_THE_BUS}" in rig.told[-1][1]
    assert app.session_recording_status is SessionRecordingStatus.READY

    rig.post(_state())

    assert not [blocker for blocker in app.recording_blockers if "can_io_module" in blocker]


def test_disabled_module_blocks_nothing(app_model):
    assert app_model.load_configuration() is True
    status = app_model.subsystem_statuses[SubsystemId.CAN_IO_MODULE.value]

    assert app_model.hardware.io_module_enabled is False
    assert status.state is SubsystemState.DISABLED
    assert status.required_for_recording is False
    assert not [blocker for blocker in app_model.recording_blockers if "can_io_module" in blocker]


def test_disabled_module_is_not_refreshed_into_anything(app_model):
    assert app_model.load_configuration() is True
    app_model._acquisition.started = True

    app_model._refresh_io_module_status()

    assert app_model.subsystem_statuses[SubsystemId.CAN_IO_MODULE.value].state is SubsystemState.DISABLED


@pytest.mark.parametrize("kind", ["pcan_basic", "pyjerrycan", "emulation"])
def test_other_transport_is_failed_with_the_reason(rig, kind):
    rig.hardware._can_device = _Device(kind=kind)

    rig.app._refresh_io_module_status()

    assert rig.status().state is SubsystemState.FAILED
    assert rig.status().error == "IO module requires SocketCAN"
    assert "can_io_module: IO module requires SocketCAN" in rig.app.recording_blockers


def test_other_transport_is_failed_before_any_connection(rig, monkeypatch):
    rig.hardware._can_device = None
    monkeypatch.setenv("REACHAQ_CAN_TRANSPORT", "pcan_basic")

    rig.app._refresh_io_module_status()

    assert rig.status().state is SubsystemState.FAILED
    assert rig.status().error == "IO module requires SocketCAN"


def test_a_real_can_device_on_another_transport_has_no_modules_and_says_so(rig):
    rig.hardware._can_device = CanDevice(
        can_transport=CanTransportConfiguration(kind="pcan_basic"), io_module_enabled=True,
    )

    rig.app._refresh_io_module_status()

    assert rig.status().error == "IO module requires SocketCAN"
    with pytest.raises(IoModuleUnavailable):
        rig.hardware.io_outputs()


def test_nothing_is_set_or_told_outside_system_mode(rig):
    rig.app._acquisition.started = False
    rig.app._configure_subsystem_intent(rig.app._loaded_configuration)
    assert rig.status().state is SubsystemState.STOPPED

    rig.post(_state(silent=True))

    assert rig.status().state is SubsystemState.STOPPED
    assert rig.told == []


def test_nothing_is_set_or_told_while_system_mode_stops(rig):
    rig.post(_state())
    rig.app._acquisition.stopping = True

    rig.post(_state(silent=True))

    assert rig.status().state is SubsystemState.READY
    assert rig.told == []
    rig.app._acquisition.stopping = False


def test_system_mode_starting_reads_the_modules_already_reporting(rig):
    # The bus can be up from Idle, and the supervisor posts a state only when it changes, so at
    # the start of System Mode, which rewrites every intent, no new message would say.
    rig.post(_state())
    rig.app._acquisition.started = False
    rig.app._configure_subsystem_intent(rig.app._loaded_configuration)
    assert rig.status().state is SubsystemState.STOPPED
    rig.app._acquisition.starting = True

    rig.app._configure_subsystem_intent(rig.app._loaded_configuration)

    assert rig.status().state is SubsystemState.READY
    assert rig.status().required_for_recording is True
    rig.app._acquisition.starting = False


def test_the_real_start_and_stop_of_system_mode_set_the_status(rig):
    rig.post(_state())
    rig.app._acquisition.started = False
    rig.app._configure_subsystem_intent(rig.app._loaded_configuration)
    assert rig.status().state is SubsystemState.STOPPED

    assert rig.app.capture_start() is True

    assert rig.status().state is SubsystemState.READY
    assert rig.status().required_for_recording is True

    stop_all = rig.device.io_modules.stop_all = mock.Mock(wraps=rig.device.io_modules.stop_all)
    rig.app.capture_stop()

    # The board stays connected in Idle, so no disconnect turns the outputs off: the stop does.
    stop_all.assert_called_once_with("System Mode stopped")
    assert rig.status().state is SubsystemState.STOPPED
    assert rig.status().reason == "CAN connection stopped"  # the fixture has no connection
    assert set(rig.hardware.io_module_states) == {8}

    rig.hardware.disconnect()

    assert rig.hardware.io_module_states == {}


def test_a_disabled_io_module_says_so_after_system_mode_stops(rig):
    rig.hardware._io_module_enabled = False
    stop_all = rig.device.io_modules.stop_all = mock.Mock()

    rig.app.capture_stop()

    stop_all.assert_not_called()
    assert rig.status().state is SubsystemState.DISABLED
    assert rig.status().reason == "IO module disabled"


def test_each_start_of_system_mode_tells_of_a_failure_again(rig):
    rig.post(_state(silent=True))

    rig.app._configure_subsystem_intent(rig.app._loaded_configuration)

    assert rig.told == [FAILURES["module silent"][1:]] * 2


# --- A failure during a recording -----------------------------------------------------------------

def _behavior_content(app_model):
    from reachaq.app.view.behavior_content import BehaviorContent

    class _Event:
        def __iadd__(self, _callback):
            return self

    inference = SimpleNamespace(
        IS_ENABLED="is_enabled", STATUS="status", MODEL_LOCATION="model_location",
        status="disabled", model_location="", property_changed=_Event())
    return BehaviorContent(app_model, app_model.behavior, inference)


def test_failure_mid_session_never_aborts(rig, qapp, monkeypatch):
    # Everything that reads a subsystem's status during a recording is here for real: the status
    # panel, Behavior's card and the degraded label read it, and the property changes run every
    # handler the application has. None of them may end the session.
    app = rig.app
    rig.post(_state())
    status_panel = HardwareStatusContent(app)
    behavior = _behavior_content(app)
    window = SimpleNamespace(_app_model=app, _status_label=mock.Mock(), _clear_startup_message=mock.Mock())
    ended = mock.Mock()
    for name in ("abort_recording", "stop_recording", "_stop_recording", "_stop_recording_locked",
                 "_abort_recording_locked", "_handle_recording_subsystem_failure", "_mark_session_invariant_unknown"):
        monkeypatch.setattr(app, name, getattr(ended, name))
    monkeypatch.setattr(app._behavior.algorithm, "end_capture_session", ended.end_capture_session)
    monkeypatch.setattr(app._session_data_recorder, "request_abort", ended.request_abort)
    monkeypatch.setattr(app._session_data_recorder, "abort", ended.recorder_abort)
    app._set_session_recording_status(SessionRecordingStatus.RECORDING)
    try:
        for fields, _title, message in FAILURES.values():
            rig.post(_state(**fields))
            qapp.processEvents()

            assert rig.status().state is SubsystemState.FAILED
            assert app.session_recording_status is SessionRecordingStatus.RECORDING
            assert behavior._stop_button.isEnabled()
            assert behavior._abort_button.isEnabled()
            assert message in status_panel._category_panels["can"].details_text
            MainWindow._update_runtime_health_label(window)
            window._status_label.setText.assert_called_with("Running (degraded)")
            assert f"can_io_module: {message}" in window._status_label.setToolTip.call_args.args[0]

            rig.post(_state())
            qapp.processEvents()

        rig.post(_state(silent=True))
        rig.hardware._disconnect_transport()  # and the connection gone from under it
        qapp.processEvents()

        assert rig.status().state is SubsystemState.BLOCKED
        assert app.session_recording_status is SessionRecordingStatus.RECORDING
        assert ended.mock_calls == []
    finally:
        app._set_session_recording_status(SessionRecordingStatus.READY)
        status_panel.deleteLater()
        behavior.deleteLater()


# --- The words the device layer uses --------------------------------------------------------------

class _RealSupervisor:
    """A real bank and a real supervisor on a fake clock, with what it posts going to the rig."""

    def __init__(self, rig):
        self.now = 1000.0
        self.rig = rig
        self.bank = rig.device.io_modules
        self.board = self.bank.board(8)
        self.board.capabilities = 0x37
        self.board.wire_schema_version = 1
        self.board.boot_id = 1
        self.board.last_frame_host_perf = self.now
        self.supervisor = IoModuleSupervisor(
            self.bank, reader_stamp=lambda: self.now, writer_stamp=lambda: self.now, post=self._post,
            request_capabilities=lambda _address: True, request_clock_sync=lambda _address: True,
            now=lambda: self.now,
        )

    def _post(self, source):
        if isinstance(source, IoModuleState):
            self.rig.post(source)

    def tick(self, seconds=0.1, *, hearing=True):
        self.now += seconds
        if hearing:
            self.board.last_frame_host_perf = self.now
        self.supervisor.tick()


def test_the_devices_outputs_may_be_off_is_read_as_that(rig):
    real = _RealSupervisor(rig)
    real.tick()
    assert rig.status().state is SubsystemState.READY
    control = real.board.control
    control.set_power("PWR1", 2500, max_on_s=5.0)
    real.board.note_echo(1_000)
    control.service()
    control.on_ack(rig.device.jc.PwmSet.call_args.args[-1], 0)
    assert control.duties[0] == 2500

    real.board.note_echo(2_501_000)
    real.tick()

    assert [title for title, _message in rig.told] == ["IO module outputs may be off"]
    assert rig.told[0][1] == (
        "Module 8 missed its heartbeat (outputs may be off: 2.50 s between the board's heartbeat "
        "answers). Every power output is treated as off and will not be turned back on automatically."
    )


def test_the_devices_module_silent_is_read_as_that(rig):
    real = _RealSupervisor(rig)
    real.board.control.lease.start()
    real.tick()
    real.tick()
    assert rig.status().state is SubsystemState.READY

    real.tick(1.0, hearing=False)
    real.tick(hearing=False)
    real.tick(hearing=False)

    assert real.board.failure == "module silent"
    assert rig.told == [FAILURES["module silent"][1:]]


def test_the_devices_analog_stop_is_read_as_that(rig):
    real = _RealSupervisor(rig)
    real.tick()
    real.board.analog.on_block(1, 1_000)
    real.board.analog.on_stopped_flag(1, 2_000, 1, "adc_overrun")

    real.tick()

    assert rig.told == [(
        "IO module analog stopped",
        "Module 8: analog stream stopped (adc_overrun). The session keeps recording without analog "
        "data. It restarts only after the board is reset by hand.",
    )]


def test_the_devices_new_boot_clears_the_status_when_nothing_was_on(rig):
    real = _RealSupervisor(rig)
    real.board.analog.on_block(1, 1_000)
    real.board.analog.on_stopped_flag(1, 2_000, 1, "adc_overrun")
    real.tick()
    assert rig.status().state is SubsystemState.FAILED

    real.board.boot_id = 2
    real.board.on_new_boot(2)
    real.board.analog.on_block(2, 1_000)
    real.tick()
    assert rig.status().state is SubsystemState.STARTING

    real.board.capabilities = 0x37
    real.board.wire_schema_version = 1
    real.tick()

    assert rig.status().state is SubsystemState.READY
    assert real.board.control.commands_allowed
