import dataclasses
import io

import humps
import pytest
import yaml

from reachaq.core import (
    SystemConfiguration,
    HardwareConfiguration,
    CameraId,
    CameraConfiguration,
    Offset3DTuple,
    LaserChannelConfiguration,
    LaserSystemConfiguration,
)
from reachaq.core.configuration import (
    GenericSafeLoader,
    NidaqDeliveryCalibration,
    NidaqSignalStreamConfiguration,
    NidaqUsvConfiguration,
    SystemConfigurationDumper,
    SystemConfigurationLoader,
)
from reachaq.core.configuration.behavior_configuration import (
    PelletDeliveryConfiguration,
    ShiftXYZBufferHandlerConfig,
)


@pytest.mark.parametrize(
    ("constructor", "kwargs", "retired_name"),
    (
        (
            NidaqSignalStreamConfiguration,
            {"record_to_acquisition": True},
            "record_to_acquisition",
        ),
        (
            ShiftXYZBufferHandlerConfig,
            {"target_x": 1.0},
            "target_x",
        ),
    ),
)
def test_current_configuration_rejects_retired_fields(
    constructor,
    kwargs,
    retired_name,
):
    with pytest.raises(TypeError, match=retired_name):
        constructor(**kwargs)

def test_same_version_unknown_attribute_raise():
    config_text = f"""
!SystemConfiguration
version: {SystemConfiguration.version}
unknown_attribute: 42
"""
    with pytest.raises(ValueError, match="unknown_attribute"):
        SystemConfiguration.load_yaml(io.StringIO(config_text))


def test_older_version_is_rejected():
    config_text = """
!SystemConfiguration
version: 56
behavior: !BehaviorConfiguration
  pelletDelivery: !PelletDeliveryConfiguration
    isEnabled: true
    maxPelletsPerSession: 20
    maxPelletsPerDay: 100
"""

    with pytest.raises(ValueError, match="requires version"):
        SystemConfiguration.load_yaml(io.StringIO(config_text))


def test_higher_version_is_rejected():
    config_text = f"""
!SystemConfiguration
version: {SystemConfiguration.version + 1}
unknown_attribute: 42
persistence: !PersistenceConfiguration
  outputLocation: /output_location_path
  another_unknown_attribute: foobar
"""
    with pytest.raises(ValueError, match="requires version"):
        SystemConfiguration.load_yaml(io.StringIO(config_text))


def test_unknown_tags_in_unsupported_version_are_rejected_by_version():
    config_text = f"""
    !SystemConfiguration
    version: {SystemConfiguration.version + 1}
    unknown_attribute: 42
    bar: !unknown_tag
    baz:
    - !second_unknown_tag
      param1: anything
    """
    with pytest.raises(ValueError, match="requires version"):
        SystemConfiguration.load_yaml(io.StringIO(config_text))


def test_save_file_without_specify_save_type_fails():
    cfg = SystemConfiguration()
    with pytest.raises(ValueError, match="Missing one of as_json or as_yaml"):
        cfg.save_file("foobar.baz")


def test_offset3d_yaml():
    o = Offset3DTuple(1, 2, 3.5)
    data = yaml.dump(o, Dumper=SystemConfigurationDumper)
    o2 = yaml.load(data, Loader=SystemConfigurationLoader)
    assert isinstance(o2, Offset3DTuple)
    assert o2 == o


def test_rfid_hardware_settings_round_trip_in_system_yaml():
    configuration = SystemConfiguration(
        hardware=HardwareConfiguration(
            can_enabled=False,
            pellet_controller_enabled=False,
            nidaq_enabled=True,
            rfid_reader_enabled=True,
            rfid_device="/dev/serial/by-id/test-rfid",
        )
    )

    loaded = SystemConfiguration.load_yaml(io.StringIO(configuration.dump_yaml()))

    assert loaded.hardware.can_enabled is False
    assert loaded.hardware.pellet_controller_enabled is False
    assert loaded.hardware.nidaq_enabled is True
    assert loaded.hardware.rfid_reader_enabled is True
    assert loaded.hardware.rfid_device == "/dev/serial/by-id/test-rfid"


def test_rehome_after_can_failure_defaults_to_on_and_round_trips_off():
    text = SystemConfiguration(hardware=HardwareConfiguration()).dump_yaml()
    # Written only when off: a file left at the default still loads in the previous release.
    assert "rehomeAfterCanFailure" not in text
    assert SystemConfiguration.load_yaml(io.StringIO(text)).hardware.rehome_after_can_failure is True

    text = SystemConfiguration(hardware=HardwareConfiguration(rehome_after_can_failure=False)).dump_yaml()
    assert "rehomeAfterCanFailure: false" in text
    assert SystemConfiguration.load_yaml(io.StringIO(text)).hardware.rehome_after_can_failure is False


def test_home_on_pause_defaults_to_off_and_round_trips_on():
    configuration = SystemConfiguration()
    text = configuration.dump_yaml()
    # Written only when on: a file left at the default still loads in the previous release.
    assert "homeOnPauseEnabled" not in text
    assert "pelletDelivery: !PelletDeliveryConfiguration" in text
    assert SystemConfiguration.load_yaml(io.StringIO(text)).behavior.pellet_delivery.home_on_pause_enabled is False

    configuration.behavior.pellet_delivery.home_on_pause_enabled = True
    text = configuration.dump_yaml()
    assert "homeOnPauseEnabled: true" in text
    assert SystemConfiguration.load_yaml(io.StringIO(text)).behavior.pellet_delivery.home_on_pause_enabled is True


def test_laser_board_trigger_wiring_round_trips_in_system_yaml():
    configuration = SystemConfiguration(
        laser=LaserSystemConfiguration.from_channels((
            LaserChannelConfiguration(
                channel_id=2,
                analog_output="Dev1/ao1",
                diode_input="Dev1/ai4",
                shutter_output="Dev1/port0/line5",
                trigger_source="/Dev1/PXI_Trig2",
                board_stim_line=2,
                board_trigger_pulse_us=1500,
            ),
        )),
    )

    text = configuration.dump_yaml()
    loaded = SystemConfiguration.load_yaml(io.StringIO(text))

    assert "boardStimLine: 2" in text
    assert "boardTriggerPulseUs: 1500" in text
    channel = loaded.laser.get_channel(2)
    assert channel.board_stim_line == 2
    assert channel.board_trigger_pulse_us == 1500


def test_a_laser_without_board_wiring_has_no_board_line():
    channel = LaserChannelConfiguration(
        channel_id=1, analog_output="a", diode_input="b", shutter_output="c")

    assert channel.board_stim_line is None
    assert channel.board_trigger_pulse_us == 1000


@pytest.mark.parametrize("line", [0, 1, 4])
def test_a_laser_refuses_a_board_line_that_cannot_trigger_it(line):
    with pytest.raises(ValueError, match="board_stim_line"):
        LaserChannelConfiguration(
            channel_id=1, analog_output="a", diode_input="b", shutter_output="c",
            board_stim_line=line)


@pytest.mark.parametrize("width", [99, 5_000_001])
def test_a_laser_refuses_a_board_pulse_outside_the_firmware_range(width):
    with pytest.raises(ValueError, match="board_trigger_pulse_us"):
        LaserChannelConfiguration(
            channel_id=1, analog_output="a", diode_input="b", shutter_output="c",
            board_trigger_pulse_us=width)


def test_the_system_configuration_is_version_60():
    # 58 added the laser channel's board trigger wiring, 59 the NI stream's delivery
    # calibration, 60 the camera order and camera nicknames.
    assert SystemConfiguration.version == 60


def test_a_version_59_file_loads_as_60_with_no_camera_order():
    config_text = """
!SystemConfiguration
version: 59
cameras:
- !CameraConfiguration
  id: 0
  name: left
persistence: !PersistenceConfiguration
  outputLocation: /output_location_path
"""
    loaded = SystemConfiguration.load_yaml(io.StringIO(config_text))
    assert loaded.version == 60 and loaded.camera_order == []
    assert loaded.cameras[0].name == "left" and loaded.cameras[0].nickname == ""


def test_the_camera_order_and_nicknames_round_trip():
    configuration = SystemConfiguration(cameras=[CameraConfiguration(id=CameraId.Left, name="camera3",
                                                                     nickname="left")],
                                        camera_order=["24152533"])
    loaded = SystemConfiguration.load_yaml(io.StringIO(configuration.dump_yaml()))
    assert loaded.camera_order == ["24152533"]
    assert (loaded.cameras[0].name, loaded.cameras[0].nickname) == ("camera3", "left")


def _calibration(**overrides):
    values = dict(offset_seconds=0.000303, spread_seconds=0.000035, sessions=27,
                  measured="2026-11-12T19:40:00-07:00", read_chunk_samples=(167, 83, 69, 61),
                  frame_rates_hz=(50.0, 100.0, 150.0), exposures_seconds=(0.000175, 0.001, 0.003),
                  camera_serials=("21192301",), delivery_floor_min_seconds=0.000203,
                  delivery_floor_max_seconds=0.000299)
    values.update(overrides)
    return NidaqDeliveryCalibration(**values)


def test_the_nidaq_delivery_calibration_round_trips_in_system_yaml():
    calibration = _calibration()
    configuration = SystemConfiguration(
        nidaq_stream=NidaqSignalStreamConfiguration(delivery_calibration=calibration))

    text = configuration.dump_yaml()
    loaded = SystemConfiguration.load_yaml(io.StringIO(text))

    assert "deliveryCalibration: !NidaqDeliveryCalibration" in text
    assert "offsetSeconds: 0.000303" in text
    assert loaded.nidaq_stream.delivery_calibration == calibration


def test_a_stream_without_a_delivery_calibration_has_none():
    configuration = SystemConfiguration()

    loaded = SystemConfiguration.load_yaml(io.StringIO(configuration.dump_yaml()))

    assert loaded.nidaq_stream.delivery_calibration is None


@pytest.mark.parametrize(("overrides", "field"), [
    ({"offset_seconds": float("nan")}, "offset_seconds"),
    ({"offset_seconds": "a lot"}, "offset_seconds"),
    ({"spread_seconds": 0.0}, "spread_seconds"),
    ({"spread_seconds": float("inf")}, "spread_seconds"),
    ({"sessions": 1}, "two sessions"),
    ({"sessions": 2.5}, "whole number"),
    ({"exposures_seconds": (0.000175, float("nan"))}, "exposures_seconds"),
    ({"delivery_floor_max_seconds": float("inf")}, "delivery_floor_max_seconds"),
])
def test_a_delivery_calibration_refuses_what_no_gate_can_use(overrides, field):
    with pytest.raises(ValueError, match=field):
        _calibration(**overrides)


def test_a_delivery_calibration_number_written_as_text_is_read_as_a_number():
    # YAML 1.1 reads 35e-6 (a float without a dot) as text; it is still the number meant.
    assert _calibration(offset_seconds="35e-6").offset_seconds == pytest.approx(35e-6)


def test_config_round_trips_and_old_files_default_off():
    configuration = SystemConfiguration(
        hardware=HardwareConfiguration(
            io_module_enabled=True,
            io_module_power_max_on_seconds=4.5,
            io_module_analog_divider_ratio=0.5952,
            io_module_analog_modes=("volts", "fsr"),
        )
    )

    text = configuration.dump_yaml()
    loaded = SystemConfiguration.load_yaml(io.StringIO(text)).hardware

    assert "ioModuleEnabled: true" in text
    assert "ioModulePowerMaxOnSeconds: 4.5" in text
    assert "ioModuleAnalogDividerRatio: 0.5952" in text
    assert loaded == configuration.hardware
    assert loaded.io_module_analog_modes == ("volts", "fsr")

    old = f"""
!SystemConfiguration
version: {SystemConfiguration.version}
hardware: !HardwareConfiguration
  pelletIdentifier: CAN
"""
    loaded = SystemConfiguration.load_yaml(io.StringIO(old)).hardware

    assert loaded.io_module_enabled is False
    assert loaded.io_module_power_max_on_seconds == 10.0
    assert loaded.io_module_analog_divider_ratio == 1.0
    assert loaded.io_module_analog_modes == ()


def test_the_analog_modes_load_as_a_tuple():
    text = f"""
!SystemConfiguration
version: {SystemConfiguration.version}
hardware: !HardwareConfiguration
  ioModuleAnalogModes: [volts, fsr]
"""
    assert SystemConfiguration.load_yaml(io.StringIO(text)).hardware.io_module_analog_modes == ("volts", "fsr")


@pytest.mark.parametrize(
    "kwargs",
    (
        {"io_module_analog_modes": ("volts", "amps")},
        {"io_module_power_max_on_seconds": 0},
        {"io_module_power_max_on_seconds": float("nan")},
        {"io_module_power_max_on_seconds": float("inf")},
        {"io_module_analog_divider_ratio": 0},
        {"io_module_analog_divider_ratio": -1.0},
        {"io_module_analog_divider_ratio": float("nan")},
        {"io_module_analog_divider_ratio": float("inf")},
        # B6-21: a quoted "false" is a truthy string.
        {"can_enabled": "false"},
        {"pellet_controller_enabled": "false"},
        {"nidaq_enabled": 1},
        {"rfid_reader_enabled": "no"},
        {"rehome_after_can_failure": "false"},
        {"io_module_enabled": "true"},
    ),
)
def test_the_io_module_settings_refuse_what_cannot_work(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        HardwareConfiguration(**kwargs)


_IO_MODULE_KEYS = (
    "ioModuleEnabled", "ioModulePowerMaxOnSeconds", "ioModuleAnalogDividerRatio", "ioModuleAnalogModes",
)


def _written(configuration, section="hardware"):
    """The keys one section of ``configuration`` is dumped with."""
    return set(yaml.load(configuration.dump_yaml(), GenericSafeLoader)[section])


def test_a_configuration_with_the_module_off_dumps_without_its_keys():
    # A run of this branch saves the file back, and an older build of version 58 does not take keys it
    # does not know: its HardwareConfiguration raises TypeError on them.
    old = f"""
!SystemConfiguration
version: {SystemConfiguration.version}
hardware: !HardwareConfiguration
  pelletIdentifier: CAN
  canEnabled: false
"""
    configuration = SystemConfiguration.load_yaml(io.StringIO(old))

    text = configuration.dump_yaml()

    assert "ioModule" not in text
    assert _written(configuration) == {
        "pelletIdentifier", "canEnabled", "pelletControllerEnabled", "nidaqEnabled", "rfidReaderEnabled",
        "rfidDevice", "minAckTimeout", "boardStatusTimeout",
    }
    assert SystemConfiguration.load_yaml(io.StringIO(text)).hardware == configuration.hardware
    assert _written(SystemConfiguration()) == _written(configuration)


@pytest.mark.parametrize(
    ("kwargs", "key"),
    (
        ({"io_module_enabled": True}, "ioModuleEnabled"),
        ({"io_module_power_max_on_seconds": 4.5}, "ioModulePowerMaxOnSeconds"),
        ({"io_module_analog_divider_ratio": 0.5952}, "ioModuleAnalogDividerRatio"),
        ({"io_module_analog_modes": ("volts", "fsr")}, "ioModuleAnalogModes"),
    ),
)
def test_an_io_module_setting_is_written_when_it_differs_from_its_default_and_alone(kwargs, key):
    configuration = SystemConfiguration(hardware=HardwareConfiguration(**kwargs))

    written = _written(configuration)

    assert written & set(_IO_MODULE_KEYS) == {key}
    loaded = SystemConfiguration.load_yaml(io.StringIO(configuration.dump_yaml())).hardware
    assert loaded == configuration.hardware


def test_a_setting_put_back_to_its_default_is_not_written():
    configuration = SystemConfiguration(hardware=HardwareConfiguration(io_module_enabled=True))
    configuration.hardware.io_module_enabled = False

    assert "ioModuleEnabled" not in _written(configuration)


def test_the_other_sections_still_write_every_field():
    configuration = SystemConfiguration()
    # The stream's USV channel is written only when there is one, as the IO module's keys are.
    omitted = {"nidaqStream": {"usv"}}

    for section in ("inference", "laser", "nidaqPorts", "nidaqStream", "persistence", "watchdog"):
        attribute = humps.decamelize(section)
        fields = dataclasses.fields(getattr(configuration, attribute))
        written = {humps.camelize(field.name) for field in fields} - omitted.get(section, set())
        assert _written(configuration, section) == written, section


def test_a_stream_without_usv_loads_as_none_and_dumps_without_the_key():
    # An older build of version 58 does not take keys it does not know: its NidaqSignalStreamConfiguration
    # raises TypeError on `usv`.
    old = f"""
!SystemConfiguration
version: {SystemConfiguration.version}
nidaqStream: !NidaqSignalStreamConfiguration
  isEnabled: false
  sampleRateHz: 10000.0
"""
    configuration = SystemConfiguration.load_yaml(io.StringIO(old))

    text = configuration.dump_yaml()

    assert configuration.nidaq_stream.usv is None
    assert "usv" not in text.lower()
    assert "usv" not in _written(configuration, "nidaqStream")
    assert SystemConfiguration.load_yaml(io.StringIO(text)).nidaq_stream == configuration.nidaq_stream


def test_a_usv_channel_round_trips_in_system_yaml():
    usv = NidaqUsvConfiguration("PXI1Slot5/ai0", sample_rate_hz=200_000.0, minimum=-2.0, maximum=2.0)
    configuration = SystemConfiguration(nidaq_stream=NidaqSignalStreamConfiguration(usv=usv))

    text = configuration.dump_yaml()
    loaded = SystemConfiguration.load_yaml(io.StringIO(text)).nidaq_stream

    assert "usv: !NidaqUsvConfiguration" in text
    assert "physicalChannel: PXI1Slot5/ai0" in text
    assert "usv" in _written(configuration, "nidaqStream")
    assert loaded.usv == usv
    assert loaded == configuration.nidaq_stream


def test_a_usv_channel_needs_only_its_channel():
    text = f"""
!SystemConfiguration
version: {SystemConfiguration.version}
nidaqStream: !NidaqSignalStreamConfiguration
  usv: !NidaqUsvConfiguration
    physicalChannel: PXI1Slot5/ai0
"""
    usv = SystemConfiguration.load_yaml(io.StringIO(text)).nidaq_stream.usv

    assert (usv.physical_channel, usv.sample_rate_hz, usv.minimum, usv.maximum) == (
        "PXI1Slot5/ai0", 250_000.0, -5.0, 5.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"physical_channel": ""}, "physical_channel"),
        ({"sample_rate_hz": 0}, "sample_rate_hz"),
        ({"sample_rate_hz": -250_000.0}, "sample_rate_hz"),
        ({"sample_rate_hz": float("nan")}, "sample_rate_hz"),
        ({"minimum": 5.0, "maximum": -5.0}, "maximum"),
        ({"minimum": 1.0, "maximum": 1.0}, "maximum"),
        ({"maximum": float("nan")}, "maximum"),
    ),
)
def test_a_usv_channel_refuses_what_cannot_work(kwargs, message):
    with pytest.raises(ValueError, match=message):
        NidaqUsvConfiguration(**{"physical_channel": "PXI1Slot5/ai0", **kwargs})
