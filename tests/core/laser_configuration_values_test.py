"""Laser channel limits must be finite (B6-10)."""
import pytest

from reachaq.core.configuration.laser_configuration import LaserChannelConfiguration


def _channel(**overrides):
    values = dict(channel_id=1, analog_output="Dev1/ao0", diode_input="Dev1/ai0",
                  shutter_output="Dev1/port0/line0")
    values.update(overrides)
    return LaserChannelConfiguration(**values)


@pytest.mark.parametrize("name", ["minimum_command_volts", "maximum_command_volts",
                                  "feedback_scale", "command_copy_scale"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_limit_or_scale_is_refused(name, value):
    with pytest.raises(ValueError, match=name):
        _channel(**{name: value})


def test_finite_limits_still_load():
    assert _channel(maximum_command_volts=4.5).clamp_command_voltage(9.0) == 4.5


from reachaq.core.configuration.laser_configuration import LaserSystemConfiguration  # noqa: E402


@pytest.mark.parametrize("field, second", [
    ("analog_output", "Dev1/ao0"),
    ("analog_output", "/dev1/AO0"),
    ("shutter_output", "Dev1/port0/line0"),
    ("auxiliary_output", "Dev1/ao0"),
])
def test_two_lasers_cannot_share_an_output_line(field, second):
    # B6-09: inputs were checked for duplicates, outputs were not.
    first = _channel()
    other = dict(channel_id=2, analog_output="Dev1/ao1", diode_input="Dev1/ai1",
                 shutter_output="Dev1/port0/line1")
    other[field] = second
    with pytest.raises(ValueError, match="each output line drives one laser"):
        LaserSystemConfiguration.from_channels((first, LaserChannelConfiguration(**other)))


def test_distinct_outputs_still_load():
    second = _channel(channel_id=2, analog_output="Dev1/ao1", diode_input="Dev1/ai1",
                      shutter_output="Dev1/port0/line1")
    assert len(LaserSystemConfiguration.from_channels((_channel(), second)).channels) == 2
