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
