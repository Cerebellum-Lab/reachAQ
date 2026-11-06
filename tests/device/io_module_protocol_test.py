"""The IO module's wire facts: firmware errno, refusals, analog flags, channel map.

The firmware numbers and the README tables below are from the IO module firmware at
reachAQ-hardware d9d4a02 (firmware/io_module/README.md and
firmware/lib/jerrycan/modules/gpio.c). The Linux ``errno`` module is not the firmware's.
"""

import dataclasses
import errno
import json

import pytest

from reachaq.device import io_module_protocol
from reachaq.device.io_module_protocol import (
    HEARTBEAT_LEASE_S,
    HEARTBEAT_PERIOD_S,
    HEARTBEAT_RENEW_S,
    IO_MODULE_BOARD_TYPE,
    NUCLEO_H1_CHANNEL_MAP,
    TIMEKEEPER_ADDRESS,
    ZEPHYR_ERRNO,
    AnalogFlags,
    IoRefusal,
    decode_analog_flags,
    gpio_refusal,
    pwm_refusal,
)


def test_firmware_errno_is_not_linux_errno():
    assert ZEPHYR_ERRNO["ETIMEDOUT"] == 116 and errno.ETIMEDOUT == 110
    assert pwm_refusal(-116) is IoRefusal.NO_HEARTBEAT
    assert pwm_refusal(-110) is IoRefusal.PWM_DRIVER  # a Linux number means nothing here


def test_the_module_does_not_borrow_the_python_errno_module():
    assert not hasattr(io_module_protocol, "errno")


@pytest.mark.parametrize("error,refusal", [
    (-116, IoRefusal.NO_HEARTBEAT), (-1, IoRefusal.ESTOP), (-22, IoRefusal.OUT_OF_RANGE),
    (-5, IoRefusal.BOARD_FAULT), (-19, IoRefusal.PWM_DRIVER), (0, None)])
def test_pwm_refusal(error, refusal):
    assert pwm_refusal(error) is refusal


@pytest.mark.parametrize("error,refusal", [
    (-16, IoRefusal.BUSY), (-22, IoRefusal.OUT_OF_RANGE), (-1, IoRefusal.NOT_PULSE_CAPABLE),
    (-2, IoRefusal.UNKNOWN_CHANNEL), (-19, IoRefusal.NOT_READY), (-134, IoRefusal.NOT_READY), (0, None)])
def test_gpio_refusal(error, refusal):
    assert gpio_refusal(error) is refusal


# (symbol, number, what pwm_refusal gives, what gpio_refusal gives). The PWM_SET column is the
# README "Power outputs" result table: -EINVAL, -EIO, -EPERM, -ETIMEDOUT, and "another negative
# errno" for the PWM driver. The GPIO column is the README's GPIO_PULSE prose (-EBUSY, -EINVAL)
# and gpio.c: -ENOENT unknown instance or gpio_idx, -EPERM pin not pulse capable, -ENODEV pulse
# counter not ready, -ENOTSUP board without a pulse counter. -ETIME is the failsafe's COMPLETED
# status, not an ack, so only its number is pinned. The numbers are written out here so that a
# wrong ZEPHYR_ERRNO entry fails.
_ERRNO_PINS = [
    ("EPERM", 1, IoRefusal.ESTOP, IoRefusal.NOT_PULSE_CAPABLE),
    ("ENOENT", 2, IoRefusal.PWM_DRIVER, IoRefusal.UNKNOWN_CHANNEL),
    ("EIO", 5, IoRefusal.BOARD_FAULT, IoRefusal.OTHER),
    ("EBUSY", 16, IoRefusal.PWM_DRIVER, IoRefusal.BUSY),
    ("ENODEV", 19, IoRefusal.PWM_DRIVER, IoRefusal.NOT_READY),
    ("EINVAL", 22, IoRefusal.OUT_OF_RANGE, IoRefusal.OUT_OF_RANGE),
    ("ETIME", 62, IoRefusal.PWM_DRIVER, IoRefusal.OTHER),
    ("ETIMEDOUT", 116, IoRefusal.NO_HEARTBEAT, IoRefusal.OTHER),
    ("ENOTSUP", 134, IoRefusal.PWM_DRIVER, IoRefusal.NOT_READY),
]


@pytest.mark.parametrize("symbol,number,pwm,gpio", _ERRNO_PINS)
def test_each_firmware_errno_keeps_the_readme_symbol_and_both_refusals(symbol, number, pwm, gpio):
    assert ZEPHYR_ERRNO[symbol] == number
    assert pwm_refusal(-number) is pwm
    assert gpio_refusal(-number) is gpio


def test_every_firmware_errno_is_pinned_above():
    assert set(ZEPHYR_ERRNO) == {symbol for symbol, _, _, _ in _ERRNO_PINS}


@pytest.mark.parametrize("flags,stopped,code,reason", [
    (0x00, False, 0, ""), (0x01, True, 0, "unspecified"), (0x11, True, 1, "adc_overrun"),
    (0x21, True, 2, "dma_error"), (0x31, True, 3, "dma_position_unreadable"),
    (0x41, True, 4, "dma_position_out_of_range"), (0x51, True, 5, "trigger_count_disagreement"),
    (0x91, True, 9, "unknown_9"), (0x0F, True, 0, "unspecified"),  # bits 1-3 are reserved: ignored
    (0x10, False, 0, ""),  # the reason is valid only when bit 0 is set
])
def test_decode_analog_flags(flags, stopped, code, reason):
    assert decode_analog_flags(flags) == AnalogFlags(stopped, code, reason)


def test_nucleo_channel_map_names_operators_see():
    m = NUCLEO_H1_CHANNEL_MAP
    assert m.ttl_index("TTL1") == 14 and m.ttl_index("TTL8") == 21
    assert m.power_channel("PWR1") == 0 and m.power_channel("PWR4") == 3
    assert m.di_levels(1 << 2) == {**{f"DI{i}": False for i in range(2, 13)}, "DI1": True}
    assert m.analog_names == tuple(f"AI{i}" for i in range(1, 9))
    with pytest.raises(ValueError):
        m.ttl_index("TTL9")
    assert m.as_record()["name"] == "nucleo-h1"


def test_di_levels_reads_the_di_bits_and_ignores_the_node_id_pins():
    m = NUCLEO_H1_CHANNEL_MAP
    assert list(m.di_levels(0)) == [f"DI{i}" for i in range(1, 13)]
    assert not any(m.di_levels(0b11).values())  # bits 0-1 are CAN_ID[0..1]
    assert not any(m.di_levels(0xFFFFFC000).values())  # nothing above the 12 DI bits
    assert m.di_levels(1 << 13)["DI12"] is True
    assert all(m.di_levels(0x3FFC).values())


def test_unknown_names_raise_value_error_naming_the_choices():
    m = NUCLEO_H1_CHANNEL_MAP
    with pytest.raises(ValueError, match="TTL1"):
        m.ttl_index("TTL0")
    with pytest.raises(ValueError, match="PWR4"):
        m.power_channel("PWR5")
    with pytest.raises(ValueError):
        m.ttl_index("ttl1")  # exact names only


def test_channel_of_index_names_inputs_and_ttl_and_nothing_else():
    m = NUCLEO_H1_CHANNEL_MAP
    assert [m.channel_of_index(i) for i in (2, 13, 14, 21)] == ["DI1", "DI12", "TTL1", "TTL8"]
    assert [m.channel_of_index(i) for i in (-1, 0, 1, 22, 99)] == [None] * 5
    for i in range(2, 14):
        assert m.channel_of_index(i) == f"DI{i - 1}"
    for name in ("TTL1", "TTL5", "TTL8"):
        assert m.channel_of_index(m.ttl_index(name)) == name


def test_as_record_is_plain_json_and_states_every_mapping():
    record = NUCLEO_H1_CHANNEL_MAP.as_record()
    assert json.loads(json.dumps(record)) == record
    assert record["di"]["DI1"] == 2 and record["di"]["DI12"] == 13 and len(record["di"]) == 12
    assert record["ttl"]["TTL1"] == 14 and record["ttl"]["TTL8"] == 21 and len(record["ttl"]) == 8
    assert record["power"] == {"PWR1": 0, "PWR2": 1, "PWR3": 2, "PWR4": 3}
    assert record["analog"] == {f"AI{i}": i - 1 for i in range(1, 9)}


def test_channel_map_cannot_be_changed_in_place():
    with pytest.raises(dataclasses.FrozenInstanceError):
        NUCLEO_H1_CHANNEL_MAP.name = "other"
    assert hash(NUCLEO_H1_CHANNEL_MAP) == hash(NUCLEO_H1_CHANNEL_MAP)


def test_refusal_values_are_the_lower_case_names_the_status_text_uses():
    assert all(refusal.value == refusal.name.lower() for refusal in IoRefusal)
    assert IoRefusal.NO_HEARTBEAT == "no_heartbeat"
    assert {r.name for r in IoRefusal} == {
        "NO_HEARTBEAT", "ESTOP", "OUT_OF_RANGE", "BOARD_FAULT", "BUSY", "PWM_DRIVER",
        "NOT_PULSE_CAPABLE", "UNKNOWN_CHANNEL", "NOT_READY", "OTHER",
        "NOT_QUALIFIED", "ESTOP_LATCHED", "OUTPUTS_ON", "NO_ECHO"}


def test_heartbeat_timing_and_addresses():
    assert (HEARTBEAT_PERIOD_S, HEARTBEAT_LEASE_S, HEARTBEAT_RENEW_S) == (0.5, 3.0, 1.0)
    assert HEARTBEAT_PERIOD_S <= 1.0  # README: the host sends HEARTBEAT at 1 Hz or faster
    assert HEARTBEAT_RENEW_S < HEARTBEAT_LEASE_S
    assert TIMEKEEPER_ADDRESS == 8 and IO_MODULE_BOARD_TYPE == 2
    # Board type is bits 2-3 of the 5-bit address: the IO modules are addresses 8-11.
    assert {(address >> 2) & 0x3 for address in range(8, 12)} == {IO_MODULE_BOARD_TYPE}
    assert (7 >> 2) & 0x3 != IO_MODULE_BOARD_TYPE and (12 >> 2) & 0x3 != IO_MODULE_BOARD_TYPE
