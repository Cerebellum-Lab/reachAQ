"""Wire facts of the IO module: firmware errno, refusals, analog flags, channel names.

No state and no I/O. The translator, the control path and the monitors read their facts
from here so that they cannot disagree about what a number on the wire means.

The facts come from the IO module firmware (README and ``gpio.c`` at reachAQ-hardware
0b366a7).
"""

from __future__ import annotations

import dataclasses
import enum
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Tuple

#: Seconds between the HEARTBEAT frames the kernel sends while a lease is held. The firmware
#: wants 1 Hz or faster.
HEARTBEAT_PERIOD_S = 0.5
#: How long the kernel keeps sending after the last renewal. The firmware itself switches
#: every power output off 2 s after the last HEARTBEAT it saw.
HEARTBEAT_LEASE_S = 3.0
#: How often the supervisor renews the lease.
HEARTBEAT_RENEW_S = 1.0
#: The address of a frame for every board. A HEARTBEAT to it would keep every module's outputs alive.
BROADCAST_ADDRESS = 0x1F

#: Board type, bits 2-3 of the 5-bit CAN address, of the IO modules (addresses 8-11). The
#: pellet is 0.
IO_MODULE_BOARD_TYPE = 2
#: Every address an IO module can have.
IO_MODULE_ADDRESSES = range(8, 12)
#: The IO module that is also the timekeeper.
TIMEKEEPER_ADDRESS = 8

#: The range of a ``GPIO_PULSE``'s ``duration_us`` (README, TTL outputs). The board refuses one
#: outside it with ``-EINVAL``; the host refuses it first.
TTL_PULSE_MIN_US = 100
TTL_PULSE_MAX_US = 5_000_000

#: The range of a ``PWM_SET``'s ``duty_permyriad`` and of a non-zero ``period_us`` (README, Power
#: outputs). The board refuses one outside it with ``-EINVAL``; the host refuses it first.
PWM_DUTY_MAX_PERMYRIAD = 10_000
PWM_PERIOD_MIN_US = 10
PWM_PERIOD_MAX_US = 6553


def check_lease_timing(period_s: float, lease_s: float) -> None:
    """Refuse a lease that would not run out as it should. python-can takes a falsy duration as "for
    ever", and a kernel task that never ends is the one thing the lease exists to rule out."""
    if not period_s or not lease_s or not 0 < period_s <= lease_s:
        raise ValueError(f"a heartbeat lease needs 0 < period <= lease, not period {period_s} s and lease {lease_s} s")


#: The firmware's errno numbers, from picolibc (Zephyr's libc), whose ``sys/errno.h`` follows
#: newlib. They are not Linux's: ``ETIMEDOUT`` is 116 here and 110 on Linux. Never take one
#: from Python's ``errno`` module. Each value was read from that header in Zephyr SDK 0.16.8
#: (``arm-zephyr-eabi/picolibc/include/sys/errno.h``). An ACK carries the negative of the
#: number.
ZEPHYR_ERRNO: Mapping[str, int] = MappingProxyType({
    "EPERM": 1,
    "ENOENT": 2,
    "EIO": 5,
    "EBUSY": 16,
    "ENODEV": 19,
    "EINVAL": 22,
    "ETIME": 62,
    "ETIMEDOUT": 116,
    "ENOTSUP": 134,
})


class IoRefusal(str, enum.Enum):
    """Why a command did not take effect. The value is the name the status text and the
    recording use. The first ten are what the board says, the last four are the host
    declining before it asks."""

    NO_HEARTBEAT = "no_heartbeat"
    ESTOP = "estop"
    OUT_OF_RANGE = "out_of_range"
    BOARD_FAULT = "board_fault"
    BUSY = "busy"
    PWM_DRIVER = "pwm_driver"
    NOT_PULSE_CAPABLE = "not_pulse_capable"
    UNKNOWN_CHANNEL = "unknown_channel"
    NOT_READY = "not_ready"
    OTHER = "other"
    # Host side.
    NOT_QUALIFIED = "not_qualified"
    ESTOP_LATCHED = "estop_latched"
    OUTPUTS_ON = "outputs_on"
    NO_ECHO = "no_echo"


#: ``PWM_SET`` results (README, Power outputs). Any other negative is the PWM driver refusing
#: a write after the checks passed.
_PWM_REFUSALS: Mapping[int, IoRefusal] = MappingProxyType({
    ZEPHYR_ERRNO["ETIMEDOUT"]: IoRefusal.NO_HEARTBEAT,
    ZEPHYR_ERRNO["EPERM"]: IoRefusal.ESTOP,
    ZEPHYR_ERRNO["EINVAL"]: IoRefusal.OUT_OF_RANGE,
    ZEPHYR_ERRNO["EIO"]: IoRefusal.BOARD_FAULT,
})

#: ``GPIO_WRITE`` and ``GPIO_PULSE`` results (README, TTL outputs, and ``gpio.c``). Any other
#: negative is ``OTHER``.
_GPIO_REFUSALS: Mapping[int, IoRefusal] = MappingProxyType({
    ZEPHYR_ERRNO["EBUSY"]: IoRefusal.BUSY,
    ZEPHYR_ERRNO["EINVAL"]: IoRefusal.OUT_OF_RANGE,
    ZEPHYR_ERRNO["EPERM"]: IoRefusal.NOT_PULSE_CAPABLE,
    ZEPHYR_ERRNO["ENOENT"]: IoRefusal.UNKNOWN_CHANNEL,
    ZEPHYR_ERRNO["ENODEV"]: IoRefusal.NOT_READY,
    ZEPHYR_ERRNO["ENOTSUP"]: IoRefusal.NOT_READY,
})


def pwm_refusal(error: int) -> Optional[IoRefusal]:
    """The refusal in a ``PWM_SET`` ACK's error, or None when the board accepted it (0)."""
    error = int(error)
    if error >= 0:
        return None
    return _PWM_REFUSALS.get(-error, IoRefusal.PWM_DRIVER)


def gpio_refusal(error: int) -> Optional[IoRefusal]:
    """The refusal in a ``GPIO_WRITE`` or ``GPIO_PULSE`` ACK's error, or None when accepted."""
    error = int(error)
    if error >= 0:
        return None
    return _GPIO_REFUSALS.get(-error, IoRefusal.OTHER)


#: Why the analog stream stopped itself (README, Analog inputs, Failures), by the reason in
#: bits 4-7 of ``flags``.
_ANALOG_STOP_REASONS: Mapping[int, str] = MappingProxyType({
    0: "unspecified",
    1: "adc_overrun",
    2: "dma_error",
    3: "dma_position_unreadable",
    4: "dma_position_out_of_range",
    5: "trigger_count_disagreement",
})


@dataclasses.dataclass(frozen=True)
class AnalogFlags:
    stopped: bool
    reason_code: int
    reason: str


def decode_analog_flags(flags: int) -> AnalogFlags:
    """Read the ``flags`` of an ``ANALOG_BLOCK``.

    Bit 0 is ``STREAM_STOPPED``. Bits 4-7 are the reason, valid only when bit 0 is set, so
    they are ignored otherwise. Bits 1-3 are reserved and ignored. A sample block has flags 0.
    """
    flags = int(flags)
    if not flags & 0x01:
        return AnalogFlags(False, 0, "")
    code = (flags >> 4) & 0x0F
    return AnalogFlags(True, code, _ANALOG_STOP_REASONS.get(code, f"unknown_{code}"))


def _lookup(table: Tuple[Tuple[str, int], ...], name: str, kind: str) -> int:
    for entry_name, number in table:
        if entry_name == name:
            return number
    raise ValueError(f"unknown {kind} {name!r}; choose from {', '.join(n for n, _ in table)}")


@dataclasses.dataclass(frozen=True)
class IoChannelMap:
    """The names an operator sees for a board's connectors, and the numbers they stand for.

    ``di`` and ``ttl`` pair a name with its GPIO index (the bit in a ``GPIO_READ`` state and
    the index in ``GPIO_WRITE`` and ``GPIO_PULSE``), ``power`` pairs a name with its
    ``PWM_SET`` channel, and ``analog_names`` lists the names in sample position order.
    """

    name: str
    di: Tuple[Tuple[str, int], ...]
    ttl: Tuple[Tuple[str, int], ...]
    power: Tuple[Tuple[str, int], ...]
    analog_names: Tuple[str, ...]

    def ttl_index(self, name: str) -> int:
        return _lookup(self.ttl, name, "TTL output")

    def power_channel(self, name: str) -> int:
        return _lookup(self.power, name, "power output")

    def di_levels(self, state: int) -> Dict[str, bool]:
        """Every digital input's level in a ``GPIO_READ`` state. Other bits are not inputs."""
        return {name: bool((state >> index) & 1) for name, index in self.di}

    def channel_of_index(self, gpio_idx: int) -> Optional[str]:
        """The name of a digital input or TTL output by GPIO index, or None for any other."""
        for name, index in self.di + self.ttl:
            if index == gpio_idx:
                return name
        return None

    def as_record(self) -> dict:
        """The map as plain data for the session record."""
        return {
            "name": self.name,
            "di": dict(self.di),
            "ttl": dict(self.ttl),
            "power": dict(self.power),
            "analog": {name: position for position, name in enumerate(self.analog_names)},
        }


#: The NUCLEO-G474RE build of the IO module (README, GPIO index map). The names are by
#: position only: ``DI1`` is the first digital input, GPIO index 2, which the firmware calls
#: ``DI0``, and the pad with ``DI1`` on the silkscreen is not H1's ``DI0`` pad. H1b fixes
#: the PCB map; a PCB gets its own map.
NUCLEO_H1_CHANNEL_MAP = IoChannelMap(
    name="nucleo-h1",
    di=tuple((f"DI{n}", n + 1) for n in range(1, 13)),  # GPIO indexes 2-13
    ttl=tuple((f"TTL{n}", n + 13) for n in range(1, 9)),  # GPIO indexes 14-21
    power=tuple((f"PWR{n}", n - 1) for n in range(1, 5)),  # PWM_SET channels 0-3
    analog_names=tuple(f"AI{n}" for n in range(1, 9)),  # sample positions 0-7
)
