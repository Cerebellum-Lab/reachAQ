import math
from dataclasses import dataclass

from typing import Optional, Tuple
from reachaq.core import make_camelize_representer, make_decamelize_constructor


@dataclass(init=False)
class HardwareConfiguration:
    pellet_identifier: str = ""
    can_enabled: bool = True
    """Enable CAN bus hardware connection attempts."""

    pellet_controller_enabled: bool = True
    """Enable the physical pellet delivery controller on the CAN bus."""

    nidaq_enabled: bool = False
    """Enable NI-DAQ hardware for this rig."""

    rfid_reader_enabled: bool = False
    """Enable the USB RFID reader for this rig."""

    rfid_device: str = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG01OZ68-if00-port0"
    """Stable serial-device path for the USB RFID reader."""

    min_ack_timeout: Optional[float] = None  # min device-ack-timeout
    """CAN uuid ACK timeout, if not set here then default code value of 3s is used."""

    board_status_timeout: Optional[float] = None
    """If any of the boards sub-device misses its status message for more than this delay -> system fault.
    If not set here then default code value of 15s is used.
    """

    rehome_after_can_failure: bool = True
    """When the CAN connection is lost during a move, the app stops the stage and reconnects by
    itself. True: it then also homes the stage, so the stage moves with nobody asking for it.
    False: the stage stays stopped until the operator's Refresh Hardware. Pellet 2.4.0 only;
    an operator's STOP, and any other stop, always holds.
    """

    io_module_enabled: bool = False
    """Read the IO modules (board type 2) on the CAN bus, and require one for Record. SocketCAN only."""

    io_module_power_max_on_seconds: float = 10.0
    """The longest one command may leave an IO module's power output on."""

    io_module_analog_divider_ratio: float = 1.0
    """What the board's divider leaves of an analog input's volts: 1.0 on the NUCLEO, 0.5952 on the PCB."""

    io_module_analog_modes: Tuple[str, ...] = ()
    """Each analog input's mode, "volts" or "fsr"; empty means all "volts". The switches cannot be read
    over CAN, so this is the only record of them, and nothing can check it.
    """

    def __init__(
        self,
        pellet_identifier: str = "",
        can_enabled: bool = True,
        pellet_controller_enabled: bool = True,
        nidaq_enabled: bool = False,
        rfid_reader_enabled: bool = False,
        rfid_device: str = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG01OZ68-if00-port0",
        min_ack_timeout: Optional[float] = None,
        board_status_timeout: Optional[float] = None,
        rehome_after_can_failure: bool = True,
        io_module_enabled: bool = False,
        io_module_power_max_on_seconds: float = 10.0,
        io_module_analog_divider_ratio: float = 1.0,
        io_module_analog_modes: Tuple[str, ...] = (),
    ):
        # Real booleans only: a quoted "false" is a non-empty string, and so true.
        for name, value in (("can_enabled", can_enabled),
                            ("pellet_controller_enabled", pellet_controller_enabled),
                            ("nidaq_enabled", nidaq_enabled),
                            ("rfid_reader_enabled", rfid_reader_enabled),
                            ("rehome_after_can_failure", rehome_after_can_failure),
                            ("io_module_enabled", io_module_enabled)):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false, not {value!r}")
        self.pellet_identifier = pellet_identifier
        self.can_enabled = can_enabled
        self.pellet_controller_enabled = pellet_controller_enabled
        self.nidaq_enabled = nidaq_enabled
        self.rfid_reader_enabled = rfid_reader_enabled
        self.rfid_device = str(rfid_device).strip()
        self.min_ack_timeout = min_ack_timeout
        self.board_status_timeout = board_status_timeout
        self.rehome_after_can_failure = bool(rehome_after_can_failure)
        self.io_module_enabled = io_module_enabled
        self.io_module_power_max_on_seconds = io_module_power_max_on_seconds
        self.io_module_analog_divider_ratio = io_module_analog_divider_ratio
        self.io_module_analog_modes = tuple(io_module_analog_modes)
        # Written so that NaN, which compares False with everything, fails them. An infinite time is no cap.
        if not (math.isfinite(io_module_power_max_on_seconds) and io_module_power_max_on_seconds > 0):
            raise ValueError(
                f"io_module_power_max_on_seconds must be finite and above 0, not {io_module_power_max_on_seconds}")
        if not (math.isfinite(io_module_analog_divider_ratio) and io_module_analog_divider_ratio > 0):
            raise ValueError(
                f"io_module_analog_divider_ratio must be finite and above 0, not {io_module_analog_divider_ratio}")
        for mode in self.io_module_analog_modes:
            if mode not in ("volts", "fsr"):
                raise ValueError(f"io_module_analog_modes takes volts or fsr, not {mode!r}")


# Written only when they differ from their default, which is when a file needs them. An older build of
# this version raises TypeError on keys it does not know, so a rig that never used the IO module is
# not left with a configuration that build refuses.
hardware_configuration_representer = make_camelize_representer(
    "!HardwareConfiguration",
    omit_when_default=(
        "rehome_after_can_failure",
        "io_module_enabled",
        "io_module_power_max_on_seconds",
        "io_module_analog_divider_ratio",
        "io_module_analog_modes",
    ),
)
