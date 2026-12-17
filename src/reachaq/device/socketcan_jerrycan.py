from __future__ import annotations

import dataclasses
import enum
import errno
import logging
import socket
import struct
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

from .can_transport import CanTransportConfiguration, CanTransportKind
from .io_module_protocol import check_lease_timing


JERRYCAN_ACTUAL_PAYLOAD_SIZE = 64
CAN_FD_MTU = 72
JERRYCAN_TIMING_TRAILER_TAG = 0xA7
JERRYCAN_TIMING_TRAILER_VERSION = 1
_TIMING_TRAILER = struct.Struct("<BBBBIIQ")

logger = logging.getLogger(__name__)


class CanTransportReadError(RuntimeError):
    """A classified failure raised by the physical CAN receive path."""

    def __init__(
        self,
        message: str,
        *,
        category: str,
        error_code: Optional[int] = None,
        diagnostics=None,
    ):
        super().__init__(message)
        self.category = category
        self.error_code = error_code
        self.diagnostics = dict(diagnostics or {})


def _exception_errno(exc: BaseException) -> Optional[int]:
    current: Optional[BaseException] = exc
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attribute in ("errno", "error_code"):
            value = getattr(current, attribute, None)
            if isinstance(value, int):
                return value
        current = current.__cause__ or current.__context__
    return None


def _classify_receive_error(exc: BaseException) -> Tuple[str, Optional[int]]:
    error_code = _exception_errno(exc)
    message = str(exc).lower()
    if error_code == errno.ENETDOWN:
        return "network_down", error_code
    if error_code in {errno.ENODEV, errno.ENXIO, errno.ENOTCONN}:
        return "device_removed", error_code
    if "bus-off" in message or "bus off" in message:
        return "bus_off", error_code
    if exc.__class__.__name__ == "CanOperationError":
        return "can_operation_error", error_code
    return "receive_error", error_code


# SocketCAN error frames, from linux/can/error.h: the error class is in the id
# and the details are in the payload.
_CAN_ERR_CRTL = 0x004
_CAN_ERR_BUSOFF = 0x040
_CAN_ERR_CNT = 0x200
_CAN_ERR_CRTL_OVERFLOW = 0x01 | 0x02  # RX and TX buffer overflow
_CAN_ERROR_CLASSES = (
    (0x001, "tx-timeout"), (0x002, "lost-arbitration"), (0x004, "controller"),
    (0x008, "protocol"), (0x010, "transceiver"), (0x020, "no-ack"),
    (0x040, "bus-off"), (0x080, "bus-error"), (0x100, "restarted"), (0x200, "counters"),
)
_CAN_CONTROLLER_STATES = (
    (0x01, "rx-overflow"), (0x02, "tx-overflow"), (0x04, "rx-warning"),
    (0x08, "tx-warning"), (0x10, "rx-passive"), (0x20, "tx-passive"),
    (0x40, "back-to-active"),
)
#: How often one kind of error notice may be logged. A controller with bus-error
#: reporting on can emit thousands a second under an electrical fault.
_ERROR_NOTICE_LOG_PERIOD_S = 1.0


def _classify_error_frame(arbitration_id: int, data: bytes) -> Tuple[Optional[str], str]:
    """Whether an error frame means frames were lost, and what it says.

    Returns a failure category for bus-off and for controller buffer overflow,
    the two cases where the host has lost frames or the controller has left the
    bus. Every other error frame is a notice: the controller moving between
    error-active, warning and passive as its error counters rise and fall.
    Those follow any stretch of unacknowledged transmission, such as a board
    reboot, and do not mean anything was lost - so they return None.
    """
    parts = [name for bit, name in _CAN_ERROR_CLASSES if arbitration_id & bit]
    if not parts:
        parts = [f"class {arbitration_id:#x}"]
    controller = data[1] if arbitration_id & _CAN_ERR_CRTL and len(data) > 1 else 0
    if arbitration_id & _CAN_ERR_CRTL:
        states = [name for bit, name in _CAN_CONTROLLER_STATES if controller & bit]
        parts.append("controller " + ("/".join(states) or "unspecified"))
    if arbitration_id & _CAN_ERR_CNT and len(data) > 7:
        parts.append(f"tx errors {data[6]}, rx errors {data[7]}")
    description = ", ".join(parts)
    if arbitration_id & _CAN_ERR_BUSOFF:
        return "bus_off", description
    if controller & _CAN_ERR_CRTL_OVERFLOW:
        return "overflow", description
    return None, description


class JerryCANCmdType(enum.IntEnum):
    ESTOP = 0x00
    HEARTBEAT = 0x3F
    STATUS = 0x01
    STEPPER_MOVE = 0x02
    SERVO_MOVE = 0x03
    STEPPER_HOME = 0x04
    CFG_WRITE = 0x05
    CFG_READ = 0x06
    CFG_RESPONSE = 0x07
    PRESSURE_READ = 0x08
    TEMP_HUM_READ = 0x09
    GPIO_READ = 0x0A
    GPIO_WRITE = 0x0B
    TONE = 0x0C
    ANALOG_OUT = 0x0D
    RESERVED_0E = 0x0E
    DOOR_SENSOR = 0x0F
    AUDIO_MAGNITUDE_DATA_BEGIN = 0x10
    AUDIO_MAGNITUDE_DATA_CONT = 0x11
    AUDIO_MAGNITUDE_DATA_END = 0x12
    RGB_LED = 0x13
    RESERVED_14 = 0x14
    STEPPER_STATUS = 0x16
    SERVO_STATUS = 0x17
    BOOTLOADER_COMMAND = 0x18
    BOOTLOADER_RESPONSE = 0x19
    BOOTLOADER_DATA = 0x1A
    DELAY = 0x1B
    FIXED_XYZ = 0x1C
    SERVO_ATTACH = 0x1D
    SERVO_DETACH = 0x1E
    TIME_SYNC_REQUEST = 0x1F
    TIME_SYNC_RESPONSE = 0x20
    GPIO_PULSE = 0x21
    GPIO_PULSE_STATUS = 0x22
    CAPABILITIES_REQUEST = 0x23
    CAPABILITIES_RESPONSE = 0x24
    SYNC_CLAP = 0x25
    SYNC_CLAP_OBSERVED = 0x26
    SYNC_BARCODE = 0x27
    ANALOG_BLOCK = 0x28
    PWM_SET = 0x29
    # 0x2A and 0x2B are reserved for the stepper home report (pellet z-homing).
    STEPPER_STOP = 0x2C  # pellet 2.4.0, capability bit 9
    STEPPER_FAULT = 0x2D  # pellet 2.4.0, capability bit 9
    ACKNOWLEDGE = 0x30


class AbsOrRel(enum.IntEnum):
    ABSOLUTE = 0
    RELATIVE = 1


class JerryCANBootloaderCmd:
    class SubCommand(enum.IntEnum):
        VERSION = 0
        START = 1
        END = 2
        REBOOT = 3
        FINALIZE = 4
        ACK = 5
        NACK = 6
        # Pellet 2.4.0's boot chain report; older firmware NACKs the request.
        BOOT_CHAIN = 7


@dataclasses.dataclass
class _EmptyCommand:
    rsvd: int = 0


@dataclasses.dataclass
class StepperMoveCommand:
    motor_id: int = 0
    save: bool = False
    abs_or_rel: AbsOrRel = AbsOrRel.ABSOLUTE
    position: float = 0.0
    max_velocity: float = 0.0
    max_acceleration: float = 0.0


ServoMoveCommand = StepperMoveCommand


@dataclasses.dataclass
class StepperHomeCommand:
    motor_id: int = 0


@dataclasses.dataclass
class ServoAttachCommand:
    motor_id: int = 0


ServoDetachCommand = ServoAttachCommand


@dataclasses.dataclass
class ServoCfg:
    motor_id: int = 0
    error: int = 0
    min_position: float = 0.0
    max_position: float = 0.0
    min_pwm_duration_us: float = 0.0
    max_pwm_duration_us: float = 0.0
    motor_max_velocity: float = 0.0
    motor_max_acceleration: float = 0.0


@dataclasses.dataclass
class StepperCfg:
    motor_id: int = 0
    error: int = 0
    flip_limit_orientation: bool = False
    microsteps: int = 0
    steps_per_revolution: float = 0.0
    motor_max_velocity: float = 0.0
    motor_max_acceleration: float = 0.0
    homing_velocity: float = 0.0


class JerryCANCfgMsg:
    class Type(enum.IntEnum):
        STEPPER = 0
        SERVO = 1

    ServoCfg = ServoCfg
    StepperCfg = StepperCfg

    def __init__(self):
        self.type = self.Type.STEPPER
        self.servo = ServoCfg()
        self.stepper = StepperCfg()


@dataclasses.dataclass
class PressureRead:
    instance: int = 0
    pressure: int = 0


@dataclasses.dataclass
class TempHumRead:
    instance: int = 0
    temperature: int = 0
    humidity: int = 0


@dataclasses.dataclass
class GPIORead:
    instance: int = 0
    state: int = 0


@dataclasses.dataclass
class GPIOWrite:
    instance: int = 0
    gpio_idx: int = 0
    state: bool = False


@dataclasses.dataclass
class Tone:
    instance: int = 0
    frequency_hz: int = 0
    duration_ms: int = 0


@dataclasses.dataclass
class AnalogOut:
    instance: int = 0
    value_mv: int = 0


@dataclasses.dataclass
class Doors:
    door1: int = 0
    door2: int = 0
    door3: int = 0
    ext_button: int = 0


@dataclasses.dataclass
class RGBLED:
    red: int = 0
    green: int = 0
    blue: int = 0


@dataclasses.dataclass
class AudioDataCmd:
    stream_id: int = 0


@dataclasses.dataclass
class AudioData:
    magnitudes: List[float] = dataclasses.field(default_factory=lambda: [0.0] * 16)


@dataclasses.dataclass
class StepperStatus:
    motor_id: int = 0
    status: int = 0
    homing_status: int = 0
    limit_switch: int = 0
    position: float = 0.0
    send_position: float = 0.0


@dataclasses.dataclass
class ServoStatus:
    motor_id: int = 0
    status: int = 0
    position: float = 0.0


@dataclasses.dataclass
class BootloaderCommand:
    type: JerryCANBootloaderCmd.SubCommand = JerryCANBootloaderCmd.SubCommand.VERSION


@dataclasses.dataclass
class BootloaderVersion:
    running_version_major: int = 0
    running_version_minor: int = 0
    running_version_patch: int = 0
    slot1_version_major: int = 0
    slot1_version_minor: int = 0
    slot1_version_patch: int = 0


@dataclasses.dataclass
class BootloaderStatus:
    active: int = 0
    bytes_written: int = 0


#: jerrycan_cmd_bootloader_boot_chain_t.flags (reachAQ-hardware jerrycan_types.h)
BOOT_CHAIN_STAGE0 = 1 << 0  # page 0 holds a reachAQ stage 0
BOOT_CHAIN_MCUBOOT_VALID = 1 << 1  # the boot descriptor is valid for the MCUboot bytes
BOOT_CHAIN_HEADER_OK = 1 << 2  # the running (slot 0) image header was read
BOOT_CHAIN_READ_ERROR = 1 << 7  # a boot-region read failed: the other flags are incomplete


@dataclasses.dataclass
class BootloaderBootChain:
    """BOOT_CHAIN's 10 bytes. desc_sequence and the prefix are 0 without MCUBOOT_VALID,
    running_build_num is valid only with HEADER_OK."""
    flags: int = 0
    desc_sequence: int = 0
    mcuboot_sha256_prefix: bytes = bytes(4)
    running_build_num: int = 0


@dataclasses.dataclass
class BootloaderResponse:
    #: A SubCommand, or the bare number of a subcommand this host does not know.
    type: Union[JerryCANBootloaderCmd.SubCommand, int] = JerryCANBootloaderCmd.SubCommand.VERSION
    version: BootloaderVersion = dataclasses.field(default_factory=BootloaderVersion)
    status: BootloaderStatus = dataclasses.field(default_factory=BootloaderStatus)
    boot_chain: BootloaderBootChain = dataclasses.field(default_factory=BootloaderBootChain)


@dataclasses.dataclass
class BootloaderData:
    data: bytes = bytes(JERRYCAN_ACTUAL_PAYLOAD_SIZE)


@dataclasses.dataclass
class DelayCommand:
    delay: int = 0


@dataclasses.dataclass
class FixedXyzCommand:
    rsvd: int = 0


@dataclasses.dataclass
class StepperStopCommand:
    motor_mask: int = 0  # bit n is stepper n; 0 is every stepper


#: jerrycan_cmd_stepper_fault_t.reason
STEPPER_FAULT_WATCHDOG = 1
STEPPER_FAULT_LIMIT = 2
STEPPER_FAULT_SWITCH_AT_START = 3
STEPPER_FAULT_DMA = 4
STEPPER_FAULT_DRIVER_NOT_IDLE = 5
STEPPER_FAULT_NEEDS_HOME = 6
#: jerrycan_cmd_stepper_fault_t.flags
STEPPER_FAULT_FLAG_HOMING = 1 << 0
STEPPER_FAULT_FLAG_TOWARD_SWITCH = 1 << 1


@dataclasses.dataclass
class StepperFaultReport:
    """STEPPER_FAULT's 20 bytes, sent by the board with the faulted command's uuid."""
    motor_id: int = 0
    reason: int = 0
    flags: int = 0
    rsvd: int = 0
    pulses_issued: int = 0
    pulses_planned: int = 0
    believed_position: float = 0.0  # turns, before any re-zero
    pulses_per_turn: float = 0.0


@dataclasses.dataclass
class Acknowledge:
    error: int = 0


class JerryCANTimestampKind(enum.IntEnum):
    TX_QUEUE = 0
    OBSERVED = 1
    COMMAND_RECEIVED = 2
    PHYSICAL_START = 3
    COMPLETED = 4
    SAMPLED = 5


@dataclasses.dataclass
class JerryCANTiming:
    version: int = 0
    kind: JerryCANTimestampKind = JerryCANTimestampKind.TX_QUEUE
    flags: int = 0
    boot_id: int = 0
    sequence: int = 0
    board_time_us: int = 0


@dataclasses.dataclass
class TimeSyncRequest:
    request_id: int = 0
    host_send_perf_ns: int = 0


@dataclasses.dataclass
class TimeSyncResponse:
    request_id: int = 0
    request_receive_time_us: int = 0
    response_queue_time_us: int = 0


@dataclasses.dataclass
class CapabilitiesResponse:
    wire_schema_version: int = 0
    capabilities: int = 0
    boot_id: int = 0


@dataclasses.dataclass
class GPIOPulse:
    instance: int = 0
    gpio_idx: int = 0
    duration_us: int = 0


@dataclasses.dataclass
class GPIOPulseStatus(GPIOPulse):
    phase: int = 0
    error: int = 0


@dataclasses.dataclass
class SyncClap:
    tick: int = 0


@dataclasses.dataclass
class SyncClapObserved:
    tick: int = 0
    clapper_node: int = 0


@dataclasses.dataclass
class SyncBarcode:
    tick: int = 0


#: Sample slots in one ANALOG_BLOCK frame; channel_count * scan_count may not exceed it.
ANALOG_BLOCK_SAMPLE_SLOTS = 16


@dataclasses.dataclass
class AnalogBlock:
    instance: int = 0
    channel_count: int = 0
    scan_count: int = 0
    flags: int = 0
    scan_period_us: int = 0
    #: Raw ADC counts, scan-major: scan 0 channels 0..n-1, then scan 1, ...
    samples: Tuple[int, ...] = ()


@dataclasses.dataclass
class PwmSet:
    channel: int = 0
    duty_permyriad: int = 0
    #: 0 keeps the current period; non-zero applies to every channel on the timer.
    period_us: int = 0


class JerryCANMsg:
    def __init__(self):
        self.type = JerryCANCmdType.HEARTBEAT
        self.dst_id = 0
        self.timestamp_ns = 0
        self.index = 0
        self.wire_length = 0
        self.board_timing_valid = False
        self.timing = JerryCANTiming()
        self.uuid = 0
        self.estop = _EmptyCommand()
        self.status = _EmptyCommand()
        self.heartbeat = _EmptyCommand()
        self.stepper_move = StepperMoveCommand()
        self.servo_move = ServoMoveCommand()
        self.stepper_home = StepperHomeCommand()
        self.servo_attach = ServoAttachCommand()
        self.servo_detach = ServoDetachCommand()
        self.cfg_response = JerryCANCfgMsg()
        self.cfg_read = JerryCANCfgMsg()
        self.cfg_write = JerryCANCfgMsg()
        self.stepper_status = StepperStatus()
        self.servo_status = ServoStatus()
        self.pressure_read = PressureRead()
        self.temp_hum_read = TempHumRead()
        self.gpio_read = GPIORead()
        self.gpio_write = GPIOWrite()
        self.tone = Tone()
        self.analog_out = AnalogOut()
        self.rgb_led = RGBLED()
        self.doors = Doors()
        self.audio_data_cmd = AudioDataCmd()
        self.audio_data = AudioData()
        self.bootloader_command = BootloaderCommand()
        self.bootloader_response = BootloaderResponse()
        self.bootloader_data = BootloaderData()
        self.delay = DelayCommand()
        self.fixed_xyz = FixedXyzCommand()
        self.stepper_stop = StepperStopCommand()
        self.stepper_fault = StepperFaultReport()
        self.ack = Acknowledge()
        self.time_sync_request = TimeSyncRequest()
        self.time_sync_response = TimeSyncResponse()
        self.capabilities_response = CapabilitiesResponse()
        self.gpio_pulse = GPIOPulse()
        self.gpio_pulse_status = GPIOPulseStatus()
        self.sync_clap = SyncClap()
        self.sync_clap_observed = SyncClapObserved()
        self.sync_barcode = SyncBarcode()
        self.analog_block = AnalogBlock()
        self.pwm_set = PwmSet()


_PAYLOAD_SIZES = {
    JerryCANCmdType.ESTOP: 1,
    JerryCANCmdType.HEARTBEAT: 1,
    JerryCANCmdType.STATUS: 8,
    JerryCANCmdType.STEPPER_MOVE: 13,
    JerryCANCmdType.SERVO_MOVE: 13,
    JerryCANCmdType.SERVO_ATTACH: 1,
    JerryCANCmdType.SERVO_DETACH: 1,
    JerryCANCmdType.STEPPER_HOME: 1,
    JerryCANCmdType.CFG_WRITE: 28,
    JerryCANCmdType.CFG_RESPONSE: 28,
    JerryCANCmdType.CFG_READ: 28,
    JerryCANCmdType.STEPPER_STATUS: 12,
    JerryCANCmdType.SERVO_STATUS: 6,
    JerryCANCmdType.PRESSURE_READ: 5,
    JerryCANCmdType.TEMP_HUM_READ: 5,
    JerryCANCmdType.GPIO_READ: 5,
    JerryCANCmdType.GPIO_WRITE: 4,
    JerryCANCmdType.TONE: 5,
    JerryCANCmdType.ANALOG_OUT: 3,
    JerryCANCmdType.RESERVED_0E: 5,
    JerryCANCmdType.AUDIO_MAGNITUDE_DATA_BEGIN: 4,
    JerryCANCmdType.AUDIO_MAGNITUDE_DATA_CONT: 64,
    JerryCANCmdType.AUDIO_MAGNITUDE_DATA_END: 4,
    JerryCANCmdType.RESERVED_14: 1,
    JerryCANCmdType.RGB_LED: 3,
    JerryCANCmdType.DOOR_SENSOR: 1,
    JerryCANCmdType.BOOTLOADER_COMMAND: 1,
    JerryCANCmdType.BOOTLOADER_RESPONSE: 7,
    JerryCANCmdType.BOOTLOADER_DATA: 64,
    JerryCANCmdType.DELAY: 2,
    JerryCANCmdType.FIXED_XYZ: 1,
    JerryCANCmdType.TIME_SYNC_REQUEST: 12,
    JerryCANCmdType.TIME_SYNC_RESPONSE: 20,
    JerryCANCmdType.GPIO_PULSE: 7,
    JerryCANCmdType.GPIO_PULSE_STATUS: 12,
    JerryCANCmdType.CAPABILITIES_REQUEST: 1,
    JerryCANCmdType.CAPABILITIES_RESPONSE: 9,
    JerryCANCmdType.SYNC_CLAP: 4,
    JerryCANCmdType.SYNC_CLAP_OBSERVED: 5,
    JerryCANCmdType.SYNC_BARCODE: 4,
    JerryCANCmdType.ANALOG_BLOCK: 38,
    JerryCANCmdType.PWM_SET: 7,
    JerryCANCmdType.STEPPER_STOP: 1,
    JerryCANCmdType.STEPPER_FAULT: 20,
    JerryCANCmdType.ACKNOWLEDGE: 4,
}

#: BOOT_CHAIN's BOOTLOADER_RESPONSE fills the whole 11-byte struct, so its uuid sits at
#: offset 11; every other subcommand keeps the legacy 7 bytes (jerrycan_types.h,
#: jerrycan_bootloader_response_wire_size).
_BOOTLOADER_RESPONSE_BOOT_CHAIN_SIZE = 11


def _payload_size(message_type: JerryCANCmdType) -> int:
    return _PAYLOAD_SIZES.get(JerryCANCmdType(message_type), 0)


def _frame_payload_size(message_type: JerryCANCmdType, data: bytes) -> int:
    """The payload length of a received frame: per subcommand for BOOTLOADER_RESPONSE."""
    if (JerryCANCmdType(message_type) == JerryCANCmdType.BOOTLOADER_RESPONSE and data
            and data[0] == JerryCANBootloaderCmd.SubCommand.BOOT_CHAIN):
        return _BOOTLOADER_RESPONSE_BOOT_CHAIN_SIZE
    return _payload_size(message_type)


def encode_can_id(message_type: JerryCANCmdType, dst_id: int) -> int:
    return ((int(message_type) & 0x3F) << 5) | (dst_id & 0x1F)


#: Board type (bits 2-3 of the 5-bit address) of the pellet device; see
#: can_interface._is_pellet_by_addr.
_PELLET_BOARD_TYPE = 0


def _board_type_of_arbitration_id(arbitration_id: int) -> int:
    return (arbitration_id >> 2) & 0x3


def _jerrycan_filters():
    """Kernel-friendly filters for standard JerryCAN command identifiers."""
    return [
        {
            "can_id": int(message_type) << 5,
            "can_mask": 0x7E0,
            "extended": False,
        }
        for message_type in JerryCANCmdType
    ]


def _socketcan_mtu(channel: str) -> Optional[int]:
    try:
        return int(Path("/sys/class/net", channel, "mtu").read_text().strip())
    except (OSError, ValueError):
        return None


def _pack_stepper_move(command: StepperMoveCommand) -> bytes:
    flags = (command.motor_id & 0x03)
    flags |= (1 if command.save else 0) << 2
    flags |= (int(command.abs_or_rel) & 0x01) << 7
    return struct.pack(
        "<Bfff",
        flags,
        float(command.position),
        float(command.max_velocity),
        float(command.max_acceleration),
    )


def _pack_cfg(cfg: JerryCANCfgMsg) -> bytes:
    cfg_type = JerryCANCfgMsg.Type(cfg.type)
    if cfg_type == JerryCANCfgMsg.Type.SERVO:
        first = (cfg.servo.motor_id & 0x03) | ((cfg.servo.error & 0x01) << 2)
        return struct.pack(
            "<BBhffffff",
            int(cfg_type),
            first,
            0,
            float(cfg.servo.min_position),
            float(cfg.servo.max_position),
            float(cfg.servo.min_pwm_duration_us),
            float(cfg.servo.max_pwm_duration_us),
            float(cfg.servo.motor_max_velocity),
            float(cfg.servo.motor_max_acceleration),
        )
    first = (cfg.stepper.motor_id & 0x03) | ((cfg.stepper.error & 0x01) << 2)
    first |= (1 if cfg.stepper.flip_limit_orientation else 0) << 3
    content = struct.pack(
        "<BBHffff",
        int(cfg_type),
        first,
        int(cfg.stepper.microsteps),
        float(cfg.stepper.steps_per_revolution),
        float(cfg.stepper.motor_max_velocity),
        float(cfg.stepper.motor_max_acceleration),
        float(cfg.stepper.homing_velocity),
    )
    return content + bytes(28 - len(content))


def _pack_payload(message: JerryCANMsg) -> bytes:
    message_type = JerryCANCmdType(message.type)
    if message_type == JerryCANCmdType.ESTOP:
        return struct.pack("<B", int(message.estop.rsvd))
    if message_type == JerryCANCmdType.HEARTBEAT:
        return struct.pack("<B", int(message.heartbeat.rsvd))
    if message_type == JerryCANCmdType.STEPPER_MOVE:
        return _pack_stepper_move(message.stepper_move)
    if message_type == JerryCANCmdType.SERVO_MOVE:
        return _pack_stepper_move(message.servo_move)
    if message_type == JerryCANCmdType.SERVO_ATTACH:
        return struct.pack("<B", int(message.servo_attach.motor_id))
    if message_type == JerryCANCmdType.SERVO_DETACH:
        return struct.pack("<B", int(message.servo_detach.motor_id))
    if message_type == JerryCANCmdType.STEPPER_HOME:
        return struct.pack("<B", int(message.stepper_home.motor_id) & 0x7F)
    if message_type == JerryCANCmdType.CFG_WRITE:
        return _pack_cfg(message.cfg_write)
    if message_type == JerryCANCmdType.CFG_READ:
        return _pack_cfg(message.cfg_read)
    if message_type == JerryCANCmdType.GPIO_WRITE:
        return struct.pack(
            "<BHB",
            int(message.gpio_write.instance),
            int(message.gpio_write.gpio_idx),
            1 if message.gpio_write.state else 0,
        )
    if message_type == JerryCANCmdType.TONE:
        return struct.pack("<BHH", int(message.tone.instance), int(message.tone.frequency_hz),
                           int(message.tone.duration_ms))
    if message_type == JerryCANCmdType.ANALOG_OUT:
        return struct.pack("<BH", int(message.analog_out.instance), int(message.analog_out.value_mv))
    if message_type == JerryCANCmdType.RGB_LED:
        return struct.pack("<BBB", int(message.rgb_led.red), int(message.rgb_led.green),
                           int(message.rgb_led.blue))
    if message_type == JerryCANCmdType.BOOTLOADER_COMMAND:
        return struct.pack("<B", int(message.bootloader_command.type))
    if message_type == JerryCANCmdType.BOOTLOADER_DATA:
        return bytes(message.bootloader_data.data).ljust(JERRYCAN_ACTUAL_PAYLOAD_SIZE, b"\0")[:64]
    if message_type == JerryCANCmdType.DELAY:
        return struct.pack("<H", int(message.delay.delay))
    if message_type == JerryCANCmdType.FIXED_XYZ:
        return struct.pack("<B", int(message.fixed_xyz.rsvd))
    if message_type == JerryCANCmdType.STEPPER_STOP:
        return struct.pack("<B", int(message.stepper_stop.motor_mask) & 0xFF)
    if message_type == JerryCANCmdType.TIME_SYNC_REQUEST:
        return struct.pack(
            "<IQ", message.time_sync_request.request_id,
            message.time_sync_request.host_send_perf_ns,
        )
    if message_type == JerryCANCmdType.CAPABILITIES_REQUEST:
        return b"\0"
    if message_type == JerryCANCmdType.GPIO_PULSE:
        return struct.pack(
            "<BHI", message.gpio_pulse.instance, message.gpio_pulse.gpio_idx,
            message.gpio_pulse.duration_us,
        )
    if message_type == JerryCANCmdType.PWM_SET:
        return struct.pack(
            "<BHI", message.pwm_set.channel, message.pwm_set.duty_permyriad,
            message.pwm_set.period_us,
        )
    raise NotImplementedError(f"packing {message_type.name} is not implemented")


def encode_frame(message: JerryCANMsg, dst_id: int) -> Tuple[int, bytes]:
    message_type = JerryCANCmdType(message.type)
    payload = _pack_payload(message)
    payload_size = _payload_size(message_type)
    payload = payload[:payload_size]
    if payload_size < JERRYCAN_ACTUAL_PAYLOAD_SIZE:
        payload += struct.pack("<B", int(message.uuid) & 0xFF)
    return encode_can_id(message_type, dst_id), payload


def _unpack_cfg(data: bytes) -> JerryCANCfgMsg:
    cfg = JerryCANCfgMsg()
    cfg.type = JerryCANCfgMsg.Type(data[0])
    if cfg.type == JerryCANCfgMsg.Type.SERVO:
        first, _, min_pos, max_pos, min_pwm, max_pwm, max_vel, max_acc = struct.unpack("<Bhffffff", data[1:28])
        cfg.servo.motor_id = first & 0x03
        cfg.servo.error = (first >> 2) & 0x01
        cfg.servo.min_position = min_pos
        cfg.servo.max_position = max_pos
        cfg.servo.min_pwm_duration_us = min_pwm
        cfg.servo.max_pwm_duration_us = max_pwm
        cfg.servo.motor_max_velocity = max_vel
        cfg.servo.motor_max_acceleration = max_acc
    else:
        first, microsteps, steps_per_rev, max_vel, max_acc, homing_vel = struct.unpack("<BHffff", data[1:20])
        cfg.stepper.motor_id = first & 0x03
        cfg.stepper.error = (first >> 2) & 0x01
        cfg.stepper.flip_limit_orientation = bool((first >> 3) & 0x01)
        cfg.stepper.microsteps = microsteps
        cfg.stepper.steps_per_revolution = steps_per_rev
        cfg.stepper.motor_max_velocity = max_vel
        cfg.stepper.motor_max_acceleration = max_acc
        cfg.stepper.homing_velocity = homing_vel
    return cfg


def decode_frame(arbitration_id: int, data: bytes, *, timestamp_ns: Optional[int] = None,
                 index: Optional[int] = None) -> JerryCANMsg:
    message = JerryCANMsg()
    message.type = JerryCANCmdType((arbitration_id >> 5) & 0x3F)
    message.dst_id = arbitration_id & 0x1F
    message.timestamp_ns = time.time_ns() if timestamp_ns is None else timestamp_ns
    message.index = time.perf_counter_ns() if index is None else index
    message.wire_length = len(data)
    payload_size = _frame_payload_size(message.type, data)
    payload = bytes(data[:payload_size])
    if payload_size < JERRYCAN_ACTUAL_PAYLOAD_SIZE and len(data) > payload_size:
        message.uuid = data[payload_size]
        trailer_offset = payload_size + 1
        if len(data) >= trailer_offset + _TIMING_TRAILER.size:
            tag, version, kind, flags, boot_id, sequence, board_time_us = (
                _TIMING_TRAILER.unpack_from(data, trailer_offset)
            )
            if tag == JERRYCAN_TIMING_TRAILER_TAG and version == 1:
                message.board_timing_valid = True
                message.timing = JerryCANTiming(
                    version=version,
                    kind=JerryCANTimestampKind(kind),
                    flags=flags,
                    boot_id=boot_id,
                    sequence=sequence,
                    board_time_us=board_time_us,
                )
    _unpack_payload(message, payload)
    return message


def _unpack_payload(message: JerryCANMsg, payload: bytes) -> None:
    message_type = JerryCANCmdType(message.type)
    if message_type == JerryCANCmdType.BOOTLOADER_RESPONSE:
        try:
            response_type = JerryCANBootloaderCmd.SubCommand(payload[0])
        except ValueError:
            # A subcommand newer than this host: kept as its number and not parsed.
            # Raising here ended the reader, and with it the pellet connection.
            message.bootloader_response.type = int(payload[0])
            return
        message.bootloader_response.type = response_type
        if response_type == JerryCANBootloaderCmd.SubCommand.VERSION:
            fields = payload[1:7].ljust(6, b"\0")
            version = BootloaderVersion(*struct.unpack("<BBBBBB", fields))
            message.bootloader_response.version = version
        elif response_type == JerryCANBootloaderCmd.SubCommand.BOOT_CHAIN:
            fields = payload[1:_BOOTLOADER_RESPONSE_BOOT_CHAIN_SIZE].ljust(10, b"\0")
            flags, sequence, prefix, build = struct.unpack("<BI4sB", fields)
            message.bootloader_response.boot_chain = BootloaderBootChain(flags, sequence, prefix, build)
        else:
            fields = payload[1:6].ljust(5, b"\0")
            active, bytes_written = struct.unpack("<BI", fields)
            message.bootloader_response.status = BootloaderStatus(active, bytes_written)
    elif message_type == JerryCANCmdType.CFG_RESPONSE:
        message.cfg_response = _unpack_cfg(payload.ljust(28, b"\0"))
    elif message_type == JerryCANCmdType.GPIO_READ:
        message.gpio_read.instance, message.gpio_read.state = struct.unpack("<BI", payload)
    elif message_type == JerryCANCmdType.TONE:
        message.tone.instance, message.tone.frequency_hz, message.tone.duration_ms = struct.unpack("<BHH", payload)
    elif message_type == JerryCANCmdType.ANALOG_OUT:
        message.analog_out.instance, message.analog_out.value_mv = struct.unpack("<BH", payload)
    elif message_type == JerryCANCmdType.PRESSURE_READ:
        message.pressure_read.instance, message.pressure_read.pressure = struct.unpack("<BI", payload)
    elif message_type == JerryCANCmdType.RGB_LED:
        message.rgb_led.red, message.rgb_led.green, message.rgb_led.blue = struct.unpack("<BBB", payload)
    elif message_type == JerryCANCmdType.AUDIO_MAGNITUDE_DATA_BEGIN:
        message.audio_data_cmd.stream_id = struct.unpack("<I", payload)[0]
    elif message_type == JerryCANCmdType.AUDIO_MAGNITUDE_DATA_CONT:
        message.audio_data.magnitudes = list(struct.unpack("<16f", payload[:64]))
    elif message_type == JerryCANCmdType.AUDIO_MAGNITUDE_DATA_END:
        message.audio_data_cmd.stream_id = struct.unpack("<I", payload)[0]
    elif message_type == JerryCANCmdType.DOOR_SENSOR:
        state = payload[0]
        message.doors.door1 = state & 0x01
        message.doors.door2 = (state >> 1) & 0x01
        message.doors.door3 = (state >> 2) & 0x01
        message.doors.ext_button = (state >> 3) & 0x01
    elif message_type == JerryCANCmdType.SERVO_STATUS:
        message.servo_status.motor_id, message.servo_status.status, message.servo_status.position = struct.unpack(
            "<BBf", payload)
    elif message_type == JerryCANCmdType.STEPPER_STATUS:
        fields = struct.unpack("<BBBBff", payload)
        message.stepper_status = StepperStatus(*fields)
    elif message_type == JerryCANCmdType.TEMP_HUM_READ:
        fields = struct.unpack("<BHH", payload)
        message.temp_hum_read = TempHumRead(*fields)
    elif message_type == JerryCANCmdType.ACKNOWLEDGE:
        message.ack.error = struct.unpack("<i", payload)[0]
    elif message_type == JerryCANCmdType.STEPPER_FAULT:
        message.stepper_fault = StepperFaultReport(*struct.unpack("<BBBBiiff", payload))
    elif message_type == JerryCANCmdType.STEPPER_STOP:
        message.stepper_stop = StepperStopCommand(payload[0])
    elif message_type == JerryCANCmdType.TIME_SYNC_RESPONSE:
        message.time_sync_response = TimeSyncResponse(*struct.unpack("<IQQ", payload))
    elif message_type == JerryCANCmdType.CAPABILITIES_RESPONSE:
        message.capabilities_response = CapabilitiesResponse(*struct.unpack("<BII", payload))
    elif message_type == JerryCANCmdType.GPIO_PULSE_STATUS:
        message.gpio_pulse_status = GPIOPulseStatus(*struct.unpack("<BHIBi", payload))
    elif message_type == JerryCANCmdType.SYNC_CLAP:
        message.sync_clap = SyncClap(*struct.unpack("<I", payload))
    elif message_type == JerryCANCmdType.SYNC_CLAP_OBSERVED:
        message.sync_clap_observed = SyncClapObserved(*struct.unpack("<IB", payload))
    elif message_type == JerryCANCmdType.SYNC_BARCODE:
        message.sync_barcode = SyncBarcode(*struct.unpack("<I", payload))
    elif message_type == JerryCANCmdType.ANALOG_BLOCK:
        instance, channel_count, scan_count, flags, scan_period_us = struct.unpack_from("<BBBBH", payload)
        used = channel_count * scan_count
        if used > ANALOG_BLOCK_SAMPLE_SLOTS:
            raise ValueError(
                f"ANALOG_BLOCK claims {channel_count}x{scan_count} samples; "
                f"a frame holds {ANALOG_BLOCK_SAMPLE_SLOTS}"
            )
        samples = struct.unpack_from(f"<{ANALOG_BLOCK_SAMPLE_SLOTS}H", payload, 6)
        message.analog_block = AnalogBlock(
            instance, channel_count, scan_count, flags, scan_period_us, tuple(samples[:used]),
        )


class SocketCanJerryCAN:
    """pyjerrycan-compatible JerryCAN backend implemented with python-can."""

    def __init__(self, configuration: CanTransportConfiguration):
        self.configuration = configuration
        self._bus = None
        self._receive_buffer_bytes: Optional[int] = None
        self._received_frames = 0
        self._received_since_log = 0
        self._receive_log_started = time.perf_counter()
        self._next_receive_log = self._receive_log_started + 60
        # Per kind of error notice: when it may next be logged, and how many
        # were suppressed since it last was.
        self._error_notice_log: dict = {}
        # Addresses of non-pellet boards already warned about for sending a
        # frame that does not decode.
        self._undecodable_foreign_addresses: set = set()

    @property
    def receive_statistics(self):
        return {
            "received_frames": self._received_frames,
            "receive_buffer_bytes": self._receive_buffer_bytes,
        }

    def _configure_receive_buffer(self) -> None:
        raw_socket = getattr(self._bus, "socket", None) or getattr(self._bus, "_socket", None)
        if raw_socket is None or not hasattr(raw_socket, "setsockopt"):
            logger.debug("CAN backend does not expose its raw socket; SO_RCVBUF unchanged")
            return
        requested = self.configuration.receive_buffer_bytes
        try:
            raw_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, requested)
            self._receive_buffer_bytes = raw_socket.getsockopt(
                socket.SOL_SOCKET,
                socket.SO_RCVBUF,
            )
        except OSError as exc:
            logger.warning("Could not set CAN socket receive buffer to %s bytes: %s", requested, exc)
            return
        logger.info(
            "CAN socket receive buffer configured: requested=%s effective=%s",
            requested,
            self._receive_buffer_bytes,
        )

    def Open(self) -> int:
        try:
            import can
        except ModuleNotFoundError:
            return -errno.ENODEV
        transport_kind = self.configuration.kind
        interface = {
            CanTransportKind.SOCKETCAN: "socketcan",
            CanTransportKind.PCAN_BASIC: "pcan",
        }[transport_kind]
        kwargs = {
            "interface": interface,
            "channel": self.configuration.channel,
            "can_filters": _jerrycan_filters(),
        }
        if self.configuration.fd or self.configuration.data_bitrate is not None:
            kwargs["fd"] = True
        if transport_kind == CanTransportKind.SOCKETCAN:
            # SocketCAN bit timing belongs to the network device and must be
            # configured with ip/netlink before the application opens it.
            # Keep error frames visible so bus-off and controller failures can
            # be classified instead of surfacing later as a generic timeout.
            kwargs["ignore_rx_error_frames"] = False
            if self.configuration.fd:
                mtu = _socketcan_mtu(self.configuration.channel)
                if mtu is not None and mtu < CAN_FD_MTU:
                    logger.error(
                        "SocketCAN channel %s has MTU %s; JerryCAN requires CAN FD MTU %s. "
                        "Configure the interface with 'fd on' before launching reachAQ.",
                        self.configuration.channel,
                        mtu,
                        CAN_FD_MTU,
                    )
                    return -errno.EPROTONOSUPPORT
        else:
            # PCAN-Basic owns adapter initialization, unlike SocketCAN.
            if self.configuration.bitrate is not None:
                kwargs["bitrate"] = self.configuration.bitrate
            if self.configuration.data_bitrate is not None:
                kwargs["data_bitrate"] = self.configuration.data_bitrate
        try:
            self._bus = can.Bus(**kwargs)
        except OSError as exc:
            logger.error(
                "Could not open CAN transport=%s channel=%s: %s",
                transport_kind.value,
                self.configuration.channel,
                exc,
            )
            return -getattr(exc, "errno", errno.EIO)
        except Exception:
            logger.exception(
                "Could not open CAN transport=%s channel=%s",
                transport_kind.value,
                self.configuration.channel,
            )
            return -errno.EIO
        self._configure_receive_buffer()
        return 0

    def Close(self) -> int:
        if self._bus is None:
            return 0
        self._bus.shutdown()
        self._bus = None
        return 0

    def SendMessage(self, msg: JerryCANMsg, dst_id: int) -> int:
        if self._bus is None:
            return -errno.ENOTCONN
        can_id, payload = encode_frame(msg, dst_id)
        if len(payload) > 8 and not self.configuration.fd:
            logger.error(
                "Refusing %s-byte JerryCAN payload because CAN FD is disabled",
                len(payload),
            )
            return -errno.EMSGSIZE
        try:
            self._bus.send(self._can_message(can_id, payload))
        except OSError as exc:
            return -getattr(exc, "errno", errno.EIO)
        except Exception:
            return -errno.EIO
        return 0

    def _can_message(self, can_id: int, payload: bytes):
        import can
        return can.Message(
            arbitration_id=can_id,
            data=payload,
            is_extended_id=False,
            is_fd=self.configuration.fd or len(payload) > 8,
            bitrate_switch=self.configuration.fd,
        )

    def ReceiveMessage(self) -> Optional[JerryCANMsg]:
        messages = self.ReceiveMessages(1, 0)
        return messages[0] if messages else None

    def ReceiveMessages(self, max_count: int = 1, collect_ms: int = 0) -> List[JerryCANMsg]:
        if self._bus is None:
            return []
        messages = []
        end = time.perf_counter() + collect_ms / 1000
        timeout = self.configuration.receive_timeout_seconds or 0.001
        while True:
            try:
                raw_message = self._bus.recv(timeout=timeout)
            except BaseException as exc:
                category, error_code = _classify_receive_error(exc)
                from .can_diagnostics import capture_can_diagnostics
                raise CanTransportReadError(
                    f"CAN receive failed on {self.configuration.channel}: {exc}",
                    category=category,
                    error_code=error_code,
                    diagnostics=capture_can_diagnostics(self.configuration.channel),
                ) from exc
            if raw_message is not None:
                if raw_message.is_error_frame:
                    category, description = _classify_error_frame(
                        raw_message.arbitration_id, bytes(raw_message.data))
                    if category is not None:
                        from .can_diagnostics import capture_can_diagnostics
                        raise CanTransportReadError(
                            f"CAN error frame id={raw_message.arbitration_id:#x} "
                            f"on {self.configuration.channel}: {description}",
                            category=category,
                            diagnostics=capture_can_diagnostics(self.configuration.channel),
                        )
                    # A state notice. Raising here ended the reader, and with it
                    # the pellet connection, every time the board rebooted.
                    self._log_error_notice(raw_message.arbitration_id, description)
                elif raw_message.is_remote_frame or raw_message.is_extended_id:
                    logger.warning(
                        "Ignoring unsupported CAN frame id=%#x remote=%s extended=%s",
                        raw_message.arbitration_id,
                        raw_message.is_remote_frame,
                        raw_message.is_extended_id,
                    )
                    if collect_ms == 0:
                        break
                    continue
                else:
                    timestamp_ns = (
                        int(raw_message.timestamp * 1e9)
                        if raw_message.timestamp is not None
                        else None
                    )
                    try:
                        decoded = decode_frame(
                            raw_message.arbitration_id,
                            bytes(raw_message.data),
                            timestamp_ns=timestamp_ns,
                        )
                    except (IndexError, struct.error, ValueError) as exc:
                        if _board_type_of_arbitration_id(raw_message.arbitration_id) == _PELLET_BOARD_TYPE:
                            from .can_diagnostics import capture_can_diagnostics
                            raise CanTransportReadError(
                                "Malformed JerryCAN frame "
                                f"id={raw_message.arbitration_id:#x} length={len(raw_message.data)}: {exc}",
                                category="malformed_frame",
                                diagnostics=capture_can_diagnostics(self.configuration.channel),
                            )
                        # Another board's garbled frame is not the pellet's
                        # fault: raising ended the reader, and with it the
                        # pellet connection. Read on.
                        self._log_undecodable_foreign_frame(raw_message, exc)
                    else:
                        messages.append(decoded)
                        self._received_frames += 1
                        self._received_since_log += 1
                        if 0 < max_count <= len(messages):
                            break
            if collect_ms == 0 or time.perf_counter() > end:
                break
        now = time.perf_counter()
        if now >= self._next_receive_log:
            elapsed = max(now - self._receive_log_started, 1e-9)
            logger.info(
                "CAN reader throughput: frames=%s rate=%.1f frames/s receive_buffer=%s",
                self._received_since_log,
                self._received_since_log / elapsed,
                self._receive_buffer_bytes,
            )
            self._received_since_log = 0
            self._receive_log_started = now
            self._next_receive_log = now + 60
        return messages

    def _log_undecodable_foreign_frame(self, raw_message, exc: BaseException) -> None:
        """Warn once per address; an IO board streams hundreds of frames a second."""
        address = raw_message.arbitration_id & 0x1F
        if address in self._undecodable_foreign_addresses:
            return
        self._undecodable_foreign_addresses.add(address)
        logger.warning(
            "Skipping undecodable CAN frame from board address %d (board type %d) "
            "id=%#x length=%d: %s",
            address, _board_type_of_arbitration_id(raw_message.arbitration_id),
            raw_message.arbitration_id, len(raw_message.data), exc,
        )

    def _log_error_notice(self, arbitration_id: int, description: str) -> None:
        now = time.perf_counter()
        next_allowed, suppressed = self._error_notice_log.get(description, (0.0, 0))
        if now < next_allowed:
            self._error_notice_log[description] = (next_allowed, suppressed + 1)
            return
        logger.warning(
            "CAN error notice on %s id=%#x: %s%s",
            self.configuration.channel,
            arbitration_id,
            description,
            f" ({suppressed} more suppressed)" if suppressed else "",
        )
        self._error_notice_log[description] = (now + _ERROR_NOTICE_LOG_PERIOD_S, 0)

    @staticmethod
    def _heartbeat_message() -> JerryCANMsg:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.HEARTBEAT
        msg.heartbeat.rsvd = 0xFF
        return msg

    def Heartbeat(self, dst_id: int = 0x1F) -> int:
        return self.SendMessage(self._heartbeat_message(), dst_id)

    def start_heartbeat_task(self, dst_id: int, period_s: float, lease_s: float):
        """Have the kernel send a HEARTBEAT to ``dst_id`` every ``period_s`` for ``lease_s``.

        Returns python-can's ``CyclicSendTask``, which runs on a SocketCAN BCM socket: the
        kernel owns the timing, so the frames keep their period while this process stalls,
        and stop when ``lease_s`` has run out, when the task is stopped, or when the socket
        is closed (which includes the process dying). The frame is the one ``Heartbeat``
        sends. Raises ``ValueError`` for a task that would not run out, and ``OSError`` when
        the transport is not open.

        The caller owns the task, so the bus does not keep it: ``shutdown`` would stop it again, and
        with the adapter unplugged that raises before the raw socket closes. Closing the bus's BCM
        socket ends a task still running.
        """
        check_lease_timing(period_s, lease_s)
        if self._bus is None:
            raise OSError(errno.ENOTCONN, "CAN transport is not open")
        can_id, payload = encode_frame(self._heartbeat_message(), dst_id)
        return self._bus.send_periodic(
            self._can_message(can_id, payload), period_s, duration=lease_s, store_task=False)

    def EStop(self, enable: bool, dst_id: int = 0x1F) -> int:
        """ESTOP, or its release. Every board on the bus obeys the broadcast (0x1F): the pellet stops
        and latches its steppers, an IO module switches its power outputs off."""
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.ESTOP
        msg.estop.rsvd = int(enable)
        return self.SendMessage(msg, dst_id)

    def StepperMove(self, dst_id: int, motor_id: int, position: float, max_velocity: float,
                    max_acceleration: float, abs_or_rel: AbsOrRel, save: bool, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.STEPPER_MOVE
        msg.uuid = uuid
        msg.stepper_move = StepperMoveCommand(motor_id, save, AbsOrRel(abs_or_rel), position, max_velocity,
                                              max_acceleration)
        return self.SendMessage(msg, dst_id)

    def ServoMove(self, dst_id: int, motor_id: int, position: float, max_velocity: float,
                  max_acceleration: float, abs_or_rel: AbsOrRel, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.SERVO_MOVE
        msg.uuid = uuid
        msg.servo_move = ServoMoveCommand(motor_id, False, AbsOrRel(abs_or_rel), position, max_velocity,
                                          max_acceleration)
        return self.SendMessage(msg, dst_id)

    def ServoAttach(self, dst_id: int, motor_id: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.SERVO_ATTACH
        msg.servo_attach.motor_id = motor_id
        return self.SendMessage(msg, dst_id)

    def ServoDetach(self, dst_id: int, motor_id: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.SERVO_DETACH
        msg.servo_detach.motor_id = motor_id
        return self.SendMessage(msg, dst_id)

    def StepperHome(self, dst_id: int, motor_id: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.STEPPER_HOME
        msg.uuid = uuid
        msg.stepper_home.motor_id = motor_id
        return self.SendMessage(msg, dst_id)

    def CfgRead(self, dst_id: int, cfg: JerryCANCfgMsg) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.CFG_READ
        msg.cfg_read = cfg
        return self.SendMessage(msg, dst_id)

    def _cfg_write(self, dst_id: int, cfg: JerryCANCfgMsg, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.CFG_WRITE
        msg.uuid = uuid
        msg.cfg_write = cfg
        return self.SendMessage(msg, dst_id)

    def StepperCfgWrite(self, dst_id: int, motor_id: int, microsteps: int, steps_per_revolution: float,
                        motor_max_velocity: float, motor_max_acceleration: float, homing_velocity: float,
                        flip_limit_orientation: bool, uuid: int) -> int:
        cfg = JerryCANCfgMsg()
        cfg.type = JerryCANCfgMsg.Type.STEPPER
        cfg.stepper.motor_id = motor_id
        cfg.stepper.flip_limit_orientation = flip_limit_orientation
        cfg.stepper.microsteps = microsteps
        cfg.stepper.steps_per_revolution = steps_per_revolution
        cfg.stepper.motor_max_velocity = motor_max_velocity
        cfg.stepper.motor_max_acceleration = motor_max_acceleration
        cfg.stepper.homing_velocity = homing_velocity
        return self._cfg_write(dst_id, cfg, uuid)

    def ServoCfgWrite(self, dst_id: int, motor_id: int, min_position: float, max_position: float,
                      min_pwm_duration_us: float, max_pwm_duration_us: float, motor_max_velocity: float,
                      motor_max_acceleration: float, uuid: int) -> int:
        cfg = JerryCANCfgMsg()
        cfg.type = JerryCANCfgMsg.Type.SERVO
        cfg.servo.motor_id = motor_id
        cfg.servo.min_position = min_position
        cfg.servo.max_position = max_position
        cfg.servo.min_pwm_duration_us = min_pwm_duration_us
        cfg.servo.max_pwm_duration_us = max_pwm_duration_us
        cfg.servo.motor_max_velocity = motor_max_velocity
        cfg.servo.motor_max_acceleration = motor_max_acceleration
        return self._cfg_write(dst_id, cfg, uuid)

    def StepperCfgRead(self, dst_id: int, motor_id: int) -> int:
        cfg = JerryCANCfgMsg()
        cfg.type = JerryCANCfgMsg.Type.STEPPER
        cfg.stepper.motor_id = motor_id
        return self.CfgRead(dst_id, cfg)

    def ServoCfgRead(self, dst_id: int, motor_id: int) -> int:
        cfg = JerryCANCfgMsg()
        cfg.type = JerryCANCfgMsg.Type.SERVO
        cfg.servo.motor_id = motor_id
        return self.CfgRead(dst_id, cfg)

    def GPIOWrite(self, dst_id: int, instance: int, gpio_idx: int, state: bool, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.GPIO_WRITE
        msg.uuid = uuid
        msg.gpio_write = GPIOWrite(instance, gpio_idx, state)
        return self.SendMessage(msg, dst_id)

    def ToneWrite(self, dst_id: int, instance: int, frequency: int, duration: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.TONE
        msg.uuid = uuid
        msg.tone = Tone(instance, frequency, duration)
        return self.SendMessage(msg, dst_id)

    def AnalogOutWrite(self, dst_id: int, instance: int, value_mv: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.ANALOG_OUT
        msg.uuid = uuid
        msg.analog_out = AnalogOut(instance, value_mv)
        return self.SendMessage(msg, dst_id)

    def RGBLEDWrite(self, dst_id: int, red: int, green: int, blue: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.RGB_LED
        msg.uuid = uuid
        msg.rgb_led = RGBLED(red, green, blue)
        return self.SendMessage(msg, dst_id)

    def BootloaderCommand(self, dst_id: int, subcmd: JerryCANBootloaderCmd.SubCommand, uuid: int = 0) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.BOOTLOADER_COMMAND
        msg.uuid = uuid
        msg.bootloader_command.type = JerryCANBootloaderCmd.SubCommand(subcmd)
        return self.SendMessage(msg, dst_id)

    def BootloaderData(self, dst_id: int, data: BootloaderData) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.BOOTLOADER_DATA
        msg.bootloader_data = data
        return self.SendMessage(msg, dst_id)

    def Delay(self, dst_id: int, delay: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.DELAY
        msg.uuid = uuid
        msg.delay.delay = delay
        return self.SendMessage(msg, dst_id)

    def StepperStop(self, dst_id: int, motor_mask: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.STEPPER_STOP
        msg.uuid = uuid
        msg.stepper_stop = StepperStopCommand(motor_mask)
        return self.SendMessage(msg, dst_id)

    def SendToFixedXYZ(self, dst_id: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.FIXED_XYZ
        msg.uuid = uuid
        return self.SendMessage(msg, dst_id)

    def TimeSync(self, dst_id: int, request_id: int, host_send_perf_ns: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.TIME_SYNC_REQUEST
        msg.time_sync_request = TimeSyncRequest(request_id, host_send_perf_ns)
        return self.SendMessage(msg, dst_id)

    def RequestCapabilities(self, dst_id: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.CAPABILITIES_REQUEST
        return self.SendMessage(msg, dst_id)

    def GPIOPulse(
        self,
        dst_id: int,
        instance: int,
        gpio_idx: int,
        duration_us: int,
        uuid: int,
    ) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.GPIO_PULSE
        msg.uuid = uuid
        msg.gpio_pulse = GPIOPulse(instance, gpio_idx, duration_us)
        return self.SendMessage(msg, dst_id)

    def PwmSet(self, dst_id: int, channel: int, duty_permyriad: int, period_us: int, uuid: int) -> int:
        msg = JerryCANMsg()
        msg.type = JerryCANCmdType.PWM_SET
        msg.uuid = uuid
        msg.pwm_set = PwmSet(channel, duty_permyriad, period_us)
        return self.SendMessage(msg, dst_id)
