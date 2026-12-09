"""
Device interface for the CANbus protocol to the Alogus device.

Extends the Device class that defines a fixed API to access the device. This
class relies on the CanInterface class to send and receive data.

"""
import collections
import copy
import dataclasses
import logging
import math
import os
import queue
import threading
import time
from functools import partial
from typing import Callable, Iterable, Tuple, Union, SupportsInt, List, Optional, Any, cast, Dict

from reachaq.core import Offset3DTuple, get_perf_now, Motor
from reachaq.core.logging import get_verbose_logger
from reachaq.core.message import SystemDataArgsKwargs

from reachaq.core import SystemStatusMessageKind, SystemCommandKind, Offset3DTuple

from .motor_steps import MotorSteps
from .device import Device
from .emulation_interface import EmulationInterface
from .device_api import DeviceApi
from .can_interface import CanInterface, Target, target_of_motor, _STEPPER_MAX_POS, STEPPER_STOP_UUID
from .can_transport import CanTransportConfiguration, CanTransportKind
from .can_failure import CanFailure, CanFailureKind
from .board_refusal import EBUSY, EPERM, CommandRefusal, RefusedCommandClass, board_error_name, is_refusal
from .motion_deadline import (READER_SILENT_BACKSTOP_S, ack_deadline, fixed_xyz_deadline, home_deadline,
                              home_time, profile_time)
from .device_interface import (
    Acknowledge,
    AnalogOutput,
    AnalogOutputs,
    BOARD_STIM_LINE_OUTPUTS,
    Motor,
    DigitalOutputs,
    Status,
    Tone,
    ColorLed,
    PelletDigitalInputs,
    ServoConfig,
    StepperConfig,
    ServoStatus,
    StepperStatus,
    StepperFault,
    Version,
    BoardTimeSync,
    BoardCapabilities,
    PelletBootChainReport,
    SyncBarcodeReport,
    SyncClapObservation,
    DigitalPulseStatus,
    PressureReading,
    IoDigitalState,
    IoAnalogBlock,
    IoAnalogStopped,
    IoPulseStatus,
    IoCommandResult,
    IoModuleState,
)
from .io_module import IoModuleBank
from .io_module_supervisor import IoModuleSupervisor


logger = get_verbose_logger(__name__)

_force_emulation = os.getenv("REACHAQ_FORCE_CAN_EMULATION_IFACE", "") == "1"
if _force_emulation:
    HAVE_CAN_DEVICE = False
else:
    try:
        from pyjerrycan import JerryCAN, JerryCANMsg, JerryCANCfgMsg, JerryCANCmdType

        HAVE_CAN_DEVICE = True
    except ModuleNotFoundError:
        HAVE_CAN_DEVICE = False


# this is used to reduce the rate of messages sent to "clients/listeners" to the property changed callback:
_similar_data_refresh_delay = os.getenv("REACHAQ_DEVICE_SIMILAR_DATA_REFRESH_DELAY") or 2.5
_similar_data_refresh_delay = float(_similar_data_refresh_delay)

# some sentinels object:

class _Sentinel:

    def __init__(self, role):
        self.role = role

    def __repr__(self):
        return self.role


# this is used from CAN reader thread to put to CAN writer thread message queue :
_uuid_ack = _Sentinel(role="uuid_ack")

# this is used by CAN writer thread to manage its handling of internal queue of received commands to be executed.
_next_compound = _Sentinel(role="next_compound")

# for eventual retry when uuid ack timeout:
_retry_compound = _Sentinel(role="retry_compound")
_retry_full = _Sentinel(role="retry_full")
_shutdown_requested = _Sentinel(role="shutdown_requested")

# ESTOP bookkeeping for the command loop. The frame itself never goes through
# the queue (CanDevice.estop writes it at once); these end what it stopped, and
# put the release on the bus in order, before the home queued after it.
_estop_abort = _Sentinel(role="estop_abort")
_estop_release = _Sentinel(role="estop_release")
# What _execute_if_active returns for a command a stop ended before its frame was written.
_stopped_before_send = _Sentinel(role="stopped_before_send")

#: The stop of a disconnect that finds the stage moving (CanDevice.disconnect).
DISCONNECT_STOP_REASON = "the CAN device disconnected during a move"
# STEPPER_STOP's motor_mask for every stepper (pellet 2.4.0).
_STOP_ALL_AXES = 0
# The longest a stop waits for a motion frame already being written, so that it goes out
# after it. A bus write does not block (python-can's SocketCAN send polls a full buffer
# once), so this is normally well under a millisecond. Past it the stop is written anyway,
# and the late frame is followed by another (CanDevice._write_motion).
_STOP_WRITE_WAIT_S = 0.02
# How long a stopped command's uuid, or a NEEDS_HOME fault's, is remembered: the board's
# late ACK or fault for it is then recognised. uuids are 8 bits and wrap after 255
# commands, so this stays well below the time that takes.
_UUID_MEMORY_S = 5.0

# A stimulus pulse is never re-sent after a lost ack (the board has most likely
# pulsed: a second GPIO_PULSE is a second STIM edge), so there is no reason to
# wait the default 3 s for an ack that is not coming. The board acks at assert,
# not when the line goes low (the pulse handler in the firmware's gpio.c starts
# the pulse and returns, which is what sends the ack), so this holds for any
# pulse length.
_STIM_ACK_TIMEOUT_S: float = 0.25


_STEP_KEY_STEPPER = {
    'x': Motor.PELLET_X_MOTOR, 'x_rel': Motor.PELLET_X_MOTOR, 'send_x_rel': Motor.PELLET_X_MOTOR,
    'y': Motor.PELLET_Y_MOTOR, 'y_rel': Motor.PELLET_Y_MOTOR, 'send_y_rel': Motor.PELLET_Y_MOTOR,
    'z': Motor.PELLET_Z_MOTOR, 'z_rel': Motor.PELLET_Z_MOTOR, 'send_z_rel': Motor.PELLET_Z_MOTOR,
}
_COMMAND_STEPPER = {
    SystemCommandKind.MOVE_X: Motor.PELLET_X_MOTOR, SystemCommandKind.SET_X: Motor.PELLET_X_MOTOR,
    SystemCommandKind.MOVE_Y: Motor.PELLET_Y_MOTOR, SystemCommandKind.SET_Y: Motor.PELLET_Y_MOTOR,
    SystemCommandKind.MOVE_Z: Motor.PELLET_Z_MOTOR, SystemCommandKind.SET_Z: Motor.PELLET_Z_MOTOR,
}
_SERVOS = (Motor.PELLET_COVER_SERVO, Motor.PELLET_LOAD_SERVO)
_XYZ = (Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR)

# SET_X/Y/Z only store the send position on the board; they move nothing.
_SET_COMMANDS = frozenset({SystemCommandKind.SET_X, SystemCommandKind.SET_Y, SystemCommandKind.SET_Z})
# Sequences that drive the steppers, directly or through SEND_TO_FIXED_XYZ (which
# runs the same firmware motion engine). An ESTOP drops them from the queue.
_STEPPER_SEQUENCES = frozenset({
    SystemCommandKind.SEND_HOME,
    SystemCommandKind.SEND_TO_LIMITS,
    SystemCommandKind.LOAD_PELLET,
    SystemCommandKind.SEND_PELLET,
    SystemCommandKind.SEND_RETRACT,
})
# Commands that would move something on the pellet board: an ESTOP drops the
# ones still queued, so none goes out once the latch is released.
_MOTION_COMMANDS = _STEPPER_SEQUENCES | {
    SystemCommandKind.MOVE_X, SystemCommandKind.MOVE_Y, SystemCommandKind.MOVE_Z,
    SystemCommandKind.SEND_FIXED_XYZ,
    SystemCommandKind.RELEASE_PELLET, SystemCommandKind.COVER_PELLET,
    SystemCommandKind.MOVE_LOAD_SERVO, SystemCommandKind.MOVE_COVER_SERVO,
}
_STEPPER_FRAME_CLASSES = frozenset({
    RefusedCommandClass.STEPPER_MOVE, RefusedCommandClass.STEPPER_HOME, RefusedCommandClass.FIXED_XYZ,
})


class _MotionHeld(Exception):
    """A stop has begun: this step or command must not be written."""


def _classify_sent_frame(prev_command) -> Tuple[RefusedCommandClass, Tuple[Motor, ...], str]:
    """(class, motors, description) of the frame a board context awaits the ack of.

    prev_command is that context's retry entry: (_retry_compound, [kind, step,
    steps], ...) for a compound step, (_retry_full, (kind, data), ...) for a
    command sent by its own handler. The class decides what the board's error
    means (board_refusal).
    """
    if prev_command is None:
        return RefusedCommandClass.OTHER, (), "unknown"
    retry_kind, payload = prev_command[0], prev_command[1]
    if retry_kind is _retry_compound:
        step = payload[1]
        description = str(step)
        for key, motor in _STEP_KEY_STEPPER.items():
            if key in step:
                return RefusedCommandClass.STEPPER_MOVE, (motor,), description
        if 'home' in step:
            return RefusedCommandClass.STEPPER_HOME, (step['home'],), description
        if step.get('predefined') == 'send':
            return RefusedCommandClass.FIXED_XYZ, _XYZ, description
        for key in ('_servo_move', '_servo_max_pos', '_servo_min_pos', '_internal_func_motor'):
            if key in step:
                motor = step[key][0] if key == '_servo_move' else step[key]
                if motor in _SERVOS:
                    return RefusedCommandClass.SERVO_MOVE, (motor,), description
        if 'stim2' in step or 'stim3' in step:
            return RefusedCommandClass.PULSE, (), description
        return RefusedCommandClass.OTHER, (), description
    kind = payload[0]
    description = getattr(kind, "name", str(kind))
    if kind in _COMMAND_STEPPER:
        return RefusedCommandClass.STEPPER_MOVE, (_COMMAND_STEPPER[kind],), description
    if kind is SystemCommandKind.SEND_FIXED_XYZ:
        return RefusedCommandClass.FIXED_XYZ, _XYZ, description
    if kind is SystemCommandKind.PULSE_DIGITAL_OUTPUT:
        return RefusedCommandClass.PULSE, (), description
    return RefusedCommandClass.OTHER, (), description


def _is_stepper_motion(prev_command, command_kind) -> bool:
    """Whether the frame a board context awaits the ack of may have set a stepper moving.

    True for a stepper move or home and SEND_TO_FIXED_XYZ, standalone or a step of
    any sequence. False for SET_X/Y/Z, which only store a position, and for a
    sequence's servo, delay and tone frames: a frame of a sequence is sent after the
    previous one was acknowledged, which the board does when the move is done, so
    none of them can leave a stepper moving. Servo and delay frames are re-sent on a
    lost ack (Ben, 2026-11-24), a tone never (Ben, 2026-12-08). command_kind is kept
    for the log and callers.
    """
    if prev_command is None:
        return False
    if prev_command[0] is _retry_full and prev_command[1][0] in _SET_COMMANDS:
        return False
    command_class, _motors, _step = _classify_sent_frame(prev_command)
    return command_class in _STEPPER_FRAME_CLASSES


def _is_tone(prev_command) -> bool:
    """Whether the awaited frame is a tone, on its own or a step of a sequence."""
    if prev_command is None:
        return False
    if prev_command[0] is _retry_full:
        return prev_command[1][0] == SystemCommandKind.PLAY_TONE
    return 'tone' in prev_command[1][1]


def _no_op():
    return True


def _no_op_handler(_):
    return True


def _to_tuple(value: Union[str, Any]):
    if not isinstance(value, str):
        return value
    if "," in value:
        parts = value.split(",")
        return float(parts[0].strip()), float(parts[1].strip())
    else:
        return float(value)


def unpack_data_arg(data):
    if isinstance(data, SystemDataArgsKwargs):
        return data.args, data.kwargs
    return (data,), {}


def apply_system_command_with_data_args(func, data):
    args, kwargs = unpack_data_arg(data)
    return func(*args, **kwargs)


MotorStatusCacheT = Dict[
    SystemStatusMessageKind,
    Tuple[float, float],  # data, perf_c
]


@dataclasses.dataclass
class _BoardPendingContext:
    uuid_ack_timeout_engaged_property_name: str  # but actually unused
    target: Optional[Target]
    ctx: Optional[str] = None  # current command context (token)
    kind: Optional[Any] = None  # "kind", can be different things
    uuid: Optional[int] = None # currently awaited uuid ack
    uuid_ack_perf_c: float = -math.inf
    skip_uuid_ack_perf_c: bool = False
    ack_perf_timeout: float = math.inf  # perf timeout for current uuid ack
    prev_command: Optional[Tuple[str, Any, str]] = None
    prev_command_relative: bool = False
    prev_command_skips_retry: bool = False  # on ack timeout: log and go on, never re-send
    last_stim_output: Optional[DigitalOutputs] = None  # line the pending STIM step pulsed (log text)
    ack_timeout_used: float = math.nan  # the ack timeout armed for the current uuid
    uuid_ack_timeout_engaged: bool = False
    repeated_command_count: int = 0
    compound_steps: Optional[List[Dict[str, Any]]] = None
    # The frame awaiting its ack (uuid) may have set a stepper moving (_is_stepper_motion).
    stepper_motion: bool = False
    # The stepper frame's expected timing, for the pellet-ack-timing log line (CanDevice).
    motion_info: Optional[Dict[str, Any]] = None
    sent_perf: float = math.nan
    # A SET the board answered -EBUSY to, held until busy_set_due (time.perf_counter) and then
    # sent again; ctx stays set meanwhile, so what is queued for the board waits behind it.
    busy_set_entry: Optional[Tuple[Any, ...]] = None
    busy_set_due: float = math.inf
    busy_set_retries: int = 0

    def is_available(self):
        return (
                self.ctx is None
            and self.uuid is None
            and self.prev_command is None
            and (self.compound_steps is None or len(self.compound_steps) == 0)
        )


class CanDevice(Device):

    default_command_write_failed_repeat_count: int = 3
    default_command_ack_timeout_duration: float = 3  # seconds

    default_command_ack_timeout_repeat_count: int = 3

    # A SET_X/Y/Z answered -EBUSY moves nothing: it is sent again this often, this many
    # times (about 3 s), before it is refused. No ESTOP (Ben, 2026-11-24).
    busy_set_retry_count: int = 12
    busy_set_retry_delay_s: float = 0.25

    # Per-move ack deadlines (motion_deadline). False: every stepper frame waits the fixed
    # default_command_ack_timeout_duration instead; a timeout still sends the ESTOP.
    # Set from motor_config.yaml's pellet.profile_ack_deadlines (HardwareModel.connect).
    profile_ack_deadlines: bool = True

    same_data_refresh_delay: float = _similar_data_refresh_delay
    """When > 0: if new data value is equal to previous value,
    and elapsed time since last one is smaller than this delay: skip data update.
    """

    default_board_status_timeout_delay: float = 15  # seconds

    _motor_to_status_kind = {
        Motor.PELLET_X_MOTOR: SystemStatusMessageKind.PELLET_MOTOR_X,
        Motor.PELLET_Y_MOTOR: SystemStatusMessageKind.PELLET_MOTOR_Y,
        Motor.PELLET_Z_MOTOR: SystemStatusMessageKind.PELLET_MOTOR_Z,
        Motor.PELLET_LOAD_SERVO: SystemStatusMessageKind.PELLET_LOAD,
        Motor.PELLET_COVER_SERVO: SystemStatusMessageKind.PELLET_COVER,
    }

    _motor_to_coordinate_char = {
        Motor.PELLET_X_MOTOR: "x",
        Motor.PELLET_Y_MOTOR: "y",
        Motor.PELLET_Z_MOTOR: "z",
    }
    _motor_to_coordinate_idx = {
        Motor.PELLET_X_MOTOR: 0,
        Motor.PELLET_Y_MOTOR: 1,
        Motor.PELLET_Z_MOTOR: 2,
    }

    def __init__(self, api: Optional[DeviceApi] = None, buffer_size: int = 50, force_emulation: bool = False,
                 *, can_transport: Optional[CanTransportConfiguration] = None,
                 required_targets: Optional[Iterable[Target]] = None,
                 shutdown_callback: Optional[Callable[[str], None]] = None,
                 failure_callback: Optional[Callable[[CanFailure], None]] = None,
                 operation_callback: Optional[Callable[..., None]] = None,
                 estop_callback: Optional[Callable[[str, Tuple[Motor, ...], bool], None]] = None,
                 hold_until_release: bool = False,
                 io_module_enabled: bool = False,
                 io_module_max_on_cap_s: float = 10.0):
        """
        Initialize the CANbus device interface.

        Args:
            api: The device API instance to use for communication
            buffer_size: Size of the measurement buffer
            force_emulation: Whether to force using emulation mode even if hardware is available
            can_transport: CAN backend selection. Defaults to the existing pyjerrycan path.
            required_targets: CAN boards that must be present for this runtime.
            estop_callback: Called as (reason, axes, sent) after every ESTOP this
                device sends, or fails to send (sent False), from the thread that sent it.
            hold_until_release: After a stop, refuse motion here until release_estop, on every
                firmware (only 2.3.1's ESTOP latches on the board). False: only what was
                accepted before the stop is refused.
            io_module_enabled: Read the IO modules (board type 2) on the bus. SocketCAN only.
            io_module_max_on_cap_s: The longest a power output may be left on, in seconds.
        """
        self._can_transport_configuration = can_transport or CanTransportConfiguration.from_environment()
        self._required_targets = tuple(required_targets or (Target.PELLET_DEVICE,))
        self._interface: Union[CanInterface, EmulationInterface] = self._make_device_interface(force_emulation)
        if io_module_enabled:
            self._enable_io_modules(io_module_max_on_cap_s)

        super().__init__(self._interface, api)

        self._want_exit = threading.Event()
        self._disconnect_lock = threading.Lock()
        self._command_execution_lock = threading.Lock()
        self._shutdown_callback = shutdown_callback
        self._failure_callback = failure_callback
        self._operation_callback = operation_callback
        self._estop_callback = estop_callback
        # Tokens of motion commands (_MOTION_COMMANDS) accepted and not yet acknowledged
        # or refused: queued, between a sequence's frames, or awaiting an ack.
        self._motion_tokens = set()
        # Set by a written ESTOP, cleared by the next motion command or stepper frame:
        # nothing is in flight that the stop did not already stop.
        self._stopped_since_motion = False
        # The order of stops and motion frames. _stop_generation counts the stops begun and is
        # raised before the stop is written; motion may be written only while it equals
        # _stop_released_generation, checked under _motion_write_lock (_write_motion).
        # _stop_cleaned_generation is the last stop whose stopped commands the loop has ended.
        # _stop_state_lock guards these and is never held across a write or a wait.
        self.hold_until_release = bool(hold_until_release)
        self._motion_write_lock = threading.Lock()
        self._stop_state_lock = threading.Lock()
        self._stop_generation = 0
        self._stop_cleaned_generation = 0
        self._stop_released_generation = 0
        self._stop_reason = ""
        # A stop was written without waiting for the motion frame being written, and a motion
        # frame did go out after the last stop: it is stopped again, and not forgotten until then.
        self._stop_overtook_write = False
        self._motion_after_stop = False
        # The frame the last stop used: "STOP" (pellet 2.4.0, bit 9) or "ESTOP"; None before any.
        self.last_stop_frame: Optional[str] = None
        # STEPPER_STOPs written whose ACK (uuid STEPPER_STOP_UUID) has not arrived.
        self._stop_acks_outstanding = 0
        # uuid -> perf of the commands a stop or a board fault ended: their late ACK, or a
        # fault frame after the ACK, is recognised (fault and ACK may come in either order).
        self._stopped_uuids: Dict[int, float] = {}
        # uuid -> (perf, motors) of STEPPER_FAULT NEEDS_HOME frames, read when that uuid's
        # -EBUSY arrives: the board refused a FIXED_XYZ whole, and these axes need a home.
        self._needs_home_faults: Dict[int, Tuple[float, Tuple[Motor, ...]]] = {}
        # The reader (a fault) and the command loop (an error ACK) both check-and-remember a
        # uuid before stopping: one stop per event.
        self._stopped_uuids_lock = threading.Lock()

        self._init_default_move_configs()
        self._compound_movement: Optional[List[Dict[str, Any]]] = None

        self._last_limit_switch: Dict[Motor, Optional[bool]] = {
            Motor.PELLET_X_MOTOR: None,
            Motor.PELLET_Y_MOTOR: None,
            Motor.PELLET_Z_MOTOR: None,
        }
        self._last_pellet_pos = Offset3DTuple(math.nan, math.nan, math.nan)
        self._last_send_pos = Offset3DTuple(math.nan, math.nan, math.nan)
        # Where each stepper was last commanded to (NaN: unknown), for per-move ack deadlines.
        self._forget_commanded_positions()
        # The expected timing of the stepper frame being sent (pellet-ack-timing), and when the
        # CAN reader last delivered anything: a deadline fires only once a frame read after it
        # was processed, so a stall of the whole process cannot fire it (or, if the reader stays
        # silent, READER_SILENT_BACKSTOP_S past it).
        self._pending_motion_info: Optional[Dict[str, Any]] = None
        self._last_rx_perf = -math.inf

        if isinstance(self._interface, EmulationInterface):
            logger.warning(
                "Pellet-board hardware or transport support not found. Using emulation interface.")

        self._motor_configs: Dict[Motor, Union[StepperConfig, ServoConfig]] = {}
        # ensure we have config for these steppers/servos, even if empty/default:
        for m in {Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR}:
            self._motor_configs[m] = StepperConfig()
        for m in {Motor.PELLET_COVER_SERVO, Motor.PELLET_LOAD_SERVO}:
            self._motor_configs[m] = ServoConfig()
        # NB: these are the config possibly written/set to the motors.
        # Not the config reported by the motor themselves.

        self._init_handlers()

        self._prev_command_timeout: float = self.default_command_ack_timeout_duration
        self._prev_command: Optional[Tuple[object, Any, type(None)]] = None
        self._prev_command_is_relative = False
        self._prev_command_skips_retry = False
        # Set by _perform_next_compound_step: the step sent nothing, it only
        # injected steps (or was _no_op). See _perform_compound_until_sent.
        self._compound_step_host_only = False

        self._commands_queue = queue.Queue()
        self._commands_handler_thread: Optional[threading.Thread] = None
        self._commands_handler_watchdog_perf_c = math.nan
        self._pellet_status_check_thread: Optional[threading.Thread] = None
        self._io_supervisor: Optional[IoModuleSupervisor] = None
        self._reader_watchdog: Optional[Callable[[], float]] = None
        self._next_clock_sync_perf = time.perf_counter() + 30.0
        # Optional latency-record hook, called as (stage, fields) from the
        # thread that reaches each stage: the caller (enqueue), the command
        # thread (dequeue, send) and the bus reader (ack). Set by the host app;
        # a failure in it never reaches the command path.
        self.latency_observer: Optional[Callable[[str, dict], None]] = None
        # internal data cache:
        self._previous_stepper_status_pos_perf_c: MotorStatusCacheT = {}  # (None, -math.inf)
        self._previous_servo_status_pos_perf_c: MotorStatusCacheT = {}  # (None, -math.inf)

        self._boards_pending_ctx: Dict[Target, _BoardPendingContext] = {
            None: _BoardPendingContext(
                target=None, uuid_ack_timeout_engaged_property_name=""
            ),
            Target.PELLET_DEVICE: _BoardPendingContext(
                target=Target.PELLET_DEVICE,
                uuid_ack_timeout_engaged_property_name=self.PELLET_UUID_ACK_TIMEOUT_ENGAGED,
            ),
        }

    @property
    def can_transport_configuration(self) -> CanTransportConfiguration:
        return self._can_transport_configuration

    @property
    def required_targets(self) -> Tuple[Target, ...]:
        return self._required_targets

    def is_target_required(self, target: Target) -> bool:
        return target in self._required_targets

    def is_motor_required(self, motor: Motor) -> bool:
        return self.is_target_required(target_of_motor(motor))

    @property
    def io_modules(self) -> Optional[IoModuleBank]:
        """The IO modules on the bus, or None when they are not enabled or not possible."""
        return getattr(self._interface, "io_modules", None)

    @property
    def io_supervisor_running(self) -> bool:
        """Whether the thread that serves the IO modules is up. Without it a non-zero duty waits for ever."""
        supervisor = self._io_supervisor
        return supervisor is not None and supervisor.running

    def _enable_io_modules(self, max_on_cap_s: float) -> None:
        interface = self._interface
        if (isinstance(interface, CanInterface)
                and self._can_transport_configuration.kind == CanTransportKind.SOCKETCAN):
            interface.enable_io_modules(max_on_cap_s=max_on_cap_s)
        else:
            logger.warning(
                "IO modules are enabled, but they need the SocketCAN transport (this is %s): "
                "they will not be used", self._can_transport_configuration.kind.value)

    def _make_device_interface(self, force_emulation: bool) -> Union[CanInterface, EmulationInterface]:
        transport = self._can_transport_configuration
        if force_emulation or transport.kind == CanTransportKind.EMULATION:
            return EmulationInterface()
        if not transport.uses_linux_can_stack and not HAVE_CAN_DEVICE:
            # The pyjerrycan backend needs its module; emulate when it is absent.
            return EmulationInterface()
        # Pass the configuration on every path: dropping it here silently replaced a
        # caller's channel and timeouts with bare constructor defaults.
        return CanInterface(required_targets=self._required_targets, can_transport=transport)

    def _init_default_move_configs(self):
        self._load_pellet = default_load_pellet()
        self._send_pellet = default_send_pellet()
        self._cover_pellet = default_cover_pellet()
        self._release_pellet = default_release_pellet()
        self._move_retract = default_move_retract()

    def _clear_caches(self):
        self._forget_commanded_positions()
        for cache in (
            self._previous_stepper_status_pos_perf_c,
            self._previous_servo_status_pos_perf_c,
        ):
            cache.clear()

    def _init_handlers(self):

        def handle_servo_move(motor: Motor, position):
            steps = self._make_servo_move_steps(motor, position)
            return self._start_sequence(MotorSteps(f"move_servo_{motor.name}", steps))

        def set_load_pellet_proc(proc):
            if isinstance(proc, MotorSteps) and not proc.is_empty:
                self._load_pellet = proc
            else:
                logger.warning("set_load_pellet_proc: empty proc: %s", proc)
            return True

        def set_send_pellet_proc(proc):
            if isinstance(proc, MotorSteps) and not proc.is_empty:
                self._send_pellet = proc
            else:
                logger.warning("set_send_pellet_proc: empty proc: %s", proc)
            return True

        def set_cover_pellet_proc(proc):
            if isinstance(proc, MotorSteps) and not proc.is_empty:
                self._cover_pellet = proc
            else:
                logger.warning("set_cover_pellet_proc: empty proc: %s", proc)
            return True

        def set_release_pellet_proc(proc):
            if isinstance(proc, MotorSteps) and not proc.is_empty:
                self._release_pellet = proc
            else:
                logger.warning("set_release_pellet_proc: empty proc: %s", proc)
            return True

        def set_move_retract_proc(proc):
            prev, self._move_retract = self._move_retract, proc
            logger.verbose("replaced retract proc by %s (prev=%s)", proc, prev)
            return True

        def pulse_output(data):
            # At most once: when an ack goes missing the board has most likely
            # pulsed, so a lost ack is logged and skipped (_skip_lost_ack),
            # never re-sent. If the command frame itself was lost, the trial
            # goes on unstimulated: no ASSERTED status for that uuid, no NI edge.
            self._prev_command_skips_retry = True
            self._prev_command_timeout = _STIM_ACK_TIMEOUT_S
            return self._interface.pulse_digital_output(DigitalOutputs(data[0]), data[1])

        def apply_set_or_move(func, motor, *args, **kwargs):
            has_relative = "relative" in kwargs
            is_relative = has_relative and kwargs["relative"]
            end = None
            if motor is not None:
                cfg = self._motor_configs[motor]
                # A move's ack is due after its own profile (motion_deadline); an
                # explicit uuid_ack_timeout in motor_config.yaml still wins.
                deadline, end = self._move_deadline(motor, args[0] if args else math.nan,
                                                    relative=is_relative)
                if cfg.uuid_ack_timeout is not None:
                    self._prev_command_timeout = cfg.uuid_ack_timeout
                elif deadline is not None:
                    self._prev_command_timeout = deadline
            self._prev_command_is_relative = is_relative
            result = func(*args, **kwargs) if motor is None else self._write_motion(func, *args, **kwargs)
            if motor is not None and result:
                self._commanded_pos[motor] = end
            return result

        def send_delay(duration):
            self._prev_command_timeout = self._timed_ack_timeout(duration)
            return self._interface.delay(duration)

        def play_tone(data):
            frequency, duration_ms = data if isinstance(data, tuple) else (data, 500)
            self._prev_command_timeout = self._timed_ack_timeout(duration_ms / 1000.0)
            self._prev_command_skips_retry = True  # at most once: the animal must not hear it twice
            return self._interface.emit_tone(frequency, duration_ms)

        def send_fixed_xyz(_):
            deadline, ends = self._fixed_xyz_deadline()
            if deadline is not None:
                self._prev_command_timeout = deadline
            result = self._write_motion(self._interface.fixed_position)
            if result:
                self._commanded_pos.update(ends)
            return result

        # Initialize command handlers lookup table
        self._command_handlers = {
            SystemCommandKind.REQUEST_VERSION:
                lambda data: self._interface.request_version(),

            SystemCommandKind.BOARD_REBOOT: self._interface.board_reboot,

            SystemCommandKind.MOVE_LOAD_SERVO: partial(handle_servo_move, Motor.PELLET_LOAD_SERVO),

            SystemCommandKind.MOVE_COVER_SERVO: partial(handle_servo_move, Motor.PELLET_COVER_SERVO),

            SystemCommandKind.SET_X: partial(apply_set_or_move, self._interface.set_motor_x, None),

            SystemCommandKind.SET_Y: partial(apply_set_or_move, self._interface.set_motor_y, None),

            SystemCommandKind.SET_Z: partial(apply_set_or_move, self._interface.set_motor_z, None),

            SystemCommandKind.MOVE_X: partial(apply_set_or_move, self._interface.move_motor_x,
                                              Motor.PELLET_X_MOTOR),

            SystemCommandKind.MOVE_Y: partial(apply_set_or_move, self._interface.move_motor_y,
                                              Motor.PELLET_Y_MOTOR),

            SystemCommandKind.MOVE_Z: partial(apply_set_or_move, self._interface.move_motor_z,
                                              Motor.PELLET_Z_MOTOR),

            # NB: at the moment SEND_TO_LIMITS == SEND_HOME basically
            SystemCommandKind.SEND_TO_LIMITS:
                lambda data: self._start_sequence(MotorSteps(
                    "send_to_limits",
                    [{"home": d}
                     for d in (data if isinstance(data, (list, tuple)) else [data])
                     ]
                )),

            SystemCommandKind.SEND_HOME:
                lambda _: self._start_sequence(MotorSteps(
                    "send_home",
                    [{"home": m} for m in (Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR, Motor.PELLET_X_MOTOR)]
                )),

            # NB: only used by test and can_console, we should always use SEND_PELLET instead.
            SystemCommandKind.SEND_FIXED_XYZ: send_fixed_xyz,

            # NB: the following sequences are using "predefined" move,
            # that are below automatically handled for possible servo attach/detach
            SystemCommandKind.LOAD_PELLET: lambda _: self._start_sequence(self._load_pellet),
            SystemCommandKind.SEND_PELLET: self._start_send_pellet_sequence,

            SystemCommandKind.RELEASE_PELLET: lambda _: self._start_sequence(self._release_pellet),
            SystemCommandKind.COVER_PELLET: lambda _: self._start_sequence(self._cover_pellet),

            SystemCommandKind.SEND_RETRACT: lambda _: self._start_sequence(self._move_retract),

            SystemCommandKind.DELAY: send_delay,

            SystemCommandKind.READ_MOTOR_CONFIGURATION: self._interface.request_motor_config,

            SystemCommandKind.WRITE_MOTOR_CONFIGURATION: self._handle_write_motor_configuration,

            SystemCommandKind.SET_LOAD_PELLET_PROCEDURE: set_load_pellet_proc,

            SystemCommandKind.SET_SEND_PELLET_PROCEDURE: set_send_pellet_proc,

            SystemCommandKind.SET_COVER_PELLET_PROCEDURE: set_cover_pellet_proc,

            SystemCommandKind.SET_RELEASE_PELLET_PROCEDURE: set_release_pellet_proc,

            SystemCommandKind.SET_MOVE_RETRACT_PROCEDURE: set_move_retract_proc,


            SystemCommandKind.SET_DIGITAL_OUTPUT:
                lambda data: self._interface.set_digital_output(DigitalOutputs(data[0]), data[1]),

            SystemCommandKind.PULSE_DIGITAL_OUTPUT: pulse_output,

            SystemCommandKind.SET_ANALOG_OUTPUT:
                lambda data: self._interface.set_analog_output(AnalogOutputs(data[0]), data[1]),

            SystemCommandKind.SET_RGB_LED:
                lambda data: self._interface.set_color_led(data[0], data[1], data[2]),

            SystemCommandKind.PLAY_TONE: play_tone,

            SystemCommandKind.SET_MOTOR_DRIFT: self._interface.set_motors_drift,
            SystemCommandKind.SET_AUTO_CORRECT_DRIFT: self._interface.set_auto_correct_motor_drift,

            SystemCommandKind.SERVO_ATTACH: self._interface.servo_attach,
            SystemCommandKind.SERVO_DETACH: self._interface.servo_detach,

        }

        # Initialize data / response handlers lookup table

        def handle_motor_config(m: Union[StepperConfig, ServoConfig]):
            # do we want to:
            #   self._motor_configs[m.motor] = m
            # as we do for written motor configs ? but probably better to not do it here.
            self._api.send_message(SystemStatusMessageKind.MOTOR_CONFIGURATION, m)

        previous_stimuli_data_perf_c = (None, -math.inf)
        def handle_stimuli_msg(m):
            nonlocal previous_stimuli_data_perf_c
            new_data = [m.stimulus_1, m.stimulus_2, m.stimulus_3, m.stimulus_4]
            prev_data, prev_perf_c = previous_stimuli_data_perf_c
            p_now = get_perf_now()
            if new_data != prev_data or p_now - prev_perf_c > self.same_data_refresh_delay:
                previous_stimuli_data_perf_c = (new_data, p_now)
                self._api.send_message(SystemStatusMessageKind.STIMULUS_INPUTS, new_data)

        previous_tone_state = None
        previous_tone_remaining_ms = 0
        previous_tone_report_perf_c = -math.inf
        def handle_tone_msg(m):
            nonlocal previous_tone_state
            nonlocal previous_tone_remaining_ms
            nonlocal previous_tone_report_perf_c
            remaining_ms = int(m.time_remaining_ms)
            new_state = (int(m.frequency_hz), int(remaining_ms > 0))
            p_now = get_perf_now()
            restarted = (
                remaining_ms > 0
                and previous_tone_remaining_ms > 0
                and remaining_ms > previous_tone_remaining_ms
            )
            if (
                new_state != previous_tone_state
                or restarted
                or p_now - previous_tone_report_perf_c
                > self.same_data_refresh_delay
            ):
                self._api.send_message(SystemStatusMessageKind.TONE_STATUS, m)
                previous_tone_report_perf_c = p_now
            previous_tone_state = new_state
            previous_tone_remaining_ms = remaining_ms

        prev_color_led = (None, -math.inf)
        def handle_color_led(m: ColorLed):
            nonlocal prev_color_led
            new_data = (m.red, m.green, m.blue)
            p_now = get_perf_now()
            prev_data, prev_perf_c = prev_color_led
            if new_data != prev_data or p_now - prev_perf_c > self.same_data_refresh_delay:
                self._api.send_message(SystemStatusMessageKind.COLOR_LED, m)
                prev_color_led = (new_data, p_now)

        self._data_handlers = {
            Status: _no_op_handler,  # No-op for Status messages
            Tone: handle_tone_msg,
            ColorLed: handle_color_led,
            AnalogOutput: _no_op_handler,

            PelletDigitalInputs: handle_stimuli_msg,

            StepperStatus: self._report_stepper_status,

            ServoStatus: self._report_servo_status,

            StepperConfig: handle_motor_config,
            ServoConfig: handle_motor_config,

            Version: lambda message: \
                self._api.send_message(SystemStatusMessageKind.FIRMWARE_VERSION, message.version),

            BoardTimeSync: lambda message: self._api.send_message(
                SystemStatusMessageKind.BOARD_TIME_SYNC, message,
            ),
            BoardCapabilities: lambda message: self._api.send_message(
                SystemStatusMessageKind.BOARD_CAPABILITIES, message,
            ),
            PelletBootChainReport: lambda message: self._api.send_message(
                SystemStatusMessageKind.PELLET_BOOT_CHAIN, message,
            ),
            DigitalPulseStatus: lambda message: self._api.send_message(
                SystemStatusMessageKind.DIGITAL_PULSE_STATUS, message,
            ),
            PressureReading: lambda message: self._api.send_message(
                SystemStatusMessageKind.PRESSURE_READING, message,
            ),
            SyncClapObservation: lambda message: self._api.send_message(
                SystemStatusMessageKind.SYNC_CLAP_OBSERVATION, message,
            ),
            SyncBarcodeReport: lambda message: self._api.send_message(
                SystemStatusMessageKind.SYNC_BARCODE_REPORT, message,
            ),
            IoDigitalState: lambda message: self._api.send_message(
                SystemStatusMessageKind.IO_DIGITAL_STATE, message,
            ),
            IoAnalogBlock: lambda message: self._api.send_message(
                SystemStatusMessageKind.IO_ANALOG_BLOCK, message,
            ),
            IoAnalogStopped: lambda message: self._api.send_message(
                SystemStatusMessageKind.IO_ANALOG_STOPPED, message,
            ),
            IoPulseStatus: lambda message: self._api.send_message(
                SystemStatusMessageKind.IO_PULSE_STATUS, message,
            ),
            IoCommandResult: lambda message: self._api.send_message(
                SystemStatusMessageKind.IO_COMMAND_RESULT, message,
            ),
            IoModuleState: lambda message: self._api.send_message(
                SystemStatusMessageKind.IO_MODULE_STATE, message,
            ),

            StepperFault: self._handle_stepper_fault,

            Acknowledge: self._handle_ack,
        }

    @property
    def writer_watchdog_perf_c(self) -> float:
        return self._commands_handler_watchdog_perf_c

    @property
    def motion_possibly_in_flight(self) -> bool:
        """A motion command is not finished, or a stepper frame awaits its ack, since the last ESTOP.

        True from the moment a motion command is accepted (before any frame of it is
        written), while it is queued, between a sequence's frames and while a stepper
        frame awaits its ack, until the command is acknowledged or refused. A teardown
        that finds it False cannot be raced by a frame of a command already accepted.
        A written ESTOP makes it False until the next motion command.
        """
        if self._stopped_since_motion:
            return False
        return bool(self._motion_tokens) or self.stepper_frame_in_flight

    @property
    def stepper_frame_in_flight(self) -> bool:
        """A stepper frame was sent and its ack has not arrived (the narrower check)."""
        if self._stopped_since_motion:
            return False
        return any(
            board.uuid is not None and board.stepper_motion
            for board in tuple(self._boards_pending_ctx.values())
        )

    def _acknowledge_command(self, token: object, *, perf_c: float = math.nan):
        self._motion_tokens.discard(token)
        super()._acknowledge_command(token, perf_c=perf_c)

    def _refuse_command(self, refusal) -> None:
        self._motion_tokens.discard(refusal.token)
        super()._refuse_command(refusal)

    @property
    def stepper_motion_safety(self) -> bool:
        """The board advertises capability bit 9 (pellet 2.4.0) and the interface can send
        STEPPER_STOP: every stop is then an all-axes STOP, not an ESTOP."""
        return getattr(self._interface, "has_stepper_motion_safety", False) is True

    def estop(self, reason: str) -> bool:
        """Stop every pellet stepper now: one stop frame, written from the calling thread.

        The frame is an all-axes STEPPER_STOP on a board with capability bit 9 (pellet
        2.4.0), and ESTOP otherwise (_write_estop picks it). STOP needs no release and is
        ACKed (uuid STEPPER_STOP_UUID); ESTOP latches until release_estop.

        Fire and forget: nothing waits for an ack (ESTOP has none; STOP's is only
        logged), it is never re-sent, and it does not wait behind the command
        awaiting its ack (it is not queued at all). A dead bus is logged and
        swallowed. Then the command loop ends what was stopped: the command in
        flight and every queued motion command are refused with the stop's
        reason, so their waiters and tokens end. Returns whether the frame reached the bus.

        No motion accepted before this call is written after the frame (_begin_stop).
        Before the write it waits for at most one motion frame already being written,
        and no longer than _STOP_WRITE_WAIT_S; never for an ack, a delay or a recorder.
        """
        generation = self._begin_stop(reason)
        sent = self._write_estop(True, reason)
        try:
            # Not _put_to_cmd_queue: no shutdown check and no liveness raise.
            # A disconnect clears what is pending anyway. Queued before the listeners
            # run, so the stopped move ends "stopped", not refused by the latched
            # board's -EPERM ack on its next status tick.
            self._commands_queue.put((_estop_abort, (generation, str(reason)), None))
        except Exception:
            logger.exception("Could not queue the ESTOP's clean-up")
        self._notify_estop(reason, sent)
        return sent

    @property
    def stop_generation(self) -> int:
        """Counts the stops begun. Read before deciding to release, and given to release_estop:
        a stop made after it was read is then not released."""
        return self._stop_generation

    @property
    def motion_held(self) -> bool:
        """A stop was made and not released: no motion frame and no sequence step is written."""
        return self._stop_generation != self._stop_released_generation

    def release_estop(self, generation: Optional[int] = None) -> None:
        """Queue the release of stop `generation` (the latest when not given), so it takes
        effect after everything queued before it.

        The board refuses every move and home with -EPERM while latched, so a
        home must follow a release. Queued, not written at once: the loop has
        then dropped what the ESTOP stopped before the latch comes off. A stop made
        since is not released: the loop drops the release, and refuses the home behind it.
        """
        if generation is None:
            generation = self._stop_generation
        self._put_to_cmd_queue((_estop_release, int(generation), None))

    def _begin_stop(self, reason: str) -> int:
        """Hold all motion from here on, then let a motion frame being written finish.

        Runs before the stop is written. Returns the stop's generation."""
        with self._stop_state_lock:
            self._stop_generation += 1
            self._stop_reason = str(reason)
            generation = self._stop_generation
        if self._motion_write_lock.acquire(timeout=_STOP_WRITE_WAIT_S):
            self._motion_write_lock.release()
        else:
            with self._stop_state_lock:
                self._stop_overtook_write = True
        return generation

    def _finish_stop(self, generation: int) -> None:
        """The loop has ended everything accepted before stop `generation`."""
        with self._stop_state_lock:
            self._stop_cleaned_generation = max(self._stop_cleaned_generation, generation)
            if not self.hold_until_release and generation == self._stop_generation:
                self._stop_released_generation = generation

    def _write_motion(self, write: Callable[..., bool], *args, **kwargs) -> bool:
        """Write one frame that can move something, unless a stop has begun (_MotionHeld).

        The one way to write motion: first frames, next steps and retries. The check and the
        write are under the lock a stop waits for, so the frame goes out before the stop or
        not at all. Only when the write outlasts that wait can it follow the stop; it is then
        stopped again at once, and kept awaited until a stop was written (_end_stopped_commands).
        """
        late = False
        try:
            with self._motion_write_lock:
                with self._stop_state_lock:
                    if self.motion_held:
                        raise _MotionHeld(self._stop_reason)
                    self._stop_overtook_write = False
                try:
                    return write(*args, **kwargs)
                finally:
                    with self._stop_state_lock:
                        late = self._stop_overtook_write
                        self._motion_after_stop = self._motion_after_stop or late
        finally:
            if late:
                self._write_estop(True, f"a motion frame followed the stop ({self._stop_reason})")

    def _release_stop(self, generation: int) -> None:
        """Write the ESTOP release and allow motion, unless another stop was made since."""
        with self._motion_write_lock:
            with self._stop_state_lock:
                current = generation == self._stop_generation and generation <= self._stop_cleaned_generation
                self._stop_overtook_write = False
            if current:
                self._write_estop(False, "released before a home")
            with self._stop_state_lock:
                late = current and self._stop_overtook_write
                if current and generation == self._stop_generation:
                    self._stop_released_generation = generation
        if late:
            self._write_estop(True, f"a release followed the stop ({self._stop_reason})")
        if not current:
            logger.error("Pellet stop not released: the stage was stopped again (%s)", self._stop_reason)

    # -- per-move ack deadlines (motion_deadline) ------------------------------------

    def _forget_commanded_positions(self) -> None:
        self._commanded_pos = {motor: math.nan for motor in _XYZ}

    def _profile(self, motor: Motor, distance: float, *, home: bool = False, rate=None) -> Optional[float]:
        config = self._motor_configs.get(motor)
        if config is None:
            return None
        velocity = config.homing_velocity if home else config.maximum_velocity
        if rate is not None:
            velocity = float(rate) / 100.0 * velocity
        return profile_time(distance, velocity, config.maximum_acceleration)

    def _timed(self, deadline: Optional[float], axes: str, distances, profile: Optional[float]) -> Optional[float]:
        """Record the frame's expected timing for its log line; the deadline, or None when
        profile deadlines are off (the fixed default timeout applies)."""
        if not self.profile_ack_deadlines:
            deadline = None
        self._pending_motion_info = {
            "axes": axes,
            "distance_mm": ",".join(f"{d:.3f}" for d in distances),
            "profile_s": profile,
            "deadline_s": deadline,
        }
        return deadline

    def _move_deadline(self, motor: Motor, target, *, relative: bool = False,
                       home: bool = False) -> Tuple[Optional[float], float]:
        """(ack deadline in s or None, where the axis ends) of a move of `motor` to `target`.

        The move starts where the axis was last commanded; from an unknown start
        it is given the full travel (_STEPPER_MAX_POS). A home is always given the
        full travel, at the homing speed with no ramp: it runs until the switch
        closes, from wherever the carriage really is (lost steps). It ends at 0.
        `target` may be a (position, rate %) pair.
        """
        axis = "XYZ"[_XYZ.index(motor)] if motor in _XYZ else str(motor)
        if home:
            config = self._motor_configs.get(motor)
            velocity = None if config is None else config.homing_velocity
            deadline = None if velocity is None else home_deadline(velocity, _STEPPER_MAX_POS)
            profile = None if velocity is None else home_time(velocity, _STEPPER_MAX_POS)
            return self._timed(deadline, axis, (_STEPPER_MAX_POS,), profile), 0.0
        rate = None
        if isinstance(target, tuple) and len(target) == 2:
            target, rate = target
        start = self._commanded_pos.get(motor, math.nan)
        try:
            target = float(target)
        except (TypeError, ValueError):
            target = math.nan
        end = start + target if relative else target
        distance = abs(end - start) if math.isfinite(start) and math.isfinite(end) else _STEPPER_MAX_POS
        profile = self._profile(motor, distance, rate=rate)
        return self._timed(ack_deadline(profile), axis, (distance,), profile), end

    def _fixed_xyz_deadline(self) -> Tuple[Optional[float], Dict[Motor, float]]:
        """SEND_TO_FIXED_XYZ moves the axes one after another, one state per status tick:
        the sum of their profiles plus the ticks (fixed_xyz_deadline)."""
        profiles, distances, ends = [], [], {}
        for motor, end in zip(_XYZ, self._last_send_pos):
            start = self._commanded_pos.get(motor, math.nan)
            known = math.isfinite(start) and math.isfinite(end)
            distance = abs(end - start) if known else _STEPPER_MAX_POS
            profiles.append(self._profile(motor, distance))
            distances.append(distance)
            ends[motor] = end if math.isfinite(end) else math.nan
        deadline = fixed_xyz_deadline(profiles)
        total = None if deadline is None else sum(profiles)
        return self._timed(deadline, "XYZ", distances, total), ends

    def _compound_step_deadline(self, step: Dict[str, Any]) -> Tuple[Optional[float], Dict[Motor, float]]:
        """The ack deadline of a sequence's stepper step, and where its axes end; (None, {}) otherwise."""
        self._pending_motion_info = None
        for key, motor in (('x', Motor.PELLET_X_MOTOR), ('y', Motor.PELLET_Y_MOTOR), ('z', Motor.PELLET_Z_MOTOR)):
            if key in step:
                deadline, end = self._move_deadline(motor, _to_tuple(step[key]))
                if step.get("save_as_fixed", False):
                    # Only the send position is stored (firmware 2.3.1, stepper.c:87-90).
                    return deadline, {}
                return deadline, {motor: end}
            if f'{key}_rel' in step:
                deadline, end = self._move_deadline(motor, step[f'{key}_rel'], relative=True)
                return deadline, {motor: end}
            if f'send_{key}_rel' in step:
                base = self._last_send_pos["xyz".index(key)]
                deadline, end = self._move_deadline(motor, base + step[f'send_{key}_rel'])
                return deadline, {motor: end}
        if 'home' in step:
            deadline, end = self._move_deadline(step['home'], 0.0, home=True)
            return deadline, {step['home']: end}
        predefined = step.get('predefined')
        if predefined == 'send':
            return self._fixed_xyz_deadline()
        if predefined == 'home':  # replaced by one home per axis, Y first
            deadline, end = self._move_deadline(Motor.PELLET_Y_MOTOR, 0.0, home=True)
            return deadline, {Motor.PELLET_Y_MOTOR: end}
        return None, {}

    def _timed_ack_timeout(self, duration_s) -> float:
        """The ack timeout of a DELAY or TONE: the board acknowledges both when they end
        (pellet 2.4.0, modules/status.c and tone.c), so their duration plus the usual timeout."""
        return float(duration_s) + self.default_command_ack_timeout_duration

    def _log_ack_timing(self, outcome: str, board_ctx: _BoardPendingContext, p_now: float, level: int) -> None:
        """One parseable line per stepper frame, acked or past its deadline (documented in
        docs/linux-install/runtime-configuration.md):

            pellet-ack-timing outcome=acked command=MOVE_Z axes=Z distance_mm=14.500
                profile_s=0.440 deadline_s=0.884 elapsed_s=0.452
        """
        info = board_ctx.motion_info or {}

        def number(value):
            return "nan" if value is None or not math.isfinite(value) else f"{value:.3f}"

        logger.log(
            level,
            "pellet-ack-timing outcome=%s command=%s axes=%s distance_mm=%s profile_s=%s deadline_s=%s elapsed_s=%s",
            outcome, getattr(board_ctx.kind, "name", board_ctx.kind), info.get("axes", "?"),
            info.get("distance_mm", "nan"), number(info.get("profile_s")),
            number(board_ctx.ack_timeout_used), number(p_now - board_ctx.sent_perf),
        )

    def _write_stepper_stop(self, reason: str, *, quiet: bool = False) -> bool:
        """An all-axes STEPPER_STOP; one immediate retry of a failed write, as for ESTOP.
        quiet: a routine stop (teardown with nothing moving), logged below ERROR."""
        sent = False
        after_motion = self._motion_after_stop  # this stop begins after that frame
        for attempt in (1, 2):
            try:
                sent = bool(self._interface.stepper_stop(_STOP_ALL_AXES))
            except Exception as err:
                logger.error("Could not write the pellet STOP frame (attempt %s/2): %s", attempt, err)
            if sent:
                break
        if sent:
            self._stop_acks_outstanding += 1
            self.last_stop_frame = "STOP"
            self._stopped_since_motion = True
            if after_motion:
                self._motion_after_stop = False
            self._forget_commanded_positions()  # where a stop left the axes is not known
            (logger.info if quiet else logger.error)("Pellet STOP (all axes) sent: %s", reason)
        elif quiet:
            # The teardown stop: nothing was moving, and an ESTOP would latch, so none follows.
            logger.warning("Pellet STOP NOT SENT (bus write failed): %s", reason)
        else:
            logger.error("Pellet STOP NOT SENT (bus write failed), trying ESTOP: %s", reason)
        return sent

    def _write_estop(self, asserted: bool, reason: str) -> bool:
        """Write a stop (asserted) or the ESTOP release. The one place that picks the frame:
        an all-axes STEPPER_STOP when the board has bit 9 (falling back to ESTOP if it cannot
        be written), ESTOP otherwise. The release is always ESTOP(0): harmless on a board
        that is not latched, and needed by one that is."""
        if asserted and self.stepper_motion_safety and self._write_stepper_stop(reason):
            self._stop_io_modules(reason)
            return True
        estop = getattr(self._interface, "estop", None)
        sent = False
        after_motion = self._motion_after_stop
        # One immediate retry of a failed write: the frame latches and is idempotent.
        # This is not a re-send of a frame that went out.
        for attempt in (1, 2):
            try:
                if estop is None:
                    raise RuntimeError(f"{type(self._interface).__name__} cannot send an ESTOP")
                sent = bool(estop(asserted))
            except Exception as err:
                logger.error("Could not write the pellet ESTOP %s frame (attempt %s/2): %s",
                             "assert" if asserted else "release", attempt, err)
            if sent or estop is None:
                break
        if asserted and sent:
            self.last_stop_frame = "ESTOP"
            self._stopped_since_motion = True
            if after_motion:
                self._motion_after_stop = False
            self._forget_commanded_positions()  # where a stop left the axes is not known
        if asserted:
            logger.error("Pellet ESTOP %s: %s", "sent" if sent else "NOT SENT (bus write failed)", reason)
            self._stop_io_modules(reason)
        elif sent:
            logger.notice("Pellet ESTOP released: %s", reason)
        else:
            logger.error("Pellet ESTOP release NOT SENT (bus write failed): %s", reason)
        return sent

    def _stop_io_modules(self, reason: str) -> None:
        """Every pellet stop also stops the IO modules (Ben, 2026-12-09), right after the pellet's
        frame, also when that frame could not be written. Their frames go on a thread of their own,
        so this never waits for the bus or an ack. The pellet's next written release takes it off."""
        bank = self.io_modules
        if bank is None:
            return
        try:
            bank.follow_pellet_stop(reason)
        except Exception:  # the pellet's stop is already written; nothing here may undo it
            logger.exception("The IO modules could not follow the pellet stop (%s)", reason)

    def _notify_estop(self, reason: str, sent: bool) -> None:
        callback = self._estop_callback
        if callback is None:
            return
        try:
            callback(str(reason), _XYZ, bool(sent))
        except Exception:
            logger.exception("ESTOP listener failed")

    def _estop_in_loop(self, reason: str, cur_commands: list, *, before_clean_up=None) -> None:
        """An ESTOP the command loop itself decided on: write it first, then end what it stopped.

        before_clean_up runs after the frame and the listeners: a refusal that
        decided the stop reaches its waiters only once the stage is stopped.
        """
        generation = self._begin_stop(reason)
        sent = self._write_estop(True, reason)
        # Motion stays held until the loop has read what was queued before the stop.
        self._commands_queue.put((_estop_abort, (generation, None), None))
        self._notify_estop(reason, sent)
        if before_clean_up is not None:
            before_clean_up()
        self._end_stopped_commands(reason, cur_commands)

    def _end_stopped_commands(self, reason: str, cur_commands: list) -> None:
        """End, with the ESTOP's reason, the pellet command in flight and every queued motion command.

        Runs on the command loop. Each command that has a token is refused
        (COMMAND_REFUSED, error -EPERM, estop_reason set): never acknowledged,
        never re-sent, its remaining steps dropped. Commands that move nothing
        (SETs, tones, LEDs) stay queued.

        A stepper frame that went out after the stop, and that no later stop could be
        written for, stays awaited: its deadline stops the stage again.
        """
        board = self._boards_pending_ctx[Target.PELLET_DEVICE]
        if self._motion_after_stop:
            self._write_estop(True, f"a motion frame followed the stop ({reason})")
        still_awaited = self._motion_after_stop and board.uuid is not None and board.stepper_motion
        if board.uuid is not None and not still_awaited:
            self._remember_stopped_uuid(board.uuid)  # the board's late ACK for it is expected
        held_set = board.busy_set_entry  # a SET moves nothing: it stays queued
        token = None if held_set is not None else board.ctx
        board.busy_set_entry = None
        board.busy_set_due = math.inf
        board.busy_set_retries = 0
        command_class, motors, step = _classify_sent_frame(board.prev_command)
        kind = board.kind
        dropped = len(board.compound_steps or [])
        was_engaged = board.uuid_ack_timeout_engaged and not still_awaited
        board.ctx = None
        board.compound_steps = None
        if not still_awaited:
            board.kind = None
            board.uuid = None
            board.prev_command = None
            board.prev_command_relative = False
            board.prev_command_skips_retry = False
            board.last_stim_output = None
            board.repeated_command_count = 0
            board.stepper_motion = False
            board.uuid_ack_timeout_engaged = False
        if was_engaged and not any(b.uuid_ack_timeout_engaged for b in self._boards_pending_ctx.values()):
            self.property_changed(self.UUID_ACK_TIMEOUT_ENGAGED, False, True)
        if token is not None:
            logger.error("ESTOP ended %s (context=%s), dropping %s remaining step(s)", kind, token, dropped)
            self._refuse_command(CommandRefusal(
                token=token, error=EPERM, command=kind, step=step,
                command_class=command_class, motors=motors, perf_c=get_perf_now(),
                estop_reason=str(reason), motion_safety=self.stepper_motion_safety,
            ))
        kept = []
        for entry in cur_commands:
            entry_kind, data, ctx = entry[0], entry[1], entry[2]
            inner = data[0] if entry_kind in (_next_compound, _retry_compound, _retry_full) else entry_kind
            moves = entry_kind in (_next_compound, _retry_compound) or inner in _MOTION_COMMANDS
            if not moves:
                kept.append(entry)
                continue
            self._refuse_unsent_motion(inner, ctx, reason)
        if held_set is not None:
            kept.insert(0, held_set)
        cur_commands[:] = kept

    def _refuse_unsent_motion(self, kind, ctx, reason: str) -> None:
        logger.error("ESTOP dropped queued %s (context=%s)", getattr(kind, "name", kind), ctx)
        if ctx is not None:
            self._refuse_command(CommandRefusal(
                token=ctx, error=EPERM, command=kind, step=getattr(kind, "name", str(kind)),
                command_class=RefusedCommandClass.OTHER, perf_c=get_perf_now(),
                estop_reason=str(reason), motion_safety=self.stepper_motion_safety,
            ))

    def _end_command_stopped_before_send(self, board: _BoardPendingContext, kind, ctx, cur_commands: list) -> None:
        """A stop began after the loop took this command or step, before its frame was written."""
        self._compound_movement = None
        self._prev_command = None
        board.kind = kind
        board.ctx = ctx
        self._end_stopped_commands(self._stop_reason, cur_commands)

    def set_reader_watchdog(self, stamp: Callable[[], float]) -> None:
        """How to read the CAN reader thread's stamp. That thread is ``DeviceConnection``'s, not
        this class's, and the IO supervisor counts a reader it cannot read as stale."""
        self._reader_watchdog = stamp
        supervisor = self._io_supervisor
        if supervisor is not None:
            supervisor.reader_stamp = stamp

    def _start_io_supervisor(self) -> None:
        bank = self.io_modules
        if bank is None:
            return
        for board in bank.boards():
            board.last_frame_host_perf = None  # a frame of the last connection says nothing of this one
            board.control.reopen()  # the last supervisor's stop closed it
        interface = self._interface
        self._io_supervisor = IoModuleSupervisor(
            bank,
            reader_stamp=self._reader_watchdog,
            writer_stamp=lambda: self._commands_handler_watchdog_perf_c,
            post=self._post_io_source,
            request_capabilities=interface.request_capabilities,
            request_clock_sync=interface.request_clock_sync,
        )
        self._io_supervisor.start()

    def _put_to_cmd_queue(self, obj):
        if self._want_exit.is_set():
            logger.warning("Ignoring CAN command while device is shutting down")
            return
        cmd_thread = self._commands_handler_thread
        # cmd thread is started on connect()
        if cmd_thread is not None and not cmd_thread.is_alive():
            raise RuntimeError("CAN command handler thread not anymore alive: %s", cmd_thread)
        self._commands_queue.put(obj)

    def _execute_if_active(self, func, *args, **kwargs):
        with self._command_execution_lock:
            if self._want_exit.is_set():
                return _shutdown_requested
            try:
                return func(*args, **kwargs)
            except _MotionHeld:
                return _stopped_before_send

    def _check_pellet_status_age(self):
        logger.verbose("running")
        while not self._want_exit.wait(1):  # no need check more often
            p_now = get_perf_now()
            if p_now >= self._next_clock_sync_perf:
                self._next_clock_sync_perf = p_now + 30.0
                request_sync = getattr(self._interface, "request_clock_sync", None)
                if request_sync is not None:
                    try:
                        if not request_sync():
                            logger.debug("Pellet-board clock synchronization unavailable")
                    except Exception:
                        logger.exception("Could not request pellet-board clock synchronization")
            boards_timeout = self.default_board_status_timeout_delay  # re-read
            pellet_age = p_now - self._interface.pellet_status_perf_c
            check_pellet = self.is_target_required(Target.PELLET_DEVICE)
            if check_pellet and pellet_age > boards_timeout / 2:
                logger.verbose("pellet_status_age=%.1f", pellet_age)
            self.pellet_status_timeout_engaged = check_pellet and pellet_age > boards_timeout
        logger.verbose("exiting")

    def _command_handler(self):
        try:
            self.__command_handler()
        except BaseException as err:
            logger.exception("command handler crashed: %s", err)
            # Nothing else stops the stage: a crash is not recovered and starts no teardown,
            # and with the loop gone no ack timeout can fire for the frame in flight.
            try:
                if self.motion_possibly_in_flight:
                    self.estop(f"the CAN command loop failed during a move ({err.__class__.__name__})")
            except Exception:
                logger.exception("Pellet ESTOP after the command handler crash failed")
            failure = getattr(err, "can_failure", None)
            if failure is None:
                failure = CanFailure(
                    CanFailureKind.COMMAND,
                    str(err) or err.__class__.__name__,
                )
            callback = self._failure_callback
            if callback is not None:
                try:
                    callback(failure)
                except Exception:
                    logger.exception("Failed to report terminal CAN failure")
            callback = self._shutdown_callback
            if callback is not None:
                try:
                    callback(f"CAN command handler failure: {err}")
                except Exception:
                    logger.exception("Failed to request CAN safety shutdown")
            raise

    def __command_handler(self):
        cur_commands = []
        t_perf_last_command_with_uuid = None
        input_q = self._commands_queue
        has_read_from_queue = False
        boards_pending_ctx = self._boards_pending_ctx

        def boards_has_ack_timeout_engaged():
            for board in boards_pending_ctx.values():
                if board.uuid_ack_timeout_engaged:
                    return True
            return False

        def sort_available_commands(r):
            k, d, c, perf_c = r  # kind data ctx perf
            t = self._find_command_next_board_target(k, d)
            b: _BoardPendingContext = self._boards_pending_ctx[t]
            return (0 if b.is_available() else 1, perf_c)

        p_before_loop = get_perf_now()
        while True:
            if self._want_exit.is_set():
                logger.verbose("CAN shutdown requested, exiting command loop")
                break
            if has_read_from_queue:
                input_q.task_done()
                has_read_from_queue = False

            p_now = get_perf_now()
            if __debug__ and os.getenv("_REACHAQ_SIMULATE_CAN_WRITER_THREAD_CRASH") == "1":
                if p_now > p_before_loop + int(os.getenv("_REACHAQ_SIMULATE_CAN_WRITER_THREAD_CRASH_TIMEOUT", "180")):
                    1 / 0

            # always update watchdog_perf_c:
            # NB: not using "p_now" but real time.perf_counter on purpose,
            # otherwise tests can fail because of patched/simulated one which is used.
            self._commands_handler_watchdog_perf_c = time.perf_counter()

            # don't loop too often, when nothing to do:
            if len(cur_commands) == 0 and all(board.is_available() for board in boards_pending_ctx.values()):
                timeout = 0.25
            else:
                timeout = 0.05  # there might be next-compound to execute, or wait for uuid-ack
            # what can anyway unblocks, is receiving anything, including _uuid_ack, in this input_q:
            try:
                raw = input_q.get(timeout=timeout)
            except queue.Empty:
                raw = None, None, None
                p_now = None
            else:
                has_read_from_queue = True
                p_now = time.perf_counter()
            if raw is None:
                input_q.task_done()
                logger.verbose("received exit sentinel, exiting main loop ..")
                break
            kind, data, ctx = raw
            if kind is _estop_abort:
                # The frame went out from the thread that called estop(). No reason: the loop
                # made the stop itself and has ended what it stopped. An earlier stop's entry
                # behind a later one's finds everything ended, and what followed is not its.
                generation, reason = data
                if generation > self._stop_cleaned_generation:
                    if reason is not None:
                        self._end_stopped_commands(reason, cur_commands)
                    self._finish_stop(generation)
                continue
            if kind is _estop_release:
                self._release_stop(data)
                continue
            if kind in _MOTION_COMMANDS and self.motion_held:
                # Refused as it is read, not kept waiting: it must not outlive the release.
                self._refuse_unsent_motion(kind, ctx, self._stop_reason)
                continue
            raw = kind, data, ctx, p_now
            if ctx is not None and p_now is not None:
                self._latency("dequeue", token=str(ctx), perf=p_now)
            found_board_with_uuid_ack = None
            refusal = None
            refused_entry = None
            if kind is _uuid_ack:
                msg_uuid, msg_perf_c, msg_error = data
                for target, board_ctx in boards_pending_ctx.items():
                    if board_ctx.uuid is not None and board_ctx.uuid == msg_uuid:
                        found_board_with_uuid_ack = board_ctx
                        ctx = board_ctx.ctx
                        if is_refusal(msg_error):
                            # Read before the resets below clear what was sent.
                            refusal = self._make_refusal(board_ctx, msg_error, msg_perf_c)
                            refused_entry = board_ctx.prev_command
                        else:
                            cur_commands.insert(0, (_uuid_ack, data, ctx, -math.inf))
                            board_ctx.busy_set_retries = 0
                            if board_ctx.stepper_motion:
                                # Timed to the reader's receive stamp, not to this loop (recheck M-2).
                                received = msg_perf_c if msg_perf_c and math.isfinite(msg_perf_c) else get_perf_now()
                                self._log_ack_timing("acked", board_ctx, received, logging.INFO)
                        board_ctx.uuid = None
                        board_ctx.stepper_motion = False
                        board_ctx.motion_info = None
                        board_ctx.repeated_command_count = 0
                        board_ctx.prev_command = None
                        board_ctx.last_stim_output = None
                        logger.debug("uuid_ack_perf_c=%.3f board=%s ctx=%s kind=%s",
                                     msg_perf_c, board_ctx.target, ctx, board_ctx.kind)
                        if board_ctx.skip_uuid_ack_perf_c:
                            board_ctx.skip_uuid_ack_perf_c = False
                        else:  # if board_ctx.ctx is not None and board_ctx.kind is not None:
                            board_ctx.uuid_ack_perf_c = msg_perf_c
                        if board_ctx.uuid_ack_timeout_engaged:
                            board_ctx.uuid_ack_timeout_engaged = False
                            if not boards_has_ack_timeout_engaged():
                                self.property_changed(
                                    self.UUID_ACK_TIMEOUT_ENGAGED,
                                    False,
                                    True,
                                )
                        break
                if found_board_with_uuid_ack is None:
                    if self._was_stopped(msg_uuid):
                        logger.info("The board ended a stopped command (uuid=%s) with %s",
                                    msg_uuid, board_error_name(msg_error) if msg_error else "0")
                    else:
                        logger.debug("skipping unknown CAN uuid: %s", data)
                    continue
                if refusal is not None:
                    if self._hold_busy_set(found_board_with_uuid_ack, refusal, refused_entry):
                        continue
                    if refusal.blocking_fault and not self._claim_stop(msg_uuid):
                        # Its fault frame already stopped the stage.
                        self._stop_refused_command(found_board_with_uuid_ack, refusal)
                    elif refusal.blocking_fault:
                        # Pellet 2.4.0 stopped the move itself; stop every axis (H1, H4).
                        self._estop_in_loop(
                            f"the board stopped {refusal.step} with {refusal.error_name}",
                            cur_commands,
                            before_clean_up=partial(
                                self._stop_refused_command, found_board_with_uuid_ack, refusal),
                        )
                    elif refusal.motion_may_continue:
                        self._estop_in_loop(
                            f"the board answered {refusal.error_name} to {refusal.step}"
                            " (an axis may still be moving)",
                            cur_commands,
                            before_clean_up=partial(
                                self._stop_refused_command, found_board_with_uuid_ack, refusal),
                        )
                    else:
                        self._stop_refused_command(found_board_with_uuid_ack, refusal)
                    continue
            else:
                if kind is not None:
                    target = self._find_command_next_board_target(kind, data)
                    board = boards_pending_ctx[target]
                    commands_for_board_waiting = any(
                        self._find_command_next_board_target(k, d) == target
                        for (k, d, _, _) in cur_commands
                    )
                    if not commands_for_board_waiting and board.is_available():
                        cur_commands.insert(0, raw)
                    else:
                        cur_commands.append(raw)
            #
            has_compound_left = any(
                board_ctx.compound_steps is not None and len(board_ctx.compound_steps) > 0
                for board_ctx in boards_pending_ctx.values()
            )
            #
            p_now = get_perf_now()
            retrying_board = None
            send_entry = send_return = None
            if kind is _uuid_ack or kind is not None:
                # ensure we don't try to retry a command when we got an uuid ack
                search_retry_boards = {}
            else:
                search_retry_boards = boards_pending_ctx
            for target, board_ctx in sorted(search_retry_boards.items(), key=lambda t: t[1].ack_perf_timeout):
                if board_ctx.uuid is None or p_now < board_ctx.ack_perf_timeout:
                    continue
                if (board_ctx.stepper_motion
                        and p_now < board_ctx.ack_perf_timeout + READER_SILENT_BACKSTOP_S
                        and (self._last_rx_perf < board_ctx.ack_perf_timeout or not input_q.empty())):
                    # Not until the reader has processed a frame read after the deadline, and
                    # what it queued has been read: a stall of the whole process delays the
                    # reader too, and must not stop a move whose ack is already on its way.
                    continue
                logger.warning(
                    "timeout waiting ack previous command: %s ; context=%s ; pending_uuid=%s",
                    board_ctx.kind,
                    board_ctx.ctx,
                    board_ctx.uuid,
                )
                if not board_ctx.uuid_ack_timeout_engaged:
                    # note: checking the "before" value doesn't really matter,
                    # given "property_changed" always relays the value to listeners.
                    before = boards_has_ack_timeout_engaged()
                    board_ctx.uuid_ack_timeout_engaged = True
                    self.property_changed(self.UUID_ACK_TIMEOUT_ENGAGED, True, before)
                board_ctx.repeated_command_count += 1
                if board_ctx.repeated_command_count >= self.default_command_ack_timeout_repeat_count:
                    err = RuntimeError(
                        f"Reached default_command_ack_timeout_repeat_count {board_ctx.repeated_command_count} on board {target}"
                    )
                    err.can_failure = CanFailure(
                        CanFailureKind.ACKNOWLEDGEMENT_TIMEOUT,
                        str(err),
                        command=board_ctx.kind,
                        context=None if board_ctx.ctx is None else str(board_ctx.ctx),
                    )
                    raise err
                if board_ctx.prev_command_skips_retry:
                    self._skip_lost_ack(board_ctx, p_now)
                    break  # only one board per pass, as for a retry
                if board_ctx.stepper_motion:
                    # Never re-sent: a stepper that has not acknowledged may still be
                    # moving, and the resend is answered -EBUSY while it runs on.
                    # Pellet firmware 2.3.1 has no motion timeout of its own.
                    kind_name = getattr(board_ctx.kind, "name", str(board_ctx.kind))
                    self._log_ack_timing("deadline_expired", board_ctx, p_now, logging.ERROR)
                    self._estop_in_loop(
                        f"{kind_name} was not acknowledged within {board_ctx.ack_timeout_used:.2f} s",
                        cur_commands,
                    )
                    break
                if board_ctx.prev_command_relative:
                    # TODO: should/could simply continue, probably, although surely only for retract command
                    err = RuntimeError(
                        f"Command {board_ctx.prev_command} uuid ack timed out ; refusing retry given relative."
                    )
                    err.can_failure = CanFailure(
                        CanFailureKind.ACKNOWLEDGEMENT_TIMEOUT,
                        str(err),
                        command=board_ctx.kind,
                        context=None if board_ctx.ctx is None else str(board_ctx.ctx),
                    )
                    raise err
                retrying_board = target
                cur_commands.insert(0, board_ctx.prev_command)
                board_ctx.prev_command = None
                board_ctx.uuid = None
                board_ctx.ctx = None  # it's also included in prev_command
                # So are the steps after it. Left attached, the board does not count as available,
                # and they would be sent ahead of the retry.
                board_ctx.compound_steps = None
                break  # only retry 1 board at a time
            # a busy SET whose wait is over goes out again, ahead of what queued behind it:
            if retrying_board is None and kind is None:
                for board_ctx in boards_pending_ctx.values():
                    entry = board_ctx.busy_set_entry
                    if entry is None or time.perf_counter() < board_ctx.busy_set_due:
                        continue
                    board_ctx.busy_set_entry = None
                    board_ctx.busy_set_due = math.inf
                    board_ctx.ctx = None  # it's also included in the entry
                    board_ctx.kind = None
                    cur_commands.insert(0, entry)
                    retrying_board = board_ctx.target
                    break
            # check for possible _next_compound to process:
            if retrying_board is None and has_compound_left and kind is not _uuid_ack:
                for board_ctx in boards_pending_ctx.values():
                    if board_ctx.uuid is None and board_ctx.compound_steps is not None:
                        cur_commands.insert(0, (_next_compound, (board_ctx.kind, board_ctx.compound_steps), board_ctx.ctx, -math.inf))
                        # don't forget detach (even if temporarily):
                        # or else below is_available() check will say no..
                        board_ctx.compound_steps = None
                        board_ctx.ctx = None
                        board_ctx.prev_command = None
                        break
            #
            if len(cur_commands) == 0:
                continue
            kind, data, ctx, perf_c = cur_commands[0]
            # check if need wait for another board:
            if kind is _uuid_ack:
                assert found_board_with_uuid_ack is not None
                steps = found_board_with_uuid_ack.compound_steps
                if steps:
                    target_board = boards_pending_ctx[self._find_steps_next_board_target(found_board_with_uuid_ack.kind, steps)]
                    if target_board is not found_board_with_uuid_ack and not target_board.is_available():
                        # target board has to finish some operation
                        cur_commands.pop(0)  # still pop it.
                        # but reinsert as _next_compound:
                        cur_commands.append((_next_compound, (found_board_with_uuid_ack.kind, steps), found_board_with_uuid_ack.ctx, perf_c))
                        found_board_with_uuid_ack.ctx = None
                        found_board_with_uuid_ack.kind = None
                        found_board_with_uuid_ack.compound_steps = None
                        continue
                else:
                    found_board_with_uuid_ack.compound_steps = None  # ensure None, always
                    target_board = found_board_with_uuid_ack
            else:
                # sort by availability and oldest first:
                # but only if not uuid_ack.
                cur_commands = sorted(cur_commands, key=sort_available_commands)
                kind, data, ctx, perf_c = cur_commands[0]
                target_board = boards_pending_ctx[self._find_command_next_board_target(kind, data)]
                if not target_board.is_available():
                    logger.spam("target %s not available yet", target_board.target)
                    continue
            # start processing of cur_commands[0]
            cur_commands.pop(0)  # (kind, data, ctx, perf_c) will be pushed back if command need to eventually retry
            if self._want_exit.is_set():
                logger.verbose("Discarding CAN command because shutdown was requested")
                self._motion_tokens.discard(ctx)
                break
            #
            # execute command
            logger.verbose("executing command kind: %s with ctx=%s ; target_board: ctx=%s",
                           kind, ctx, target_board.ctx)
            #
            self._prev_command_is_relative = False  # always before trying new command, it's used on ack timeout
            self._prev_command_skips_retry = False  # same: set by the sender of a command that must not be re-sent
            before_uuid = self._interface.uuid()  # to know if some command has used, or not, a new CAN uuid
            #
            if kind is _retry_compound:
                kind, step, steps = data
                logger.verbose("retrying perform next compound with %s", step)
                steps.insert(0, step)
                data = kind, steps
                kind = _next_compound
            #
            # preset the possible default command (uuid) timeout:
            self._prev_command_timeout = self.default_command_ack_timeout_duration
            self._pending_motion_info = None
            #
            if kind is _next_compound:
                kind, steps = data
                target_board.kind = kind
                target_board.compound_steps = steps
                result = self._execute_if_active(self._perform_compound_until_sent, target_board, steps)
                if result is _shutdown_requested:
                    break
                if result is _stopped_before_send:
                    self._end_command_stopped_before_send(target_board, kind, ctx, cur_commands)
                    continue

            elif kind is _uuid_ack:
                assert found_board_with_uuid_ack is not None
                assert target_board is not None
                logger.debug("executing ack perform next compound, board_target=%s",
                             found_board_with_uuid_ack.target)
                # detach current steps:
                kind = found_board_with_uuid_ack.kind
                steps = found_board_with_uuid_ack.compound_steps
                found_board_with_uuid_ack.compound_steps = None
                if steps is not None and len(steps) > 0:
                    # and attach to target:
                    assert target_board.compound_steps is None
                    target_board.compound_steps = steps
                    target_board.ctx = found_board_with_uuid_ack.ctx
                    target_board.kind = found_board_with_uuid_ack.kind
                    if found_board_with_uuid_ack is not target_board:
                        found_board_with_uuid_ack.ctx = None
                        found_board_with_uuid_ack.kind = None
                    result = self._execute_if_active(self._perform_compound_until_sent, target_board, steps)
                    if result is _shutdown_requested:
                        break
                    if result is _stopped_before_send:
                        self._end_command_stopped_before_send(target_board, kind, ctx, cur_commands)
                        continue
                else:
                    assert target_board is found_board_with_uuid_ack

            else:
                if kind is _retry_full:
                    kind, data = data
                handler = self._command_handlers.get(kind)
                if handler is None:  # actually not anymore necessary,
                    # since we check target_board
                    logger.warning("unhandled command queue message: %s", kind)
                    self._motion_tokens.discard(ctx)
                    continue
                success = False
                send_entry = time.perf_counter()
                for _ in range(self.default_command_write_failed_repeat_count):
                    logger.debug("executing cmd %s with ctx %s", kind, ctx)
                    if isinstance(data, SystemDataArgsKwargs):
                        result = self._execute_if_active(handler, *data.args, **data.kwargs)
                    else:
                        result = self._execute_if_active(handler, data)
                    if result is _shutdown_requested or result is _stopped_before_send:
                        break
                    success = result
                    if success:
                        break
                    logger.error("Failed sending %s to bus", kind)
                if self._want_exit.is_set():
                    break
                if result is _stopped_before_send:
                    self._end_command_stopped_before_send(target_board, kind, ctx, cur_commands)
                    continue
                if not success:
                    err = RuntimeError(f"Failed writing too many consecutive times to the device/bus. kind={kind} ctx={ctx}")
                    err.can_failure = CanFailure(
                        CanFailureKind.TRANSPORT,
                        str(err),
                        command=kind,
                        context=None if ctx is None else str(ctx),
                    )
                    raise err
                send_return = time.perf_counter()
                target_board.kind = kind  # only used for debug/log
            # end possible handling cases
            if self._want_exit.is_set():
                break
            #
            # get CAN uuid after, to distinguish both cases (with or without uuid used):
            after_uuid = self._interface.uuid()
            if ctx is not None and send_entry is not None:
                # The handler call encloses bus.send; the uuid binds this token
                # to the board's ack, which arrives by uuid alone.
                self._latency(
                    "send", token=str(ctx), kind=getattr(kind, "name", str(kind)),
                    can_uuid=after_uuid if after_uuid != before_uuid else None,
                    perf=send_entry, perf_end=send_return,
                )
            #
            if ctx is not None and target_board.ctx != ctx:
                logger.debug("attaching ctx %s to target_board %s", ctx, target_board.target)
                assert target_board.ctx is None or ctx == target_board.ctx
                target_board.ctx = ctx
            #
            compound = self._compound_movement
            if compound is not None and len(compound) > 0:  # on start_sequence commands
                assert target_board.compound_steps is None, f"{target_board.compound_steps=}"
                target_board.compound_steps = compound
                self._compound_movement = None
            #
            target_board.prev_command_relative = self._prev_command_is_relative
            self._prev_command_is_relative = False
            target_board.prev_command_skips_retry = self._prev_command_skips_retry
            self._prev_command_skips_retry = False
            #
            if after_uuid != before_uuid:
                assert target_board.target is not None, (kind, ctx,)
                assert target_board.uuid is None
                #
                t_perf_last_command_with_uuid = get_perf_now()
                # for now we have this rule:
                if after_uuid != before_uuid + 1 and (before_uuid != 255 or after_uuid != 1):
                    # but this can eventually happens if/when we retry several time the same (write-) command
                    logger.warning("Unexpected uuid change count: before=%s after=%s", before_uuid, after_uuid)
                #
                prev_command = self._prev_command
                self._prev_command = None
                if prev_command is None:  # given compound step do set it itself
                    prev_command = (_retry_full, (kind, data), ctx, perf_c)
                else:
                    assert prev_command[0] is _retry_compound
                    prev_command[1][0] = kind
                    prev_command[2] = ctx  # ensure it keeps the context/token as well
                    prev_command[3] = perf_c  # and the perf_c as well.
                target_board.uuid = after_uuid
                with self._stopped_uuids_lock:  # the 8-bit uuid was reissued: forget its last use
                    self._stopped_uuids.pop(after_uuid, None)
                self._needs_home_faults.pop(after_uuid, None)
                command_timeout_delay = self._prev_command_timeout or self.default_command_ack_timeout_duration
                target_board.ack_perf_timeout = t_perf_last_command_with_uuid + command_timeout_delay
                target_board.ack_timeout_used = command_timeout_delay
                self._prev_command_timeout = self.default_command_ack_timeout_duration
                target_board.prev_command = tuple(prev_command)
                target_board.stepper_motion = (
                    _is_stepper_motion(target_board.prev_command, target_board.kind)
                    and not target_board.prev_command_skips_retry
                )
                if target_board.stepper_motion:
                    self._stopped_since_motion = False
                target_board.motion_info = self._pending_motion_info if target_board.stepper_motion else None
                target_board.sent_perf = t_perf_last_command_with_uuid
                self._pending_motion_info = None
            else:
                # no uuid generated
                compound_steps = target_board.compound_steps
                has_compound_left = compound_steps is not None and len(compound_steps) > 0
                if not has_compound_left:
                    target_board.compound_steps = None
                    logger.success("finished executing %s ; target_board=%s ctx=%s board=%s perf_c=%.3f",
                                   kind, target_board.target, ctx, target_board.ctx, target_board.uuid_ack_perf_c)
                    if ctx is not None:
                        self._acknowledge_command(ctx, perf_c=target_board.uuid_ack_perf_c)
                        target_board.ctx = None
                    target_board.kind = None

    def _latency(self, stage: str, **fields) -> None:
        observer = getattr(self, "latency_observer", None)
        if observer is None:
            return
        try:
            observer(stage, fields)
        except Exception:
            logger.exception("CAN latency observer failed")

    def _skip_lost_ack(self, board_ctx: _BoardPendingContext, p_now: float) -> None:
        """
        Stop waiting for the ack of a command that must not be re-sent.

        Called from the timeout branch of the command loop for a stimulus
        pulse or a tone. The ack travels back after the board has acted, so a
        missing ack most likely means it went out: re-sending would fire a second
        STIM edge, or play the tone twice. The loss is logged and recorded as an
        "ack_lost" latency stage (a tone's always as PLAY_TONE, also inside a
        sequence), and the command goes on as if it had been acknowledged: the
        next compound step is sent, or the command is acknowledged to its caller.
        """
        kind_name = getattr(board_ctx.kind, "name", str(board_ctx.kind))
        is_tone = _is_tone(board_ctx.prev_command)
        output = board_ctx.last_stim_output
        what = kind_name if output is None else f"{output.name} pulse in {kind_name}"
        if is_tone and kind_name != SystemCommandKind.PLAY_TONE.name:
            what = f"the tone in {kind_name}"
        waited = p_now - (board_ctx.ack_perf_timeout - board_ctx.ack_timeout_used)
        logger.warning(
            "ack lost for %s (uuid=%s ctx=%s) after %.3f s; not re-sending: %s; continuing",
            what, board_ctx.uuid, board_ctx.ctx, waited,
            "the tone would be heard twice" if is_tone
            else "a second stimulus would be a second STIM edge",
        )
        self._latency(
            "ack_lost",
            token="" if board_ctx.ctx is None else str(board_ctx.ctx),
            kind=SystemCommandKind.PLAY_TONE.name if is_tone else kind_name,
            can_uuid=board_ctx.uuid, perf=p_now, waited=waited,
        )
        # A sequence is timed by its other steps' acks, not by its tone's, lost or not.
        done_perf_c = board_ctx.uuid_ack_perf_c if board_ctx.skip_uuid_ack_perf_c else math.nan
        board_ctx.skip_uuid_ack_perf_c = False
        board_ctx.uuid = None
        board_ctx.prev_command = None
        board_ctx.repeated_command_count = 0
        board_ctx.last_stim_output = None
        if board_ctx.uuid_ack_timeout_engaged:
            board_ctx.uuid_ack_timeout_engaged = False
            if not any(b.uuid_ack_timeout_engaged for b in self._boards_pending_ctx.values()):
                self.property_changed(self.UUID_ACK_TIMEOUT_ENGAGED, False, True)
        if board_ctx.compound_steps:
            # Steps remain: leave them attached. The command loop's check for a
            # next compound step runs later in this same pass (only a retrying
            # board suppresses it) and sends the next one, as after an ack.
            return
        board_ctx.compound_steps = None
        if board_ctx.ctx is not None:
            self._acknowledge_command(board_ctx.ctx, perf_c=done_perf_c)
        board_ctx.ctx = None
        board_ctx.kind = None

    def _make_refusal(self, board_ctx: _BoardPendingContext, error: int, perf_c: float) -> CommandRefusal:
        """Describe the refused frame from what the board context sent.

        prev_command is the retry entry of the frame awaiting this ack: the
        compound step, or the command itself. repeated_command_count says it
        was re-sent after an ack timeout.
        """
        command_class, motors, step = _classify_sent_frame(board_ctx.prev_command)
        return CommandRefusal(
            token=board_ctx.ctx,
            error=int(error),
            command=board_ctx.kind,
            step=step,
            command_class=command_class,
            motors=motors,
            resent=board_ctx.repeated_command_count > 0,
            perf_c=perf_c,
            motion_safety=self.stepper_motion_safety,
            needs_home_axes=self._take_needs_home_faults(board_ctx.uuid),
        )

    # -- pellet 2.4.0 STOP acks and STEPPER_FAULT (capability bit 9) -------------------

    def _remember_stopped_uuid(self, uuid) -> None:
        with self._stopped_uuids_lock:
            now = get_perf_now()
            self._stopped_uuids = {
                u: t for u, t in self._stopped_uuids.items() if now - t < _UUID_MEMORY_S
            }
            self._stopped_uuids[int(uuid)] = now

    def _claim_stop(self, uuid) -> bool:
        """True, and the uuid remembered, unless a stop for it was already made."""
        with self._stopped_uuids_lock:
            if self._was_stopped(uuid):
                return False
            now = get_perf_now()
            self._stopped_uuids = {
                u: t for u, t in self._stopped_uuids.items() if now - t < _UUID_MEMORY_S
            }
            self._stopped_uuids[int(uuid)] = now
            return True

    def _was_stopped(self, uuid) -> bool:
        stamp = self._stopped_uuids.get(int(uuid))
        return stamp is not None and get_perf_now() - stamp < _UUID_MEMORY_S

    def _take_needs_home_faults(self, uuid) -> Tuple[Motor, ...]:
        """The axes NEEDS_HOME fault frames named for `uuid`, forgotten once read."""
        if uuid is None:
            return ()
        entry = self._needs_home_faults.pop(int(uuid), None)
        if entry is None or get_perf_now() - entry[0] >= _UUID_MEMORY_S:
            return ()
        return entry[1]

    def _handle_stepper_fault(self, fault: StepperFault) -> None:
        """A STEPPER_FAULT, on the reader thread, before the ACK it precedes is queued.

        NEEDS_HOME (reason 6) moved nothing: it is kept for the -EBUSY ACK of the same
        uuid, whose refusal then names the axes to home before resending. Every other
        reason is the board stopping a move or home it found wrong: the host stops every
        axis at once (H1: a FIXED_XYZ finishes its other axes otherwise) and the stop's
        listener raises the blocking alert (H4). Not twice for one command: a fault that
        follows its own error ACK (either order, H6), which already stopped the stage,
        is only reported. Every fault goes on to the api, for the session data and
        metadata.
        """
        description = fault.describe()
        uuid = int(fault.uuid)
        if fault.needs_home_only:
            logger.warning("Pellet board: %s (uuid=%s)", description, uuid)
            now = get_perf_now()
            previous = self._needs_home_faults.get(uuid)
            motors = () if previous is None or now - previous[0] >= _UUID_MEMORY_S else previous[1]
            self._needs_home_faults[uuid] = (now, tuple(dict.fromkeys((*motors, fault.motor))))
        else:
            logger.error("Pellet board fault: %s (uuid=%s)", description, uuid)
            if not self._claim_stop(uuid):
                logger.info("Stage already stopped for uuid=%s; not stopping it again", uuid)
            else:
                try:
                    self.estop(f"the pellet board reported a fault: {description}")
                except Exception:
                    logger.exception("Pellet STOP after a board fault failed")
        api = self._api
        if api is not None:
            api.send_message(SystemStatusMessageKind.PELLET_STEPPER_FAULT, fault)

    def _on_stop_ack(self, error: int) -> None:
        self._stop_acks_outstanding = max(0, self._stop_acks_outstanding - 1)
        if error == 0:
            logger.info("Pellet STOP acknowledged by the board")
        else:
            # The board never refuses STOP (pellet 2.4.0): an error here is unexpected.
            logger.error("Pellet STOP answered %s (%s)", board_error_name(error), error)

    def _hold_busy_set(self, board_ctx: _BoardPendingContext, refusal: CommandRefusal, sent) -> bool:
        """Hold a SET_X/Y/Z the board answered -EBUSY to, and send it again once its wait is over.

        A SET only stores the send position, so a busy one stops nothing: it waits
        busy_set_retry_delay_s for the axis to be idle, up to busy_set_retry_count
        times, and is then refused as any refusal is. Returns whether it was held.
        """
        if (refusal.error != EBUSY or sent is None or sent[0] is not _retry_full
                or sent[1][0] not in _SET_COMMANDS):
            return False
        name = getattr(sent[1][0], "name", str(sent[1][0]))
        if board_ctx.busy_set_retries >= self.busy_set_retry_count:
            logger.error("Pellet board still busy: %s refused after %s retries", name, board_ctx.busy_set_retries)
            board_ctx.busy_set_retries = 0
            return False
        board_ctx.busy_set_retries += 1
        board_ctx.busy_set_entry = sent
        board_ctx.busy_set_due = time.perf_counter() + self.busy_set_retry_delay_s
        logger.warning("Pellet board busy: %s answered EBUSY; sending it again in %.2f s (%s/%s)",
                       name, self.busy_set_retry_delay_s, board_ctx.busy_set_retries, self.busy_set_retry_count)
        return True

    def _stop_refused_command(self, board_ctx: _BoardPendingContext, refusal: CommandRefusal) -> None:
        """End a command whose frame the board refused, sending none of its remaining steps.

        The resets an ack does were already done by the command loop. The
        command is not acknowledged; its waiters get the refusal. A timeout
        stays the only reason to re-send: a refusal never is. Steps dropped
        here may include cover, release, retract or servo steps, and they do
        not run: nothing moves on its own after a refusal.
        """
        dropped = board_ctx.compound_steps or []
        if refusal.command_class in _STEPPER_FRAME_CLASSES and refusal.command not in _SET_COMMANDS:
            # The axes did not reach the target noted when the frame was sent. Where they are is
            # unknown, so the next move's deadline allows the full travel, as after a stop.
            self._commanded_pos.update({motor: math.nan for motor in refusal.motors})
        logger.error(
            "board refused %s with %s (%s); context=%s ; resent=%s ; dropping %s remaining step(s): %s",
            refusal.step, refusal.error_name, refusal.error, refusal.token, refusal.resent,
            len(dropped), refusal.message,
        )
        board_ctx.compound_steps = None
        board_ctx.ctx = None
        board_ctx.kind = None
        if refusal.token is not None:
            self._refuse_command(refusal)

    def _handle_ack(self, msg: Acknowledge):
        cur_can_uuid = self._interface.uuid()
        perf_c = msg.perf_c
        logger.debug("Received ack: target=%s - uuid=%s ; cur_can_uuid=%s ; perf_c=%.3f",
                     msg.target, msg.uuid, cur_can_uuid, perf_c)
        kernel_ns = getattr(msg, "timestamp_ns", None)
        self._latency(
            "ack", can_uuid=int(msg.uuid), perf=perf_c,
            kernel_wall=(kernel_ns / 1e9
                         if isinstance(kernel_ns, int) and kernel_ns > 0 else None),
        )
        error = int(getattr(msg, "error", 0))
        if int(msg.uuid) == STEPPER_STOP_UUID and self._stop_acks_outstanding > 0:
            # A STOP's own ACK (pellet 2.4.0): no command waits on uuid 0.
            self._on_stop_ack(error)
            return
        # The board's error goes with the uuid: a refusal must not look like a success.
        self._put_to_cmd_queue((_uuid_ack, (msg.uuid, perf_c, error), None))

    @property
    def api(self):
        """
        Get the current device API instance.

        Returns:
            The current DeviceApi instance
        """
        return self._api

    @api.setter
    def api(self, value: DeviceApi):
        """
        Set the device API instance.

        Args:
            value: The DeviceApi instance to use
        """
        self._api = value

    @property
    def connected(self) -> bool:
        iface = self._interface
        thread = self._commands_handler_thread
        return iface is not None and iface.is_open and thread is not None and thread.is_alive()

    def connect(self):
        # only start the command handler thread on connect,
        # which means we have already obtained the addr of desired devices.
        if self._commands_handler_thread is not None:
            logger.verbose("CAN command Handler thread already alive")
            self.disconnect()

        self._want_exit.clear()
        self._prev_command_timeout = self.default_command_ack_timeout_duration
        self._clear_caches()
        self._init_default_move_configs()

        logger.info("Starting CanCommandHandler thread handler")
        self._commands_handler_watchdog_perf_c = time.perf_counter()  # get_perf_now()
        thread = threading.Thread(
            target=self._command_handler, name="CanCommandHandler", daemon=True)
        thread.start()
        self._commands_handler_thread = thread  # only assign after start
        self._start_io_supervisor()
        thread = self._pellet_status_check_thread
        if thread is not None and thread.is_alive():
            logger.debug("PelletStatus check thread already alive")
        else:
            thread = threading.Thread(target=self._check_pellet_status_age, name="CheckPelletStatus", daemon=True)
            thread.start()
            self._pellet_status_check_thread = thread

    def _clear_pending_commands(self):
        cmd_queue = self._commands_queue
        while True:
            try:
                cmd_queue.get_nowait()
            except queue.Empty:
                break
            else:
                cmd_queue.task_done()

        self._compound_movement = None
        self._prev_command = None
        self._prev_command_is_relative = False
        self._prev_command_skips_retry = False
        self._prev_command_timeout = self.default_command_ack_timeout_duration
        for board in self._boards_pending_ctx.values():
            board.ctx = None
            board.kind = None
            board.uuid = None
            board.uuid_ack_perf_c = -math.inf
            board.skip_uuid_ack_perf_c = False
            board.ack_perf_timeout = math.inf
            board.ack_timeout_used = math.nan
            board.prev_command = None
            board.prev_command_relative = False
            board.prev_command_skips_retry = False
            board.last_stim_output = None
            board.uuid_ack_timeout_engaged = False
            board.repeated_command_count = 0
            board.compound_steps = None
            board.stepper_motion = False
            board.busy_set_entry = None
            board.busy_set_due = math.inf
            board.busy_set_retries = 0
        self._motion_tokens.clear()
        self._motion_after_stop = False
        self._finish_stop(self._stop_generation)  # its clean-up entry may have been drained above

    def disconnect(self):
        # The device-level choke point: HardwareModel's teardown, the transport worker's
        # finally (a reader crash) and connect() all pass here. Stop a stage that may be
        # moving before what is pending is dropped and the loop is told to exit.
        try:
            if getattr(self._interface, "is_open", False):
                if self.motion_possibly_in_flight:
                    self.estop(DISCONNECT_STOP_REASON)
                elif self.stepper_motion_safety:
                    # H1: a STOP on every teardown, before CAN closes. On a 2.4.0 board it
                    # needs no release and leaves an idle axis homed, so it costs nothing;
                    # nothing was moving, so no stop is reported. A 2.3.1 board is left
                    # alone: its ESTOP latches and every axis would need a home.
                    self._write_stepper_stop("teardown: the CAN device is disconnecting", quiet=True)
        except Exception:
            logger.exception("Pellet stop before the device disconnect failed")
        # Next, with the bus and both CAN threads still up: every IO output off, every lease stopped.
        supervisor, self._io_supervisor = self._io_supervisor, None
        if supervisor is not None:
            try:
                supervisor.stop("disconnect")
            except Exception:  # the pellet's teardown below must not depend on the IO modules
                logger.exception("Could not stop the IO module supervisor")
        with self._disconnect_lock:
            self._want_exit.set()
            with self._command_execution_lock:
                pass
            self._clear_pending_commands()

            cmd_thread, cmd_queue = self._commands_handler_thread, self._commands_queue
            if cmd_thread is not None:
                if cmd_thread.is_alive():
                    cmd_queue.put(None)
                if cmd_thread is not threading.current_thread():
                    cmd_thread.join(3)
                if cmd_thread.is_alive() and cmd_thread is not threading.current_thread():
                    logger.warning("CanCommand handler thread still alive: %s", cmd_thread)
                self._commands_handler_thread = None

            thread = self._pellet_status_check_thread
            if thread is not None:
                if thread is not threading.current_thread():
                    thread.join(3)
                if thread.is_alive() and thread is not threading.current_thread():
                    logger.warning("Pellet status check thread still alive")
                self._pellet_status_check_thread = None

            self._clear_pending_commands()

    def _start_sequence(self, movements: MotorSteps) -> bool:
        """
        Start a sequence of activities.

        Args:
            movements: The motor/device steps to execute
        """
        move_steps = movements.steps
        logger.notice("Starting sequence %s (%s steps): %s", movements.name, len(move_steps), move_steps)
        assert self._compound_movement is None or len(self._compound_movement) == 0
        self._compound_movement = move_steps
        tgt = self._find_steps_next_board_target("sequence", move_steps)
        board = self._boards_pending_ctx[tgt]
        before_uuid = self._interface.uuid()
        success = self._perform_next_compound_step(board, move_steps)
        if not success:
            self._compound_movement = None  # the command loop starts the sequence again
        if success and self._can_carry_on_after_host_only_step(move_steps, before_uuid):
            # The command loop never sees this first step, so without this it
            # would wait its 50 ms before the next one, as after any other
            # host-only step: a standalone COVER or RELEASE opens with one.
            self._perform_compound_until_sent(board, move_steps)
        return success

    def _start_send_pellet_sequence(self, data) -> bool:
        steps = self._send_pellet.steps
        if isinstance(data, dict) and data.get("pre_reveal_stimulus") is not None:
            # (delay_ms, pulse_us, board STIM line). The line is the trial
            # laser's own: on the reference rig laser 2 is wired to STIM2, and a
            # pulse fixed on STIM3 never triggered it. Data from before the
            # line was carried has two elements and meant STIM3, so it still
            # does.
            stimulus = tuple(data["pre_reveal_stimulus"])
            if len(stimulus) == 2:
                stimulus += (3,)
            delay_ms, pulse_duration_us, stim_line = stimulus
            delay_ms = int(delay_ms)
            pulse_duration_us = int(pulse_duration_us)
            stim_line = int(stim_line)
            if stim_line not in BOARD_STIM_LINE_OUTPUTS:
                raise ValueError(
                    f"Board STIM{stim_line} cannot carry a stimulus pulse; use "
                    "board STIM2 or STIM3"
                )
            if not 1 <= delay_ms <= 60_000:
                raise ValueError("Pre-reveal delay must be within 1..60000 ms")
            if not 100 <= pulse_duration_us <= 5_000_000:
                raise ValueError(
                    f"STIM{stim_line} pulse duration must be within 100 us..5 s"
                )
            delay_us = delay_ms * 1000
            if pulse_duration_us >= delay_us:
                raise ValueError(
                    f"STIM{stim_line} pulse duration must be shorter than the "
                    "pre-reveal delay"
                )
            # GPIO_PULSE is acknowledged when the firmware raises the output,
            # not when it returns it low (see _STIM_ACK_TIMEOUT_S), so the delay
            # step already starts at the rising edge: the whole interval is
            # waited, and pre_reveal_ms means rising edge -> pellet reveal.
            steps[0:0] = [
                {f"stim{stim_line}": pulse_duration_us},
                {"delay": delay_us / 1_000_000.0},
                {"predefined": "release"},
            ]
        if isinstance(data, dict) and data.get("embedded_tone") is not None:
            frequency_hz, duration_ms = data["embedded_tone"]
            frequency_hz = int(frequency_hz)
            duration_ms = int(duration_ms)
            if frequency_hz <= 0 or duration_ms <= 0:
                raise ValueError("Embedded tone frequency and duration must be positive")
            steps.append({"tone": f"{frequency_hz},{duration_ms / 1000.0}"})
        return self._start_sequence(MotorSteps("send_pellet", steps))

    def _find_step_board(self, step) -> Optional[Target]:
        if 'x' in step or 'x_rel' in step or 'send_x_rel' in step:
            motor = Motor.PELLET_X_MOTOR
        elif 'y' in step or 'y_rel' in step or 'send_y_rel' in step:
            motor = Motor.PELLET_Y_MOTOR
        elif 'z' in step or 'z_rel' in step or 'send_z_rel' in step:
            motor = Motor.PELLET_Z_MOTOR
        elif 'load_arm' in step:
            motor = Motor.PELLET_LOAD_SERVO
        elif 'barrier_arm' in step:
            motor = Motor.PELLET_COVER_SERVO
        elif '_servo_move' in step:
            motor = step['_servo_move'][0]
        elif '_servo_max_pos' in step:
            motor = step['_servo_max_pos']
        elif '_servo_min_pos' in step:
            motor = step['_servo_min_pos']
        elif 'delay' in step:
            motor = Motor.DELAY
        elif 'tone' in step:
            motor = Motor.TONE
        elif 'stim2' in step or 'stim3' in step:
            # STIM2 and STIM3 are physically owned by the pellet board.
            # Motor.TONE is used only as the existing compound-step timeout
            # category.
            motor = Motor.TONE
        elif 'servo_attach' in step:
            motor = step['servo_attach']
        elif 'servo_detach' in step:
            motor = step['servo_detach']
        elif 'home' in step:
            motor = step['home']
        elif '_internal_func_motor' in step:
            motor = step['_internal_func_motor']
        elif 'predefined' in step:
            predef = step['predefined']
            if predef in {'send', 'cover', 'release', 'retrieve', 'home', 'scoop'}:
                # single one where we don't use motor = ..
                # but they are all on PELLET board.
                return Target.PELLET_DEVICE
            return None
        else:
            return None
        return target_of_motor(motor)

    def _find_steps_next_board_target(self, kind, steps) -> Optional[Target]:
        if len(steps) == 0:
            logger.warning("find_steps_next_board: got empty steps ; kind=%s", kind)
            return None
        for step in steps:
            tgt = self._find_step_board(step)
            if tgt is not None:
                return tgt
        raise ValueError(f"Found no target board for kind={kind} steps: {steps}")

    def _find_command_next_board_target(self, kind, data) -> Optional[Target]:
        # NB: following is kind of fragile:
        # would need update if at least some of the devices change of board(target)
        if kind is _next_compound:
            kind, steps = data
            return self._find_steps_next_board_target(kind, steps)
        elif kind is _retry_compound:
            kind, step, steps = data
            return self._find_steps_next_board_target(kind, [step] + steps)
        elif kind is _retry_full:
            kind, data = data
            return self._find_command_next_board_target(kind, data)
        elif kind in {
            SystemCommandKind.SET_DIGITAL_OUTPUT,
            SystemCommandKind.PULSE_DIGITAL_OUTPUT,
            SystemCommandKind.SET_ANALOG_OUTPUT,
            SystemCommandKind.SET_RGB_LED,
            SystemCommandKind.MOVE_X,
            SystemCommandKind.MOVE_Y,
            SystemCommandKind.MOVE_Z,
            SystemCommandKind.SET_X,
            SystemCommandKind.SET_Y,
            SystemCommandKind.SET_Z,
            SystemCommandKind.COVER_PELLET,
            SystemCommandKind.RELEASE_PELLET,
            SystemCommandKind.LOAD_PELLET,
            SystemCommandKind.SEND_PELLET,
            SystemCommandKind.SEND_HOME,
            SystemCommandKind.MOVE_COVER_SERVO,
            SystemCommandKind.MOVE_LOAD_SERVO,
            SystemCommandKind.SEND_TO_LIMITS,
            SystemCommandKind.SEND_RETRACT,
            SystemCommandKind.SEND_FIXED_XYZ,
        }:
            return Target.PELLET_DEVICE
        elif kind == SystemCommandKind.DELAY:
            motor = Motor.DELAY
        elif kind == SystemCommandKind.PLAY_TONE:
            motor = Motor.TONE
        elif kind == SystemCommandKind.WRITE_MOTOR_CONFIGURATION:
            motor = data[0]
        elif kind == SystemCommandKind.READ_MOTOR_CONFIGURATION:
            motor = data
        elif kind == SystemCommandKind.SERVO_ATTACH:
            motor = data
        elif kind == SystemCommandKind.SERVO_DETACH:
            motor = data
        elif kind == SystemCommandKind.BOARD_REBOOT:
            return data
        elif kind == SystemCommandKind.REQUEST_VERSION:
            # It does not use uuid, so there is no single board pending context to track.
            return None
        elif kind in {
            SystemCommandKind.SET_LOAD_PELLET_PROCEDURE,
            SystemCommandKind.SET_SEND_PELLET_PROCEDURE,
            SystemCommandKind.SET_COVER_PELLET_PROCEDURE,
            SystemCommandKind.SET_RELEASE_PELLET_PROCEDURE,
            SystemCommandKind.SET_MOVE_RETRACT_PROCEDURE,
        }:
            # is no CAN operation
            return None
        elif kind in {
            SystemCommandKind.SET_MOTOR_DRIFT, SystemCommandKind.SET_AUTO_CORRECT_DRIFT
        }:
            # no CAN operation, also currently unused.
            return None
        else:
            raise ValueError(f"Invalid kind for _find_command_next_board: {kind}")
        return target_of_motor(motor)

    def _handle_write_motor_configuration(self, data: Tuple[Motor, Union[StepperConfig, ServoConfig]]):
        """
        Handle writing motor configuration.

        Args:
            data: A tuple containing motor and config
        """
        # assert isinstance(data, Tuple)
        motor = data[0]
        config = data[1]
        # assert isinstance(motor, Motor)
        # assert isinstance(config, (ServoConfig, StepperConfig))
        success = self._interface.set_motor_configuration(motor, config)
        if success:
            logger.debug("setting internal motor %s cfg to %s", motor, config)
            self._motor_configs[motor] = copy.deepcopy(config)
        return success

    def notify_message(
        self,
        kind: SystemCommandKind,
        data: Any,  # Union[str, float, int, SupportsInt],
        context: object = None,
    ) -> None:
        """
        This method is called when a command to a target is requested. This method
        translates the application command to the appropriate call to the CanInterface
        instance.
        
        Args:
            kind: The kind of system command
            data: The data associated with the command
            context: The context object for this command
        """
        if self._interface is None:
            return

        if context is not None:
            self._latency("enqueue", token=str(context),
                          kind=getattr(kind, "name", str(kind)), perf=time.perf_counter())
        if kind in _MOTION_COMMANDS and not self._want_exit.is_set():
            if context is not None:
                self._motion_tokens.add(context)
            self._stopped_since_motion = False
        self._put_to_cmd_queue((kind, data, context))
        return

    def notify_data(self, data: Any, *, read_started: Optional[float] = None) -> None:
        """
        This method is called when data from the target is received. The data is
        forwarded to a DeviceAPI class.

        Args:
            data: The data received from the device
        """
        if self._api is None:
            return

        for message in data:
            # Get handler for the message type
            handler = self._data_handlers.get(type(message))
            if handler is not None:
                handler(message)
            else:
                logger.warning("Unhandled data type: %s", type(message))
        # The proof of life a waiting deadline needs (recheck R-1): a read that *began* after
        # the deadline has completed, its frames handled and any ack in them queued. Stamped
        # with when the read began (get_perf_now() before the reader's read, from
        # DeviceConnection), never with when it was processed: after a stall of the whole
        # process the first batch holds frames received before the deadline.
        self._last_rx_perf = get_perf_now() if read_started is None else float(read_started)

    def _post_io_source(self, source) -> None:
        """Hand on what the IO supervisor reports, as a frame's Source is handed on, without the
        reader's stamp: that stamp proves a read begun after a motion deadline has completed, and a
        supervisor tick that runs before the reader after a stall proves nothing of the kind."""
        if self._api is None:
            return
        handler = self._data_handlers.get(type(source))
        if handler is None:
            logger.warning("Unhandled data type: %s", type(source))
        else:
            handler(source)

    def _report_stepper_status(self, message: StepperStatus):
        """
        Report stepper status to the API.

        Args:
            message: StepperStatus
        """
        motor_idx = self._motor_to_coordinate_idx.get(message.motor, None)
        if motor_idx is not None:
            prev_limit_switch = self._last_limit_switch[message.motor]
            last_pos = list(self._last_pellet_pos)
            last_send_pos = list(self._last_send_pos)
            if message.is_at_limit != prev_limit_switch:
                logger.notice("%s: limit_switch: %s -> %s ; pos=%.02f (last=%.02f) send_pos=%.02f",
                              message.motor, prev_limit_switch, message.is_at_limit,
                              message.position, last_pos[motor_idx], message.send_position)
                self._last_limit_switch[message.motor] = message.is_at_limit
            last_pos[motor_idx] = message.position
            last_send_pos[motor_idx] = message.send_position
            self._last_pellet_pos = Offset3DTuple(last_pos)
            self._last_send_pos = Offset3DTuple(last_send_pos)
        kind = CanDevice._motor_to_status_kind.get(message.motor, None)
        api = self._api
        if api is not None and kind is not None:
            prev_data, prev_perf_c = self._previous_stepper_status_pos_perf_c.get(kind, (None, -math.inf))
            perf_now = get_perf_now()
            data = (message.position, message.send_position, message.is_at_limit, message.position_error,
                    message.status)
            if data != prev_data or perf_now - prev_perf_c > self.same_data_refresh_delay:
                self._previous_stepper_status_pos_perf_c[kind] = (data, perf_now)
                api.send_message(kind, message)

    def _report_servo_status(self, message: ServoStatus):
        """
        Report servo status to the API.

        Args:
            motor: The motor that has reported its status
            position: The current position of the motor
        """
        motor = message.motor
        position = message.position
        kind = CanDevice._motor_to_status_kind.get(motor, None)
        if kind is None:
            return
        api = self._api
        # if self._api is not None and kind is not None:
        prev_data, prev_perf_c = self._previous_servo_status_pos_perf_c.get(kind, (None, -math.inf))
        perf_now = get_perf_now()
        if prev_data != position or perf_now - prev_perf_c > self.same_data_refresh_delay:
            self._previous_servo_status_pos_perf_c[kind] = (position, perf_now)
            api.send_message(kind, position)
    #

    def _make_servo_steps(self, motor: Motor) -> Tuple[Dict, List[Dict]]:
        cfg = self._motor_configs[motor]
        assert isinstance(cfg, ServoConfig)
        want_detach = cfg.detach
        step = {}
        if cfg.uuid_ack_timeout is not None:
            step['uuid_ack_timeout'] = cfg.uuid_ack_timeout
        if want_detach:
            return step, [{'servo_attach': motor}, step, {'servo_detach': motor}]
        return step, [step]

    def _make_servo_move_steps(self, motor, position):
        step, steps = self._make_servo_steps(motor)
        step['_servo_move'] = (motor, position)
        return steps

    def _make_servo_iface_func_steps(self, motor, func):
        step, steps = self._make_servo_steps(motor)
        step['_internal_func'] = func
        step['_internal_func_motor'] = motor
        return step, steps

    def _handle_servo_move_compound(self, compound_movements, motor, position):
        steps = self._make_servo_move_steps(motor, position)
        # replace current compound move by this new list of steps:
        # the [0] = : replace whatever previous step leaded to this _handle_servo_move_compound,
        # by one doing nothing now:
        compound_movements[0] = {
            '_internal_func': _no_op,
            '_internal_func_motor': motor,
        }  # noqa
        compound_movements[1:1] = steps
        logger.verbose("injected steps: new=%s", compound_movements)
        self._compound_step_host_only = True
        return True

    def _handle_servo_iface_cmd_compound(self, compound_movements, motor, iface_func):
        step, steps = self._make_servo_iface_func_steps(motor, iface_func)
        # replace current compound move by this new list of steps:
        # the [0] = : replace whatever previous step leaded to this _handle_servo_iface_cmd_compound,
        # by one doing nothing now:
        compound_movements[0] = {
            '_internal_func': _no_op,
            '_internal_func_motor': motor,
        }  # noqa
        compound_movements[1:1] = steps
        self._compound_step_host_only = True
        return True

    def _perform_send_rel_move(self, step: Dict[str, Any]):
        if 'send_x_rel' in step:
            rel_val = step['send_x_rel']
            motor = Motor.PELLET_X_MOTOR
            meth = self._interface.move_motor_x
            m_idx = 0
        elif 'send_y_rel' in step:
            rel_val = step['send_y_rel']
            motor = Motor.PELLET_Y_MOTOR
            meth = self._interface.move_motor_y
            m_idx = 1
        else:
            assert 'send_z_rel' in step
            rel_val = step['send_z_rel']
            motor = Motor.PELLET_Z_MOTOR
            meth = self._interface.move_motor_z
            m_idx = 2
        # calculate position:
        new_pos = self._last_send_pos[m_idx] + rel_val
        if not math.isfinite(new_pos):
            logger.warning(
                "skipping %s given last known send_position not finite (%s)",
                step, self._last_send_pos,
            )
            # or should we move to 0 instead ?
            return motor, True
        return motor, self._write_motion(meth, new_pos)

    def _send_then_record(self, board: _BoardPendingContext, kind, data, send: Callable[[], bool]) -> bool:
        """
        Put a frame on the bus, then hand the operation to the recorder callback.

        The callback runs the hardware model and the session recorder (a lock
        and JSON), which takes milliseconds. Run before the send, it delayed the
        frame by that much: on the reference rig the PULSE row to the NI rise took
        3.5-15.7 ms, and this callback was part of it (latency-report.md 3.1).
        The stamp the row carries is still taken before the
        send. A send that is refused or raises is recorded too, once.

        If the send raised and the recording fails as well, the recording's
        failure is logged and the send's exception is the one raised: the
        caller must see the bus failure, not the recorder's. A recording that
        fails after a send that returned still raises, as it always did.
        """
        callback = self._operation_callback
        if callback is None:
            return send()
        perf_time, wall_time = time.perf_counter(), time.time()
        record = partial(callback, kind, data, board.ctx, board.target, perf_time, wall_time)
        try:
            result = send()
        except BaseException as send_error:
            try:
                record()
            except Exception:
                logger.exception(
                    "Recording %s failed after its send raised %r; raising the send's error."
                    " data=%s ctx=%s target=%s",
                    kind, send_error, data, board.ctx, board.target,
                )
            raise
        record()
        return result

    def _perform_compound_until_sent(self, board: _BoardPendingContext, steps: Optional[List[Dict]]):
        """
        Run compound steps until one has sent something to the board.

        A host-only step sends nothing: the predefined cover, release, retrieve
        and scoop, load_arm and barrier_arm only inject the servo steps, and
        _no_op does nothing. Returning to the command loop after one cost the
        loop's 50 ms wait before the next step went out (reference rig
        session004: the pre-reveal release went out 69-111 ms after its
        1500 ms target, 50 ms of it this wait). So the pass carries on after a
        host-only step and ends at the first step that sent a frame. That
        step's uuid and its retry command are then what the loop's bookkeeping
        finds, as they would have been one iteration later. servo_attach and
        servo_detach send a frame without a uuid, so they end the pass and keep
        the loop's wait after them: the attach -> move and detach -> next
        intervals do not change.
        """
        if steps is None or len(steps) == 0:
            logger.warning("Got empty compound steps. board=%s kind=%s ctx=%s",
                           board.target, board.kind, board.ctx)
            return
        self._prev_command_timeout = self.default_command_ack_timeout_duration
        # A host-only step removes itself, and one that injects adds steps that
        # send, so the pass reaches a sender or runs out of steps. The budget
        # only guards against a loop.
        host_only_budget = len(steps)
        while True:
            before_uuid = self._interface.uuid()
            attempt_idx = 0
            while True:
                success = self._perform_next_compound_step(board, steps)
                if success:
                    break
                attempt_idx += 1
                if attempt_idx > self.default_command_write_failed_repeat_count:
                    break
            if not success:
                raise RuntimeError("too many failure trying _perform_next_compound_step")
            if host_only_budget <= 0 or not self._can_carry_on_after_host_only_step(steps, before_uuid):
                return
            host_only_budget -= 1

    def _can_carry_on_after_host_only_step(self, steps: List[Dict], before_uuid: int) -> bool:
        """
        Whether the step just run sent nothing, so the next one can follow at once.

        It was host-only (see _perform_compound_until_sent) and took no uuid,
        steps remain, and no shutdown was requested.
        """
        return (
            self._compound_step_host_only
            and len(steps) > 0
            and self._interface.uuid() == before_uuid
            and not self._want_exit.is_set()
        )

    def _perform_next_compound_step(self, board: _BoardPendingContext, compound_movements: List[Dict[str, Any]]) -> bool:
        """
        Issue the next step in a multi-step motor sequence.

        Raises _MotionHeld once a stop has begun: none of a stopped sequence's steps goes
        out, its delays, tones and stimulus pulses included.
        """
        if self.motion_held:
            raise _MotionHeld(self._stop_reason)
        step = compound_movements[0]
        orig_step = step.copy()
        logger.debug("executing next compound step: %s (remains after=%s)",
                     step,
                     len(compound_movements) - 1,  # don't include current one
                     )

        assert isinstance(step, dict)
        save_as_fixed = step.get("save_as_fixed", False)

        self._compound_step_host_only = False
        motor = None
        before_uuid = self._interface.uuid()
        step_deadline, step_ends = self._compound_step_deadline(step)

        if 'x' in step:
            motor = Motor.PELLET_X_MOTOR
            location = _to_tuple(step['x'])
            success = self._write_motion(self._interface.move_motor_x, location, save_as_fixed=save_as_fixed)

        elif 'y' in step:
            motor = Motor.PELLET_Y_MOTOR
            location = _to_tuple(step['y'])
            success = self._write_motion(self._interface.move_motor_y, location, save_as_fixed=save_as_fixed)

        elif 'z' in step:
            motor = Motor.PELLET_Z_MOTOR
            location = _to_tuple(step['z'])
            success = self._write_motion(self._interface.move_motor_z, location, save_as_fixed=save_as_fixed)

        elif '_servo_move' in step:  # should be internal only
            motor, position = step['_servo_move']  # noqa
            success = self._write_motion(self._interface.move_servo_motor, motor, position)

        elif 'load_arm' in step:
            motor = Motor.PELLET_LOAD_SERVO
            location = _to_tuple(step['load_arm'])
            success = self._handle_servo_move_compound(compound_movements, motor, location)

        elif 'barrier_arm' in step:
            motor = Motor.PELLET_COVER_SERVO
            location = _to_tuple(step['barrier_arm'])
            success = self._handle_servo_move_compound(compound_movements, motor, location)

        # _servo_max_pos / _servo_max_pos are internal and should not be used from outside.
        elif '_servo_max_pos' in step:
            motor: Motor = step['_servo_max_pos']  # noqa
            cfg = self._motor_configs[motor]
            success = self._write_motion(self._interface.move_servo_motor, motor, cfg.maximum_position)

        elif '_servo_min_pos' in step:
            motor: Motor = step['_servo_min_pos']  # noqa
            cfg = self._motor_configs[motor]
            success = self._write_motion(self._interface.move_servo_motor, motor, cfg.minimum_position)

        elif 'delay' in step:
            motor = Motor.DELAY
            duration = step['delay']
            success = self._interface.delay(duration)
            step_deadline = self._timed_ack_timeout(duration)

        elif 'tone' in step:
            motor = Motor.TONE
            freq, duration = step['tone'].split(',')  # noqa  # (hz), (sec)
            frequency_hz = int(freq)
            duration_ms = round(float(duration) * 1000)  # not int(): "1.001" * 1000 is 1000.999...
            step_deadline = self._timed_ack_timeout(duration_ms / 1000.0)
            success = self._send_then_record(
                board,
                SystemCommandKind.PLAY_TONE,
                (frequency_hz, duration_ms),
                partial(self._interface.emit_tone, frequency_hz, duration_ms),
            )
            if success:
                board.skip_uuid_ack_perf_c = True
                self._prev_command_skips_retry = True  # at most once, as a standalone PLAY_TONE

        elif 'stim2' in step or 'stim3' in step:
            # The step names the board line, as the board does; a configured
            # procedure's 'stim3' step keeps meaning STIM3.
            motor = Motor.TONE
            stim_line = 2 if 'stim2' in step else 3
            output = BOARD_STIM_LINE_OUTPUTS[stim_line]
            duration_us = int(step[f'stim{stim_line}'])
            # (output, duration) as HardwareModel.pulse_stim sends it, so
            # the recorded event names the line actually pulsed.
            success = self._send_then_record(
                board,
                SystemCommandKind.PULSE_DIGITAL_OUTPUT,
                (int(output.value), duration_us),
                partial(self._interface.pulse_digital_output, output, duration_us),
            )
            if success:
                # At most once, as for a standalone PULSE_DIGITAL_OUTPUT: a lost
                # ack is skipped (_skip_lost_ack), the step is never re-sent.
                self._prev_command_skips_retry = True
                self._prev_command_timeout = _STIM_ACK_TIMEOUT_S
                board.last_stim_output = output

        elif 'predefined' in step:

            predefined = step['predefined']

            if predefined == 'send':
                motor = Motor.PELLET_X_MOTOR  # could choose Y or Z
                success = self._write_motion(self._interface.fixed_position)

            elif predefined == 'cover':
                motor = Motor.PELLET_COVER_SERVO
                success = self._handle_servo_iface_cmd_compound(compound_movements, motor, self._interface.cover_pellet)

            elif predefined == 'release':
                motor = Motor.PELLET_COVER_SERVO
                success = self._handle_servo_iface_cmd_compound(compound_movements, motor, self._interface.release_pellet)

            elif predefined == 'retrieve':
                motor = Motor.PELLET_LOAD_SERVO
                success = self._handle_servo_iface_cmd_compound(compound_movements, motor, self._interface.retrieve_pellet)

            elif predefined == 'scoop':  # NB: unused
                motor = Motor.PELLET_LOAD_SERVO
                success = self._handle_servo_iface_cmd_compound(compound_movements, motor, self._interface.scoop_pellet)

            elif predefined == 'home':
                # replace by home steps (not predefined->home), 1 for each XYZ :
                motor = Motor.PELLET_Y_MOTOR
                step = {'home': motor}  # for possible retry on ack timeout
                compound_movements[0] = step
                # inject at index 1 the steps:
                compound_movements[1:1] = [
                    {'home': m}
                    for m in [Motor.PELLET_Z_MOTOR, Motor.PELLET_X_MOTOR]
                ]
                logger.debug("initiated home steps: %s", compound_movements)
                success = self._write_motion(self._interface.stepper_home, motor)

            else:
                raise RuntimeError(f"Received unknown/unhandled compound step: {step}")

        elif 'servo_attach' in step:
            motor: Motor = step['servo_attach']  # noqa
            success = self._write_motion(self._interface.servo_attach, motor)

        elif 'servo_detach' in step:
            motor: Motor = step['servo_detach']  # noqa
            success = self._interface.servo_detach(motor)

        elif 'home' in step:
            # NB: to not mix with predefined->home, which is 3 times this home but each with separate stepper.
            motor: Motor = step['home']  # noqa
            success = self._write_motion(self._interface.stepper_home, motor)

        elif '_internal_func' in step:
            func = step['_internal_func']
            motor: Motor = step['_internal_func_motor']  # noqa
            if func is _no_op:
                success = True
                self._compound_step_host_only = True
            else:
                success = self._write_motion(func)  # noqa

        elif 'send_x_rel' in step or 'send_y_rel' in step or 'send_z_rel' in step:
            motor, success = self._perform_send_rel_move(step)

        elif 'x_rel' in step:
            motor = Motor.PELLET_X_MOTOR
            success = self._write_motion(self._interface.move_motor_x, step['x_rel'], relative=True)

        elif 'y_rel' in step:
            motor = Motor.PELLET_Y_MOTOR
            success = self._write_motion(self._interface.move_motor_y, step['y_rel'], relative=True)

        elif 'z_rel' in step:
            motor = Motor.PELLET_Z_MOTOR
            success = self._write_motion(self._interface.move_motor_z, step['z_rel'], relative=True)

        else:
            raise RuntimeError(f"Received unknown/unhandled compound step: {step}")

        assert motor is not None, "all possible compound steps relate to a specific Motor"

        if success:
            if 'x_rel' in step or 'y_rel' in step or 'z_rel' in step:
                self._prev_command_is_relative = True

            after_uuid = self._interface.uuid()
            compound_movements.pop(0)  # remove the one that was just executed successfully
            logger.debug("executed %s write command ; uuid: before=%s after=%s",
                         orig_step, before_uuid, after_uuid)
            if after_uuid != before_uuid:
                # in case need for retry for ack timeout:
                self._prev_command = [_retry_compound, [None, step, compound_movements], None, None]
                # prefer eventual step.uuid_ack_timeout over motor_config.uuid_ack_timeout:
                cmd_ack_timeout = step.get('uuid_ack_timeout')
                if cmd_ack_timeout is None:
                    if motor is not None:
                        motor_cfg = self._motor_configs.get(motor)
                        if motor_cfg is not None:
                            cmd_ack_timeout = motor_cfg.uuid_ack_timeout
                if cmd_ack_timeout is None:
                    cmd_ack_timeout = step_deadline  # a stepper step's profile, a delay's or tone's duration
                elif 'delay' in step or 'tone' in step:
                    cmd_ack_timeout = max(cmd_ack_timeout, step_deadline)  # never less than it takes
                if cmd_ack_timeout is not None:
                    self._prev_command_timeout = cmd_ack_timeout
            self._commanded_pos.update(step_ends)
        else:
            logger.error("%s write command failed", step)

        return success


_STEPPER_AXIS_OF_MOTOR = {Motor.PELLET_X_MOTOR: 0, Motor.PELLET_Y_MOTOR: 1, Motor.PELLET_Z_MOTOR: 2}


def sequence_stepper_targets(
    steps: Iterable[Dict[str, Any]],
    position: Iterable[float],
    send_position: Iterable[float],
) -> Iterable[Tuple[str, float]]:
    """
    Yield (axis, target mm) for every stepper move the compound `steps` command, in order,
    as _perform_next_compound_step runs them, starting from the stepper `position` (x, y, z)
    and the saved send `position` (x, y, z).

    The target is the one CanInterface sends: an absolute step, or a relative one from the
    position the steps before it leave, clamped to [0, _STEPPER_MAX_POS] as
    CanInterface._move_stepper_motor clamps it. x/y/z_rel are relative to the position,
    send_x/y/z_rel to the send position, and predefined send goes to the send position on
    each axis. A save_as_fixed step moves the send position instead. A target the host
    cannot know (relative to an unknown position) is nan; a home step leaves its axis at 0. Servo, delay, tone and stimulus steps yield nothing.
    """
    pos = [float(v) for v in position]
    send = [float(v) for v in send_position]

    def clamp(value: float) -> float:
        return min(max(value, 0.0), _STEPPER_MAX_POS) if math.isfinite(value) else math.nan

    for step in steps:
        for idx, axis in enumerate("xyz"):
            if axis in step:
                value = _to_tuple(step[axis])
                target = clamp(float(value[0] if isinstance(value, tuple) else value))
            elif f"{axis}_rel" in step:
                target = clamp(pos[idx] + float(step[f"{axis}_rel"]))
            elif f"send_{axis}_rel" in step:
                target = clamp(send[idx] + float(step[f"send_{axis}_rel"]))
            else:
                continue
            if step.get("save_as_fixed", False):  # saves the send position, does not move
                send[idx] = target
            else:
                pos[idx] = target
            yield axis, target
        if "home" in step and step["home"] in _STEPPER_AXIS_OF_MOTOR:
            pos[_STEPPER_AXIS_OF_MOTOR[step["home"]]] = 0.0
        predefined = step.get("predefined")
        if predefined == "home":
            pos = [0.0, 0.0, 0.0]
        elif predefined == "send":
            for idx, axis in enumerate("xyz"):
                pos[idx] = send[idx]
                yield axis, send[idx]


def sequence_wait_s(steps: Iterable[Dict[str, Any]]) -> float:
    """Seconds the delay and tone steps of `steps` take on the board."""
    total = 0.0
    for step in steps:
        if 'delay' in step:
            total += float(step['delay'])
        elif 'tone' in step:
            total += float(step['tone'].split(',')[1])
    return total


def default_load_pellet() -> MotorSteps:
    """
    Create the default motor step sequence for loading a pellet.

    Returns:
        A MotorSteps object containing the load pellet sequence
    """
    return MotorSteps("load_pellet",
                      [
                          {'x': 0.0},
                          {'predefined': 'retrieve'},
                          {'delay': 1.0},  # in sec
                          {'z': 5.0},
                          {'predefined': 'scoop'},
                          {'delay': 1.0},
                          {'z': 0.0},  # in mm
                          {'delay': 1.0},
                      ]
                      )


def default_send_pellet() -> MotorSteps:
    """
    Create the default motor step sequence for sending a pellet.

    Returns:
        A MotorSteps object containing the send pellet sequence
    """
    return MotorSteps("send_pellet",
                      [
                          {'predefined': 'send'},
                      ]
                      )


def default_cover_pellet() -> MotorSteps:
    """
    Create the default motor step sequence for covering a pellet.

    Returns:
        A MotorSteps object containing the cover pellet sequence
    """
    return MotorSteps("cover_pellet",
                      [
                          {'predefined': 'cover'},
                      ]
                      )


def default_release_pellet() -> MotorSteps:
    """
    Create the default motor step sequence for releasing a pellet.

    Returns:
        A MotorSteps object containing the release pellet sequence
    """
    return MotorSteps("release_pellet",
                      [
                          {'predefined': 'release'},
                      ]
                      )


def default_move_retract() -> MotorSteps:
    """
    Create the default motor step sequence for move retract.

    Returns:
        A MotorSteps object containing the move retract sequence
    """
    return MotorSteps("move_retract", [
        # NB: need to have each one, even if 0 relative,
        # to make the corresponding axis move to the desired send axis position.
            {"send_z_rel": 0},  # move up/down first
            {"send_x_rel": 0},  # then left/right
            {"send_y_rel": -15},  # then forward/backward
        ],
    )
