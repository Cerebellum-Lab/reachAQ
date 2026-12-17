from __future__ import annotations

import argparse
import contextlib
import signal
import sys
import time
from pathlib import Path
from typing import List, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (
    "src",
    "src",
):
    sys.path.insert(0, str(_REPO_ROOT / _path))

from reachaq.core import Motor
from reachaq.device import (
    CanInterface,
    CanTransportConfiguration,
    MotorConfigurationFile,
    Target,
)
from reachaq.device.can_interface import STEPPER_STOP_UUID, _STEPPER_MAX_POS
from reachaq.device.device_interface import Acknowledge, Version
from reachaq.device.motion_deadline import home_deadline

#: How long a home is waited for when the board did not report its homing velocity.
DEFAULT_HOME_SECONDS = 10.0
#: How long the board has to acknowledge a STOP before it is sent an ESTOP as well.
STOP_CONFIRM_SECONDS = 0.5
#: Signals that end the tool, and so must stop the stage first.
_STOP_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP")


def main() -> int:
    args = _parse_args()
    transport = CanTransportConfiguration(
        kind=args.transport,
        channel=args.channel,
        bitrate=args.bitrate,
        data_bitrate=args.data_bitrate,
        fd=args.fd,
        receive_timeout_seconds=args.receive_timeout_seconds,
    )
    interface = CanInterface(
        required_targets=(Target.PELLET_DEVICE,),
        can_transport=transport,
    )
    try:
        print(
            f"opening CAN transport={transport.kind.value} channel={transport.channel} "
            f"bitrate={transport.bitrate} fd={transport.fd}"
        )
        if not interface.open():
            raise RuntimeError("CAN interface failed to open")
        if not interface.are_addresses_valid():
            raise RuntimeError("required pellet CAN board address was not discovered")
        print(f"pellet board address: {interface.pellet_address}")

        if args.action == "discover":
            messages = _listen(interface, args.listen_seconds)
            if not messages:
                raise RuntimeError("no answer: nothing was received from the board")
            return _refusal_exit_status(messages)
        if args.action == "version":
            if not interface.request_version():
                raise RuntimeError("firmware version request failed")
            messages = _listen(interface, args.listen_seconds)
            if not any(isinstance(message, Version) for message in messages):
                raise RuntimeError("the board did not answer the version request")
            return _refusal_exit_status(messages)
        if args.action == "listen":
            return _refusal_exit_status(_listen(interface, args.listen_seconds))
        if args.action == "request-motor-config":
            motor = _motor_from_name(args.motor)
            if not interface.request_motor_config(motor):
                raise RuntimeError(f"motor configuration request failed for {motor}")
            return _refusal_exit_status(_listen(interface, args.listen_seconds))
        if args.action == "write-motor-config":
            _require_config_write_allowed(args)
            motor = _motor_from_name(args.motor)
            config_path = args.motor_config.expanduser()
            if not config_path.is_file():
                raise RuntimeError(f"motor configuration file does not exist: {config_path}")
            config = _motor_config_from_file(config_path, motor)
            print(f"writing {motor.name} configuration from {config_path}: {config!r}")
            _require_success(interface.set_motor_configuration(motor, config), args.action)
            if not interface.request_motor_config(motor):
                raise RuntimeError(f"motor configuration readback request failed for {motor}")
            return _refusal_exit_status(_listen(interface, args.listen_seconds))

        _require_motion_allowed(args)
        if args.action == "set-x":
            _require_success(interface.set_motor_x(args.position, relative=args.relative), args.action)
        elif args.action == "set-y":
            _require_success(interface.set_motor_y(args.position, relative=args.relative), args.action)
        elif args.action == "set-z":
            _require_success(interface.set_motor_z(args.position, relative=args.relative), args.action)
        elif args.action == "move-load-servo":
            _require_success(interface.move_load_servo(args.position), args.action)
        elif args.action == "move-cover-servo":
            _require_success(interface.move_cover_servo(args.position), args.action)
        elif args.action == "home":
            return _home(interface, _motor_from_name(args.motor), args.listen_seconds)
        else:
            raise RuntimeError(f"Unhandled action: {args.action}")
        return _refusal_exit_status(_listen(interface, args.listen_seconds))
    finally:
        interface.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate reachAQ SocketCAN/PCAN pellet-board communication.")
    parser.add_argument("--transport", choices=("socketcan", "pcan_basic"), default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1000000)
    parser.add_argument("--data-bitrate", type=int, default=5000000)
    parser.add_argument(
        "--fd",
        action="store_true",
        default=True,
        help="Use CAN FD (required by JerryCAN; enabled by default).",
    )
    parser.add_argument("--receive-timeout-seconds", type=float, default=0.0)
    parser.add_argument(
        "--action",
        choices=(
            "discover",
            "version",
            "listen",
            "request-motor-config",
            "write-motor-config",
            "set-x",
            "set-y",
            "set-z",
            "move-load-servo",
            "move-cover-servo",
            "home",
        ),
        default="discover",
    )
    parser.add_argument("--listen-seconds", type=float, default=2.0)
    parser.add_argument("--allow-motion", action="store_true", help="Required for any command that can move hardware.")
    parser.add_argument(
        "--allow-config-write",
        action="store_true",
        help="Required to write a motor configuration to the board; this action does not move hardware.",
    )
    parser.add_argument(
        "--motor-config",
        type=Path,
        default=MotorConfigurationFile.DEFAULT_LOCATION,
        help="Motor configuration YAML used by write-motor-config.",
    )
    parser.add_argument("--position", type=float, default=0.0, help="Position for set/move actions.")
    parser.add_argument("--relative", action="store_true", help="Use relative movement for set-x/set-y/set-z.")
    parser.add_argument("--motor", choices=("x", "y", "z", "load", "cover"), default="x")
    return parser.parse_args()


def _home(interface: CanInterface, motor: Motor, listen_seconds: float) -> int:
    """Home one axis and wait for the board to say it ended.

    The board acknowledges a home when the axis has finished. No acknowledgement
    by the time the slowest home is over means the axis may still be moving, so
    that, and anything else that ends the wait, stops the stage before the bus
    is closed.
    """
    if motor in (Motor.PELLET_LOAD_SERVO, Motor.PELLET_COVER_SERVO):
        raise RuntimeError("home needs --motor x, y or z")
    seconds = max(listen_seconds, _home_seconds(interface, motor))
    with _stop_the_stage_on_error(interface):
        _require_success(interface.stepper_home(motor), "home")
        uuid = interface.uuid()
        messages = _listen(interface, seconds, until_uuid=uuid)
        if not _acknowledged(messages, uuid):
            raise RuntimeError(
                f"the board did not answer the home within {seconds:.1f} s")
    return _refusal_exit_status(messages)


def _home_seconds(interface: CanInterface, motor: Motor) -> float:
    """How long the axis may take to home: full travel at the homing velocity it reported."""
    config = getattr(interface, "get_motor_configuration", lambda _motor: None)(motor)
    seconds = home_deadline(getattr(config, "homing_velocity", None), _STEPPER_MAX_POS)
    return DEFAULT_HOME_SECONDS if seconds is None else seconds


def _acknowledged(messages: Sequence, uuid: int) -> bool:
    return any(isinstance(message, Acknowledge) and message.uuid == uuid for message in messages)


@contextlib.contextmanager
def _stop_the_stage_on_error(interface: CanInterface):
    """Stop the stage if the block ends in any error, an interrupt included.

    SIGTERM and SIGHUP end it as Ctrl-C does. All of them are ignored while the
    stop is sent, so that a second Ctrl-C cannot cut it short.
    """
    def interrupt(_number, _frame):
        raise KeyboardInterrupt

    signals = [getattr(signal, name) for name in _STOP_SIGNALS if hasattr(signal, name)]
    previous = {number: signal.signal(number, interrupt) for number in signals}
    try:
        try:
            yield
        except BaseException:
            for number in signals:
                signal.signal(number, signal.SIG_IGN)
            _stop_the_stage(interface)
            raise
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _stop_the_stage(interface: CanInterface) -> None:
    """STEPPER_STOP where the board has it (capability bit 9), else ESTOP.

    ESTOP follows a STOP the board does not acknowledge. It latches, so the
    operator is told how to clear it. Nothing here raises.
    """
    if interface.has_stepper_motion_safety and _send_stop(interface):
        print("STOP sent and acknowledged: the axis needs a home before it moves again.",
              file=sys.stderr)
        return
    if any(_sent(lambda: interface.estop(True), "ESTOP") for _attempt in range(2)):
        print(
            "ESTOP sent: the board is latched and refuses motion. To clear it, use Hardware "
            "Control > Home or Refresh Hardware in reachAQ.", file=sys.stderr)
        return
    print("ERROR: the stage could not be stopped: cut the stage's power now.", file=sys.stderr)


def _send_stop(interface: CanInterface) -> bool:
    """Send STEPPER_STOP to every axis. True only once the board has acknowledged it."""
    if not _sent(interface.stepper_stop, "STOP"):
        return False
    end = time.perf_counter() + STOP_CONFIRM_SECONDS
    try:
        while time.perf_counter() < end:
            for message in interface.read(50, collect_ms=5):
                if (isinstance(message, Acknowledge) and message.uuid == STEPPER_STOP_UUID
                        and message.error == 0):
                    return True
            time.sleep(0.005)
    except Exception as error:
        print(f"ERROR: reading the STOP's answer failed: {error}", file=sys.stderr)
    return False


def _sent(send, name: str) -> bool:
    try:
        if send():
            return True
        print(f"ERROR: {name} was not written to the bus", file=sys.stderr)
    except Exception as error:
        print(f"ERROR: {name} failed: {error}", file=sys.stderr)
    return False


def _listen(interface: CanInterface, seconds: float, *, until_uuid=None) -> List:
    """Print and return what arrives in `seconds`, or until `until_uuid` is acknowledged."""
    print(f"listening for {seconds:.3f} seconds")
    end = time.perf_counter() + seconds
    received: List = []
    while time.perf_counter() < end:
        messages = interface.read(50, collect_ms=5)
        for message in messages:
            received.append(message)
            print(f"  {message!r}")
        if until_uuid is not None and _acknowledged(messages, until_uuid):
            break
        if not messages:
            time.sleep(0.005)
    print(f"received {len(received)} translated CAN messages")
    return received


def _refusal_exit_status(messages: Sequence) -> int:
    refusals = [message for message in messages
                if isinstance(message, Acknowledge) and message.is_failure]
    for refusal in refusals:
        print(f"ERROR: uuid {refusal.uuid}: {refusal.failure_reason}", file=sys.stderr)
    return 1 if refusals else 0


def _motor_from_name(name: str) -> Motor:
    if name == "x":
        return Motor.PELLET_X_MOTOR
    if name == "y":
        return Motor.PELLET_Y_MOTOR
    if name == "z":
        return Motor.PELLET_Z_MOTOR
    if name == "load":
        return Motor.PELLET_LOAD_SERVO
    if name == "cover":
        return Motor.PELLET_COVER_SERVO
    raise ValueError(f"Unhandled motor name: {name}")


def _motor_config_from_file(path: Path, motor: Motor):
    configurations = MotorConfigurationFile.from_file(path)
    by_motor = {
        configured_motor: config
        for configured_motor, config in (
            configurations.x_config,
            configurations.y_config,
            configurations.z_config,
            configurations.load_config,
            configurations.cover_config,
        )
    }
    try:
        return by_motor[motor]
    except KeyError as exc:
        raise ValueError(f"No pellet motor configuration available for {motor}") from exc


def _require_config_write_allowed(args: argparse.Namespace) -> None:
    if not args.allow_config_write:
        raise RuntimeError(
            "write-motor-config changes board configuration; rerun with --allow-config-write after reviewing the file"
        )


def _require_motion_allowed(args: argparse.Namespace) -> None:
    if not args.allow_motion:
        raise RuntimeError(f"{args.action} can move hardware; rerun with --allow-motion after confirming rig safety")


def _require_success(result: bool, action: str) -> None:
    if not result:
        raise RuntimeError(f"CAN action failed: {action}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
