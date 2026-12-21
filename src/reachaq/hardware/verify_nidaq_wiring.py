"""Check the NI-DAQ channel map against the cables, and record the result.

The configuration asserts which pin carries what. Nothing tested those
assertions, and on this rig several were wrong for weeks while the stream
recorded them happily: inputs that are not connected to what they are named
for still answered to a laser being driven, so they produced clean pulses
rather than silence. That is worse than a dead channel, because it looks like
data. Part of that turned out to be this application's own doing - analog
channels were added without a terminal configuration, which is not uniform
across a 6221 - and part is in the cabling.

Method: drive one thing at a time and watch everything readable.

  * each board stimulus output is held high in turn, with every digital line
    on both boards read as a static level. This needs no timing and no edge
    detection, so it names the pin for each output outright;
  * each laser command output is held at a DC level while the configured
    analog channels are read. A laser's trigger readback (laserN_trigger,
    or laserN_trigger_readback) and its trigger input (laserN_trigger_in)
    follow the board STIM rather than the command, and are not checked
    against it; the board output sweep checks the digital ones.

It reports what it saw and where that contradicts the configuration. It does
not diagnose why: a mislabelled cable, a split, and coupling between inputs
are indistinguishable from this side, and an earlier version of this tool
asserted a mechanism - multiplexer ghosting - that a later measurement
refuted. A channel answering to another channel's driver is reported as
exactly that, and left for someone with a meter.

Shutters stay closed unless --open-shutters is given, so the default run
confirms command copies, tone lines and stimulus triggers without emitting
anything. The photodiodes can only be confirmed with light on them, which is
why that is opt-in.

    python verify_nidaq_wiring.py                 # safe: no emission
    python verify_nidaq_wiring.py --open-shutters # also tests the photodiodes
    python verify_nidaq_wiring.py --dry-run       # show the points, touch nothing
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Run by path from a checkout, prefer that checkout's sources. The app runs it
# as a module, also from a wheel install, where parents[3] is lib/pythonX.Y.
if (_REPO_ROOT / "pyproject.toml").is_file():
    for _path in (
        "src",
    ):
        sys.path.insert(0, str(_REPO_ROOT / _path))
    sys.path.insert(0, str(_REPO_ROOT))

from reachaq.core.configuration import SystemConfiguration  # noqa: E402
from reachaq.app.model.nidaq_wiring_report import (  # noqa: E402
    build_report,
    format_report,
)
from reachaq.app.model.nidaq_wiring_verification import (  # noqa: E402
    CONFIRMED,
    DRIVER,
    OPAQUE,
    SILENT,
    UNEXPECTED,
    UNTESTED,
    WiringCheck,
    WiringVerification,
    wiring_points,
)

DEFAULT_CONFIG = SystemConfiguration.DEFAULT_PATH.expanduser()
DEFAULT_RECORD = SystemConfiguration.DEFAULT_CONFIG_DIR.expanduser() / "nidaq_wiring_verification.json"

#: Ports holding every digital line worth watching. port1 and port2 are the
#: PFI pins on an M-series board, which is where a stimulus trigger lands.
DIGITAL_PORTS = ("port0", "port1", "port2")
SETTLE_SECONDS = 0.15
#: How long each confirmation tone sounds. Long enough to be unmissable
#: in a poll, short enough that nobody minds hearing two of them.
TONE_MS = 400
ANALOG_RATE_HZ = 10_000.0
ANALOG_SAMPLES = 500
#: A response has to clear this to count, which keeps noise and the tail of a
#: decaying ghost from registering as a connection.
ANALOG_THRESHOLD_V = 0.25


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify the NI-DAQ channel map against the cables.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    parser.add_argument("--open-shutters", action="store_true",
                        help="open each shutter while its laser is driven, so "
                             "the photodiodes can be confirmed. This emits "
                             "light.")
    parser.add_argument("--command-volts", type=float, default=1.0,
                        help="level each laser command is held at (default 1.0)")
    parser.add_argument("--observe", type=float, default=0.0, metavar="SECONDS",
                        help="after the driven checks, watch the lines "
                             "nothing here can drive - cam_frames, barcode "
                             "- for this long, and confirm any that change. "
                             "Start the camera or trigger a barcode during "
                             "the window.")
    parser.add_argument("--report", type=Path, default=None,
                        help="also write the formatted report here")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the points the configuration asserts and "
                             "stop, without touching the hardware")
    return parser.parse_args()


def digital_snapshot(tasks):
    return {port: int(task.read()) for port, task in tasks.items()}


def changed_lines(device, before, after):
    """Terminals that went high between two static reads."""
    names = []
    for port, before_bits in before.items():
        rising = (after[port] ^ before_bits) & after[port]
        for bit in range(8):
            if not rising & (1 << bit):
                continue
            if port == "port1":
                names.append(f"/{device}/PFI{bit}")
            elif port == "port2":
                names.append(f"/{device}/PFI{bit + 8}")
            else:
                names.append(f"{device}/port0/line{bit}")
    return names


def check_tones(nidaqmx, interface, configuration, points, report):
    """Confirm the tone lines through the tone, not through a spare output.

    Holding STIM0 high with a digital write proves the cable. It does not
    prove the thing the rig actually depends on, which is that asking the
    board for a tone raises the line the configuration reads as tone1 or
    tone2 - a different mechanism, driven by the tone generator rather than
    by the host, and gated on the frequency matching the one the devicetree
    assigns to that pin.

    So each mapped frequency is played and the line that follows is recorded.
    A tone at an unmapped frequency raises nothing, by design, which is why
    the frequencies come from the board's mapping rather than from taste.
    """
    from reachaq.device.device_interface import TONE_CONFIRMATION_FREQUENCIES_HZ

    ports = getattr(configuration, "nidaq_ports", None)
    by_field = {}
    for frequency, field in TONE_CONFIRMATION_FREQUENCIES_HZ:
        channel = getattr(ports, field, None)
        if channel:
            by_field[frequency] = (field, channel)
    if not by_field:
        print("\n" + "no tone confirmation lines are configured")
        return

    devices = sorted({channel.strip("/").split("/", 1)[0]
                      for _field, channel in by_field.values()})
    tasks = {}
    try:
        for device in devices:
            for port in DIGITAL_PORTS:
                try:
                    task = nidaqmx.Task(f"tone_{device}_{port}")
                    task.di_channels.add_di_chan(f"{device}/{port}")
                    task.read()
                    tasks[(device, port)] = task
                except Exception:
                    continue
        if not tasks:
            print("\n" + "no digital port could be opened to watch the tones")
            return

        print("\n" + "--- tone confirmations, one mapped frequency at a time ---")
        for frequency, (field, channel) in sorted(by_field.items()):
            device = channel.strip("/").split("/", 1)[0]
            before = {port: int(task.read())
                      for (dev, port), task in tasks.items() if dev == device}
            if not interface.emit_tone(int(frequency), int(TONE_MS)):
                print(f"  {frequency} Hz was not accepted by the board")
                continue
            seen = set()
            deadline = time.time() + TONE_MS / 1000.0 + 0.3
            while time.time() < deadline:
                after = {port: int(task.read())
                         for (dev, port), task in tasks.items() if dev == device}
                seen.update(changed_lines(device, before, after))
            observed = sorted(seen)
            print(f"  {frequency} Hz raised: {', '.join(observed) or 'nothing'}")
            for point in points:
                if point.name != field:
                    continue
                if any(matches(point.physical_channel, name) for name in observed):
                    report(point, f"raised by a {frequency} Hz tone, which is "
                                  "the mapping the board assigns to this line")
    finally:
        for task in tasks.values():
            try:
                task.close()
            except Exception:
                pass


def observe_undriven(nidaqmx, points, seconds, undriven, report):
    """Watch the lines nothing in this run drives, and see if they move.

    cam_frames and barcode are sourced by a running camera and a session,
    neither of which exists here, so the driven phase can only ever report
    them untested. It cannot drive them; it can watch while somebody else
    does, which turns "nothing is known" into an answer an operator can
    produce in one action.

    What this confirms is weaker than the driven checks, and is recorded as
    such: a line that changes while being watched carries something, which is
    not the same as carrying what the configuration says it does. The
    operator asserts the cause by choosing when to start the camera.
    """
    # Only the digital ports are read: an analog trigger readback listed here
    # could never be seen to change.
    watched = [point for point in points if point.fingerprint in undriven
               and not (is_trigger_readback(point) and _is_analog(point))]
    if not watched:
        # Any undriven point left out is an analog readback: it had no
        # driver either, and saying every point had one was wrong.
        analog = [point.name for point in points if point.fingerprint in undriven]
        if analog:
            print("\n" + "nothing to observe: the undriven points left are "
                  "analog, and only digital lines can be watched: "
                  + ", ".join(analog))
        else:
            print("\n" + "nothing to observe: every point had a driver")
        return
    devices = sorted({point.physical_channel.strip("/").split("/", 1)[0]
                      for point in watched})
    tasks = {}
    try:
        for device in devices:
            for port in DIGITAL_PORTS:
                try:
                    task = nidaqmx.Task(f"observe_{device}_{port}")
                    task.di_channels.add_di_chan(f"{device}/{port}")
                    task.read()
                    tasks[(device, port)] = task
                except Exception:
                    continue
        if not tasks:
            print("\n" + "no digital port could be opened to observe")
            return

        print("\n" + f"--- watching {len(watched)} undriven line(s) "
              f"for {seconds:g}s: {', '.join(p.name for p in watched)} ---")
        print("    start the camera or trigger a barcode now")
        baseline = {key: int(task.read()) for key, task in tasks.items()}
        seen = set()
        deadline = time.time() + seconds
        while time.time() < deadline:
            for (device, port), task in tasks.items():
                try:
                    word = int(task.read())
                except Exception:
                    continue
                for name in changed_lines(
                        device, {port: baseline[(device, port)]}, {port: word}):
                    seen.add(name)
        print(f"    changed: {', '.join(sorted(seen)) if seen else 'nothing'}")
        for point in watched:
            if any(matches(point.physical_channel, name) for name in seen):
                report(point, f"changed while watched for {seconds:g}s; nothing "
                              "in this run drove it, so what caused it is the "
                              "operator's assertion")
    finally:
        for task in tasks.values():
            try:
                task.close()
            except Exception:
                pass


def matches(point_channel, observed):
    """Whether an observed terminal is the one a config point names.

    The two are spelled differently in places - a configuration says
    `PXI1Slot5/port0/line0` and a terminal is `/PXI1Slot5/PFI0` - so compare
    on the normalised tail rather than the exact string.
    """
    return point_channel.strip("/").lower() == observed.strip("/").lower()


def check_digital(nidaqmx, interface, configuration, points, report):
    """Hold each board output high and see which pin follows it."""
    from reachaq.device import DigitalOutputs
    from reachaq.device.device_interface import BOARD_STIM_LINE_OUTPUTS

    label_of = {output: f"board STIM{line}"
                for line, output in BOARD_STIM_LINE_OUTPUTS.items()}
    devices = sorted({point.physical_channel.strip("/").split("/", 1)[0]
                      for point in points
                      if "/" in point.physical_channel.strip("/")})

    tasks = {}
    try:
        for device in devices:
            for port in DIGITAL_PORTS:
                try:
                    task = nidaqmx.Task(f"verify_{device}_{port}")
                    task.di_channels.add_di_chan(f"{device}/{port}")
                    task.read()
                    tasks[(device, port)] = task
                except Exception:
                    # A board without this port simply has nothing to watch.
                    continue

        for output in DigitalOutputs:
            label = label_of.get(output, output.name)
            per_device_before = {
                device: {port: int(task.read())
                         for (dev, port), task in tasks.items() if dev == device}
                for device in devices
            }
            interface.set_digital_output(output, True)
            try:
                time.sleep(SETTLE_SECONDS)
                per_device_after = {
                    device: {port: int(task.read())
                             for (dev, port), task in tasks.items() if dev == device}
                    for device in devices
                }
            finally:
                # A failed read must not leave the board output high.
                interface.set_digital_output(output, False)
            time.sleep(SETTLE_SECONDS)

            observed = []
            for device in devices:
                observed.extend(changed_lines(
                    device, per_device_before[device], per_device_after[device]))
            report(label, observed)
    finally:
        for task in tasks.values():
            try:
                task.close()
            except Exception:
                pass


def read_analog(nidaqmx, channels, terminal_config):
    """One short buffered read of these channels, referenced as the stream is.

    Referencing matters more than it looks: left to DAQmx the mode is not
    uniform across a 6221's channel range, and the run would then measure a
    different circuit from the one the application records.
    """
    from nidaqmx.constants import AcquisitionType

    task = nidaqmx.Task("verify_analog")
    try:
        for channel in channels:
            if terminal_config is None:
                task.ai_channels.add_ai_voltage_chan(channel)
            else:
                task.ai_channels.add_ai_voltage_chan(
                    channel, terminal_config=terminal_config)
        task.timing.cfg_samp_clk_timing(
            ANALOG_RATE_HZ, sample_mode=AcquisitionType.FINITE,
            samps_per_chan=ANALOG_SAMPLES)
        raw = task.read(number_of_samples_per_channel=ANALOG_SAMPLES, timeout=5.0)
        rows = raw if isinstance(raw[0], list) else [raw]
        return {channel: sum(row) / len(row) for channel, row in zip(channels, rows)}
    finally:
        try:
            task.close()
        except Exception:
            pass


def inspect_configuration(configuration):
    """What the boards say about this map, before anything is driven.

    Discovery needs the hardware, and this tool is useful without it, so a
    failure to discover is reported as a note rather than swallowed: the
    configuration could not be checked, which is not the same as it passing.
    """
    try:
        from reachaq.app.model.nidaq_discovery import discover_nidaq_devices
        from reachaq.app.model.nidaq_validation import (
            chassis_identification_note,
            validate_nidaq_configuration,
        )
    except Exception as error:
        return (), (f"configuration could not be checked: {error}",)

    devices, error = discover_nidaq_devices()
    if error or not devices:
        detail = f": {error}" if error else ""
        return (), (f"no boards to check the configuration against{detail}",)

    issues = validate_nidaq_configuration(
        devices,
        stream=configuration.nidaq_stream,
        ports=configuration.nidaq_ports,
        laser=configuration.laser,
    )
    notes = tuple(n for n in (chassis_identification_note(devices),) if n)
    return tuple(issue.describe() for issue in issues), notes


#: A laser's board-trigger readback: laserN_trigger, as the channel plan
#: names it, or laserN_trigger_readback, the custom channel the reference rig
#: acquires it as (the NI block fixture under tests/).
_TRIGGER_READBACK = re.compile(r"laser\d+_trigger(?:_readback)?")
#: What a trigger readback's check says when nothing here confirmed it.
TRIGGER_READBACK_NOT_CHECKED = (
    "trigger readback: not checked against the command (it follows the "
    "board STIM)")


def is_trigger_readback(point) -> bool:
    """Whether `point` is a laser's board-trigger readback (_TRIGGER_READBACK)."""
    return bool(_TRIGGER_READBACK.fullmatch(point.name))


def _is_analog(point) -> bool:
    return "/ai" in point.physical_channel


def follows_laser_command(point, number) -> bool:
    """Whether `point` should follow laser `number`'s command.

    Its inputs do, by name. Its trigger readback does not: it carries the
    board's STIM line, and held against the command a correctly wired one
    read as silent. Nor does its trigger input, laserN_trigger_in, the PFI
    the STIM arrives on: the board output sweep checks it, and with CAN down
    it read as silent, nothing having driven it.
    """
    return (point.name.startswith(f"laser{number}_")
            and not is_trigger_readback(point)
            and not point.name.endswith("_trigger_in"))


def record_laser_responses(analog_points, number, levels, observed_by_point):
    """Note what moved while laser `number`'s command was held; the channels.

    A point belongs to this laser when the configuration says so by name.
    Anything else that moved is a contradiction, and the run reports it
    without deciding what causes it.
    """
    responded = sorted(c for c, v in levels.items()
                       if abs(v) >= ANALOG_THRESHOLD_V)
    for point in analog_points:
        if point.physical_channel not in responded:
            continue
        if follows_laser_command(point, number):
            observed_by_point[point.fingerprint] = (
                CONFIRMED,
                f"responded to laser {number} at "
                f"{levels[point.physical_channel]:.3f} V")
        else:
            observed_by_point.setdefault(point.fingerprint, (
                UNEXPECTED,
                f"responded to laser {number}, which it is not "
                f"assigned to, at "
                f"{levels[point.physical_channel]:.3f} V"))
    return responded


def driver_exercised(point, lasers_driven, board_outputs_exercised) -> bool:
    """Whether this run drove anything that should have moved this point.

    The distinction decides between "did not respond", which is evidence
    of a missing cable, and "nothing asked it to", which is no evidence at
    all. cam_frames and barcode fall in the second group: their sources
    are a running camera and a session, neither of which exists here.
    """
    for number in lasers_driven:
        if follows_laser_command(point, number):
            return True
    if not board_outputs_exercised:
        return False
    # The sweep holds each board STIM high and reads every digital line: a
    # digital trigger readback is asked there. An analog one is read by
    # nothing here while a STIM line is held.
    return (point.name in {"tone1", "tone2"}
            or point.name.endswith("_trigger_in")
            or (is_trigger_readback(point) and not _is_analog(point)))


def judge_points(points, observed_by_point, lasers_driven,
                 board_outputs_exercised):
    """A check for every point, from what moved and what was driven."""

    def exercised(point):
        return driver_exercised(point, lasers_driven, board_outputs_exercised)

    checks = []
    # Observable points first: a driver is confirmed by what it moved, so its
    # witnesses have to exist before it is judged.
    for point in sorted(points, key=lambda p: p.kind == DRIVER):
        if point.kind == OPAQUE:
            checks.append(WiringCheck.for_point(
                point, UNTESTED, "not observable", point.opaque_reason))
            continue
        method = ("held DC on its laser command"
                  if "/ai" in point.physical_channel
                  else "static level while each board output was held high")
        if point.fingerprint in observed_by_point and not exercised(point):
            method = "watched while the operator drove it"

        if point.fingerprint in observed_by_point:
            status, detail = observed_by_point[point.fingerprint]
        elif point.kind == DRIVER:
            # An output cannot answer to itself. It is confirmed by what it
            # made move: if this laser's command copy responded, the command
            # output reached it.
            witnesses = [c for c in checks
                         if c.status == CONFIRMED
                         and c.name.startswith(point.name + "_")]
            if witnesses:
                status = CONFIRMED
                method = "confirmed through what it drove"
                detail = "drove " + ", ".join(c.name for c in witnesses)
            else:
                status = SILENT
                method = "confirmed through what it drove"
                detail = "driving it moved nothing it is wired to"
        elif exercised(point):
            status = SILENT
            detail = "its driver was exercised and it did not respond"
        elif is_trigger_readback(point):
            # The command says nothing about it: an analog readback, which
            # nothing here reads while a STIM line is held, or a digital one
            # with no board output sweep (CAN down).
            status = UNTESTED
            method = "not checked against the command"
            detail = TRIGGER_READBACK_NOT_CHECKED
        else:
            status = UNTESTED
            method = "no driver available"
            detail = "nothing in this run drives it"
        checks.append(WiringCheck.for_point(point, status, method, detail))
    return checks


def emit_report(configuration, verification, issues, notes, path) -> None:
    report = build_report(configuration, verification, issues=issues,
                          notes=notes)
    text = format_report(report)
    print()
    print(text)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + chr(10), encoding="utf-8")
        print()
        print(f"report written to {path}")


def main() -> int:
    args = parse_args()
    configuration = SystemConfiguration.load_yaml_file(args.config,
                                                       save_backup=False)
    points = wiring_points(configuration)
    issues, notes = inspect_configuration(configuration)

    print(f"{len(points)} points asserted by {args.config}")
    for point in points:
        note = f"  ({point.opaque_reason})" if point.kind == OPAQUE else ""
        print(f"  {point.name:<26} {point.physical_channel:<26} "
              f"{point.role}{note}")
    if args.dry_run:
        # Everything that can be said without touching the rig: where
        # each point is on the block, anything the boards already disagree
        # with, and what the last run found. Reading the existing record
        # matters - a dry run that ignored it would report a confirmed rig
        # as entirely unknown.
        emit_report(configuration, WiringVerification.load(args.record),
                    issues, notes, args.report)
        return 0

    import nidaqmx
    from reachaq.device import (
        CanInterface,
        CanTransportConfiguration,
        LaserChannelId,
        Target,
    )
    from reachaq.app.model.laser_model import LaserModel

    analog_points = [p for p in points
                     if p.kind != OPAQUE and "/ai" in p.physical_channel]
    observed_by_point = {}
    # Which drivers actually ran, so a point that stayed silent can be told
    # apart from one nothing asked a question of.
    lasers_driven = set()
    board_outputs_exercised = False

    def record_digital(label, observed):
        print(f"\n{label} drives: "
              + (", ".join(observed) if observed else "nothing"))
        for point in points:
            if point.kind == OPAQUE:
                continue
            if any(matches(point.physical_channel, terminal)
                   for terminal in observed):
                observed_by_point[point.fingerprint] = (
                    CONFIRMED, f"held high by {label}")

    # The transport the app opens (REACHAQ_CAN_*; SocketCAN can0, 1 M / 5 M
    # FD by default on a Linux PC), not a fixed one.
    interface = CanInterface(
        required_targets=(Target.PELLET_DEVICE,),
        can_transport=CanTransportConfiguration.from_environment(),
    )
    laser = LaserModel()
    try:
        if not interface.open() or not interface.are_addresses_valid():
            print("CAN did not come up; board outputs cannot be checked")
        else:
            print("\n--- board outputs, held high one at a time ---")
            check_digital(nidaqmx, interface, configuration, points,
                          record_digital)
            board_outputs_exercised = True
            # After the digital sweep, so a tone confirmation replaces the
            # weaker evidence rather than the other way round.
            try:
                check_tones(nidaqmx, interface, configuration, points,
                            lambda point, detail: observed_by_point.__setitem__(
                                point.fingerprint, (CONFIRMED, detail)))
            except Exception as error:
                print(f"tone confirmation check failed: {error}")

        if analog_points and configuration.laser.backend == "nidaq":
            from nidaqmx.constants import TerminalConfiguration
            mode_name = getattr(
                configuration.nidaq_stream, "analog_terminal_config", "") or ""
            terminal_config = getattr(
                TerminalConfiguration, mode_name.upper(), None)
            print(f"\n--- laser commands, held at {args.command_volts:g} V, "
                  f"analog referencing {mode_name or 'as DAQmx chooses'} ---")
            laser.load_configuration(configuration.laser,
                                     feedback_reader=lambda _c: 0.0)
            order = [p.physical_channel for p in analog_points]
            for channel in configuration.laser.channels:
                number = channel.channel_id.value
                if args.open_shutters:
                    laser.set_shutter_open(LaserChannelId(number), True)
                laser.set_command_voltage(LaserChannelId(number),
                                          args.command_volts)
                time.sleep(SETTLE_SECONDS)
                levels = read_analog(nidaqmx, order, terminal_config)
                laser.set_command_voltage(
                    LaserChannelId(number), channel.minimum_command_volts)
                if args.open_shutters:
                    laser.set_shutter_open(LaserChannelId(number), False)

                responded = record_laser_responses(
                    analog_points, number, levels, observed_by_point)
                print(f"\nlaser {number} at {args.command_volts:g} V moved: "
                      + (", ".join(f"{c.split('/')[-1]}={levels[c]:.3f}V"
                                   for c in responded) or "nothing"))
                lasers_driven.add(number)
    finally:
        try:
            laser.close()
        except Exception:
            pass
        try:
            interface.close()
        except Exception:
            pass

    if args.observe > 0:
        undriven = {
            point.fingerprint for point in points
            if point.kind != OPAQUE
            and point.fingerprint not in observed_by_point
            and not driver_exercised(point, lasers_driven,
                                     board_outputs_exercised)
        }

        def record_observed(point, detail):
            observed_by_point[point.fingerprint] = (CONFIRMED, detail)

        try:
            observe_undriven(nidaqmx, points, args.observe, undriven,
                             record_observed)
        except Exception as error:
            print(f"observation failed: {error}")

    checks = judge_points(points, observed_by_point, lasers_driven,
                          board_outputs_exercised)

    verification = WiringVerification(
        checks=tuple(checks),
        generated_on=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    verification.save(args.record)

    print()
    print(f"--- result, written to {args.record} ---")
    emit_report(configuration, verification, issues, notes, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
