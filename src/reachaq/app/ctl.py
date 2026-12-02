"""reachaq-ctl: drive a running reachAQ (the operator GUI or reachaq-headless) from a shell.

It talks to the app's local API (loopback, port from the discovery record), so it works
over ``ssh`` without the rig's display. With no app running, start a display-less host:

    reachaq-headless --start-mode idle &

Every command prints one JSON object on stdout:

    {"ok": true|false, "command": "...", "result": "success|failed|...", "data": ..., "error": ...}

``watch`` prints one JSON event per line instead.

Commands that move the pellet stage need ``--confirm-motion``. Record also needs
``--confirm-laser`` when the selected protocol can fire a stimulus. The app checks
both, so a raw client cannot skip them. ``stage stop`` (ESTOP) never needs one.

Commands that change anything take the rig exclusive lock (``flock -n`` on
/tmp/reachaq-rig-exclusive.lock) for as long as they run, and exit 4 when another
holder has it. Inside a sequence already wrapped in ``flock``, pass ``--lock-held``:
the lock is then checked to be held, not taken. Read-only commands (instances,
status, watch, calib list) and the stops (stage stop, record stop) never take it.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | refused or failed |
| 2 | usage, including a missing confirmation |
| 3 | no running instance, or several |
| 4 | rig lock busy |
| 5 | timed out |
"""

import argparse
import json
import os
import queue
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

try:
    import fcntl
except ImportError:  # Windows: no flock, and no rig runs there.
    fcntl = None

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_NO_INSTANCE = 3
EXIT_LOCK_BUSY = 4
EXIT_TIMEOUT = 5

RIG_LOCK_PATH = Path("/tmp/reachaq-rig-exclusive.lock")
USER_DEFINED = "USER_DEFINED"

#: The commands that answer "pending" and send their result when the job ends. reachaq-ctl
#: waits for that result however long it takes (unless --timeout is given), so the rig lock
#: is held for as long as the job runs.
LONG_JOBS = frozenset({"capture.start", "capture.stop", "hardware.refresh", "calib.dcs", "calib.make3d"})
#: How long to wait for an answer to anything else, and for a long job's first answer.
DEFAULT_TIMEOUT = 30.0
#: How often a long wait checks that the app is still connected.
POLL_S = 1.0

#: The confirmations each command needs (the app checks them too; record may add "laser").
CONFIRMATIONS = {
    "capture.start": ("motion",),
    "hardware.refresh": ("motion",),
    "record.start": ("motion",),
    "calib.make3d": ("motion",),
    "stage.home": ("motion",),
    "stage.set": ("motion",),
    **{f"pellet.{name}": ("motion",) for name in ("load", "send", "retract", "release", "cover")},
}

READ_ONLY = {"instances", "status", "watch", "calib.list"}
#: Never wait on the rig lock: stopping must work while a long job (make3d) holds it.
STOPS = {"stage.stop", "record.stop"}


class CtlError(Exception):
    def __init__(self, message: str, code: int = EXIT_FAILED, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


def emit(payload: Dict[str, Any], stream=None) -> None:
    stream = stream or sys.stdout
    stream.write(json.dumps(payload, default=str) + "\n")
    stream.flush()


# --- rig lock --------------------------------------------------------------------------

@contextmanager
def rig_lock(path: Path, *, held: bool) -> Iterator[str]:
    """Hold the rig exclusive lock for the block, non-blocking; CtlError(EXIT_LOCK_BUSY) when
    another holder has it. With `held` the caller says an outer flock holds it: it is only
    checked to be held (taking it must fail). Yields how the lock was honoured."""
    if fcntl is None:
        yield "unsupported"
        return
    path = Path(path)
    try:
        handle = open(path, "a")
    except OSError as err:
        raise CtlError(f"cannot open the rig lock {path}: {err}", EXIT_LOCK_BUSY) from None
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            taken = True
        except BlockingIOError:
            taken = False
        if taken and held:
            fcntl.flock(handle, fcntl.LOCK_UN)
            raise CtlError(f"--lock-held was given, but nothing holds {path}", EXIT_LOCK_BUSY)
        if not taken and not held:
            raise CtlError(f"rig lock {path} is held by another process; wait, or pass --lock-held "
                           "if this command runs inside your own flock", EXIT_LOCK_BUSY)
        if not taken:
            yield "held-by-caller"
            return
        try:
            yield "taken"
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# --- API -------------------------------------------------------------------------------

def connect(args):
    from reachaq.core.api.client import ApiClient
    from reachaq.core.api.discovery import ApiInstanceNotFound

    simulated = {"rig": False, "simulated": True}.get(args.instance)
    try:
        return ApiClient(host=args.host, port=args.port, timeout=args.connect_timeout, simulated=simulated)
    except ApiInstanceNotFound as err:
        raise CtlError(str(err), EXIT_NO_INSTANCE) from None
    except OSError as err:
        raise CtlError(f"cannot reach the reachAQ local API: {err}", EXIT_NO_INSTANCE) from None


def _outcome(command: str, response: Dict[str, Any]) -> Dict[str, Any]:
    result = response.get("result")
    ok = result == "success"
    payload = {"ok": ok, "command": command, "result": result, "data": response.get("data"),
               "error": None if ok else response.get("errorMessage")}
    if not ok:
        message = response.get("errorMessage") or f"{command}: {result}"
        code = EXIT_USAGE if "needs confirmation" in message else EXIT_FAILED
        raise CtlError(message, code, payload)
    return payload


def _timed_out(command: str, timeout: float) -> CtlError:
    return CtlError(f"{command}: no answer within {timeout:.0f} s; the app may still be running it "
                    "and the rig lock is released (reachaq-ctl status / watch; stage stop to halt motion)",
                    EXIT_TIMEOUT)


def _wait_final(client, command: str, nonce: str, timeout: Optional[float]) -> Dict[str, Any]:
    """A long job's final response. Without `timeout` it waits for as long as the job runs,
    checking that the app is still connected; the first Ctrl-C only says the job goes on
    (leaving would release the rig lock under it), the second leaves."""
    deadline = None if timeout is None else time.monotonic() + timeout
    interrupted = False
    while True:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise _timed_out(command, timeout)
        try:
            return client.wait_response(nonce, timeout=POLL_S if remaining is None else min(POLL_S, remaining))
        except queue.Empty:
            pass
        except KeyboardInterrupt:
            if interrupted:
                raise
            interrupted = True
            sys.stderr.write(f"reachaq-ctl: {command} is still running in the app; waiting for it so the rig "
                             "lock stays held. Ctrl-C again to leave anyway (stage stop halts motion).\n")
            continue
        if not client.connected:
            try:  # an answer read just before the connection closed
                return client.wait_response(nonce, timeout=0)
            except queue.Empty:
                pass
            raise CtlError(f"{command}: the app closed the connection before the job ended; its outcome is "
                           "unknown (reachaq-ctl status)", EXIT_NO_INSTANCE)


def request(client, command: str, data: Dict[str, Any], *, timeout: Optional[float],
            api_command: str = USER_DEFINED):
    """Send `command`, wait for its final response, and return the payload to print. A long
    job is waited for however long it takes unless `timeout` is given."""
    import uuid

    nonce = uuid.uuid4().hex
    custom = command if api_command == USER_DEFINED else None
    first_timeout = DEFAULT_TIMEOUT if timeout is None else min(timeout, DEFAULT_TIMEOUT)
    try:
        first = client.request(api_command, data, nonce=nonce, custom_command=custom, timeout=first_timeout)
    except queue.Empty:
        raise _timed_out(command, first_timeout) from None
    if first.get("result") == "pending_with_notification":
        first = _wait_final(client, command, nonce, timeout)
    return _outcome(command, first)


# --- commands --------------------------------------------------------------------------

def _confirmations(args) -> List[str]:
    return [name for name, flag in (("motion", args.confirm_motion), ("laser", args.confirm_laser)) if flag]


def build_request(args) -> (str, Dict[str, Any]):
    """The API command name and data for the parsed arguments."""
    group, action = args.group, getattr(args, "action", None)
    data: Dict[str, Any] = {}
    if group == "status":
        return "status", data
    if group == "capture":
        return f"capture.{action}", data
    if group == "hardware":
        return "hardware.refresh", data
    if group == "record":
        if action == "start" and args.accept_setup_difference:
            data["acceptSetupDifference"] = True
        return f"record.{action}", data
    if group == "live3d":
        return "live3d.set", {"enabled": action == "on"}
    if group == "calib":
        if action == "list":
            return "calib.list", data
        if action == "activate":
            return "calib.activate", {"id": args.id}
        if action == "dcs":
            data.update(duration=args.duration, overwrite=args.overwrite, dryRun=args.dry_run)
            if args.output:
                data["path"] = args.output
            return "calib.dcs", data
        if action == "make3d":
            data.update(moveList=args.move_list, rescout=args.rescout,
                        acceptScoutAdvice=args.accept_scout_advice, activate=args.activate)
            if args.cameras:
                data["cameras"] = [name.strip() for name in args.cameras.split(",") if name.strip()]
            return "calib.make3d", data
    if group == "stage":
        if action == "set":
            return "stage.set", {"x": args.x, "y": args.y, "z": args.z, "dcs": args.dcs}
        return f"stage.{action}", data
    if group == "pellet":
        return f"pellet.{action}", data
    raise CtlError(f"unknown command {group} {action}", EXIT_USAGE)


def run_instances(args) -> Dict[str, Any]:
    from reachaq.core.api.discovery import list_api_instances

    instances = list_api_instances()
    return {"ok": True, "command": "instances", "result": "success", "error": None,
            "data": [{"pid": i.pid, "host": i.host, "port": i.port, "simulated": i.simulated} for i in instances]}


def run_watch(args) -> int:
    kinds = {k.lower() for k in args.kind or ()}
    until = args.until.lower() if args.until else None
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    seen = 0
    with connect(args) as client:
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return EXIT_TIMEOUT if until else EXIT_OK
            try:
                event = client.events.get(timeout=1.0 if remaining is None else min(1.0, remaining))
            except queue.Empty:
                continue
            name = str(event.get("name") or event.get("kind")).lower()
            if kinds and name not in kinds:
                continue
            emit(event)
            seen += 1
            if until and name == until:
                return EXIT_OK
            if args.count and seen >= args.count:
                return EXIT_OK


def run(args) -> int:
    if args.group == "instances":
        emit(run_instances(args))
        return EXIT_OK
    if args.group == "watch":
        return run_watch(args)
    command, data = build_request(args)
    missing = [name for name in CONFIRMATIONS.get(command, ()) if name not in _confirmations(args)]
    if missing:
        raise CtlError(f"{command} needs confirmation: {' '.join('--confirm-' + m for m in missing)}",
                       EXIT_USAGE)
    data["confirm"] = _confirmations(args)
    timeout = args.timeout

    def call():
        with connect(args) as client:
            return request(client, command, data, timeout=timeout)

    if command in READ_ONLY or command in STOPS:
        payload = call()
    else:
        with rig_lock(args.rig_lock, held=args.lock_held) as lock:
            payload = call()
            payload["rigLock"] = lock
    emit(payload)
    return EXIT_OK


# --- arguments -------------------------------------------------------------------------

def _common() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    group = common.add_argument_group("connection and safety")
    group.add_argument("--port", type=int, default=None, help="the API port (default: from the discovery record)")
    group.add_argument("--host", default="127.0.0.1", help="the API host, with --port")
    group.add_argument("--instance", choices=("any", "rig", "simulated"), default="any",
                       help="which running instance, when a --simulate one runs beside the rig's")
    group.add_argument("--timeout", type=float, default=None,
                       help="seconds to wait for the result (default: 30, and a long job until it ends)")
    group.add_argument("--connect-timeout", type=float, default=5.0, help=argparse.SUPPRESS)
    group.add_argument("--confirm-motion", action="store_true", help="allow the pellet stage to move")
    group.add_argument("--confirm-laser", action="store_true", help="allow the laser or a stimulus to fire")
    group.add_argument("--lock-held", action="store_true",
                       help="the rig lock is held by the caller's own flock: check it, do not take it")
    group.add_argument("--rig-lock", type=Path, default=RIG_LOCK_PATH, help=argparse.SUPPRESS)
    return common


def make_parser() -> argparse.ArgumentParser:
    common = _common()
    parser = argparse.ArgumentParser(
        prog="reachaq-ctl", description="Drive a running reachAQ from a shell; prints JSON.",
        epilog="Exit codes: 0 ok, 1 refused/failed, 2 usage or missing confirmation, 3 no instance, "
               "4 rig lock busy, 5 timed out.")
    groups = parser.add_subparsers(dest="group", required=True, metavar="COMMAND")

    groups.add_parser("instances", parents=[common], help="list the running instances with an API")
    groups.add_parser("status", parents=[common], help="status, calibration, DCS, stage and ESTOP")
    watch = groups.add_parser("watch", parents=[common], help="print the app's events as JSON lines")
    watch.add_argument("--kind", action="append", help="only this event name (repeatable)")
    watch.add_argument("--until", help="stop after this event name (exit 5 if it never comes)")
    watch.add_argument("--count", type=int, default=0, help="stop after this many events")

    def actions(name, help, choices):
        sub = groups.add_parser(name, help=help)
        acts = sub.add_subparsers(dest="action", required=True, metavar="ACTION")
        made = {}
        for choice, choice_help in choices:
            made[choice] = acts.add_parser(choice, parents=[common], help=choice_help)
        return made

    actions("capture", "System Mode", [("start", "start acquisition (homes the stage)"),
                                       ("stop", "stop acquisition")])
    hardware = groups.add_parser("hardware", help="Refresh Hardware")
    hardware_actions = hardware.add_subparsers(dest="action", required=True, metavar="ACTION")
    hardware_actions.add_parser("refresh", parents=[common], help="refresh or retry hardware (may home the stage)")
    record = actions("record", "Record", [("start", "start recording"), ("stop", "stop recording")])
    record["start"].add_argument("--accept-setup-difference", action="store_true",
                                 help="record although the cameras differ from the calibration or look moved")
    actions("live3d", "live 3D", [("on", "switch live 3D on"), ("off", "switch live 3D off")])
    calib = actions("calib", "calibration", [
        ("list", "the calibration library"),
        ("activate", "set a library entry active"),
        ("dcs", "Calibrate Coordinate System (send the pellet first)"),
        ("make3d", "Make 3D calibration (moves the stage)"),
    ])
    calib["activate"].add_argument("id", help="the calibration id")
    calib["dcs"].add_argument("--duration", type=float, default=3.0, help="seconds captured")
    calib["dcs"].add_argument("--output", help="where to save (default: the configured DCS file)")
    calib["dcs"].add_argument("--overwrite", action="store_true", help="replace an existing file")
    calib["dcs"].add_argument("--dry-run", action="store_true",
                              help="capture and check only: save nothing, and print the numbers")
    calib["make3d"].add_argument("--cameras", help="comma-separated camera names (default: all usable)")
    calib["make3d"].add_argument("--move-list", choices=("handwritten", "scout"), default="handwritten")
    calib["make3d"].add_argument("--rescout", action="store_true", help="scout again, ignoring the saved list")
    calib["make3d"].add_argument("--accept-scout-advice", action="store_true",
                                 help="go on when the scout says a camera saw too little")
    calib["make3d"].add_argument("--activate", choices=("never", "if-pass", "always"), default="never",
                                 help="make it active: never (default), on a pass, or on a pass or warn")
    stage = actions("stage", "pellet stage", [("stop", "ESTOP now (no confirmation)"),
                                              ("home", "home (releases an operator STOP)"),
                                              ("set", "set the send position")])
    for axis in "xyz":
        stage["set"].add_argument(axis, type=float, help=f"{axis} (mm)")
    stage["set"].add_argument("--dcs", action="store_true", help="values are DCS mm, not motor mm")
    actions("pellet", "pellet", [(name, name) for name in ("load", "send", "retract", "release", "cover")])
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = make_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return EXIT_USAGE if exit_.code else EXIT_OK
    try:
        return run(args)
    except CtlError as err:
        payload = err.data or {"ok": False, "command": getattr(args, "group", None), "result": "failed",
                               "data": None, "error": None}
        payload["error"] = str(err)
        emit(payload)
        return err.code
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
