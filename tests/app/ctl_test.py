"""reachaq-ctl (app/ctl.py) end to end over a real local API service on port 0.

The service's delegate is the registry's own dispatch over a stand-in app model, so the
wire, the confirmations, the long-job notification, the exit codes and the rig lock are
all exercised; the handlers themselves are covered in remote_commands_test.
"""

import json
import threading
from types import SimpleNamespace

import pytest

from reachaq.app import ctl
from reachaq.app.model import remote_commands
from reachaq.app.model.remote_commands import RemoteCommand, handle_remote_command
from reachaq.core.api import ApiOptions, RpcService

needs_flock = pytest.mark.skipif(ctl.fcntl is None, reason="flock is POSIX only")


def _wait_for_no_long_job(timeout=5.0):
    # A test whose long job timed out (or that ends right after one) leaves its job thread
    # finishing in the background; the next long job would be refused as still running.
    assert remote_commands._job_lock.acquire(timeout=timeout), "a long job is still running"
    remote_commands._job_lock.release()


@pytest.fixture
def service(monkeypatch):
    _wait_for_no_long_job()
    calls = []
    app = SimpleNamespace(rpc_service=None)

    def fake(name, result=None, *, long_running=False, confirm=(), error=None):
        def handler(app_model, data):
            calls.append((name, data))
            if error is not None:
                raise remote_commands.CommandRefused(error)
            return result
        monkeypatch.setitem(remote_commands.COMMANDS, name,
                            RemoteCommand(name, handler, frozenset(confirm), long_running))

    rpc = RpcService(ApiOptions(port=0, discovery_dir=None))
    rpc.command_request_delegate = lambda request: handle_remote_command(app, request)
    app.rpc_service = rpc
    assert rpc.start()
    yield SimpleNamespace(port=rpc.port, calls=calls, fake=fake, rpc=rpc)
    rpc.stop()
    _wait_for_no_long_job()


def _ctl(capsys, *argv):
    code = ctl.main(list(argv))
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    return code, lines


@pytest.fixture
def lock_path(tmp_path):
    return str(tmp_path / "rig.lock")


def test_a_read_only_command_prints_one_json_object(service, capsys):
    service.fake("status", {"appStatus": "idle"})
    code, (out,) = _ctl(capsys, "status", "--port", str(service.port))
    assert code == ctl.EXIT_OK
    assert out == {"ok": True, "command": "status", "result": "success", "data": {"appStatus": "idle"}, "error": None}


def test_a_missing_confirmation_exits_2_without_connecting(service, capsys, lock_path):
    service.fake("stage.home", {"sent": True}, confirm=("motion",))
    code, (out,) = _ctl(capsys, "stage", "home", "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_USAGE and out["ok"] is False and "--confirm-motion" in out["error"]
    assert service.calls == []


def test_the_confirmation_reaches_the_app(service, capsys, lock_path):
    service.fake("stage.home", {"sent": True}, confirm=("motion",))
    code, (out,) = _ctl(capsys, "stage", "home", "--confirm-motion", "--port", str(service.port),
                        "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK and out["data"] == {"sent": True}
    assert service.calls == [("stage.home", {"confirm": ["motion"]})]


def test_a_confirmation_only_the_app_knows_exits_2(service, capsys, lock_path):
    # record.start's laser confirmation depends on the selected protocol.
    service.fake("record.start", confirm=("motion", "laser"))
    code, (out,) = _ctl(capsys, "record", "start", "--confirm-motion", "--port", str(service.port),
                        "--rig-lock", lock_path)
    assert code == ctl.EXIT_USAGE and "--confirm-laser" in out["error"]


def test_a_refusal_exits_1_with_the_reason(service, capsys, lock_path):
    service.fake("stage.stop", error="the pellet board is not connected")
    code, (out,) = _ctl(capsys, "stage", "stop", "--port", str(service.port))
    assert code == ctl.EXIT_FAILED
    assert out["ok"] is False and out["result"] == "failed" and out["error"] == "the pellet board is not connected"


def test_stage_set_sends_its_values(service, capsys, lock_path):
    service.fake("stage.set", {"sent": True}, confirm=("motion",))
    code, _ = _ctl(capsys, "stage", "set", "1", "2.5", "3", "--dcs", "--confirm-motion",
                   "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK
    assert service.calls == [("stage.set", {"x": 1.0, "y": 2.5, "z": 3.0, "dcs": True, "confirm": ["motion"]})]


def test_a_long_job_waits_for_its_final_result(service, capsys, lock_path):
    service.fake("calib.dcs", {"path": "/cfg/diamond.yaml"}, long_running=True)
    code, (out,) = _ctl(capsys, "calib", "dcs", "--confirm-motion", "--overwrite", "--duration", "4",
                        "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK and out["data"] == {"path": "/cfg/diamond.yaml"}
    assert service.calls == [("calib.dcs", {"duration": 4.0, "overwrite": True, "dryRun": False, "confirm": ["motion"]})]


def test_a_long_job_that_does_not_finish_times_out(service, capsys, lock_path, monkeypatch):
    release = threading.Event()

    def slow(app_model, data):
        release.wait(5)
        return {}

    monkeypatch.setitem(remote_commands.COMMANDS, "calib.dcs", RemoteCommand("calib.dcs", slow, frozenset(), True))
    try:
        code, (out,) = _ctl(capsys, "calib", "dcs", "--confirm-motion", "--timeout", "0.3",
                            "--port", str(service.port), "--rig-lock", lock_path)
    finally:
        release.set()
    assert code == ctl.EXIT_TIMEOUT and "no answer" in out["error"]


def test_make3d_options_reach_the_app(service, capsys, lock_path):
    service.fake("calib.make3d", {}, long_running=True, confirm=("motion",))
    code, _ = _ctl(capsys, "calib", "make3d", "--cameras", "left, right", "--move-list", "scout", "--rescout",
                   "--activate", "if-pass", "--confirm-motion", "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK
    (_, data), = service.calls
    assert data["cameras"] == ["left", "right"] and data["moveList"] == "scout" and data["rescout"] is True
    assert data["activate"] == "if-pass" and data["acceptScoutAdvice"] is False


def test_no_instance_exits_3(capsys):
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    code, (out,) = _ctl(capsys, "status", "--port", str(port))
    assert code == ctl.EXIT_NO_INSTANCE and "cannot reach" in out["error"]


def test_usage_errors_exit_2(capsys):
    assert ctl.main(["stage", "set", "1", "2"]) == ctl.EXIT_USAGE


@needs_flock
def test_a_busy_rig_lock_exits_4_and_sends_nothing(service, capsys, lock_path):
    service.fake("stage.home", {"sent": True}, confirm=("motion",))
    home = ("stage", "home", "--confirm-motion", "--port", str(service.port), "--rig-lock", lock_path)
    with open(lock_path, "a") as handle:
        ctl.fcntl.flock(handle, ctl.fcntl.LOCK_EX | ctl.fcntl.LOCK_NB)
        code, (out,) = _ctl(capsys, *home)
        assert code == ctl.EXIT_LOCK_BUSY and "held by another process" in out["error"]
        assert service.calls == []
        # Inside the caller's own flock: checked, not taken.
        code, (out,) = _ctl(capsys, *home, "--lock-held")
        assert code == ctl.EXIT_OK and out["rigLock"] == "held-by-caller"


@needs_flock
@pytest.mark.parametrize("argv, name", [(("stage", "stop"), "stage.stop"), (("record", "stop"), "record.stop")])
def test_the_stops_never_wait_on_the_rig_lock(service, capsys, lock_path, argv, name):
    # A make3d holds the lock for hours while the stage moves; its ESTOP must still go.
    service.fake(name, {"sent": True})
    with open(lock_path, "a") as handle:
        ctl.fcntl.flock(handle, ctl.fcntl.LOCK_EX | ctl.fcntl.LOCK_NB)
        code, (out,) = _ctl(capsys, *argv, "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK and "rigLock" not in out
    assert [call[0] for call in service.calls] == [name]


@needs_flock
def test_lock_held_with_nothing_holding_it_exits_4(service, capsys, lock_path):
    service.fake("stage.home", {"sent": True}, confirm=("motion",))
    code, (out,) = _ctl(capsys, "stage", "home", "--confirm-motion", "--lock-held", "--port", str(service.port),
                        "--rig-lock", lock_path)
    assert code == ctl.EXIT_LOCK_BUSY and "nothing holds" in out["error"]
    assert service.calls == []


@needs_flock
def test_a_lock_file_that_cannot_be_opened_exits_4(service, capsys, tmp_path):
    service.fake("stage.home", {"sent": True}, confirm=("motion",))
    code, (out,) = _ctl(capsys, "stage", "home", "--confirm-motion", "--port", str(service.port),
                        "--rig-lock", str(tmp_path))  # a directory
    assert code == ctl.EXIT_LOCK_BUSY and "cannot open the rig lock" in out["error"]
    assert service.calls == []


@needs_flock
def test_a_mutating_command_holds_the_lock_while_it_runs(service, capsys, lock_path, monkeypatch):
    held = []

    def probe(app_model, data):
        with open(lock_path, "a") as handle:
            try:
                ctl.fcntl.flock(handle, ctl.fcntl.LOCK_EX | ctl.fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)
        return {}

    monkeypatch.setitem(remote_commands.COMMANDS, "pellet.load",
                        RemoteCommand("pellet.load", probe, frozenset({"motion"}), False))
    code, (out,) = _ctl(capsys, "pellet", "load", "--confirm-motion", "--port", str(service.port),
                        "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK and out["rigLock"] == "taken" and held == [True]


@needs_flock
def test_a_read_only_command_ignores_a_busy_lock(service, capsys, lock_path):
    service.fake("status", {})
    with open(lock_path, "a") as handle:
        ctl.fcntl.flock(handle, ctl.fcntl.LOCK_EX | ctl.fcntl.LOCK_NB)
        code, _ = _ctl(capsys, "status", "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK


def test_watch_prints_events_until_the_one_asked_for(service, capsys):
    from reachaq.core.api import ApiEvent, ApiEventKind

    def publish():
        import time
        # After the client connected: the service sends events to connected clients only.
        deadline = time.monotonic() + 5
        while not service.rpc._clients and time.monotonic() < deadline:
            time.sleep(0.02)
        for kind in (ApiEventKind.systemStatus, ApiEventKind.calibrationDcsCompleted, ApiEventKind.systemStatus):
            service.rpc.send_event(ApiEvent(kind=kind, context={}))

    threading.Thread(target=publish, daemon=True).start()
    code, lines = _ctl(capsys, "watch", "--until", "calibrationDcsCompleted", "--timeout", "5",
                       "--port", str(service.port))
    assert code == ctl.EXIT_OK
    assert [line["name"] for line in lines] == ["systemStatus", "calibrationDcsCompleted"]


def test_a_long_job_is_waited_for_past_the_default_timeout(service, capsys, lock_path, monkeypatch):
    monkeypatch.setattr(ctl, "DEFAULT_TIMEOUT", 0.2)  # first answers come at once; the job takes longer

    def slow(app_model, data):
        import time
        time.sleep(0.8)
        return {"done": True}

    monkeypatch.setitem(remote_commands.COMMANDS, "calib.dcs", RemoteCommand("calib.dcs", slow, frozenset(), True))
    code, (out,) = _ctl(capsys, "calib", "dcs", "--confirm-motion", "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_OK and out["data"] == {"done": True}


def test_a_long_job_whose_app_goes_away_exits_3(service, capsys, lock_path, monkeypatch):
    def stop_the_app(app_model, data):
        threading.Thread(target=service.rpc.stop, daemon=True).start()
        threading.Event().wait(5)
        return {}

    monkeypatch.setitem(remote_commands.COMMANDS, "calib.dcs",
                        RemoteCommand("calib.dcs", stop_the_app, frozenset(), True))
    code, (out,) = _ctl(capsys, "calib", "dcs", "--confirm-motion", "--port", str(service.port), "--rig-lock", lock_path)
    assert code == ctl.EXIT_NO_INSTANCE and "closed the connection" in out["error"]


class _Client:
    """wait_response raising in turn what `steps` gives (an exception or a response)."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.connected = True

    def wait_response(self, nonce, timeout):
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def test_the_first_ctrl_c_keeps_waiting_and_the_second_leaves(capsys):
    import queue

    client = _Client(KeyboardInterrupt(), queue.Empty(), {"result": "success"})
    assert ctl._wait_final(client, "calib.make3d", "n", None) == {"result": "success"}
    assert "still running in the app" in capsys.readouterr().err
    client = _Client(KeyboardInterrupt(), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        ctl._wait_final(client, "calib.make3d", "n", None)


def test_an_answer_read_just_before_the_connection_closed_is_kept():
    import queue

    client = _Client(queue.Empty(), {"result": "success"})
    client.connected = False
    assert ctl._wait_final(client, "calib.dcs", "n", None) == {"result": "success"}
