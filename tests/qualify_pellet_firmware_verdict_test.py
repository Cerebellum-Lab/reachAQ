"""What the pellet qualification's record may call passed."""

import json
import sys
import types
from types import SimpleNamespace as NS

import pytest

from reachaq.device.device_interface import Acknowledge
from reachaq.hardware import qualify_pellet_firmware as qualify

_HEALTHY = {"state": "ERROR-ACTIVE", "tx_errors": 0, "rx_errors": 0, "bus_off": 0}
_IDENTITY = {"version": "2.4.0", "wire_schema_version": 1, "capabilities": 0xFFFF, "boot_id": 7}


def _passing(name, result=None):
    def check(evidence, *args):
        evidence.add(name, True, "")
        return result
    return check


def _main(monkeypatch, tmp_path, *flags, health=(_HEALTHY, _HEALTHY)):
    """The run itself, with every check that needs the rig stood in for by one that passes."""
    monkeypatch.setitem(sys.modules, "nidaqmx", types.ModuleType("nidaqmx"))
    healths = iter(health)
    monkeypatch.setattr(qualify, "can_health", lambda channel="can0": next(healths))
    monkeypatch.setattr(qualify, "open_interface", lambda: NS(close=lambda: None))
    monkeypatch.setattr(qualify, "identify", lambda interface: dict(_IDENTITY))
    monkeypatch.setattr(qualify, "map_stim_terminals", lambda *a: {"STIM3": "/Dev1/PFI0"})
    monkeypatch.setattr(qualify, "PortWatcher", lambda *a: NS(close=lambda: None))
    for name in ("check_identity", "check_tones", "check_reconnects", "check_reboot",
                 "check_timing_labels"):
        monkeypatch.setattr(qualify, name, _passing(name))
    for name in ("check_pulses", "check_refusals", "check_drops"):
        monkeypatch.setattr(qualify, name, _passing(name, []))
    configuration = NS(nidaq_ports=NS(tone1="Dev1/port0/line0", tone2="Dev1/port0/line1"))
    monkeypatch.setattr(qualify, "SystemConfiguration",
                        NS(load_yaml_file=lambda *a, **k: configuration))
    monkeypatch.setattr(qualify, "FirmwareCompatibilityPolicy", NS(load=lambda: None))
    path = tmp_path / "record.json"
    monkeypatch.setattr(sys, "argv", ["qualify", "--record", str(path), *flags])
    status = qualify.main()
    return status, json.loads(path.read_text(encoding="utf-8"))


def _check(record, name):
    (check,) = [check for check in record["checks"] if check["name"] == name]
    return check


def test_a_whole_run_passes(monkeypatch, tmp_path):
    status, record = _main(monkeypatch, tmp_path)
    assert status == 0 and record["passed"] is True
    assert record["schema"] == 1


@pytest.mark.parametrize("pulses", ["0", "-5", "some"])
def test_fewer_than_one_pulse_is_refused(monkeypatch, pulses):
    monkeypatch.setattr(sys, "argv", ["qualify", "--pulses", pulses])
    with pytest.raises(SystemExit) as refused:
        qualify.parse_args()
    assert refused.value.code == 2


def test_one_pulse_is_accepted(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qualify", "--pulses", "1"])
    assert qualify.parse_args().pulses == 1


def test_a_skipped_reboot_is_in_the_record_and_fails_it(monkeypatch, tmp_path):
    status, record = _main(monkeypatch, tmp_path, "--skip-reboot")
    assert status == 1 and record["passed"] is False
    check = _check(record, "reboot")
    assert check["passed"] is False and check["measured"]["skipped"] is True
    assert "skipped" in check["detail"]


@pytest.mark.parametrize("health", [
    ({"error": "ip: command not found"}, {"error": "ip: command not found"}),
    ({}, {}),
    ({}, _HEALTHY),
    (_HEALTHY, {}),
    (_HEALTHY, {"state": "ERROR-ACTIVE"}),
    ({"state": "ERROR-ACTIVE"}, _HEALTHY),
], ids=["no-ip", "empty", "none-before", "none-after", "no-counts-after", "no-counts-before"])
def test_can_health_that_was_not_measured_fails(monkeypatch, tmp_path, health):
    status, record = _main(monkeypatch, tmp_path, health=health)
    assert status == 1 and record["passed"] is False
    check = _check(record, "CAN health")
    assert check["passed"] is False and "not measured" in check["detail"]


def test_a_bus_off_during_the_run_still_fails(monkeypatch, tmp_path):
    status, record = _main(monkeypatch, tmp_path, health=(_HEALTHY, dict(_HEALTHY, bus_off=1)))
    assert status == 1 and not _check(record, "CAN health")["passed"]


# the tones

_LINES = {5_000: ["tone1"], 6_000: ["tone2"], qualify.UNMAPPED_TONE_HZ: []}


class _ToneBoard:
    """Queues frames as the socket does: whatever is unread is read first."""

    pellet_address = 1

    def __init__(self, errors, *, backlog=0):
        self.errors = errors
        self.queue = [Acknowledge(uuid=0, error=0) for _ in range(backlog)]
        self.backlog_at_send = []
        self._jc = self

    def ToneWrite(self, address, instance, frequency, duration, uuid):
        self.backlog_at_send.append(len(self.queue))
        self.queue += [Acknowledge(uuid=uuid, error=error)
                       for error in self.errors.get(frequency, ())]
        return 0

    def read(self, max_count, *, collect_ms=0):
        out, self.queue = self.queue[:max_count], self.queue[max_count:]
        return out


def _tones(monkeypatch, board):
    monkeypatch.setattr(qualify, "TONE_ACK_SECONDS", 0.05, raising=False)
    frequencies = iter(_LINES)
    monkeypatch.setattr(qualify, "watch", lambda *a: _LINES[next(frequencies)])
    monkeypatch.setattr(qualify, "matches", lambda channel, terminal: channel == terminal)
    evidence = qualify.Evidence()
    qualify.check_tones(evidence, board, NS(snapshot=lambda: {}),
                        NS(nidaq_ports=NS(tone1="tone1", tone2="tone2")))
    return {check["name"]: check for check in evidence.checks}


_ALL_ACKED = {frequency: [0] for frequency in _LINES}


def test_tones_the_board_acknowledged_pass(monkeypatch):
    checks = _tones(monkeypatch, _ToneBoard(_ALL_ACKED))
    assert [check["passed"] for check in checks.values()] == [True] * 3


def test_an_unmapped_tone_the_board_never_received_fails(monkeypatch):
    checks = _tones(monkeypatch, _ToneBoard({**_ALL_ACKED, qualify.UNMAPPED_TONE_HZ: []}))
    check = checks[f"tone {qualify.UNMAPPED_TONE_HZ} Hz"]
    assert check["passed"] is False and check["measured"]["ack_errors"] == []
    assert "acknowledge" in check["detail"]
    assert checks["tone 5000 Hz"]["passed"] is True


def test_a_tone_the_board_refused_fails(monkeypatch):
    checks = _tones(monkeypatch, _ToneBoard({**_ALL_ACKED, 6_000: [-2]}))
    assert checks["tone 6000 Hz"]["passed"] is False


def test_the_unread_traffic_of_earlier_checks_cannot_hide_the_first_tones_answer(monkeypatch):
    """Every record up to 2.4.0 shows no answer to the first tone, from a board that gave one.

    The output mapping before it runs for seconds and reads nothing, so the
    socket is full when the first tone is sent and its answer is lost or last.
    """
    board = _ToneBoard(_ALL_ACKED, backlog=2000)
    checks = _tones(monkeypatch, board)
    assert board.backlog_at_send[0] == 0
    assert checks["tone 5000 Hz"]["passed"] is True
