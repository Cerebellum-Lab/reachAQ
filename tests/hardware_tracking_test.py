from types import SimpleNamespace

from reachaq.app.model.hardware_tracking import (
    HardwareEventKind,
    HardwareEventLog,
    HardwareTracker,
)
from reachaq.app.model.recording_session_controller import (
    MAX_HARDWARE_EVENTS,
    RecordingSessionController,
)
from reachaq.app.model.subsystem_status import SubsystemState


def _tracker(maxlen=500):
    clock = iter(range(1000, 100000))
    log = HardwareEventLog(maxlen, wall_clock=lambda: next(clock), perf_clock=lambda: 5.0)
    return HardwareTracker(log), log


def _status(state, reason="", error=""):
    return SimpleNamespace(state=state, reason=reason, error=error)


def _kinds(log):
    return [(event.source, event.kind) for event in log.events()]


def test_subsystem_transitions_become_connect_fault_recover_disconnect():
    tracker, log = _tracker()
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.STOPPED)})
    assert log.events() == ()  # a configured, not started camera is not an event
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.READY)})
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.READY)})  # repeat
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.FAILED, error="lost")})
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.BLOCKED)})  # still down
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.READY)})
    tracker.observe_subsystems({"camera.camera4": _status(SubsystemState.STOPPED)})
    assert _kinds(log) == [
        ("camera4", HardwareEventKind.CONNECT),
        ("camera4", HardwareEventKind.FAULT),
        ("camera4", HardwareEventKind.RECOVER),
        ("camera4", HardwareEventKind.DISCONNECT),
    ]
    assert "lost" in log.events()[1].detail


def test_transient_states_do_not_hide_a_stop_or_a_retry():
    tracker, log = _tracker()
    for state in (
        SubsystemState.STARTING, SubsystemState.READY,  # start
        SubsystemState.STOPPING, SubsystemState.STOPPED,  # a normal Stop
        SubsystemState.STARTING, SubsystemState.FAILED,  # a failed start
        SubsystemState.STARTING, SubsystemState.READY,  # retry
    ):
        tracker.observe_subsystems({"laser": _status(state)})
    assert [event.kind for event in log.events()] == [
        HardwareEventKind.CONNECT,
        HardwareEventKind.DISCONNECT,
        HardwareEventKind.FAULT,
        HardwareEventKind.RECOVER,
    ]


def test_untracked_subsystems_and_can_pellet_are_ignored():
    tracker, log = _tracker()
    tracker.observe_subsystems({
        "session_logs": _status(SubsystemState.FAILED),
        "can_pellet": _status(SubsystemState.READY),  # the CAN state says it, finer
        "nidaq_stream": _status(SubsystemState.READY),
    })
    assert _kinds(log) == [("nidaq_stream", HardwareEventKind.CONNECT)]


def test_can_state_records_recovery_and_ignores_connecting():
    tracker, log = _tracker()
    for state, error in (
        ("connecting", ""), ("ready", ""), ("recovering", "bus off"), ("connecting", ""),
        ("ready", ""), ("failed", "no adapter"), ("stopped", ""),
    ):
        tracker.observe_can_state({"state": state, "error": error})
    assert [event.kind for event in log.events()] == [
        HardwareEventKind.CONNECT,
        HardwareEventKind.DISCONNECT,
        HardwareEventKind.RECOVER,  # recovering -> connecting -> ready, as recovery runs it
        HardwareEventKind.FAULT,
    ]
    assert "bus off" in log.events()[1].detail
    assert tracker.can_state == {"state": "stopped", "error": ""}


def test_pellet_version_estop_timeout_and_faults():
    tracker, log = _tracker()
    tracker.observe_pellet_version("")
    tracker.observe_pellet_version("2.4.0")
    tracker.observe_pellet_version("2.4.0")
    tracker.observe_status_timeout(True)
    tracker.observe_status_timeout(True)
    tracker.observe_status_timeout(False)
    tracker.observe_estop({"event": {"reason": "operator STOP"}})
    tracker.observe_estop(None)
    tracker.observe_estop(None)
    tracker.observe_driver_faults(("Y",))
    tracker.observe_driver_faults(("Y",))
    tracker.observe_driver_faults(())
    tracker.observe_stepper_fault({"axis": "Z", "reasonName": "WATCHDOG"})
    tracker.observe_pellet_version("")
    details = [(event.kind, event.detail) for event in log.events()]
    assert details == [
        (HardwareEventKind.CONNECT, "firmware 2.4.0"),
        (HardwareEventKind.FAULT, "status frames stopped (stale)"),
        (HardwareEventKind.RECOVER, "status frames resumed"),
        (HardwareEventKind.FAULT, "ESTOP: operator STOP"),
        (HardwareEventKind.RECOVER, "homed after ESTOP"),
        (HardwareEventKind.FAULT, "driver fault on Y"),
        (HardwareEventKind.RECOVER, "driver faults cleared"),
        (HardwareEventKind.FAULT, "stepper fault Z: WATCHDOG"),
        (HardwareEventKind.DISCONNECT, "board disconnected"),
    ]


def test_presence_records_first_sight_and_changes_only():
    tracker, log = _tracker()
    tracker.observe_presence({"camera1": True, "PXI1Slot2": False})
    tracker.observe_presence({"camera1": True, "PXI1Slot2": False})
    tracker.observe_presence({"camera1": False, "PXI1Slot2": True})
    assert [(e.source, e.kind, e.detail) for e in log.events()] == [
        ("camera1", HardwareEventKind.CONNECT, "found by refresh"),
        ("PXI1Slot2", HardwareEventKind.FAULT, "missing at refresh"),
        ("camera1", HardwareEventKind.DISCONNECT, "missing at refresh"),
        ("PXI1Slot2", HardwareEventKind.CONNECT, "back at refresh"),
    ]


def test_calibration_and_dcs_changes():
    tracker, log = _tracker()
    tracker.observe_calibration(None, "missing")
    tracker.observe_calibration("abc", "valid")
    tracker.observe_calibration("abc", "valid")
    tracker.observe_calibration("def", "stale")
    tracker.observe_calibration("def", "valid")
    assert [(e.source, e.kind) for e in log.events()] == [
        ("calibration", HardwareEventKind.INFO),
        ("calibration", HardwareEventKind.INFO),
        ("dcs", HardwareEventKind.FAULT),
        ("dcs", HardwareEventKind.RECOVER),
    ]


def test_log_is_bounded_and_records_are_metadata_shaped():
    tracker, log = _tracker(maxlen=3)
    seen = []
    log.subscribe(seen.append)
    for index in range(5):
        log.record(f"dev{index}", HardwareEventKind.INFO, "multi\n  line")
    assert [event.source for event in log.events()] == ["dev2", "dev3", "dev4"]
    assert len(seen) == 5
    assert log.events()[-1].to_record() == {
        "wallTime": 1004.0, "perfTime": 5.0, "source": "dev4", "kind": "info", "detail": "multi line",
    }


def test_a_failing_listener_does_not_stop_recording():
    _, log = _tracker()

    def broken(_event):
        raise RuntimeError("boom")

    log.subscribe(broken)
    log.record("can", HardwareEventKind.FAULT, "x")
    assert len(log.events()) == 1


def test_session_keeps_events_since_record_and_caps_them():
    session = RecordingSessionController()
    session.add_hardware_event({"source": "old"})
    session._prepare_record_unlocked({})  # what begin_record runs at Record
    assert session.hardware_events == ()
    for index in range(MAX_HARDWARE_EVENTS + 5):
        session.add_hardware_event({"index": index})
    assert len(session.hardware_events) == MAX_HARDWARE_EVENTS
    assert session.hardware_events[-1] == {"index": MAX_HARDWARE_EVENTS + 4}


def test_pellet_ready_transitions_are_logged_once():
    tracker, log = _tracker()
    for ready in (False, True, True, False, False, True):
        tracker.observe_pellet_ready(ready)
    assert [event.detail.split(":")[0] for event in log.events()] == ["ready", "not ready", "ready"]
    assert all(event.source == "pellet" and event.kind is HardwareEventKind.INFO for event in log.events())


def test_dcs_stale_events_carry_the_reason_and_record_a_new_one():
    tracker, log = _tracker()
    tracker.observe_calibration("abc", "valid")
    tracker.observe_calibration("abc", "stale", "measured against another calibration")
    tracker.observe_calibration("abc", "stale", "measured against another calibration")
    tracker.observe_calibration("abc", "stale", "does not record the stage scale in use")
    tracker.observe_calibration("abc", "valid")
    assert [(e.source, e.kind, e.detail) for e in log.events()][1:] == [
        ("dcs", HardwareEventKind.FAULT, "DCS stale: measured against another calibration"),
        ("dcs", HardwareEventKind.FAULT, "DCS stale: does not record the stage scale in use"),
        ("dcs", HardwareEventKind.RECOVER, "DCS valid"),
    ]
