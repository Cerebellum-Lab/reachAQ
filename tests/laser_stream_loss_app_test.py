"""The NI input stream fails under a trial whose laser runs on its clock.

Ben's decision (2026-12-08): keep recording with no laser, mark the current
trial a hardware failure, and arm no stream-clocked pulse until the stream runs
again. The shutter itself is closed beside the laser, not here
(nidaq_laser_stream_loss_test, laser_stream_loss_process_test).
"""


from types import SimpleNamespace

import pytest

from dcs_no_file_protocol_test import _protocol
from pellet_refusal_app_model_test import _errors
from reachaq.app.model.app_model_status import SessionRecordingStatus
from reachaq.app.model.laser_model import LaserModel
from reachaq.app.model.subsystem_status import SubsystemId, SubsystemState
from reachaq.app.model.trial_action import LaserPulseProfile, PreparedState, PreparedTrialOperation
from reachaq.app.model.trial_protocol_schedule import LaserTriggerRoute
from reachaq.behavior.pellet_trial import TrialOutcome
from reachaq.core import NidaqTimingPlan
from reachaq.device import LaserChannelConfiguration, LaserSystemConfiguration
from reachaq.device.laser import LaserStreamClockLost
from reachaq.device.nidaq_stream_clock import FAILED

LOST = LaserStreamClockLost("the NI-DAQ input stream failed, which clocked the laser pulse")
PLAN = NidaqTimingPlan(
    requested_mode="auto", resolved_mode="single_device", is_valid=True, master_device="Dev1",
    sample_clock_source="/Dev1/ai/SampleClock", sample_clock_rate_hz=10_000.0,
    hardware_output_devices=("Dev1",))


def _lasers():
    return LaserSystemConfiguration.from_channels((LaserChannelConfiguration(
        channel_id=1, analog_output="Dev1/ao0", diode_input="Dev1/ai0",
        shutter_output="Dev1/port0/line1", trigger_source="/Dev1/PFI0", board_stim_line=3),),
        backend="nidaq", hardware_timed=True, sample_rate_hz=100_000.0)


class _EndedLaser:
    """A laser operation that has ended with `error`."""

    def __init__(self, error, trial_operation_id="op-1"):
        self.error = error
        self.state = SimpleNamespace(value="failed" if error else "completed")
        self.context = {"trial_operation_id": trial_operation_id}

    def cancel(self):
        return False

    def wait_until_finished(self, timeout=None):
        return True

    def to_record(self):
        return {"state": self.state.value, "error": str(self.error)}


def _trial(app_model, state, operation_id="op-1"):
    """The executor holding a trial in `state`, its laser armed."""
    recipe = SimpleNamespace(
        operation_id=operation_id, session_generation=1, logical_trial_id=1,
        requested_row={}, to_record=lambda: {},
        laser_firing=SimpleNamespace(trigger_route=LaserTriggerRoute.HARDWARE_STIM3))
    operation = PreparedTrialOperation(recipe)
    for step in (PreparedState.PREPARED, PreparedState.SEND_ACCEPTED, PreparedState.ACTIVE):
        if operation.state is state:
            break
        operation.transition(step)
    executor = app_model._trial_action_executor
    executor._operation = operation
    executor._laser_handle = _EndedLaser(LOST)
    executor._send_context = "send-1"
    return operation


def test_the_current_trial_is_a_hardware_failure_that_says_why(app_model):
    assert app_model.behavior.algorithm.start_session(reason="stream-loss-test")
    app_model._on_pellet_sending(perf_c=10.0, context="send-1")
    operation = _trial(app_model, PreparedState.ACTIVE)
    shown = _errors(app_model)

    app_model._on_protocol_laser_ended(_EndedLaser(LOST))

    (attempt,) = app_model._trial_ledger.attempts
    assert attempt.outcome is TrialOutcome.HARDWARE_ERROR
    assert "NI-DAQ input stream failed" in attempt.error
    assert app_model._trial_ledger.count() == 0
    assert operation.state is PreparedState.FAILED
    assert "NI-DAQ input stream failed" in shown[-1][1]
    assert app_model.behavior.algorithm.is_in_session, "the session goes on"


def test_a_cycle_that_ends_as_the_trial_is_failed_still_records_the_failure(
        app_model, monkeypatch):
    """The laser's thread has failed the operation, and not yet the attempt."""
    assert app_model.behavior.algorithm.start_session(reason="stream-loss-test")
    app_model._on_pellet_sending(perf_c=10.0, context="send-1")
    _trial(app_model, PreparedState.ACTIVE)
    monkeypatch.setattr(
        app_model, "_persist_protocol_operation",
        lambda: app_model._on_pellet_cycle_completed(perf_c=11.0))

    app_model._on_protocol_laser_ended(_EndedLaser(LOST))

    (attempt,) = app_model._trial_ledger.attempts
    assert attempt.outcome is TrialOutcome.HARDWARE_ERROR
    assert "NI-DAQ input stream failed" in attempt.error


def test_a_loss_between_the_send_and_its_attempt_still_records_the_failure(app_model):
    """The SEND was bound and its attempt not yet begun: the laser's thread finds none."""
    assert app_model.behavior.algorithm.start_session(reason="stream-loss-test")
    _trial(app_model, PreparedState.SEND_ACCEPTED)
    app_model._on_protocol_laser_ended(_EndedLaser(LOST))
    app_model._on_pellet_sending(perf_c=10.0, context="send-1")
    app_model._on_pellet_cycle_completed(perf_c=11.0)
    (attempt,) = app_model._trial_ledger.attempts
    assert attempt.outcome is TrialOutcome.HARDWARE_ERROR


def test_a_trial_prepared_but_not_sent_is_not_sent(app_model):
    assert app_model.behavior.algorithm.start_session(reason="stream-loss-test")
    operation = _trial(app_model, PreparedState.PREPARED)
    app_model._on_protocol_laser_ended(_EndedLaser(LOST))
    assert operation.state is PreparedState.FAILED
    with pytest.raises(RuntimeError, match="requires Prepared state"):
        app_model._trial_action_executor.require_send_permission("op-1", 1)
    assert app_model._trial_ledger.attempts == ()


@pytest.mark.parametrize("handle", [
    _EndedLaser(None), _EndedLaser(RuntimeError("DAQmx refused the start")),
    _EndedLaser(LOST, trial_operation_id="an-earlier-trial")])
def test_another_end_or_another_trials_laser_leaves_the_trial_running(app_model, handle):
    """One that failed otherwise is judged at the cycle's end, as before."""
    assert app_model.behavior.algorithm.start_session(reason="stream-loss-test")
    app_model._on_pellet_sending(perf_c=10.0, context="send-1")
    operation = _trial(app_model, PreparedState.ACTIVE)
    app_model._on_protocol_laser_ended(handle)
    assert operation.state is PreparedState.ACTIVE
    assert app_model._trial_ledger.active_attempt is not None


def test_a_protocol_laser_tells_the_application_how_it_ended(app_model, monkeypatch):
    told = []
    monkeypatch.setattr(app_model, "_on_protocol_laser_ended", told.append)
    callbacks = []
    handle = SimpleNamespace(add_terminal_callback=callbacks.append)
    monkeypatch.setattr(app_model._laser, "prepare_pulse_profile", lambda *a, **k: handle)
    recipe = SimpleNamespace(laser_firing=SimpleNamespace(trigger_terminal=""))
    assert app_model._prepare_protocol_laser(None, recipe) is handle
    callbacks[0](handle)
    assert told == [handle]


# Later trials ------------------------------------------------------------------


@pytest.fixture
def laser_protocol(app_model, tmp_path, monkeypatch):
    """A protocol whose trial fires laser 1 on the board route, recording."""
    monkeypatch.setattr(LaserModel, "configuration", property(lambda self: _lasers()))
    app_model._laser_profiles = {"stim-a": LaserPulseProfile(
        profile_id="stim-a", revision=1, amplitude_volts=2.0, pulse_duration_ms=5.0)}
    token = _protocol(
        app_model, tmp_path, laser_profile_id="stim-a", laser_channel_id=1,
        laser_trigger_route="hardware_stim3", laser_phase="pellet_presentation",
        stimulus_assignment="always", stimulus_trigger="first_reach")
    return app_model, token


def _stream(app_model, *, running):
    clock = app_model.nidaq_signal_monitor.stream_clock
    generation = clock.begin(read_seconds=100.0)
    clock.mark_read(generation)
    if not running:
        clock.mark_ended(generation, FAILED)


def test_a_laser_trial_is_refused_before_anything_moves_until_the_stream_runs(laser_protocol):
    app_model, token = laser_protocol
    _stream(app_model, running=False)
    with pytest.raises(RuntimeError, match="input stream failed"):
        app_model._compile_protocol_trial(token, 1)
    _stream(app_model, running=True)
    assert app_model._compile_protocol_trial(token, 1).laser_firing.is_board_trigger


def test_automation_asks_once_and_goes_on_when_the_stream_is_back(
        laser_protocol, monkeypatch):
    app_model, token = laser_protocol
    monkeypatch.setattr(type(app_model.behavior.algorithm), "is_in_session", True)
    prepared = []
    monkeypatch.setattr(
        app_model._trial_action_executor, "prepare",
        lambda recipe: prepared.append(recipe) or (_ for _ in ()).throw(RuntimeError("enough")))
    shown = _errors(app_model)

    def ask():
        asked = app_model.request_pellet_send(force=False, automatic=True)
        thread = app_model._protocol_action_thread
        if thread is not None:
            thread.join(5.0)
        return asked

    _stream(app_model, running=False)
    assert ask()
    assert [ask(), ask(), ask()] == [False] * 3
    assert len(shown) == 1 and "input stream failed" in shown[0][1]
    assert prepared == []
    assert app_model.session_recording_status is SessionRecordingStatus.RECORDING

    _stream(app_model, running=True)
    assert ask()
    assert len(prepared) == 1


def test_a_trial_without_a_board_triggered_laser_needs_no_stream(app_model, tmp_path):
    token = _protocol(app_model, tmp_path)
    _stream(app_model, running=False)
    assert app_model._compile_protocol_trial(token, 1).laser_firing is None


# What the operator sees ----------------------------------------------------------


def test_the_laser_status_says_why_board_pulses_are_off_and_when_they_are_back(
        app_model, monkeypatch):
    monkeypatch.setattr(LaserModel, "configuration", property(lambda self: _lasers()))
    app_model._laser_timing_plan = PLAN
    monitor = app_model.nidaq_signal_monitor
    _stream(app_model, running=True)
    app_model._set_subsystem_status(
        SubsystemId.LASER, SubsystemState.READY, reason=app_model._laser_ready_reason())
    shown = _errors(app_model)

    def status():
        return app_model._acquisition.subsystems.get(SubsystemId.LASER)

    assert status().reason == "laser controller connected"
    _stream(app_model, running=False)
    app_model._on_nidaq_monitor_property_changed(monitor.ERROR_MESSAGE, "overrun", "")
    assert status().state is SubsystemState.READY, "Run Pulse still works"
    assert "input stream failed" in status().reason
    assert len(shown) == 1 and "Refresh Hardware" in shown[0][1]

    _stream(app_model, running=True)
    app_model._on_nidaq_monitor_property_changed(monitor.IS_RUNNING, True, False)
    assert status().reason == "laser controller connected"
    assert len(shown) == 1


def test_a_stream_failure_does_not_make_a_failed_laser_ready(app_model, monkeypatch):
    monkeypatch.setattr(LaserModel, "configuration", property(lambda self: _lasers()))
    app_model._laser_timing_plan = PLAN
    app_model._set_subsystem_status(SubsystemId.LASER, SubsystemState.FAILED, error="dead")
    _stream(app_model, running=False)
    app_model._on_nidaq_monitor_property_changed(
        app_model.nidaq_signal_monitor.ERROR_MESSAGE, "overrun", "")
    assert app_model._acquisition.subsystems.get(SubsystemId.LASER).state is SubsystemState.FAILED


def test_system_mode_gives_the_laser_the_streams_clock(app_model, monkeypatch):
    given = {}
    monkeypatch.setattr(LaserModel, "configuration", property(lambda self: _lasers()))
    monkeypatch.setattr(
        app_model._laser, "load_configuration", lambda *args, **kwargs: given.update(kwargs))
    monkeypatch.setattr(app_model._laser, "start_direct_trigger_receiver", lambda *a: None)
    app_model._start_laser_domain()
    assert given["stream_clock"] is app_model.nidaq_signal_monitor.stream_clock


def test_test_stim_raises_what_ended_its_pulse(app_model):
    from stim_bench_run_test import FakeHardware, FakeLaser, FakeOperation, make_profile
    operation = FakeOperation()
    operation.error = LOST
    app_model._laser, app_model._hardware = FakeLaser(operation), FakeHardware(operation)
    with pytest.raises(LaserStreamClockLost):
        app_model.run_stim_bench_test(make_profile(), 1, "hardware_stim3")
