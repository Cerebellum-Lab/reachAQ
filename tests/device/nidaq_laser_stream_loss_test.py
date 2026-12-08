"""A board-triggered pulse whose sample clock, the NI input stream's, stops.

On the hardware_stim3 route the output runs on the input stream's sample
clock. A stream that failed while the laser was on left the output where it
was, with the shutter open, until the arm window (120 s) and more had passed.

The fake holds the sample the output had reached, which is the worst case:
what the PXI-6713 does is not known. Nothing here touches a driver or a board.
"""

import logging
import multiprocessing
import threading
import time

import pytest

from reachaq.core import NidaqTimingPlan
from reachaq.device import (
    LaserOperationState,
    LaserPulseTrain,
    LaserSynchronizedPulseTrain,
    NidaqLaserController,
    nidaq_laser,
    nidaq_stream_clock,
)
from reachaq.device.laser import LaserPulseRefused, LaserStreamClockLost
from reachaq.device.nidaq_stream_clock import DIED, FAILED, STOPPED, NidaqStreamClock

from nidaq_daqmx_fake import FakeDaqError, FakeDaqmx, FakeSampleClock, rig_lasers

AO = "PXI1Slot4/ao0"
SHUTTER = "PXI1Slot5/port0/line4"
AMPLITUDE = 4.0
RATE = 10_000.0
PLAN = NidaqTimingPlan(
    requested_mode="auto", resolved_mode="backplane", is_valid=True,
    master_device="PXI1Slot5", sample_clock_source="/PXI1Slot5/ai/SampleClock",
    sample_clock_rate_hz=RATE, hardware_output_devices=("PXI1Slot4",))
#: The arm window a trial has: none of these may wait for it.
ARM_WINDOW_S = 125.0


class Stream:
    """The NI input stream as the laser sees it: its sample clock and its stamps."""

    def __init__(self, daq):
        self.clock = NidaqStreamClock(multiprocessing.get_context("spawn"))
        self.daq = daq
        daq.external_clock = FakeSampleClock(RATE)
        self._stamping = None
        self.start()

    def start(self):
        self.generation = self.clock.begin()
        self.daq.external_clock.restart()
        stamping = self._stamping = threading.Event()
        generation = self.generation
        self.clock.mark_read(generation)

        def stamp():
            while not stamping.wait(0.01):
                self.clock.mark_read(generation)

        threading.Thread(target=stamp, daemon=True).start()

    def stall(self):
        """The clock stops and no read returns, with no error from anything."""
        self.daq.external_clock.stop()
        self._stamping.set()

    def end(self, why):
        self.stall()
        self.clock.mark_ended(self.generation, why)


@pytest.fixture
def daq(monkeypatch):
    daq = FakeDaqmx()
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    monkeypatch.setattr(nidaq_laser, "apply_reference_clock", lambda *args, **kwargs: None)
    return daq


@pytest.fixture
def stream(daq):
    stream = Stream(daq)
    yield stream
    stream._stamping.set()


@pytest.fixture
def controller(daq, stream):
    controller = NidaqLaserController(
        rig_lasers(), timing_plan=PLAN, feedback_reader=lambda channel: 0.0,
        stream_clock=stream.clock)
    yield controller
    controller.close()
    assert [task.label for task in daq.tasks if not task.closed] == []


def _train(duration_ms=400.0, **overrides):
    values = dict(
        pulse_trains=(LaserPulseTrain(
            channel_id=1, amplitude_volts=AMPLITUDE, duration_ms=duration_ms),),
        trigger_source="/PXI1Slot4/PXI_Trig0", wait=False, timeout_seconds=ARM_WINDOW_S)
    values.update(overrides)
    return LaserSynchronizedPulseTrain(**values)


def _lit(daq):
    return daq.level(SHUTTER) is True and (daq.level(AO) or 0.0) > 0.0


def _wait_for(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met"
        time.sleep(0.002)


def _pulse_on(daq, controller, **kwargs):
    operation = controller.run_synchronized_pulse_train(_train(**kwargs))
    assert operation.to_record()["timing_status"]["status"] == "hardware_synchronized"
    daq.external_clock.trigger()
    _wait_for(lambda: _lit(daq))
    return operation


def _events(daq, since):
    """(event, what) of the shutter's closes, the abort and the command resets since."""
    names = []
    for entry in daq.timeline:
        if entry.time < since:
            continue
        if entry.event == "write" and "shutter" in entry.task and entry.data is False:
            names.append("shutter closed")
        elif entry.event == "abort" and entry.task == "laser_sync_pulse_ao":
            names.append("output aborted")
        elif entry.event == "write" and entry.task.endswith("manual_ao") and entry.data == 0.0:
            names.append("command reset")
    return names


@pytest.mark.parametrize("why, said", [
    (FAILED, "failed"), (DIED, "worker process"), (STOPPED, "stopped or restarted")])
def test_a_stream_that_ends_mid_pulse_closes_the_shutter_then_resets_the_command(
        daq, stream, controller, why, said):
    operation = _pulse_on(daq, controller)
    lost_at = time.monotonic()
    stream.end(why)

    assert operation.wait_until_finished(2.0)
    closed_at = next(
        entry.time for entry in daq.timeline
        if entry.time >= lost_at and entry.event == "write"
        and "shutter" in entry.task and entry.data is False)
    assert closed_at - lost_at < 0.25
    events = _events(daq, lost_at)
    assert events[:2] == ["shutter closed", "output aborted"]
    assert "command reset" in events
    assert daq.level(SHUTTER) is False
    assert daq.level(AO) == 0.0
    assert operation.state is LaserOperationState.FAILED
    assert isinstance(operation.error, LaserStreamClockLost)
    assert said in str(operation.error)


def test_a_stream_that_stalls_with_no_error_ends_the_pulse(daq, stream, controller):
    operation = _pulse_on(daq, controller)
    lost_at = time.monotonic()
    stream.stall()

    assert operation.wait_until_finished(3.0)
    assert time.monotonic() - lost_at < nidaq_stream_clock.STALLED_AFTER_S + 0.4
    assert not _lit(daq)
    assert "no samples" in str(operation.error)


def test_a_stream_that_ends_before_the_trigger_disarms_the_pulse(daq, stream, controller):
    operation = controller.run_synchronized_pulse_train(_train())
    assert daq.level(SHUTTER) is True
    stream.end(FAILED)

    assert operation.wait_until_finished(2.0)
    assert daq.level(SHUTTER) is False
    assert operation.state is LaserOperationState.FAILED
    daq.external_clock.restart()
    daq.external_clock.trigger()
    assert not daq.level(AO)


def test_no_pulse_is_armed_until_the_stream_runs_again(daq, stream, controller):
    operation = _pulse_on(daq, controller)
    stream.end(FAILED)
    assert operation.wait_until_finished(2.0)

    tasks = len(daq.tasks)
    with pytest.raises(LaserPulseRefused, match="input stream failed"):
        controller.run_synchronized_pulse_train(_train())
    assert len(daq.tasks) == tasks

    stream.start()
    again = _pulse_on(daq, controller, duration_ms=20.0)
    assert again.wait(2.0) is LaserOperationState.COMPLETED
    assert daq.level(SHUTTER) is False and daq.level(AO) == 0.0


def test_a_restart_between_two_looks_still_ends_the_pulse(daq, stream, controller):
    """The new stream's clock is not the one the output was armed on."""
    operation = controller.run_synchronized_pulse_train(_train())
    stream._stamping.set()
    stream.start()
    assert operation.wait_until_finished(2.0)
    assert isinstance(operation.error, LaserStreamClockLost)
    assert daq.level(SHUTTER) is False


@pytest.mark.parametrize("early_ms", [-4, -2, -1, 0, 1, 2, 4])
def test_a_stream_that_ends_as_a_pulse_finishes_leaves_the_laser_safe(
        daq, stream, controller, early_ms):
    operation = controller.run_synchronized_pulse_train(_train(duration_ms=40.0))
    daq.external_clock.trigger()
    time.sleep(0.040 + early_ms / 1000.0)
    stream.end(FAILED)

    assert operation.wait_until_finished(2.0)
    assert daq.level(SHUTTER) is False and daq.level(AO) == 0.0
    if operation.state is LaserOperationState.COMPLETED:
        assert operation.error is None
    else:
        assert operation.state is LaserOperationState.FAILED
        assert isinstance(operation.error, LaserStreamClockLost)


def test_a_failure_after_the_pulses_wait_returned_leaves_it_completed(
        daq, stream, controller, monkeypatch):
    operation = controller.run_synchronized_pulse_train(_train(duration_ms=20.0))
    cleaning, go_on = threading.Event(), threading.Event()
    cleanup = controller._cleanup_pulse_train

    def held(**kwargs):
        cleaning.set()
        go_on.wait(2.0)
        cleanup(**kwargs)

    monkeypatch.setattr(controller, "_cleanup_pulse_train", held)
    daq.external_clock.trigger()
    assert cleaning.wait(2.0)
    stream.end(FAILED)
    time.sleep(0.05)
    go_on.set()
    assert operation.wait(2.0) is LaserOperationState.COMPLETED


def test_a_cancel_of_a_pulse_already_ended_by_the_stream_changes_nothing(
        daq, stream, controller):
    operation = _pulse_on(daq, controller)
    stream.end(FAILED)
    assert operation.wait_until_finished(2.0)
    assert operation.cancel() is False
    assert operation.state is LaserOperationState.FAILED


def test_a_waited_for_pulse_on_the_streams_clock_raises_what_ended_it(
        daq, stream, controller):
    raised = []

    def run():
        try:
            controller.run_synchronized_pulse_train(_train(wait=True))
        except Exception as error:
            raised.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    _wait_for(lambda: any(
        task.label == "laser_sync_pulse_ao" and task.started for task in daq.tasks))
    stream.end(FAILED)
    thread.join(3.0)
    assert [type(error) for error in raised] == [LaserStreamClockLost]


@pytest.mark.parametrize("overrides", [
    dict(trigger_source=None, defer_start=True, start_wait_seconds=5.0),
    dict(trigger_source=None, wait=True),
])
def test_a_pulse_on_its_own_clock_needs_no_stream(daq, stream, controller, overrides):
    stream.end(FAILED)
    operation = controller.run_synchronized_pulse_train(
        _train(duration_ms=5.0, timeout_seconds=2.0, **overrides))
    if operation is not None:
        operation.trigger()
        assert operation.wait(2.0) is LaserOperationState.COMPLETED
    assert daq.position_reads == 0


# The limit of its own, for a clock that stops while the stream reads healthy ----------


def test_a_pulse_that_does_not_end_after_its_trigger_is_ended_by_the_waveform(
        daq, stream, controller):
    """The clock is lost between the stream and the output: its worker sees nothing."""
    operation = _pulse_on(daq, controller, duration_ms=300.0)
    daq.external_clock.stop()
    stopped_at = time.monotonic()

    assert operation.wait_until_finished(3.0)
    assert time.monotonic() - stopped_at < 0.3 + nidaq_laser._OUTPUT_END_MARGIN_S + 0.3
    assert operation.state is LaserOperationState.FAILED
    assert "after its trigger" in str(operation.error)
    assert _events(daq, stopped_at)[0] == "shutter closed"
    assert daq.level(SHUTTER) is False and daq.level(AO) == 0.0


def test_waiting_for_the_trigger_is_not_bounded_by_the_waveform(
        daq, stream, controller, caplog):
    operation = controller.run_synchronized_pulse_train(_train(duration_ms=60.0))
    time.sleep(0.06 + nidaq_laser._OUTPUT_END_MARGIN_S + 0.2)
    assert operation.state is LaserOperationState.ARMED
    with caplog.at_level(logging.INFO):
        daq.external_clock.trigger()
        assert operation.wait(2.0) is LaserOperationState.COMPLETED
    # The bench check reads this line.
    assert "trigger seen" in caplog.text


def test_an_output_that_ended_while_this_process_was_paused_is_not_overdue(
        daq, stream, controller, monkeypatch):
    """Past its limit, it is waited for once more before it is judged."""
    operation = controller.run_synchronized_pulse_train(_train(duration_ms=200.0))
    ao = daq.task("laser_sync_pulse_ao")
    wait, running = ao.wait_until_done, []

    def pausing(timeout):
        try:
            return wait(timeout=timeout)
        except FakeDaqError:
            if ao.generated():
                running.append(True)
                # By the third its trigger has been seen, and its limit set.
                if len(running) == 3:
                    time.sleep(0.3 + nidaq_laser._OUTPUT_END_MARGIN_S)
            raise

    monkeypatch.setattr(ao, "wait_until_done", pausing)
    daq.external_clock.trigger()
    assert operation.wait(3.0) is LaserOperationState.COMPLETED
    assert len(running) == 3


def test_a_line_that_does_not_end_with_its_output_holds_the_shutter_no_longer(
        daq, stream, controller, monkeypatch):
    make, waits = daq.Task, []

    def making(name):
        task = make(name)
        if name == "laser_pmt_shutter_do":
            def wait(timeout):
                waits.append(timeout)
                raise FakeDaqError(-200560, "Wait Until Done did not indicate done")
            task.wait_until_done = wait
        return task

    monkeypatch.setattr(daq, "Task", making)
    operation = controller.run_synchronized_pulse_train(
        _train(duration_ms=20.0, enable_pmt_shutter=True))
    daq.external_clock.trigger()
    assert operation.wait_until_finished(2.0)
    assert waits == [nidaq_laser._OUTPUT_END_MARGIN_S]
    assert daq.level(SHUTTER) is False


def test_an_unfired_pulse_still_ends_at_its_arm_window(daq, stream, controller):
    operation = controller.run_synchronized_pulse_train(
        _train(duration_ms=20.0, timeout_seconds=0.2))
    assert operation.wait_until_finished(2.0)
    assert isinstance(operation.error, FakeDaqError)
    assert operation.error.error_code == -200560
    assert daq.level(SHUTTER) is False


def test_a_card_that_does_not_report_its_position_keeps_the_arm_window_and_says_so(
        daq, stream, controller, caplog):
    daq.position_supported = False
    with caplog.at_level(logging.WARNING):
        operation = controller.run_synchronized_pulse_train(_train(duration_ms=20.0))
        daq.external_clock.trigger()
        assert operation.wait(2.0) is LaserOperationState.COMPLETED
    assert "cannot see its trigger" in caplog.text


def test_a_position_that_is_not_zero_while_armed_is_not_taken_for_a_trigger(
        daq, stream, controller, monkeypatch, caplog):
    """A card that counts the samples it has been given, not those it has put out."""
    from nidaq_daqmx_fake import _FakeOutStream
    monkeypatch.setattr(
        _FakeOutStream, "total_samp_per_chan_generated", property(lambda self: 100))
    with caplog.at_level(logging.WARNING):
        operation = controller.run_synchronized_pulse_train(_train(duration_ms=20.0))
        time.sleep(0.02 + nidaq_laser._OUTPUT_END_MARGIN_S + 0.2)
        assert operation.state is LaserOperationState.ARMED
        daq.external_clock.trigger()
        assert operation.wait(2.0) is LaserOperationState.COMPLETED
    assert "cannot see its trigger" in caplog.text
