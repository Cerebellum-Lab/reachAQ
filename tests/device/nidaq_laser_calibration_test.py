"""The NI-DAQ laser calibration ramp, against a stand-in for NI-DAQmx.

Nothing here touches a driver or a board: nidaqmx is replaced by the fake in
nidaq_daqmx_fake, which records what is done to each task and every write,
refuses a channel another started task reserves (as DAQmx does, at -50103),
and records the terminals routed.
"""

import dataclasses
import logging
import threading
import time

import pytest

from reachaq.device import (
    LaserCalibrationRamp,
    LaserChannelId,
    NidaqLaserController,
)
from reachaq.device import nidaq_laser

from nidaq_daqmx_fake import (
    FakeDaqError,
    FakeDaqmx as _FakeDaqmx,
    rig_lasers as _rig_lasers,
)


RAMP = LaserCalibrationRamp(
    channel_id=LaserChannelId.LASER_1,
    start_volts=0.0,
    stop_volts=5.0,
    steps=3,
    samples_per_step=10,
    timeout_seconds=5.0,
    # 2 samples at 100 kHz: these short steps would keep none of 600 us.
    settle_seconds=20e-6,
)


@pytest.fixture
def daq(monkeypatch):
    fake = _FakeDaqmx()
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: fake)
    yield fake
    # A running task's abort returned only once its woken owner had closed
    # it: the fake never had to give up on one.
    assert not [entry.task for entry in fake.timeline
                if entry.event == "abort gave up on owner"]


def _wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met")
        time.sleep(0.01)


def test_closing_the_controller_mid_ramp_stops_the_ramp_and_resets_the_laser(daq):
    # reachAQ closing mid-ramp closes the ramp's controller from its own
    # thread while the ramp thread waits inside DAQmx. The ramp's tasks hold
    # the analog output, so the command reset in close() failed at -50103,
    # and the 6713 kept its last sample with the shutter open.
    # The interleaving is the test's own: an abort that takes no time,
    # so the ramp lets go only when the test says.
    daq.abort_seconds = 0.0
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())
    outcome = []

    def ramp():
        try:
            outcome.append(controller.run_calibration_ramp(RAMP))
        except Exception as error:
            outcome.append(error)

    thread = threading.Thread(target=ramp)
    thread.start()
    _wait_for(lambda: any(
        task.label.endswith("calibration_ao") and task.started for task in daq.tasks))
    shutter = daq.task("laser_1_shutter")
    assert shutter.writes[-1] is True

    controller.close()
    thread.join(5.0)

    assert not thread.is_alive()
    assert ("laser_1_calibration_ao", "abort") in daq.controlled
    assert ("laser_1_calibration_ai", "abort") in daq.controlled
    # The command went back to its minimum and the shutter closed.
    assert daq.task("laser_1_manual_ao").writes == [0.0]
    assert shutter.writes[-1] is False
    error, = outcome
    assert isinstance(error, RuntimeError) and "was closed while it ran" in str(error)
    # The ramp's clock route, released once, by whichever let go of it.
    route = ("/PXI1Slot4/ao/SampleClock", "/PXI1Slot4/PXI_Trig1")
    assert daq.disconnected.count(route) == 1
    assert controller._trigger_routes == []


def _ramp_in_thread(controller):
    outcome = []

    def ramp():
        try:
            outcome.append(controller.run_calibration_ramp(RAMP))
        except Exception as error:
            outcome.append(error)

    # A daemon: a ramp the driver never lets go of must not hold the test
    # process open.
    thread = threading.Thread(target=ramp, daemon=True)
    thread.start()
    return thread, outcome


def test_close_waits_for_the_ramp_to_let_go_of_the_output_before_resetting_it(monkeypatch):
    # close() aborted the ramp and reset the laser at once, and the ramp's own
    # cleanup skipped its reset once it found the controller closed. Were the
    # abort not to release ao0, the reset failed at -50103 and the 6713 held
    # the last ramp sample. The pulse path waits for its owner first; so now
    # does the ramp's.
    daq = _FakeDaqmx(block_wait=True, abort_releases=False)
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    controller = NidaqLaserController(_rig_lasers())
    thread, outcome = _ramp_in_thread(controller)
    _wait_for(lambda: any(
        task.label.endswith("calibration_ao") and task.started for task in daq.tasks))
    shutter = daq.task("laser_1_shutter")

    controller.close()
    thread.join(5.0)

    assert not thread.is_alive()
    # The ramp's own closed-branch write, from its own thread. The last
    # manual_ao task is close()'s own reset, which says nothing about the
    # ramp's: this passed with that branch deleted.
    assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao", thread=thread) == [0.0]
    # Then close()'s, after the ramp let go.
    assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao")[-2:] == [0.0, 0.0]
    assert shutter.writes[-1] is False
    assert daq.reserved == {}
    error, = outcome
    assert "was closed while it ran" in str(error)


def test_a_ramp_that_outlives_the_wait_still_puts_the_command_back(monkeypatch):
    # An abort that neither releases ao0 nor returns the ramp's wait: close()
    # gives up waiting, its reset is refused at -50103, and it raises. When
    # the driver later lets the ramp go, the ramp's own cleanup is what puts
    # the command back to its minimum.
    monkeypatch.setattr(nidaq_laser, "_CALIBRATION_RELEASE_TIMEOUT_S", 0.1)
    daq = _FakeDaqmx(block_wait=True, abort_releases=False, abort_unblocks=False,
                     hold_waits=True)
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    controller = NidaqLaserController(_rig_lasers())
    thread, outcome = _ramp_in_thread(controller)
    _wait_for(lambda: any(
        task.label.endswith("calibration_ao") and task.started for task in daq.tasks))
    shutter = daq.task("laser_1_shutter")

    with pytest.raises(RuntimeError, match="channel 1 reset"):
        controller.close()
    assert thread.is_alive()
    assert shutter.writes[-1] is False
    daq.waits_released.set()
    thread.join(5.0)

    assert not thread.is_alive()
    assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao", thread=thread) == [0.0]
    assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao")[-1] == 0.0
    assert daq.reserved == {}
    error, = outcome
    assert "was closed while it ran" in str(error)


def test_a_close_between_holding_the_tasks_and_routing_the_clock_leaves_no_route(daq):
    # The ramp counted the routes it found and released those after the
    # count, from its own thread, while close() released all of them from
    # another: a close in between emptied the list, the ramp's clock route
    # was then added at index 0, and "since 1" released nothing. Now the
    # ramp releases the routes it added, by name, and adds none once closed.
    trigger_route = ("/PXI1Slot5/PFI0", "/PXI1Slot5/PXI_Trig0")
    controller = NidaqLaserController(_rig_lasers(
        trigger_source="/PXI1Slot4/PXI_Trig0", trigger_route_source="/PXI1Slot5/PFI0"))
    assert daq.connected == [trigger_route]
    shared_clock_for = controller._shared_clock_for
    closer = threading.Thread(target=controller.close)

    def close_first(*args, **kwargs):
        if not closer.is_alive() and not controller._closed:
            closer.start()
            _wait_for(lambda: controller._closed)
            # Done, or waiting for this ramp to let go: either way closed.
            closer.join(1.0)
        return shared_clock_for(*args, **kwargs)

    controller._shared_clock_for = close_first

    with pytest.raises(RuntimeError, match="closed"):
        controller.run_calibration_ramp(RAMP)
    closer.join(5.0)

    assert not closer.is_alive()
    assert all(daq.disconnected.count(route) == 1 for route in daq.connected)
    assert controller._trigger_routes == []
    assert not any(task.started for task in daq.tasks)


def _close_as_the_ramp_output_starts(daq, controller, *, stall):
    """Close the controller between the ramp's two checks for closed.

    As the ramp starts its output, the close runs on its own thread; the
    start goes on once the controller is marked closed, or, when `stall` is
    given, once that event is set, as a start slow in the driver would.
    """
    closer = {}

    def close_first(task):
        if not task.label.endswith("calibration_ao") or closer:
            return
        outcome = []

        def close():
            try:
                outcome.append(controller.close())
            except Exception as error:
                outcome.append(error)

        closer["thread"] = threading.Thread(target=close, daemon=True)
        closer["outcome"] = outcome
        closer["thread"].start()
        _wait_for(lambda: controller._closed)
        if stall is not None:
            closer["stalled"] = True
            stall.wait(10.0)

    daq.before_start = close_first
    return closer


def test_a_close_between_the_ramps_checks_resets_the_laser_after_the_ramp(daq):
    # The starts are made outside the lock, with a check for closed before
    # and after. A close that lands between them finds the output not yet
    # started: the check after ends the ramp, and the close resets the laser
    # once the ramp has let go.
    controller = NidaqLaserController(_rig_lasers())
    closer = _close_as_the_ramp_output_starts(daq, controller, stall=None)

    with pytest.raises(RuntimeError, match="closed as the calibration ramp started"):
        controller.run_calibration_ramp(RAMP)
    closer["thread"].join(5.0)

    assert closer["outcome"] == [None]
    assert controller.work_left_running() == ()
    assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao")[-1] == 0.0
    assert daq.reserved == {}


def test_a_ramp_start_that_stalls_past_the_close_is_a_close_error(monkeypatch):
    # The close waited for the ramp to let go, gave up, and reset the laser;
    # the stalled start then drove the output after that reset, and the
    # close had logged it as an ERROR only. It is a close error now, and the
    # ramp is named as still running until it lets go.
    monkeypatch.setattr(nidaq_laser, "_CALIBRATION_RELEASE_TIMEOUT_S", 0.2)
    daq = _FakeDaqmx()
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    controller = NidaqLaserController(_rig_lasers())
    stall = threading.Event()
    closer = _close_as_the_ramp_output_starts(daq, controller, stall=stall)
    ramp, ramp_outcome = _ramp_in_thread(controller)
    try:
        _wait_for(lambda: closer.get("stalled"))
        closer["thread"].join(5.0)
        assert not closer["thread"].is_alive()
        error, = closer["outcome"]
        assert isinstance(error, RuntimeError)
        assert "calibration ramp release" in str(error)
        assert controller.work_left_running() == ("the calibration ramp",)

        stall.set()
        ramp.join(5.0)
        assert not ramp.is_alive()
        assert "closed as the calibration ramp started" in str(ramp_outcome[0])
        assert controller.work_left_running() == ()
        # The ramp's own reset, after the output it started late.
        assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao",
                             thread=ramp)[-1] == 0.0
        assert daq.reserved == {}
    finally:
        stall.set()
        ramp.join(5.0)


def test_a_failed_input_task_leaves_the_ramps_output_task_closed(daq, monkeypatch):
    # The ramp created its output and input tasks before its cleanup scope:
    # an input task that failed to create left the output task open.
    controller = NidaqLaserController(_rig_lasers())

    def refuse(_channel, _name):
        raise RuntimeError("DAQmx -200170: the physical channel does not exist")

    monkeypatch.setattr(controller, "_create_calibration_input_task", refuse)

    with pytest.raises(RuntimeError, match="-200170"):
        controller.run_calibration_ramp(RAMP)

    assert daq.task("laser_1_calibration_ao").closed
    assert daq.reserved == {}
    # And the laser was put back as after any ramp.
    assert daq.task("laser_1_manual_ao").writes == [0.0]


def test_a_ramp_on_a_closed_controller_starts_nothing(daq):
    # A close that came first has reset the outputs; the ramp must not then
    # drive the laser after it.
    controller = NidaqLaserController(_rig_lasers())
    controller.close()

    with pytest.raises(RuntimeError, match="closed"):
        controller.run_calibration_ramp(RAMP)

    assert not any(task.started for task in daq.tasks)


# ------------------------------------------------------ the cross-board clock


def test_the_ramp_clocks_its_inputs_over_a_backplane_line(daq):
    # The AI task on the 6221 was clocked from /PXI1Slot4/ao/SampleClock by
    # name, a route DAQmx makes across the backplane only by reserving a
    # line - which it refuses on this unidentified chassis, -89125. The clock
    # is put on PXI_Trig1 on the 6713 and read as the 6221's PXI_Trig1, as
    # a pulse train's shared clock is.
    import dataclasses

    controller = NidaqLaserController(_rig_lasers())

    points = controller.run_calibration_ramp(
        dataclasses.replace(RAMP, enable_pmt_shutter=True))

    assert len(points) == 3
    route = ("/PXI1Slot4/ao/SampleClock", "/PXI1Slot4/PXI_Trig1")
    assert daq.connected == [route]
    assert daq.task("laser_1_calibration_ai").timing_kwargs["source"] == "/PXI1Slot5/PXI_Trig1"
    assert daq.task("laser_pmt_shutter_calibration_do").timing_kwargs["source"] == (
        "/PXI1Slot5/PXI_Trig1")
    # Held for the ramp alone.
    assert daq.disconnected == [route]
    assert controller._trigger_routes == []


def test_the_ramp_releases_its_clock_route_when_it_fails(monkeypatch):
    daq = _FakeDaqmx(failing_task="calibration_ai")
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    controller = NidaqLaserController(_rig_lasers())

    with pytest.raises(RuntimeError, match="refused to start"):
        controller.run_calibration_ramp(RAMP)

    route = ("/PXI1Slot4/ao/SampleClock", "/PXI1Slot4/PXI_Trig1")
    assert daq.connected == [route]
    assert daq.disconnected == [route]
    assert controller._trigger_routes == []


def test_the_ramp_keeps_the_controllers_own_trigger_route(daq):
    controller = NidaqLaserController(_rig_lasers(
        trigger_source="/PXI1Slot4/PXI_Trig0", trigger_route_source="/PXI1Slot5/PFI0"))
    trigger_route = ("/PXI1Slot5/PFI0", "/PXI1Slot5/PXI_Trig0")
    assert daq.connected == [trigger_route]

    controller.run_calibration_ramp(RAMP)

    assert daq.disconnected == [("/PXI1Slot4/ao/SampleClock", "/PXI1Slot4/PXI_Trig1")]
    assert controller._trigger_routes == [trigger_route]


def test_a_ramp_on_one_board_needs_no_route(daq):
    controller = NidaqLaserController(_rig_lasers(analog_output="PXI1Slot5/ao0"))

    controller.run_calibration_ramp(RAMP)

    assert daq.connected == []
    assert daq.task("laser_1_calibration_ai").timing_kwargs["source"] == "/PXI1Slot5/ao/SampleClock"



# ------------------------------------------- close()'s abort and the ramp's own


def _wait_until_ramping(daq):
    _wait_for(lambda: any(
        task.label.endswith("calibration_ao") and task.started for task in daq.tasks))


def _abort_log(caplog):
    return [record for record in caplog.records
            if record.levelno > logging.DEBUG and "abort" in record.getMessage()]


def test_an_abort_the_ramps_own_cleanup_overtakes_is_not_a_failure(daq, caplog):
    # close() aborted the ramp's tasks one by one. The first abort let the
    # ramp's wait return, and its finally stopped and closed both tasks
    # while close() was still on its way to the second: that abort met a
    # closed task, and close() reported a "calibration task abort" failure
    # on a laser that was reset.
    # The interleaving is the test's own: an abort that takes no time,
    # so the ramp lets go only when the test says.
    daq.abort_seconds = 0.0
    daq.block_wait = True
    daq.hold_waits = True
    controller = NidaqLaserController(_rig_lasers())
    ramp, ramp_outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)
    at_input, go_on = threading.Event(), threading.Event()

    def hold_the_second_abort(task):
        if task.label.endswith("calibration_ai"):
            at_input.set()
            go_on.wait(5.0)

    daq.before_control = hold_the_second_abort
    with caplog.at_level(logging.DEBUG):
        closer = threading.Thread(target=controller.close)
        closer.start()
        assert at_input.wait(5.0), "close() did not reach the second abort"
        # The first abort let the ramp go; its own cleanup closes both tasks.
        ramp.join(5.0)
        assert not ramp.is_alive()
        assert daq.task("laser_1_calibration_ai").closed
        go_on.set()
        closer.join(5.0)

    assert not closer.is_alive()
    assert _abort_log(caplog) == []
    assert "was closed while it ran" in str(ramp_outcome[0])
    # The laser was put back.
    assert daq.writes_to("PXI1Slot4/ao0", task_suffix="manual_ao")[-1] == 0.0


def test_a_task_the_ramp_has_let_go_of_is_not_aborted(daq, caplog):
    # close() took its snapshot while the ramp held its tasks, then the ramp
    # ended and let go of them before the aborts were made.
    daq.block_wait = True
    daq.hold_waits = True
    controller = NidaqLaserController(_rig_lasers())
    ramp, ramp_outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)
    abort = controller._abort_calibration_ramp
    snapshot_taken, go_on = threading.Event(), threading.Event()

    def abort_after_the_ramp_ends(tasks):
        snapshot_taken.set()
        go_on.wait(5.0)
        return abort(tasks)

    controller._abort_calibration_ramp = abort_after_the_ramp_ends
    with caplog.at_level(logging.DEBUG):
        closer = threading.Thread(target=controller.close)
        closer.start()
        assert snapshot_taken.wait(5.0)
        daq.waits_released.set()
        ramp.join(5.0)
        assert not ramp.is_alive()
        go_on.set()
        closer.join(5.0)

    assert not closer.is_alive()
    assert daq.controlled == []
    assert _abort_log(caplog) == []


def test_a_ramp_task_started_before_a_close_is_logged_as_running(daq, caplog):
    # The ramp starts its input, then its output. A close landing between
    # the starts found the ramp not yet marked started, and logged the
    # running input's abort as "not started". Each task is marked as it
    # starts now. The output's start waits here until the input is aborted.
    controller = NidaqLaserController(_rig_lasers())
    closer = []

    def close_as_the_output_starts(task):
        if not task.label.endswith("calibration_ao") or closer:
            return
        closer.append(threading.Thread(target=controller.close, daemon=True))
        closer[0].start()
        _wait_for(lambda: ("laser_1_calibration_ai", "abort") in daq.controlled)

    daq.before_start = close_as_the_output_starts
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RuntimeError, match="closed"):
            controller.run_calibration_ramp(RAMP)
        closer[0].join(5.0)

    assert not closer[0].is_alive()
    messages = [record.getMessage() for record in caplog.records]
    assert ("laser 1's calibration ramp: aborting its running task "
            "laser_1_calibration_ai (DAQmx may warn 200010)") in messages
    assert ("laser 1's calibration ramp: aborting its task "
            "laser_1_calibration_ao, not started") in messages


def test_an_abort_that_fails_on_a_task_the_ramp_still_holds_is_reported(monkeypatch, caplog):
    # The ramp stays in its wait, holding both tasks, whatever is aborted.
    daq = _FakeDaqmx(block_wait=True, hold_waits=True, abort_unblocks=False)
    daq.failing_abort = "calibration_ai"
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    monkeypatch.setattr(nidaq_laser, "_CALIBRATION_RELEASE_TIMEOUT_S", 0.1)
    controller = NidaqLaserController(_rig_lasers())
    ramp, _ramp_outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)
    try:
        with pytest.raises(RuntimeError, match="calibration task abort"):
            controller.close()
        assert any(record.levelname == "ERROR"
                   and "Failed to abort a NI-DAQ laser calibration task"
                   in record.getMessage() for record in caplog.records)
    finally:
        daq.waits_released.set()
        ramp.join(5.0)


# ---------------------------------------------------- settling at each step


def _lagging_step_response(ramp, lag):
    """Each step's samples, the first `lag` still at the step before."""
    def read(task, count):
        # The steps, and the minimum the output ends on.
        assert count == ramp.steps * ramp.samples_per_step + 2
        levels = [ramp.start_volts + index * (ramp.stop_volts - ramp.start_volts)
                  / (ramp.steps - 1) for index in range(ramp.steps)]
        samples = []
        for index, level in enumerate(levels):
            previous = levels[index - 1] if index else level
            samples.extend([previous] * lag + [level] * (ramp.samples_per_step - lag))
        samples.extend([0.0, 0.0])
        return [list(samples) for _ in task.channels]
    return read


def test_each_point_is_the_level_the_step_settled_to(daq):
    # The input converts on the edge the output updates on, and the laser
    # and diode take time to follow: the first samples of each step read the
    # step before. Averaged in, they pulled every point of a rising ramp low
    # (2.0 V for a 2.5 V step, with 2 of 10 samples lagging).
    ramp = RAMP
    daq.read_samples = _lagging_step_response(ramp, lag=2)
    controller = NidaqLaserController(_rig_lasers())

    points = controller.run_calibration_ramp(ramp)

    assert [point.diode_volts for point in points] == [0.0, 2.5, 5.0]
    assert [point.command_copy_volts for point in points] == [0.0, 2.5, 5.0]
    # 20 us at 100 kHz: 2 of these 10 samples.
    assert ramp.settle_sample_count(100_000.0) == 2


def _calibration_output(daq):
    """The ramp's analog output task, as the fake recorded it."""
    task, = [task for task in daq.tasks if task.label == "laser_1_calibration_ao"]
    return task


@pytest.mark.parametrize("steps, samples_per_step", [(11, 501), (3, 11)])
def test_a_ramp_of_an_odd_sample_count_is_padded_for_the_6713(daq, steps, samples_per_step):
    # The PXI-6713 refuses a timed write whose samples per channel times
    # channels is odd (-200692): Run Pulse's buffers were padded to even
    # (4043360b), but the ramp's were not, so 11 steps x 501 samples, which
    # the panel allows, was refused before any output.
    ramp = LaserCalibrationRamp(
        channel_id=LaserChannelId.LASER_1, start_volts=0.0, stop_volts=5.0,
        steps=steps, samples_per_step=samples_per_step, timeout_seconds=5.0,
        settle_seconds=20e-6)
    step_samples = steps * samples_per_step
    levels = [5.0 * index / (steps - 1) for index in range(steps)]

    def read(task, count):
        # Every sample the input clocked, the pad's included.
        assert count == step_samples + 1
        samples = [level for level in levels for _ in range(samples_per_step)] + [0.0]
        return [list(samples) for _ in task.channels]

    daq.read_samples = read
    controller = NidaqLaserController(_rig_lasers())

    points = controller.run_calibration_ramp(ramp)

    assert [point.diode_volts for point in points] == pytest.approx(levels)
    written, = _calibration_output(daq).writes
    assert len(written) == step_samples + 1
    # The pad is the laser's minimum, after the last step: the output ends
    # off, as a pulse train's does, not on the ramp's top level.
    assert written[:step_samples] == [level for level in levels for _ in range(samples_per_step)]
    assert written[-1] == 0.0


def test_a_ramp_of_an_even_sample_count_ends_on_the_minimum_too(daq):
    # Written as it was, it ended on its last level, which the 6713 holds
    # until the cleanup's reset: two samples, as the count stays even.
    controller = NidaqLaserController(_rig_lasers())

    controller.run_calibration_ramp(RAMP)

    written, = _calibration_output(daq).writes
    steps = RAMP.steps * RAMP.samples_per_step
    assert written[:steps] == [level for level in (0.0, 2.5, 5.0) for _ in range(10)]
    assert written[steps:] == [0.0, 0.0]


def test_a_ramp_that_already_ends_on_the_minimum_is_written_as_it_is(daq):
    controller = NidaqLaserController(_rig_lasers())
    controller.run_calibration_ramp(
        dataclasses.replace(RAMP, start_volts=5.0, stop_volts=0.0))
    written, = _calibration_output(daq).writes
    assert len(written) == RAMP.steps * RAMP.samples_per_step


@pytest.mark.parametrize("close_shutter", [True, False])
def test_the_laser_is_off_before_the_ramps_input_is_waited_for(daq, close_shutter):
    # A stalled input held the shutter open, and the command where the ramp
    # ended, for the input's whole timeout: 5 s and more.
    controller = NidaqLaserController(_rig_lasers())
    task = daq.Task
    seen = []

    def making(name):
        made = task(name)
        if name.endswith("calibration_ai"):
            def wait(timeout):
                output = _calibration_output(daq)
                seen.append((output.closed, daq.levels["PXI1Slot4/ao0"],
                             daq.levels["PXI1Slot5/port0/line4"],
                             any(entry.event == "write" and entry.time >= output_started
                                 for entry in daq.timeline
                                 if entry.task == "laser_1_manual_ao")))
                raise FakeDaqError(-200560, "Wait Until Done did not indicate done")
            made.wait_until_done = wait
        return made

    daq.Task = making
    output_started = time.monotonic()
    with pytest.raises(FakeDaqError, match="-200560"):
        controller.run_calibration_ramp(dataclasses.replace(RAMP, close_shutter=close_shutter))
    # The output let go of, its command written back, and the shutter as asked.
    assert seen == [(True, 0.0, not close_shutter, True)]
    controller.close()
    assert [made.label for made in daq.tasks if not made.closed] == []


def test_a_ramp_whose_output_fails_shuts_before_it_stops_its_tasks(daq):
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())
    with pytest.raises(RuntimeError, match="-200560"):
        controller.run_calibration_ramp(dataclasses.replace(RAMP, timeout_seconds=0.05))
    ended = [
        (entry.event, entry.task) for entry in daq.timeline
        if (entry.event == "write" and entry.task == "laser_1_shutter" and entry.data is False)
        or (entry.event == "stop" and "calibration" in entry.task)
        or (entry.event == "write" and entry.task == "laser_1_manual_ao")][2:]
    assert ended == [
        ("write", "laser_1_shutter"), ("stop", "laser_1_calibration_ao"),
        ("write", "laser_1_manual_ao"), ("stop", "laser_1_calibration_ai")]


def test_a_close_after_the_ramps_output_ended_leaves_its_task_alone(daq, caplog):
    # The output's task is closed while the input is still read: a close then
    # must not abort it.
    controller = NidaqLaserController(_rig_lasers())
    reading, go_on = threading.Event(), threading.Event()

    def read(task, count):
        reading.set()
        go_on.wait(5.0)
        return [[0.0] * count for _ in task.channels]

    daq.read_samples = read
    thread, outcome = _ramp_in_thread(controller)
    assert reading.wait(5.0)
    closing = threading.Thread(target=controller.close, daemon=True)
    with caplog.at_level(logging.ERROR):
        closing.start()
        _wait_for(lambda: ("laser_1_calibration_ai", "abort") in daq.controlled)
        go_on.set()
        thread.join(5.0)
        closing.join(5.0)
    assert not closing.is_alive() and len(outcome) == 1
    assert ("laser_1_calibration_ao", "abort") not in daq.controlled
    assert [record.getMessage() for record in caplog.records
            if record.levelno >= logging.ERROR] == []
    assert daq.levels["PXI1Slot4/ao0"] == 0.0


# ---------------------------------------------- round 8: the inputs' referencing


def _ai_channels(daq):
    """Every analog input channel added: (task, physical channel, kwargs)."""
    return [(task.label, channel, kwargs)
            for task in daq.tasks for channel, kwargs in task.ai_added]


def test_every_input_the_controller_adds_is_referenced_as_the_stream_says(daq):
    # They took DAQmx's default: on christielab10's 6221, ai3, ai4 and ai5
    # differential, paired with ai11-ai13, where the stream reads all of them
    # as RSE (hardware check, phase 2 final).
    controller = NidaqLaserController(_rig_lasers(), analog_terminal_config="rse")
    controller.run_calibration_ramp(RAMP)

    added = _ai_channels(daq)
    assert {(task, channel) for task, channel, _kwargs in added} == {
        ("laser_1_ai", "PXI1Slot5/ai8"),
        ("laser_1_command_copy_ai", "PXI1Slot5/ai3"),
        ("laser_1_calibration_ai", "PXI1Slot5/ai8"),
        ("laser_1_calibration_ai", "PXI1Slot5/ai3"),
    }
    assert [kwargs for _task, _channel, kwargs in added] == [
        {"terminal_config": daq.constants.TerminalConfiguration.RSE}] * 4


def test_with_no_terminal_config_the_inputs_are_left_to_daqmx(daq):
    controller = NidaqLaserController(_rig_lasers())
    controller.run_calibration_ramp(RAMP)

    added = _ai_channels(daq)
    assert len(added) == 4
    assert [kwargs for _task, _channel, kwargs in added] == [{}] * 4


# ---------------------------------------------- round 8: a close mid-ramp


def test_a_close_mid_ramp_says_so_not_what_the_abort_raised(daq):
    # The ramp's caller got the abort's own DaqError, -88709, which says
    # nothing of the close that caused it. It is told the ramp was stopped by
    # the close, as a pulse is, with the driver's error kept as the cause.
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())
    thread, outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)

    controller.close()
    thread.join(5.0)

    error, = outcome
    assert type(error) is RuntimeError
    assert str(error) == (
        "the laser calibration ramp was stopped: the laser controller was "
        "closed while it ran")
    assert getattr(error.__cause__, "error_code", None) == -88709


def test_a_ramp_that_fails_by_itself_keeps_the_drivers_error(daq):
    # Not closed: the driver's own error, and its code, reach the caller.
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())

    with pytest.raises(RuntimeError, match="-200560"):
        controller.run_calibration_ramp(dataclasses.replace(RAMP, timeout_seconds=0.05))


# ---------------------------------------------- round 8: the ramp's own stop


def test_the_ramp_notes_a_task_it_stops_before_it_finished(daq, caplog):
    # close() aborts the output; the ramp, woken, stops its input, which is
    # still running, itself. DAQmx warns 200010 for that stop, the filter
    # hides it, and nothing recorded that it had happened.
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())
    thread, _outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)

    with caplog.at_level(logging.DEBUG):
        controller.close()
        thread.join(5.0)

    messages = [record.getMessage() for record in caplog.records]
    assert ("laser 1's calibration ramp: stopping its task laser_1_calibration_ai "
            "before it finished (DAQmx may warn 200010)") in messages


def test_a_ramp_that_ends_by_itself_notes_no_early_stop(daq, caplog):
    controller = NidaqLaserController(_rig_lasers())

    with caplog.at_level(logging.DEBUG):
        controller.run_calibration_ramp(RAMP)

    assert not [record for record in caplog.records
                if "before it finished" in record.getMessage()]


# ---------------------------------------------- round 8: the settle as a time


def test_the_default_settle_leaves_out_600_us_of_each_step(daq):
    # 60 samples at christielab10's 100 kHz, whatever the step's length: with
    # 61 lagging, the 61st is the first sample averaged into the point.
    ramp = LaserCalibrationRamp(
        channel_id=LaserChannelId.LASER_1, start_volts=0.0, stop_volts=5.0,
        steps=3, samples_per_step=500, timeout_seconds=5.0)
    daq.read_samples = _lagging_step_response(ramp, lag=61)
    controller = NidaqLaserController(_rig_lasers())

    points = controller.run_calibration_ramp(ramp)

    kept = 500 - 60
    assert [point.diode_volts for point in points] == pytest.approx(
        [0.0, 2.5 * (kept - 1) / kept, 2.5 + 2.5 * (kept - 1) / kept])


def test_a_settle_that_leaves_no_sample_is_refused_before_any_task(daq):
    ramp = LaserCalibrationRamp(
        channel_id=LaserChannelId.LASER_1, start_volts=0.0, stop_volts=5.0,
        steps=3, samples_per_step=60)
    controller = NidaqLaserController(_rig_lasers())
    made = len(daq.tasks)

    with pytest.raises(ValueError, match="60 samples of each step"):
        controller.run_calibration_ramp(ramp)

    assert daq.tasks[made:] == []


def test_the_ramp_does_not_note_the_stop_of_a_task_close_aborted(daq, caplog):
    # close() aborted the output, and the ramp's own stop of it after that
    # is no early stop of a running task: only the input, still running
    # when the ramp stopped it, is noted.
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())
    thread, _outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)

    with caplog.at_level(logging.DEBUG):
        controller.close()
        thread.join(5.0)

    assert [record.getMessage() for record in caplog.records
            if "before it finished" in record.getMessage()] == [
        "laser 1's calibration ramp: stopping its task laser_1_calibration_ai "
        "before it finished (DAQmx may warn 200010)"]



# ---------------------------------------------- the final fix round


def test_a_ramps_refused_command_reset_is_critical(daq, caplog):
    # The ramp's own reset of the command, refused, left the output on the
    # ramp's last level: that is CRITICAL, whatever else ended the ramp.
    controller = NidaqLaserController(_rig_lasers())
    daq.failing_write = "laser_1_manual_ao"
    try:
        with caplog.at_level(logging.ERROR):
            with pytest.raises(RuntimeError, match="channel 1 command reset"):
                controller.run_calibration_ramp(RAMP)
    finally:
        daq.failing_write = None

    critical = [record.getMessage() for record in caplog.records
                if record.levelno == logging.CRITICAL]
    assert len(critical) == 1
    assert "Laser 1" in critical[0] and "PXI1Slot4/ao0" in critical[0]


# ---------------------------------------------- workstream D: the follow-ups


def _ramp_with_its_reset_refused(controller, daq, ramp=RAMP):
    daq.failing_write = "laser_1_manual_ao"
    try:
        with pytest.raises(RuntimeError, match="channel 1 command reset"):
            controller.run_calibration_ramp(ramp)
    finally:
        daq.failing_write = None


@pytest.mark.parametrize("start, stop", [(0.0, 5.0), (5.0, 0.0)])
def test_a_ramps_refused_reset_names_the_highest_level_it_commanded(daq, caplog, start, stop):
    # It named the level it could not reach, the minimum, and not the one
    # the output may still hold. Stopped part-way, a ramp's output holds a
    # level between its ends: its stop, named alone, said 0 V for a falling
    # ramp that may have left 5 V.
    controller = NidaqLaserController(_rig_lasers())
    try:
        with caplog.at_level(logging.ERROR):
            _ramp_with_its_reset_refused(
                controller, daq, dataclasses.replace(RAMP, start_volts=start, stop_volts=stop))

        critical = [record.getMessage() for record in caplog.records
                    if record.levelno == logging.CRITICAL]
        assert len(critical) == 1
        assert ("The output may still hold up to 5 V, the ramp's highest "
                f"command (a {start:g} V to {stop:g} V ramp)") in critical[0]
    finally:
        controller.close()


def test_a_close_that_resets_a_laser_a_ramp_left_driven_says_so(daq, caplog):
    controller = NidaqLaserController(_rig_lasers())
    with caplog.at_level(logging.WARNING):
        _ramp_with_its_reset_refused(controller, daq)
        controller.close()

    warnings_ = [record.getMessage() for record in caplog.records
                 if record.levelno == logging.WARNING and "after all" in record.getMessage()]
    assert len(warnings_) == 1
    assert "Laser 1" in warnings_[0] and "PXI1Slot4/ao0" in warnings_[0]


def test_a_closed_ramps_refused_reset_is_critical(daq, caplog):
    # close() mid-ramp: the ramp's closed branch writes the command back
    # itself, as close() waits for it. That write refused was covered by no
    # test, where the normal branch's was.
    daq.block_wait = True
    controller = NidaqLaserController(_rig_lasers())
    thread, outcome = _ramp_in_thread(controller)
    _wait_until_ramping(daq)
    daq.failing_write = "laser_1_manual_ao"
    try:
        with caplog.at_level(logging.ERROR):
            # close()'s own reset is refused as well.
            with pytest.raises(RuntimeError, match="channel 1 reset"):
                controller.close()
            thread.join(5.0)
    finally:
        daq.failing_write = None

    assert not thread.is_alive()
    error, = outcome
    assert "was closed while it ran" in str(error)
    critical = [record.getMessage() for record in caplog.records
                if record.levelno == logging.CRITICAL]
    assert len(critical) == 1
    assert "after a closed calibration ramp" in critical[0]
    assert "Laser 1" in critical[0] and "PXI1Slot4/ao0" in critical[0]
    assert "up to 5 V, the ramp's highest command (a 0 V to 5 V ramp)" in critical[0]
    assert "make the laser safe by hand" in critical[0]
