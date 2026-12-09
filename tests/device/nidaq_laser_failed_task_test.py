"""A laser task that could not be given its channel is closed, not left open.

Its name stayed in use, and DAQmx refuses a second task of one (-200089): a
command reset whose channel add failed once was refused ever after, close()'s
own included, with the output on its last command. The fake refuses the name
as DAQmx documents; that has not been seen on a rig.
"""

import dataclasses

import pytest

from reachaq.device import LaserPulseTrain, NidaqLaserController, nidaq_laser

from nidaq_daqmx_fake import FakeDaqError, FakeDaqmx, rig_lasers

AO = "PXI1Slot4/ao0"


@pytest.fixture
def daq(monkeypatch):
    daq = FakeDaqmx()
    monkeypatch.setattr(nidaq_laser, "_load_nidaqmx", lambda: daq)
    return daq


def _open(daq):
    return [task.label for task in daq.tasks if not task.closed]


def test_a_command_reset_works_again_after_one_failed(daq):
    controller = NidaqLaserController(rig_lasers())
    controller.set_command_voltage(1, 4.0)
    held = _open(daq)
    daq.failing_adds = {"manual_ao"}
    with pytest.raises(FakeDaqError, match="-200220"):
        controller.set_command_voltage(1, 0.0)
    assert _open(daq) == held
    daq.failing_adds = set()

    controller.set_command_voltage(1, 0.0)
    assert daq.level(AO) == 0.0
    controller.close()
    assert _open(daq) == []


def test_a_pulse_works_again_after_its_output_task_failed(daq):
    controller = NidaqLaserController(rig_lasers())
    pulse = LaserPulseTrain(channel_id=1, amplitude_volts=1.0, duration_ms=1.0)
    daq.failing_adds = {"pulse_ao"}
    with pytest.raises(FakeDaqError, match="-200220"):
        controller.run_pulse_train(pulse)
    daq.failing_adds = set()
    controller.run_pulse_train(pulse)
    controller.close()
    assert _open(daq) == []


@pytest.mark.parametrize("failing, hardware_timed", [
    ("laser_1_ao", False), ("laser_1_ai", True), ("command_copy_ai", True),
    ("laser_1_shutter", True), ("laser_1_aux", True)])
def test_a_controller_that_could_not_make_its_tasks_leaves_none_open(
        daq, failing, hardware_timed):
    lasers = dataclasses.replace(
        rig_lasers(auxiliary_output="PXI1Slot5/port0/line5"), hardware_timed=hardware_timed)
    daq.failing_adds = {failing}
    with pytest.raises(FakeDaqError, match="-200220"):
        NidaqLaserController(lasers)
    assert _open(daq) == []
    # The outputs were still driven safe, where the failure left a way to.
    daq.failing_adds = set()
    NidaqLaserController(lasers).close()
    assert _open(daq) == []


def test_a_failed_close_does_not_hide_why_the_task_could_not_be_made(daq, monkeypatch):
    controller = NidaqLaserController(rig_lasers())
    daq.failing_adds = {"manual_ao"}
    make = daq.Task

    def making(name):
        task = make(name)
        close = task.close

        def close_then_raise():
            close()
            raise FakeDaqError(-200088, "Task specified is invalid or does not exist")
        if name.endswith("manual_ao"):
            task.close = close_then_raise
        return task

    monkeypatch.setattr(daq, "Task", making)
    with pytest.raises(FakeDaqError, match="-200220"):
        controller.set_command_voltage(1, 0.0)
