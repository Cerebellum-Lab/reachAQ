"""A pellet command the host gives up on ends the pellet machine's command too (audit B2-01).

The real HardwareModel, CanDevice and DeviceConnection over the emulated board (as pellet
2.3.1, whose LOAD the host runs step by step), with the real PelletMachine on top (the
algorithm's thread off, so relayed calls run in place). A LOAD is lost two ways: its load servo is never acknowledged, so the CAN command
loop gives up after its retries; or the CAN reader dies while it runs. The host stops the
stage and the operator reconnects (Refresh Hardware) and homes. The machine must not go on
waiting for the lost LOAD, or no automatic cycle ever runs again.
"""

import pytest

from reachaq.app.model.hardware_model import HardwareModel
from reachaq.behavior.behavior_algorithm import BehaviorAlgorithm
from reachaq.behavior.pellet import PelletState
from reachaq.behavior.pellet.pellet_machine import PelletMachine
from reachaq.core import Motor
from reachaq.device import EmulationInterface

from hardware_model_stop_holds_test import _Rig, _network_down, _until, queue_  # noqa: F401 (fixture)


@pytest.fixture
def board(monkeypatch):
    return _Rig(monkeypatch, 0)


@pytest.fixture
def hardware(board, queue_):
    model = HardwareModel(queue_)
    try:
        assert model.connect(queue_.input_queue) is True
        yield model
    finally:
        model.disconnect()


@pytest.fixture
def machine(hardware, queue_, monkeypatch):
    monkeypatch.setattr(BehaviorAlgorithm, "_no_handler_thread", True)
    pellet_m = PelletMachine(BehaviorAlgorithm(), queue_, hardware)
    pellet_m.state = PelletState.home
    return pellet_m


@pytest.fixture
def servo_ack_lost(monkeypatch):
    """While set, the load servo's frames go out and no ack ever comes back."""
    real_load, real_servo = EmulationInterface.move_load_servo, EmulationInterface.move_servo_motor
    lost = [True]

    def move_load_servo(interface, position, _save=False):
        if lost[0] and interface.is_open:
            EmulationInterface.next_uuid()
            return True
        return real_load(interface, position, _save)

    def move_servo_motor(interface, motor, position):
        if lost[0] and interface.is_open and motor is Motor.PELLET_LOAD_SERVO:
            EmulationInterface.next_uuid()
            return True
        return real_servo(interface, motor, position)

    monkeypatch.setattr(EmulationInterface, "move_load_servo", move_load_servo)
    monkeypatch.setattr(EmulationInterface, "move_servo_motor", move_servo_motor)
    return lost


@pytest.mark.parametrize("loss", ["servo ack never comes", "CAN reader dies"])
def test_a_lost_load_does_not_block_the_pellet_machine_after_refresh_hardware(
    hardware, machine, queue_, board, servo_ack_lost, loss,
):
    hardware._can_device.default_command_ack_timeout_duration = 0.2
    machine.load_pellet(force=True)
    token = machine._api_status_token
    assert token is not None and machine._token_pellet_load == token
    if loss == "CAN reader dies":
        board.read_error = _network_down()

    _until(lambda: hardware.command_outcome(token) not in (None, "pending"), 30)
    servo_ack_lost[0] = False
    _until(lambda: hardware._can_recovery_thread is None
           and hardware._can_connection_state["state"] in {"ready", "failed"}, 30)
    assert hardware.command_outcome(token) in {"failed", "unknown"}, "lost, not acknowledged or refused"
    if hardware._can_connection_state["state"] != "ready":
        with hardware.operator_start():  # Refresh Hardware
            hardware.disconnect()
            assert hardware.connect(queue_.input_queue) is True
    if hardware.estop_active:  # Hardware Control > Home
        hardware.wait_pending_command_acked(hardware.home_after_estop(), timeout=10)
    assert hardware.pellet_ready and not hardware.estop_active

    machine.environment_changed(caller="pose")

    assert machine._token_pellet_load is None
    assert machine._api_status_token != token, "the lost LOAD no longer holds the machine"
    # Its next automatic step (out of a session: the retract) went out to the board.
    assert machine._token_move_retract is not None
    assert hardware.command_outcome(machine._token_move_retract) in {"pending", "acknowledged"}


def test_the_hardware_model_reports_each_commands_outcome(hardware, machine):
    machine.move_home(force=True)
    token = machine._token_move_home

    assert hardware.command_outcome(token) in {"pending", "acknowledged"}
    hardware.wait_pending_command_acked(token, timeout=10)
    assert hardware.command_outcome(token) == "acknowledged"
    assert hardware.command_outcome("not-a-token") is None
