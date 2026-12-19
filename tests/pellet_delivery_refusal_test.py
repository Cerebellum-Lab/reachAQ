"""The pellet-delivery tool clears "command pending" on a refusal, as on an ack."""

from reachaq.core import Motor, ObservableObject, SystemCommandKind
from reachaq.device import CommandRefusal, RefusedCommandClass
from reachaq.pellet_delivery.model.app_model import AppModel


def _model_waiting_on(token):
    model = object.__new__(AppModel)
    ObservableObject.__init__(model)
    model._command_pending = True
    model._last_command = token
    return model


def _refusal(token):
    return CommandRefusal(
        token=token, error=-1, command=SystemCommandKind.SEND_HOME, step="{'home': Y}",
        command_class=RefusedCommandClass.STEPPER_HOME, motors=(Motor.PELLET_Y_MOTOR,),
    )


def test_a_refusal_of_the_pending_command_clears_command_pending():
    model = _model_waiting_on("home-1")

    model.reader_command_refused("home-1", refusal=_refusal("home-1"))

    assert model._last_command is None
    assert model.command_pending is False


def test_a_refusal_of_another_command_leaves_the_pending_one():
    model = _model_waiting_on("home-1")

    model.reader_command_refused("other", refusal=_refusal("other"))

    assert model._last_command == "home-1"
    assert model.command_pending is True


class _FakeConnection:
    instances = []

    def __init__(self, *args, **kwargs):
        self.disconnected = False
        self.sent = []
        _FakeConnection.instances.append(self)

    def request_connect(self):
        pass

    def request_disconnect(self):
        self.disconnected = True

    def send_message(self, message, data, context):
        self.sent.append(message)


def test_disconnect_clears_a_command_whose_ack_never_came():
    # B8-11: a lost ack used to block every later command, even after a reconnect.
    model = _model_waiting_on("move-1")
    model._is_connected = True
    model._device_connection = _FakeConnection()
    for name in ("_config", "_x", "_y", "_z", "_send_x", "_send_y", "_send_z",
                 "_travel_limits"):
        setattr(model, name, None)
    model._firmware_version = ""

    model.disconnect_from_device()

    assert model._last_command is None
    assert model.command_pending is False


def test_a_motor_configuration_that_fails_to_load_closes_the_connection(monkeypatch, tmp_path):
    # B8-14: is_connected stayed False with the connection open, so Disconnect
    # did nothing and the next Connect opened a second one.
    import pytest
    from reachaq.pellet_delivery.model import app_model as module

    _FakeConnection.instances.clear()
    monkeypatch.setattr(module, "DeviceConnection", _FakeConnection)
    monkeypatch.setattr(module, "CanDevice", lambda **kwargs: object())
    broken = tmp_path / "motors.yaml"
    broken.write_text("not: [a motor configuration", encoding="utf-8")
    model = _model_waiting_on(None)
    model._command_pending = False
    model._is_connected = False
    model._hardware_configuration = broken.as_posix()
    model._message_handler = type("Handler", (), {"input_queue": None})()

    with pytest.raises(Exception):
        model.connect_to_device()

    assert len(_FakeConnection.instances) == 1
    assert _FakeConnection.instances[0].disconnected
    assert model._device_connection is None
    assert model.is_connected is False
