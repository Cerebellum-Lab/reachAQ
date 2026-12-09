"""No motion reaches the pellet board until its connection has configured and homed it.

The version and the compatibility check (which make Hardware Control look connected)
come before the connect writes motor_config.yaml / move_config.yaml and homes. A move,
home or sequence sent in that window would interleave with those writes and the connect
HOME, and on a first connect the travel is not even loaded. So motion is refused until
pellet_ready, and a move or sequence fails closed while no motor configuration is loaded.
"""

import contextlib
import logging
from queue import Queue
from types import SimpleNamespace

import pytest

from reachaq.app.model import hardware_model as hardware_model_module
from reachaq.app.model.hardware_model import HardwareModel
from reachaq.core import Offset3DTuple, SystemCommandKind
from reachaq.device.motor_configuration_file import MotorConfigurationFile

_TRAVEL = {"x": {"min_pos": 0, "max_pos": 30}, "y": {"min_pos": 0, "max_pos": 30},
           "z": {"min_pos": 0, "max_pos": 30}}


def _configurations():
    return MotorConfigurationFile.from_yaml_dict({"pellet": _TRAVEL}, source=None)


class _Board:
    """A device connection and CanDevice in one: records what is sent; the connect's
    acknowledged commands (await_acknowledge) return at once."""

    default_command_ack_timeout_duration = 0.1

    def __init__(self):
        self.sent = []
        self.motion_possibly_in_flight = False
        self.profile_ack_deadlines = True

    def send_message(self, kind, data=None, context=None):
        self.sent.append(kind)

    stop_generation = 0

    def release_estop(self, generation=None):
        self.sent.append("release")

    def await_acknowledge(self, tokens, timeout):
        return contextlib.nullcontext()


def _wire(hardware, *, ready, configurations=True):
    board = _Board()
    hardware._device_conn = hardware._can_device = board
    hardware._motor_configurations = _configurations() if configurations else None
    hardware._pellet_sequences = {}
    hardware._can_connection_state = {"state": "ready" if ready else "connecting", "error": ""}
    hardware._set_pellet_ready(ready)
    return board


@pytest.mark.parametrize("call", [
    lambda hw: hw.send_home(),
    lambda hw: hw.move_x(5.0),
    lambda hw: hw.send_to_limits(),
    lambda hw: hw.home_after_estop(),
])
def test_motion_is_refused_until_the_connection_is_ready(hardware_model, call):
    board = _wire(hardware_model, ready=False)

    assert call(hardware_model) is None
    assert board.sent == []  # not even the ESTOP release before a refused home


def test_a_set_is_not_motion_and_still_goes_out_while_connecting(hardware_model):
    board = _wire(hardware_model, ready=False)

    assert hardware_model.set_x(5.0) is not None
    assert board.sent == [SystemCommandKind.SET_X]


def test_once_ready_the_same_motion_goes_out(hardware_model):
    board = _wire(hardware_model, ready=True)

    assert hardware_model.send_home() is not None
    assert hardware_model.move_x(5.0) is not None
    assert board.sent == [SystemCommandKind.SEND_HOME, SystemCommandKind.MOVE_X]


def test_a_move_fails_closed_without_a_motor_configuration(hardware_model):
    board = _wire(hardware_model, ready=True, configurations=False)

    assert hardware_model.move_x(5.0) is None
    assert hardware_model._refuse_sequence_outside_travel("send_pellet") is True
    assert board.sent == []


def test_pellet_ready_is_published_both_ways(hardware_model):
    seen = []
    hardware_model.property_changed += lambda name, value, previous: (
        seen.append(value) if name == HardwareModel.PELLET_READY_PROPERTY else None)

    hardware_model._set_pellet_ready(True)
    hardware_model._set_pellet_ready(True)  # no change, no event
    hardware_model._set_pellet_ready(False)

    assert seen == [True, False]


# -- the real connect: a click during the connect HOME is refused ----------------------

class _Subscribers:
    def __iadd__(self, other):
        return self

    def __isub__(self, other):
        return self


class _ConnectDevice:
    """CanDevice for connect() (as hardware_model_estop_test's)."""

    default_command_ack_timeout_duration = 0.1
    default_board_status_timeout_delay = 1.0
    motion_possibly_in_flight = False
    stepper_frame_in_flight = False

    def __init__(self, **kwargs):
        self.property_changed = _Subscribers()
        self.latency_observer = None
        self.device_interface = None
        self.estop_callback = kwargs.get("estop_callback")

    stop_generation = 0

    def release_estop(self, generation=None):
        _ConnectConnection.sent.append("release")


class _ConnectConnection:
    """DeviceConnection for connect(); `on_home` runs as the connect HOME goes out,
    standing for an operator click at that moment."""

    sent = None
    model = None
    on_home = None

    def __init__(self, can_device, cmd_queue, **kwargs):
        self.device = SimpleNamespace(connected=True)
        self._api = SimpleNamespace(message_callback=None)

    def request_connect(self):
        pass

    def wait_connected(self, *, timeout):
        pass

    def await_acknowledge(self, tokens, timeout):
        return contextlib.nullcontext()

    def send_message(self, kind, data=None, context=None):
        type(self).sent.append(kind)
        if kind is SystemCommandKind.REQUEST_VERSION:
            type(self).model._firmware_version_received.set()
        if kind is SystemCommandKind.SEND_HOME and type(self).on_home is not None:
            hook, type(self).on_home = type(self).on_home, None
            hook()

    def load_default_motor_config(self):
        type(self).sent.append("motor_config")
        return _configurations()

    def load_default_move_config(self):
        type(self).sent.append("move_config")
        return None

    def request_disconnect(self):
        pass

    def join(self):
        return True


@pytest.fixture
def real_connect(hardware_model, monkeypatch):
    sent = []
    monkeypatch.setattr(_ConnectConnection, "sent", sent)
    monkeypatch.setattr(_ConnectConnection, "model", hardware_model)
    monkeypatch.setattr(hardware_model_module, "CanDevice", _ConnectDevice)
    monkeypatch.setattr(hardware_model_module, "DeviceConnection", _ConnectConnection)
    monkeypatch.setattr(HardwareModel, "pellet_commands_allowed", property(lambda self: True))
    monkeypatch.setattr(HardwareModel, "_request_board_capabilities", lambda self, device: None)
    monkeypatch.setattr(HardwareModel, "_check_timedout_commands_handler", lambda self: None)
    return sent


def test_a_click_during_the_connect_home_is_refused(hardware_model, real_connect, monkeypatch, caplog):
    clicks = []

    def operator_clicks():
        # A send position inside the travel, so only the gate can refuse the SEND_PELLET.
        hardware_model._last_requested_set_coordinates = Offset3DTuple(5.0, 5.0, 5.0)
        # Version, compatibility and the motor configuration are known by now: before the
        # gate, Hardware Control was enabled here and these went out mid-HOME.
        clicks.append((hardware_model.pellet_ready,
                       hardware_model.send_pellet(), hardware_model.move_z(5.0),
                       hardware_model.send_home()))

    monkeypatch.setattr(_ConnectConnection, "on_home", operator_clicks)

    with caplog.at_level(logging.ERROR):
        hardware_model.connect(Queue())

    (ready_then, *tokens), = clicks
    still_connecting = [r for r in caplog.records if "still connecting" in r.getMessage()]
    assert [r.getMessage().split()[1] for r in still_connecting] == ["SEND_PELLET", "MOVE_Z", "SEND_HOME"]
    assert ready_then is False
    assert tokens == [None, None, None]
    connect_homes = [kind for kind in real_connect if kind is SystemCommandKind.SEND_HOME]
    assert connect_homes == [SystemCommandKind.SEND_HOME]  # the connect's own, nothing else
    assert SystemCommandKind.SEND_PELLET not in real_connect
    assert SystemCommandKind.MOVE_Z not in real_connect
    assert hardware_model.pellet_ready


def test_a_click_while_the_configuration_is_written_is_refused(hardware_model, real_connect, monkeypatch):
    refused = []
    original = _ConnectConnection.load_default_motor_config

    def config_then_click(self):
        refused.append(hardware_model.move_x(1.0))
        return original(self)

    monkeypatch.setattr(_ConnectConnection, "load_default_motor_config", config_then_click)

    hardware_model.connect(Queue())

    assert refused == [None]
    assert SystemCommandKind.MOVE_X not in real_connect


# -- a start that finds the board connected re-reads changed configurations, and homes --

@pytest.fixture
def edited_configuration(hardware_model, monkeypatch):
    """motor_config.yaml / move_config.yaml as the connect read them, then edited."""
    hardware_model._motion_config_fingerprint = ("read at connect", None)
    monkeypatch.setattr(hardware_model_module, "_motion_config_fingerprint", lambda: ("edited", None))


def test_unchanged_configurations_are_not_rewritten_and_nothing_moves(hardware_model, monkeypatch):
    board = _wire(hardware_model, ready=True)
    hardware_model._motion_config_fingerprint = ("same", None)
    monkeypatch.setattr(hardware_model_module, "_motion_config_fingerprint", lambda: ("same", None))
    board.load_default_motor_config = lambda: pytest.fail("rewrote an unchanged configuration")

    assert hardware_model.reload_motion_configuration() is False
    assert board.sent == []
    assert hardware_model.pellet_ready


def test_a_changed_configuration_is_rewritten_then_homed_with_motion_held(hardware_model, edited_configuration):
    board = _wire(hardware_model, ready=True)
    during = []
    new = _configurations()

    def motor_config():
        board.sent.append("motor_config")
        during.append((hardware_model.pellet_ready, hardware_model.send_home(), hardware_model.move_x(1.0)))
        return new

    board.load_default_motor_config = motor_config
    board.load_default_move_config = lambda: board.sent.append("move_config")

    assert hardware_model.reload_motion_configuration() is True

    assert during == [(False, None, None)]
    assert hardware_model._motor_configurations is new
    # New steps or limit orientation take effect at once: the stage is homed under them
    # before any motion is accepted again, the release first, as at a connect.
    assert board.sent == ["motor_config", "move_config", "release", SystemCommandKind.SEND_HOME,
                          SystemCommandKind.SERVO_DETACH, SystemCommandKind.SERVO_DETACH]
    assert hardware_model.pellet_ready
    assert hardware_model.pellet_axes_needing_home == ()
    # And the next start finds nothing changed.
    board.load_default_motor_config = lambda: pytest.fail("rewrote it again")
    assert hardware_model.reload_motion_configuration() is False


def test_reload_leaves_a_running_command_alone(hardware_model, edited_configuration):
    board = _wire(hardware_model, ready=True)
    board.load_default_motor_config = lambda: pytest.fail("rewrote the configuration under a move")
    hardware_model._pending_tokens["move"] = (SystemCommandKind.MOVE_Z, 0.0)
    try:
        assert hardware_model.reload_motion_configuration() is False
        assert hardware_model.pellet_ready
        assert board.sent == []
    finally:
        hardware_model._pending_tokens.clear()


def test_a_failed_reload_keeps_motion_refused_and_raises(hardware_model, edited_configuration):
    board = _wire(hardware_model, ready=True)

    def broken():
        raise ValueError("motor_config.yaml: bad max_pos")

    board.load_default_motor_config = broken

    with pytest.raises(ValueError):
        hardware_model.reload_motion_configuration()
    assert not hardware_model.pellet_ready
    assert hardware_model.send_home() is None
    assert SystemCommandKind.SEND_HOME not in board.sent
    # Not recorded as read: the next start (after the reconnect) reads them again.
    assert hardware_model._motion_config_fingerprint == ("read at connect", None)


def test_reload_does_nothing_while_disconnected_or_connecting(hardware_model, edited_configuration):
    assert hardware_model.reload_motion_configuration() is False
    board = _wire(hardware_model, ready=False)
    assert hardware_model.reload_motion_configuration() is False
    assert board.sent == []


def test_a_stopped_stage_is_not_released_by_a_reload(hardware_model, edited_configuration):
    """Only the operator's Home (or a reconnect) releases a stop; the reload homes, so it
    waits. Unchanged files leave the latch alone too, so the two cases now agree."""
    board = _wire(hardware_model, ready=True)
    board.load_default_motor_config = lambda: pytest.fail("rewrote the configuration while stopped")
    hardware_model._on_device_estop("operator STOP", (), True)

    assert hardware_model.reload_motion_configuration() is False

    assert board.sent == []  # no release, no home
    assert hardware_model.estop_active
    assert hardware_model.pellet_ready  # the operator's Home stays possible
    assert hardware_model._motion_config_fingerprint == ("read at connect", None)  # next start retries


def test_a_stop_pressed_during_the_reload_writes_is_kept_and_nothing_homes(hardware_model, edited_configuration):
    board = _wire(hardware_model, ready=True)

    def motor_config():
        hardware_model._on_device_estop("operator STOP", (), True)  # the operator presses STOP now
        return _configurations()

    board.load_default_motor_config = motor_config
    board.load_default_move_config = lambda: None

    assert hardware_model.reload_motion_configuration() is False

    assert "release" not in board.sent
    assert SystemCommandKind.SEND_HOME not in board.sent
    assert hardware_model.estop_active
    assert hardware_model.pellet_ready  # so Hardware Control ▸ Home can home it


def test_no_reload_on_a_connection_that_is_not_ready(hardware_model, edited_configuration):
    board = _wire(hardware_model, ready=True)
    hardware_model._can_connection_state = {"state": "recovering", "error": "bus off"}
    board.load_default_motor_config = lambda: pytest.fail("reloaded over a failing transport")

    assert hardware_model.reload_motion_configuration() is False
    assert board.sent == []


def test_a_teardown_refuses_motion_before_it_checks_for_a_move(hardware_model, monkeypatch):
    """No motion can go out after the teardown's ESTOP-if-moving check."""
    _wire(hardware_model, ready=True)
    hardware_model._device_conn.request_disconnect = lambda: None
    hardware_model._device_conn.join = lambda: True
    hardware_model._can_device.property_changed = _Subscribers()
    seen = []
    monkeypatch.setattr(hardware_model, "estop_if_moving",
                        lambda reason: seen.append(hardware_model.pellet_ready))

    hardware_model._disconnect_transport_locked(command_outcome="cancelled")

    assert seen == [False]


def test_a_failing_boot_chain_observer_does_not_stop_a_teardown(hardware_model):
    def broken(name, value, previous):
        if name == HardwareModel.PELLET_BOOT_CHAIN_PROPERTY:
            raise RuntimeError("panel crashed")

    hardware_model.property_changed += broken
    hardware_model._pellet_boot_chain = SimpleNamespace()  # something to clear

    hardware_model.disconnect()  # must reach the end of the teardown

    assert hardware_model.pellet_boot_chain is None
    assert not hardware_model.pellet_ready
