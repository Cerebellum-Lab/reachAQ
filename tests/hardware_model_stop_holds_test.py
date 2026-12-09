"""A stop holds until the operator homes or reconnects after it (audit B1-03, B1-02).

The real HardwareModel connect, recovery, reload and home over the emulated CAN device, as a
pellet 2.4.0 board (STEPPER_STOP, which does not latch) and as a 2.3.1 board whose ESTOP
latches, also across a reconnect. Every stop is made at a fixed point, from a hook in the code
under test, and the order of the frames is checked.
"""

import threading
import time
from queue import Queue

import pytest

import reachaq.app.model.hardware_model as hardware_model_module
from reachaq.app.model.hardware_model import HardwareModel, OPERATOR_STOP_REASON, PelletStageStoppedError
from reachaq.core import HardwareConfiguration, Motor, SystemCommandKind, SystemMessageHandler
from reachaq.device import BoardCapabilities, CanDevice, DeviceConnection, EmulationInterface, Target
from reachaq.device.can_failure import CanFailure, CanFailureKind
from reachaq.device.device_interface import Acknowledge
from reachaq.device.socketcan_jerrycan import CanTransportReadError

_FAILURE = "MOVE_Z was not acknowledged within 0.90 s"


class _Rig:
    """One emulated board behind every EmulationInterface the model creates."""

    def __init__(self, monkeypatch, capabilities):
        self.frames = []
        self.is_240 = bool(capabilities & 0x200)
        self.latched = False
        self.stops_fail = False
        self.moves_run = False  # a move is not acknowledged: the axis is still running
        self.writes_fail = False
        self.read_error = None  # raised once by the next read of the bus
        self.on_home = {}  # axis -> called as its home frame goes out
        real = {name: getattr(EmulationInterface, name)
                for name in ("__init__", "stepper_home", "estop", "stepper_stop", "move_motor_x", "read")}
        rig = self

        def init(interface, *args, **kwargs):
            real["__init__"](interface, *args, **kwargs)
            interface.board_capabilities = capabilities

        def request_capabilities(interface):  # the emulator does not answer it
            interface._messages.append(BoardCapabilities(
                target=Target.PELLET_DEVICE, wire_schema_version=0, capabilities=capabilities or 0x04))
            return True

        monkeypatch.setattr(EmulationInterface, "request_capabilities", request_capabilities, raising=False)

        def home(interface, motor):
            axis = motor.name[7]
            rig.frames.append(f"HOME {axis}")
            hook = rig.on_home.pop(axis, None)
            if hook is not None:
                hook()
            if rig.latched:
                interface._messages.append(Acknowledge(uuid=EmulationInterface.next_uuid(), error=-1))
                return True
            return real["stepper_home"](interface, motor)

        def estop(interface, asserted=True):
            if not interface.is_open or (asserted and rig.stops_fail):
                return False
            rig.latched = bool(asserted)
            rig.frames.append("STOP" if asserted else "release")
            return real["estop"](interface, asserted)

        def stop(interface, motor_mask=0):
            if not interface.is_open or rig.stops_fail:
                return False
            rig.frames.append("STOP")
            return real["stepper_stop"](interface, motor_mask)

        def move_x(interface, *args, **kwargs):
            if rig.writes_fail:
                return False
            rig.frames.append("MOVE X")
            if rig.moves_run:
                EmulationInterface.next_uuid()
                return True
            return real["move_motor_x"](interface, *args, **kwargs)

        def read(interface, *args, **kwargs):
            error, rig.read_error = rig.read_error, None
            if error is not None:
                raise error
            return real["read"](interface, *args, **kwargs)

        for name, method in (("__init__", init), ("stepper_home", home), ("estop", estop),
                             ("stepper_stop", stop), ("move_motor_x", move_x), ("read", read)):
            monkeypatch.setattr(EmulationInterface, name, method)

    def homes(self):
        return [frame for frame in self.frames if frame.startswith("HOME")]


@pytest.fixture(params=[0x217, 0], ids=["2.4.0", "2.3.1"])
def rig(request, monkeypatch):
    return _Rig(monkeypatch, request.param)


@pytest.fixture
def queue_():
    handler = SystemMessageHandler(Queue())  # the real clock: see can_recovery_refused_home_test
    handler.start()
    try:
        yield handler
    finally:
        handler.request_terminate()
        handler.wait_terminated()


@pytest.fixture
def hardware(rig, queue_):
    model = HardwareModel(queue_)
    try:
        yield model
    finally:
        model.disconnect()


def _until(condition, timeout=15.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def _connect(hardware, queue_, rig):
    assert hardware.connect(queue_.input_queue) is True
    rig.frames.clear()


def _recover(hardware):
    """Fail the CAN connection and wait for its recovery to end; the state it leaves."""
    hardware.report_can_watchdog_failure("reader stalled (test)")
    _until(lambda: hardware._can_recovery_thread is None)
    return hardware._can_connection_state


def _network_down():
    return CanTransportReadError("CAN receive failed on can0 (test)", category="network_down", error_code=100)


def _move(hardware, rig):
    """An X move that is still running."""
    rig.moves_run = True
    assert hardware.move_x(5.0) is not None
    _until(lambda: "MOVE X" in rig.frames and hardware.stepper_frame_in_flight)


def _lose_connection(hardware, rig, error=None, *, bus_dead=False):
    """The bus fails under the app; wait for the recovery to end. The state it leaves.

    bus_dead: nothing can be written to the old connection either, the stop included."""
    if bus_dead:
        rig.stops_fail = True
        real = HardwareModel._connect_locked

        def connect_locked(*args, **kwargs):
            rig.stops_fail = False
            rig.frames.append("<new connection>")
            return real(hardware, *args, **kwargs)

        hardware._connect_locked = connect_locked
    generation = hardware._can_recovery_generation
    rig.read_error = error or _network_down()
    _until(lambda: hardware._can_recovery_generation != generation and hardware._can_recovery_thread is None
           and hardware._can_connection_state["state"] in {"ready", "failed"}
           and hardware._can_connection_state["error"] != hardware._first_can_failure.error)
    return hardware._can_connection_state


def _stop_once(hardware, rig):
    """A hook that presses STOP once and marks it in the frames."""
    pressed = []

    def press(*_args, **_kwargs):
        if not pressed:
            pressed.append(True)
            rig.frames.append("<STOP pressed>")
            hardware.estop(OPERATOR_STOP_REASON)

    return press


def _after_press(rig):
    return rig.frames[rig.frames.index("<STOP pressed>") + 1:]


def _assert_still_stopped(hardware):
    assert hardware.estop_active
    assert hardware.pellet_estop["kind"] == "operator"
    assert hardware.pellet_axes_needing_home == ("X", "Y", "Z")
    assert hardware.move_x(1.0) is None and hardware.send_home() is None


# -- automatic recovery ------------------------------------------------------------------

@pytest.mark.parametrize("reason", [OPERATOR_STOP_REASON, _FAILURE], ids=["operator", "failure"])
def test_a_recovery_while_stopped_never_homes(hardware, queue_, rig, reason):
    _connect(hardware, queue_, rig)
    hardware.estop(reason)

    state = _recover(hardware)

    assert rig.homes() == [] and "release" not in rig.frames
    assert hardware.estop_active and hardware.pellet_estop["reason"] == reason
    assert not hardware.pellet_ready
    assert hardware.pellet_axes_needing_home == ("X", "Y", "Z")
    # The operator is told why, and how to continue; the transport is closed, so that works.
    assert state["state"] == "failed"
    assert state["error"].startswith("CAN recovery stopped") and "Refresh Hardware" in state["error"]
    assert reason in state["error"]
    assert not hardware.connected


def test_the_operators_reconnect_after_a_stopped_recovery_homes_and_clears(hardware, queue_, rig):
    _connect(hardware, queue_, rig)
    hardware.estop(OPERATOR_STOP_REASON)
    _recover(hardware)
    rig.frames.clear()

    assert hardware.connect(queue_.input_queue) is True

    assert rig.frames == ["release", "HOME Y", "HOME Z", "HOME X"]
    assert not hardware.estop_active and hardware.pellet_ready
    assert hardware.move_x(1.0) is not None


def test_a_recovery_with_no_stop_still_homes(hardware, queue_, rig):
    _connect(hardware, queue_, rig)

    assert _recover(hardware)["state"] == "ready"

    assert rig.homes() == ["HOME Y", "HOME Z", "HOME X"]
    assert hardware.pellet_ready and not hardware.estop_active


def test_a_stop_between_two_recovery_attempts_is_not_lost(hardware, queue_, rig, monkeypatch):
    # No device exists there, so no frame can be written; the stop must count all the same.
    _connect(hardware, queue_, rig)
    press = _stop_once(hardware, rig)
    real = HardwareModel._connect_locked
    attempts = []

    def connect_locked(self, *args, **kwargs):
        attempts.append(self._can_device)
        if len(attempts) == 1:
            press()
            raise RuntimeError("the first attempt fails (test)")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(HardwareModel, "_connect_locked", connect_locked)
    state = _recover(hardware)

    assert attempts[0] is None, "the test did not press STOP without a device"
    assert rig.homes() == []
    assert state["error"].startswith("CAN recovery stopped")
    _assert_still_stopped(hardware)


def test_a_stop_the_dead_bus_did_not_take_is_written_by_the_recovery(hardware, queue_, rig):
    # The stage may still be moving: the recovery's new bus carries the stop, and no home.
    _connect(hardware, queue_, rig)
    rig.stops_fail = True
    assert hardware.estop(OPERATOR_STOP_REASON) is False
    rig.frames.clear()
    original = HardwareModel._disconnect_transport

    def disconnect(self, **kwargs):
        result = original(self, **kwargs)
        rig.stops_fail = False  # the old connection is gone; the bus works again
        return result

    hardware._disconnect_transport = disconnect.__get__(hardware)
    _recover(hardware)

    assert "STOP" in rig.frames and rig.homes() == []
    assert hardware.pellet_estop["event"]["sent"] is True
    _assert_still_stopped(hardware)


# -- a STOP during a connect or a recovery ------------------------------------------------

def _hook_before(owner, name):
    def install(monkeypatch, _rig, press):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            press()
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)
    return install


def _hook_after(owner, name):
    def install(monkeypatch, _rig, press):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            result = real(*args, **kwargs)
            press()
            return result

        monkeypatch.setattr(owner, name, call)
    return install


def _at_home(axis):
    return lambda _monkeypatch, rig, press: rig.on_home.update({axis: press})


def _at_detach(monkeypatch, _rig, press):
    real = HardwareModel._send_command

    def send(self, device, cmd, data=None, context=None):
        result = real(self, device, cmd, data, context)
        if cmd is SystemCommandKind.SERVO_DETACH and data is Motor.PELLET_COVER_SERVO:
            press()
        return result

    monkeypatch.setattr(HardwareModel, "_send_command", send)


def _in_a_configuration_write(monkeypatch, _rig, press):
    """The write is on the bus and not yet acknowledged as STOP is pressed."""
    real = EmulationInterface.set_motor_configuration
    pressed = []

    def write(interface, *args, **kwargs):
        if pressed:
            return real(interface, *args, **kwargs)
        pressed.append(threading.Timer(0.05, press))
        EmulationInterface.next_uuid()  # no ack
        pressed[0].start()
        return True

    monkeypatch.setattr(EmulationInterface, "set_motor_configuration", write)


_BEFORE_THE_HOME = {
    "configuration write in flight": _in_a_configuration_write,
    "no device yet": _hook_before(CanDevice, "__init__"),
    "transport not open": _hook_before(DeviceConnection, "request_connect"),
    "version request": _hook_after(HardwareModel, "_request_board_capabilities"),
    "motor configuration write": _hook_after(DeviceConnection, "load_default_motor_config"),
    "move configuration write": _hook_after(DeviceConnection, "load_default_move_config"),
    "just before the home": _hook_before(HardwareModel, "_home_and_detach_pellet"),
}
_DURING_THE_HOME = {"home of Y": _at_home("Y"), "home of X": _at_home("X"), "servo detach": _at_detach}


@pytest.mark.parametrize("recovery", [False, True, "after a move"],
                         ids=["connect", "recovery", "recovery that may re-home"])
@pytest.mark.parametrize("where", [*_BEFORE_THE_HOME, *_DURING_THE_HOME])
def test_a_stop_during_a_connect_ends_it_and_is_never_cleared_by_it(
    hardware, queue_, rig, monkeypatch, where, recovery,
):
    if recovery:
        _connect(hardware, queue_, rig)
    if recovery == "after a move":
        if not rig.is_240 and where in _DURING_THE_HOME:
            pytest.skip("no automatic home on 2.3.1")
        _move(hardware, rig)
    press = _stop_once(hardware, rig)
    install = {**_BEFORE_THE_HOME, **_DURING_THE_HOME}[where]
    if where == "just before the home" and recovery == "after a move" and not rig.is_240:
        pytest.skip("no automatic home on 2.3.1")
    if where == "just before the home":
        real = HardwareModel._home_and_detach_pellet  # a staticmethod

        def home(send):
            press()
            return real(send)

        monkeypatch.setattr(HardwareModel, "_home_and_detach_pellet", staticmethod(home))
    else:
        install(monkeypatch, rig, press)

    if recovery == "after a move":
        assert _lose_connection(hardware, rig)["error"].startswith("CAN recovery stopped")
    elif recovery:
        assert _recover(hardware)["error"].startswith("CAN recovery stopped")
    else:
        with pytest.raises(PelletStageStoppedError, match="Refresh Hardware"):
            hardware.connect(queue_.input_queue)

    after = _after_press(rig)
    assert not [frame for frame in after if frame.startswith("HOME")], after
    if "release" in rig.frames:  # queued before the stop: it may not follow it
        assert "release" not in after
    assert not hardware.pellet_ready
    _assert_still_stopped(hardware)


def test_the_next_operator_connect_after_a_stopped_connect_homes_and_clears(hardware, queue_, rig):
    press = _stop_once(hardware, rig)
    rig.on_home["Z"] = press
    with pytest.raises(PelletStageStoppedError):
        hardware.connect(queue_.input_queue)
    hardware.disconnect()
    rig.frames.clear()

    assert hardware.connect(queue_.input_queue) is True

    assert rig.homes() == ["HOME Y", "HOME Z", "HOME X"]
    assert not hardware.estop_active and hardware.pellet_ready


# -- a connection lost during a move: the one stop an automatic recovery may home after ------

def _assert_not_homed(hardware, rig, state, kind="failure"):
    assert rig.homes() == [] and "release" not in rig.frames
    assert state["state"] == "failed" and state["error"].startswith("CAN recovery stopped")
    assert "Refresh Hardware" in state["error"]
    assert hardware.estop_active and hardware.pellet_estop["kind"] == kind
    assert hardware.pellet_axes_needing_home == ("X", "Y", "Z")
    assert hardware.move_x(1.0) is None and hardware.send_home() is None


@pytest.mark.parametrize("bus_dead", [False, True], ids=["stop written", "bus dead"])
@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
def test_the_setting_decides_whether_a_connection_lost_during_a_move_is_homed(
    hardware, queue_, rig, enabled, bus_dead, caplog,
):
    configuration = HardwareConfiguration()
    assert configuration.rehome_after_can_failure is True, "the default is to re-home"
    configuration.rehome_after_can_failure = enabled
    hardware.load_config(configuration)
    _connect(hardware, queue_, rig)
    events = []
    hardware.device_event += lambda direction, kind, data, *_: events.append((kind, data))
    _move(hardware, rig)

    state = _lose_connection(hardware, rig, bus_dead=bus_dead)

    frames = rig.frames
    if enabled and rig.is_240:
        assert state["state"] == "ready" and hardware.pellet_ready
        assert rig.homes() == ["HOME Y", "HOME Z", "HOME X"]
        # The stage is known to be stopped before it is homed, also when the old bus took no stop.
        assert "STOP" in frames[:frames.index("HOME Y")]
        if bus_dead:
            assert frames.index("<new connection>") < frames.index("STOP")
        assert not hardware.estop_active and hardware.pellet_axes_needing_home == ()
        assert [data["reason"] for kind, data in events if kind == "automatic_rehome"]
        assert any("homing the pellet stage by itself" in r.getMessage() for r in caplog.records)
        rig.moves_run = False
        assert hardware.move_x(1.0) is not None
    else:  # off, or 2.3.1, which stays stopped whatever the setting
        _assert_not_homed(hardware, rig, state)
        assert "STOP" in frames
        assert not [kind for kind, _data in events if kind == "automatic_rehome"]


@pytest.fixture
def board_240(monkeypatch):
    return _Rig(monkeypatch, 0x217)


@pytest.fixture
def moving(board_240, queue_):
    """A connected 2.4.0 board with an X move running, and the setting at its default (on)."""
    model = HardwareModel(queue_)
    try:
        _connect(model, queue_, board_240)
        _move(model, board_240)
        yield model
    finally:
        board_240.stops_fail = False
        model.disconnect()


@pytest.mark.parametrize("error", [
    CanTransportReadError("buffer overflow", category="overflow"),
    CanTransportReadError("malformed", category="malformed_frame"),
    CanTransportReadError("unknown", category="receive_error"),
    ValueError("a fault in the reader itself"),
], ids=["overflow", "malformed frame", "unclassified", "reader fault"])
def test_a_reader_failure_that_is_not_a_lost_connection_holds(moving, board_240, error):
    _assert_not_homed(moving, board_240, _lose_connection(moving, board_240, error))


def test_a_stalled_reader_or_writer_holds(moving, board_240):
    _assert_not_homed(moving, board_240, _recover(moving))


def test_a_command_loop_that_failed_during_the_move_holds(moving, board_240):
    board_240.writes_fail = True
    moving._can_device.default_command_ack_timeout_duration = 0.1
    generation = moving._can_recovery_generation
    moving._send_with_token(moving._device_conn, SystemCommandKind.MOVE_X, 6.0)
    board_240.moves_run = False
    moving._can_device.device_interface._messages.append(
        Acknowledge(uuid=moving._can_device.device_interface.uuid()))  # the first move ends
    _until(lambda: moving._can_recovery_generation != generation and moving._can_recovery_thread is None)

    assert "command loop failed" in moving.pellet_estop["reason"]
    _assert_not_homed(moving, board_240, moving._can_connection_state)


@pytest.mark.parametrize("stop_written", [True, False], ids=["stop written", "bus dead"])
@pytest.mark.parametrize("reason, kind", [
    (OPERATOR_STOP_REASON, "operator"),
    (_FAILURE, "failure"),
    ("axis Z WATCHDOG", "failure"),
    ("the board answered EBUSY to MOVE_X (an axis may still be moving)", "failure"),
    ("the CAN command loop failed during a move (RuntimeError)", "failure"),
])
def test_any_other_stop_before_the_connection_is_lost_holds(moving, board_240, reason, kind, stop_written):
    # With the bus dead the stage still counts as moving, so the lost connection makes its own stop on top.
    board_240.stops_fail = not stop_written
    assert moving.estop(reason) is stop_written

    state = _lose_connection(moving, board_240, bus_dead=not stop_written)

    _assert_not_homed(moving, board_240, state, kind)
    assert "STOP" in board_240.frames
    if kind == "operator":
        assert moving.pellet_estop["reason"] == OPERATOR_STOP_REASON
        assert OPERATOR_STOP_REASON in state["error"]


@pytest.mark.parametrize("where", ["failure reported", "before the old connection closes",
                                   "after the old connection closed", "between two attempts"])
def test_an_operator_stop_while_the_connection_is_lost_wins(moving, board_240, monkeypatch, where):
    press = _stop_once(moving, board_240)
    if where == "failure reported":
        _hook_before(HardwareModel, "_set_can_connection_state")(monkeypatch, board_240, press)
    elif where == "before the old connection closes":
        _hook_before(HardwareModel, "_disconnect_transport_locked")(monkeypatch, board_240, press)
    elif where == "after the old connection closed":
        _hook_after(HardwareModel, "_disconnect_transport_locked")(monkeypatch, board_240, press)
    else:
        real, attempts = HardwareModel._connect_locked, []

        def connect_locked(self, *args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                threading.Timer(0.1, press).start()  # the next attempt is 0.5 s away
                raise RuntimeError("the first attempt fails (test)")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(HardwareModel, "_connect_locked", connect_locked)

    state = _lose_connection(moving, board_240)

    _assert_not_homed(moving, board_240, state, "operator")
    assert moving.pellet_estop["reason"] == OPERATOR_STOP_REASON
    assert OPERATOR_STOP_REASON in state["error"], "the message hides the operator's STOP"
    _assert_still_stopped(moving)


def test_an_operator_stop_marked_but_not_yet_written_already_wins(moving, board_240, monkeypatch):
    # STOP marks the stop before it writes and records it: the recovery may run in between.
    marked = []

    def mark(*_args, **_kwargs):
        if not marked:
            marked.append(True)
            moving._note_stop(OPERATOR_STOP_REASON)

    _hook_before(HardwareModel, "connect")(monkeypatch, board_240, mark)

    state = _lose_connection(moving, board_240)

    assert marked and board_240.homes() == []
    assert OPERATOR_STOP_REASON in state["error"]


def test_a_lost_connection_does_not_take_over_an_earlier_teardown_stop(moving, board_240):
    teardown = hardware_model_module._TEARDOWN_STOP_REASON
    moving.estop(teardown)  # closed on purpose: no failure is being recovered from
    assert moving._connection_lost_record is None
    moving._can_recovery_failure = CanFailure(CanFailureKind.TRANSPORT, "lost", category="network_down")

    moving.estop(teardown)

    assert moving.estop_active and not moving._recovery_may_home()


def test_a_stop_after_the_automatic_home_is_a_stop_like_any_other(moving, board_240):
    assert _lose_connection(moving, board_240)["state"] == "ready"
    board_240.frames.clear()
    moving.estop(OPERATOR_STOP_REASON)

    _assert_not_homed(moving, board_240, _lose_connection(moving, board_240), "operator")


def test_an_automatic_home_that_loses_the_connection_again_is_not_repeated(moving, board_240):
    # One automatic home per recovery: a connection that keeps failing must not keep moving the stage.
    real = EmulationInterface.stepper_home

    def home(interface, motor):
        if motor is Motor.PELLET_Z_MOTOR:
            board_240.frames.append("HOME Z")
            EmulationInterface.next_uuid()  # still homing as the connection goes
            board_240.read_error = _network_down()
            return True
        return real(interface, motor)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EmulationInterface, "stepper_home", home)
        state = _lose_connection(moving, board_240)

    assert board_240.homes() == ["HOME Y", "HOME Z"]
    assert state["state"] == "failed" and moving.estop_active
    assert moving.move_x(1.0) is None


def test_the_stop_of_an_operators_disconnect_is_not_one_of_a_lost_connection(moving, board_240, queue_):
    # Closed on purpose during a move, then a connection that fails: nobody saw the stage since.
    moving.disconnect()
    assert moving.estop_active
    board_240.frames.clear()
    board_240.moves_run = False
    real, failed = HardwareModel._request_board_capabilities, []

    def capabilities(device):
        if not failed:
            failed.append(True)
            board_240.read_error = _network_down()
            _until(lambda: moving._can_recovery_failure is not None)
            raise RuntimeError("the connection was lost during the connect (test)")
        return real(moving, device)

    moving._request_board_capabilities = capabilities
    with pytest.raises(RuntimeError, match="during the connect"):
        moving.connect(queue_.input_queue)
    _until(lambda: moving._can_recovery_thread is None)

    _assert_not_homed(moving, board_240, moving._can_connection_state)


# -- the operator's own action -------------------------------------------------------------

@pytest.mark.parametrize("connected", [True, False], ids=["connected", "disconnected"])
def test_a_stop_after_the_operators_action_began_is_not_cleared_by_its_connect(
    hardware, queue_, rig, connected,
):
    # Refresh Hardware scans cameras and cards for seconds before it reconnects the board.
    if connected:
        _connect(hardware, queue_, rig)
    with hardware.operator_start():
        hardware.estop(OPERATOR_STOP_REASON)
        hardware.disconnect()
        rig.frames.clear()
        with pytest.raises(PelletStageStoppedError):
            hardware.connect(queue_.input_queue)

    assert rig.homes() == []
    _assert_still_stopped(hardware)


def test_an_operators_action_after_the_stop_clears_it(hardware, queue_, rig):
    _connect(hardware, queue_, rig)
    hardware.estop(OPERATOR_STOP_REASON)

    with hardware.operator_start():
        hardware.disconnect()
        assert hardware.connect(queue_.input_queue) is True

    assert not hardware.estop_active


def test_the_stop_of_the_connects_own_teardown_does_not_block_it(hardware, queue_, rig):
    # A connect over a moving stage (a calibration capture) stops it, then homes, as before.
    _connect(hardware, queue_, rig)
    with hardware.operator_start():
        hardware._can_device._motion_tokens.add("a move in flight")
        hardware._can_device._stopped_since_motion = False

        assert hardware.connect(queue_.input_queue) is True

    assert rig.frames[0] == "STOP" and rig.homes() == ["HOME Y", "HOME Z", "HOME X"]
    assert not hardware.estop_active


# -- the operator's home, and the session-end home -----------------------------------------

def test_the_operators_home_clears_the_stop(hardware, queue_, rig):
    _connect(hardware, queue_, rig)
    hardware.estop(OPERATOR_STOP_REASON)

    token = hardware.home_after_estop()
    hardware.wait_pending_command_acked(token)
    _until(lambda: not hardware.estop_active)

    assert rig.frames == ["STOP", "release", "HOME Y", "HOME Z", "HOME X"]
    assert hardware.move_x(1.0) is not None


def test_a_stop_during_the_operators_home_is_not_cleared_by_it(hardware, queue_, rig):
    _connect(hardware, queue_, rig)
    hardware.estop(OPERATOR_STOP_REASON)
    rig.on_home["Z"] = _stop_once(hardware, rig)

    token = hardware.home_after_estop()
    with pytest.raises(RuntimeError, match="stopped"):
        hardware.wait_pending_command_acked(token)

    assert "HOME X" not in rig.frames
    _assert_still_stopped(hardware)


def test_a_stop_while_the_home_ack_clears_the_previous_one_stays(hardware, queue_, rig):
    # The last instant: the acknowledged home has cleared needs-home, and STOP is pressed.
    _connect(hardware, queue_, rig)
    hardware.estop(OPERATOR_STOP_REASON)
    press = _stop_once(hardware, rig)

    def changed(name, value, _previous):
        if name == HardwareModel.PELLET_NEEDS_HOME_PROPERTY and not value:
            press()

    hardware.property_changed += changed
    hardware.wait_pending_command_acked(hardware.home_after_estop())
    _until(lambda: "<STOP pressed>" in rig.frames)
    time.sleep(0.1)

    _assert_still_stopped(hardware)


def test_the_session_end_home_does_not_release_an_operator_stop_made_as_it_starts(
    hardware, queue_, rig, monkeypatch,
):
    _connect(hardware, queue_, rig)
    hardware.estop(_FAILURE)  # a failure stop: the session-end home may clear this one
    press = _stop_once(hardware, rig)
    real = HardwareModel.home_after_estop

    def home(self, *args, **kwargs):
        press()
        return real(self, *args, **kwargs)

    monkeypatch.setattr(HardwareModel, "home_after_estop", home)
    with pytest.raises(RuntimeError):
        hardware.send_home_and_wait(timeout=3.0, release_estop=True)

    assert _after_press(rig) == ["STOP"]
    _assert_still_stopped(hardware)


def test_the_session_end_home_still_clears_a_failure_stop(hardware, queue_, rig):
    _connect(hardware, queue_, rig)
    hardware.estop(_FAILURE)

    hardware.send_home_and_wait(timeout=3.0, release_estop=True)
    _until(lambda: not hardware.estop_active)

    assert rig.frames == ["STOP", "release", "HOME Y", "HOME Z", "HOME X"]


# -- the model's own check ------------------------------------------------------------------

def test_a_move_whose_sender_waited_for_the_lock_is_refused_once_stopped(hardware, queue_, rig):
    # The audit's section G: the sender had passed the stop check and then took the lock.
    _connect(hardware, queue_, rig)
    hardware._last_motor_coordinates = hardware._last_motor_coordinates.replace(x=0.0)
    waiting, go_on = threading.Event(), threading.Event()
    real = hardware._lock

    class _PausedLock:
        def __enter__(self):
            if threading.current_thread().name == "sender" and not waiting.is_set():
                waiting.set()
                assert go_on.wait(5)
            return real.__enter__()

        def __exit__(self, *args):
            return real.__exit__(*args)

    hardware._lock = _PausedLock()
    tokens = []
    sender = threading.Thread(target=lambda: tokens.append(hardware.move_x(1.0)), name="sender")
    sender.start()
    assert waiting.wait(5)
    hardware.estop(OPERATOR_STOP_REASON)
    go_on.set()
    sender.join(5)

    assert tokens == [None]
    time.sleep(0.1)
    assert rig.frames == ["STOP"]


# -- the configuration reload ----------------------------------------------------------------

@pytest.mark.parametrize("where", ["writes", "home"])
def test_a_stop_during_a_configuration_reload_holds_until_the_operators_home(
    hardware, queue_, rig, monkeypatch, where,
):
    _connect(hardware, queue_, rig)
    monkeypatch.setattr(hardware_model_module, "_motion_config_fingerprint", lambda: ("edited", None))
    press = _stop_once(hardware, rig)
    if where == "home":
        rig.on_home["Y"] = press
    else:
        _hook_after(DeviceConnection, "load_default_motor_config")(monkeypatch, rig, press)

    assert hardware.reload_motion_configuration() is False

    assert not [frame for frame in _after_press(rig) if frame.startswith("HOME")]
    _assert_still_stopped(hardware)
    # Still connected: Hardware Control's Home is the way on, and it works.
    hardware.wait_pending_command_acked(hardware.home_after_estop())
    _until(lambda: not hardware.estop_active)


def test_a_stop_that_cuts_the_reloads_writes_short_needs_a_reconnect(hardware, queue_, rig, monkeypatch):
    # The board holds part of the new configuration: no home may run under it.
    _connect(hardware, queue_, rig)
    monkeypatch.setattr(hardware_model_module, "_motion_config_fingerprint", lambda: ("edited", None))
    _in_a_configuration_write(monkeypatch, rig, _stop_once(hardware, rig))

    with pytest.raises(PelletStageStoppedError, match="Refresh Hardware"):
        hardware.reload_motion_configuration()

    assert not hardware.pellet_ready and rig.homes() == []
    assert hardware.home_after_estop() is None
    _assert_still_stopped(hardware)


# -- the 30 s limit on a pending command (audit B1-05) -----------------------------------------

@pytest.mark.parametrize("send, longest_s", [
    (lambda hm: hm.send_pellet(pre_reveal_stimulus=(60_000, 1000, 3)), 60.0),
    (lambda hm: hm.send_pellet(embedded_tone=(5000, 40_000)), 40.0),
    (lambda hm: hm.play_tone(5000, 40.0), 40.0),
    (lambda hm: hm.delay(40.0), 40.0),
], ids=["pre-reveal", "embedded-tone", "tone", "delay"])
def test_a_command_with_a_long_delay_is_not_given_up_while_it_runs(
    hardware, queue_, rig, monkeypatch, send, longest_s,
):
    _connect(hardware, queue_, rig)
    hardware._last_requested_set_coordinates = hardware._last_requested_set_coordinates.replace(x=1., y=1., z=1.)
    monkeypatch.setattr(hardware, "_send_command", lambda *args, **kwargs: True)  # stays pending
    token = send(hardware)
    started = hardware._pending_tokens[token][1]

    class _OnePass:
        def __init__(self):
            self.waits = iter((False, True))

        def wait(self, _timeout):
            return next(self.waits)

    for age, pending in ((longest_s + 25.0, True), (longest_s + 35.0, False)):
        monkeypatch.setattr(hardware_model_module, "get_perf_now", lambda age=age: started + age)
        with monkeypatch.context() as patched:
            patched.setattr(hardware, "_disconnect_event", _OnePass())
            hardware._check_timedout_commands_handler()
        assert (token in hardware._pending_tokens) is pending
