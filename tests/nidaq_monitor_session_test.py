"""The monitor's model half: what it streams, what it polls, what it drives.

Two of these pin behaviour that was measured on the rig rather than designed,
and both cost a working monitor until they were found.
"""

import threading
from types import SimpleNamespace

import pytest

from reachaq.app.model import nidaq_monitor_session as module
from reachaq.app.model.nidaq_monitor_session import NidaqMonitorSession


class _Stream:
    """Enough of NidaqSignalMonitorModel to watch what the session asks it."""

    IS_RUNNING = "is_running"
    ERROR_MESSAGE = "error_message"

    def __init__(self, starts=True):
        self.is_running = False
        self.is_starting = False
        self.error_message = ""
        self.sample_ring = object()
        self.loaded = None
        self.timing = None
        self.hardware_enabled = None
        self._starts = starts
        self.property_changed = _Event()

    def load_configuration(self, configuration):
        self.loaded = configuration

    def configure_timing(self, configuration, **kwargs):
        self.timing = (configuration, kwargs)

    def set_hardware_enabled(self, enabled, **_kwargs):
        self.hardware_enabled = enabled

    def start(self):
        self.is_running = self._starts
        return self._starts

    def stop(self):
        self.is_running = False

    def close(self):
        pass


class _Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def __isub__(self, handler):
        if handler in self.handlers:
            self.handlers.remove(handler)
        return self

    def __call__(self, *args):
        for handler in list(self.handlers):
            handler(*args)


def _device(name="PXI1Slot5", analog=("ai0", "ai1"), digital_rate=1_000_000.0):
    digital = tuple(f"{name}/{port}/line{n}"
                    for port in ("port0", "port1") for n in range(2))
    return SimpleNamespace(
        name=name, analog_inputs=tuple(f"{name}/{c}" for c in analog),
        analog_outputs=(), digital_inputs=digital, digital_outputs=(),
        counter_inputs=(), counter_outputs=(), terminals=(),
        digital_input_max_rate=digital_rate)


def _configuration():
    return SimpleNamespace(
        nidaq_ports=SimpleNamespace(
            device_identities=(SimpleNamespace(
                logical_name="PXI1Slot5", runtime_name="PXI1Slot5",
                breakout="BNC-2090A"),),
            timing=SimpleNamespace(sync_mode="auto"),
            tone1=None, tone2=None, tone3_r=None, tone3_l=None,
            cam_frames=None, barcode=None),
        nidaq_stream=SimpleNamespace(channels=(), analog_terminal_config="rse"),
        laser=SimpleNamespace(channels=(SimpleNamespace(
            channel_id=SimpleNamespace(value=1), analog_output="PXI1Slot4/ao0",
            diode_input=None, shutter_output=None, trigger_route_source=None,
            minimum_command_volts=0.2),)),
    )


class _App:
    def __init__(self, configuration=None, hardware=None, laser=None):
        self.loaded_configuration = configuration or _configuration()
        self.hardware = hardware
        self.laser = laser


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(module, "NidaqSignalMonitorModel", _Stream)
    monkeypatch.setattr(module, "discover_nidaq_devices",
                        lambda: ((_device(),), None))
    return NidaqMonitorSession(_App())


def test_a_refresh_surveys_the_cards_and_locates_every_line(session):
    assert session.refresh()

    assert session.survey.devices == ("PXI1Slot5",)
    by_terminal = {line.terminal: line for line in session.survey.lines}
    assert by_terminal["ai0"].label == 'BNC-2090A "AI 0" (BNC)'
    assert "4 lines across 1 card(s)" not in session.status_message
    assert "streamed" in session.status_message


def test_discovery_failing_is_reported_rather_than_raised(monkeypatch):
    monkeypatch.setattr(module, "NidaqSignalMonitorModel", _Stream)
    monkeypatch.setattr(module, "discover_nidaq_devices",
                        lambda: ((), "the driver is not installed"))
    session = NidaqMonitorSession(_App())

    assert not session.refresh()
    assert "the driver is not installed" in session.error_message
    assert session.survey.lines == ()


def test_starting_streams_the_clocked_half_at_the_configured_referencing(session):
    session.refresh()

    assert session.start(sample_rate_hz=1234.0)

    loaded = session.stream.loaded
    assert {c.physical_channel for c in loaded.channels} == {
        "PXI1Slot5/ai0", "PXI1Slot5/ai1",
        "PXI1Slot5/port0/line0", "PXI1Slot5/port0/line1"}
    assert loaded.sample_rate_hz == 1234.0
    # Letting DAQmx choose would read half a 6221's range against pins it is
    # also reading directly, so the configured mode is carried over.
    assert loaded.analog_terminal_config == "rse"


def test_the_stream_is_input_only_and_declares_no_output_devices(session):
    """Naming the laser outputs would pull an output board into the graph."""
    session.refresh()
    session.start()

    _configuration_argument, kwargs = session.stream.timing
    assert "hardware_timed_output_devices" not in kwargs
    assert "hardware_timed_output_channels" not in kwargs
    assert kwargs["device_identities"]


def test_static_tasks_are_closed_before_the_stream_process_is_spawned(session):
    """Measured: with DI tasks open here, spawning the worker fails at EFAULT.

    The failure names the Python executable and says "Bad address", which
    points nowhere near the cause, so this is pinned rather than left to be
    rediscovered.
    """
    session.refresh()
    closed = []
    session._static_tasks = {("PXI1Slot5", "port1"): SimpleNamespace(
        close=lambda: closed.append("port1"))}

    session.start()

    assert closed == ["port1"]
    assert session._static_tasks == {}


def test_the_stream_reaching_running_is_forwarded(session):
    """It happens on the model's reader thread, after start() has returned."""
    session.refresh()
    seen = []
    session.property_changed += (
        lambda name, new, old: seen.append((name, new)))

    session.stream.property_changed(_Stream.IS_RUNNING, True, False)

    assert (NidaqMonitorSession.IS_RUNNING, True) in seen


def test_a_laser_hold_returns_the_channel_to_its_configured_rest(session):
    """Its own minimum, not zero: zero would leave a channel driven."""
    commands = []
    session._app_model.laser = SimpleNamespace(
        set_command_voltage=lambda channel, volts: commands.append(volts),
        set_shutter_open=lambda channel, state: None)

    assert session.hold_laser_command(1, 1.5, 0.05)

    assert commands == [1.5, 0.2]


def test_a_laser_hold_still_returns_to_rest_when_the_hold_fails(session):
    commands = []

    def set_voltage(channel, volts):
        commands.append(volts)
        if len(commands) == 1:
            raise RuntimeError("the output is not armed")

    session._app_model.laser = SimpleNamespace(
        set_command_voltage=set_voltage,
        set_shutter_open=lambda channel, state: None)

    assert not session.hold_laser_command(1, 1.5, 0.05)
    assert commands == [1.5, 0.2]
    assert "not armed" in session.error_message


def test_a_laser_hold_closes_its_shutter_when_the_restore_fails(session):
    # The restore and the shutter close shared one try: a refused restore
    # left the shutter open on the held level, and the hold said it had
    # driven the laser.
    shutter = []

    def set_voltage(channel, volts):
        if volts == 0.2:
            raise RuntimeError("-50103 the output is reserved")

    session._app_model.laser = SimpleNamespace(
        set_command_voltage=set_voltage,
        set_shutter_open=lambda channel, state: shutter.append(state),
        close_all_shutters=lambda: shutter.append("all"))

    assert not session.hold_laser_command(1, 1.5, 0.05, open_shutter=True)

    assert shutter[0] is True and False in shutter
    assert "did not return to rest" in session.error_message


def test_a_laser_hold_falls_back_to_closing_every_shutter(session):
    shutter = []

    def set_shutter(channel, state):
        if state is False:
            raise RuntimeError("shutter line refused")
        shutter.append(state)

    session._app_model.laser = SimpleNamespace(
        set_command_voltage=lambda channel, volts: None,
        set_shutter_open=set_shutter,
        close_all_shutters=lambda: shutter.append("all"))

    assert not session.hold_laser_command(1, 1.5, 0.05, open_shutter=True)

    assert shutter == [True, "all"]
    assert "shutter" in session.error_message


def test_a_board_line_is_pulsed_through_the_existing_command_path(session):
    pulses = []

    def pulse_stim(duration_us, line):
        pulses.append((duration_us, line))
        return "token"  # what _send_with_token returns when it is queued

    session._app_model.hardware = SimpleNamespace(pulse_stim=pulse_stim)

    assert session.pulse_board_line(3, 0.25)

    assert pulses == [(250_000, 3)]


def test_a_board_line_the_device_does_not_queue_is_not_reported_as_driven():
    """pulse_stim returns None when nothing was sent, which is not success."""
    session = NidaqMonitorSession(_App(hardware=SimpleNamespace(
        pulse_stim=lambda duration_us, line: None)))

    assert not session.pulse_board_line(3)
    assert "not queued" in session.error_message


def test_driving_something_that_is_not_connected_says_so(session):
    session._app_model.hardware = None

    assert not session.pulse_board_line(3)
    assert "pellet device" in session.error_message
    assert not session.play_tone(8000, 0.3)


def test_the_wiring_test_command_names_the_record_it_will_write(session):
    command = session.wiring_test_command(open_shutters=True,
                                          command_volts=2.0)

    assert "--open-shutters" in command
    assert "--command-volts" in command and "2" in command
    assert command[1:3] == ("-m", "reachaq.hardware.verify_nidaq_wiring")


def test_the_wiring_test_stops_the_stream_before_it_runs(session, monkeypatch):
    """Two clients reserving the same port is -89137 with no explanation."""
    session.refresh()
    session.start()
    assert session.is_running
    monkeypatch.setattr(module.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(
                            returncode=0, stdout="done", stderr=""))

    ok, output = session.run_wiring_test()

    assert ok and output == "done"
    assert not session.is_running


def test_a_wiring_test_that_never_finishes_is_reported(session, monkeypatch):
    def timeout(*_args, **_kwargs):
        raise module.subprocess.TimeoutExpired("verify", 1)

    monkeypatch.setattr(module.subprocess, "run", timeout)

    ok, message = session.run_wiring_test(timeout=1.0)

    assert not ok and "did not finish" in message


class _PausingApp(_App):
    """An application that records being asked to give up its stream."""

    def __init__(self):
        super().__init__()
        self.holds = []

    def pause_nidaq_stream(self, holder, reason):
        self.holds.append(("pause", holder, reason))

    def resume_nidaq_stream(self, holder):
        self.holds.append(("resume", holder))


def test_the_application_stream_is_paused_while_the_monitor_is_open(monkeypatch):
    # The application's own stream runs by itself now. Left running, it holds
    # the digital port and counter this monitor opens tasks on, and the two
    # fail each other at -89137.
    monkeypatch.setattr(module, "NidaqSignalMonitorModel", _Stream)
    monkeypatch.setattr(module, "discover_nidaq_devices",
                        lambda: ((_device(),), None))
    app = _PausingApp()

    session = NidaqMonitorSession(app)

    assert len(app.holds) == 1
    kind, holder, reason = app.holds[0]
    assert (kind, holder) == ("pause", session)
    assert "DAQ Monitor" in reason

    session.close()
    session.close()

    assert app.holds[1:] == [("resume", session)]


def test_a_session_that_fails_to_build_leaves_the_application_stream_alone(
    monkeypatch,
):
    # The pause used to come first, so a session that failed after it held
    # the application's stream stopped with nothing left to resume it.
    def broken_stream():
        raise RuntimeError("no shared memory for the survey ring")

    monkeypatch.setattr(module, "NidaqSignalMonitorModel", broken_stream)
    app = _PausingApp()

    with pytest.raises(RuntimeError, match="shared memory"):
        NidaqMonitorSession(app)

    assert app.holds == []


def test_the_application_stream_waits_for_a_wiring_test_that_outlives_the_window(
    monkeypatch,
):
    # Closing the monitor waits five seconds for the wiring test and then
    # closes the session. The verify tool can run for three minutes on the
    # same lines, so resuming the application's stream at close put two
    # clients on them.
    monkeypatch.setattr(module, "NidaqSignalMonitorModel", _Stream)
    monkeypatch.setattr(module, "discover_nidaq_devices",
                        lambda: ((_device(),), None))
    app = _PausingApp()
    session = NidaqMonitorSession(app)
    running, finish = threading.Event(), threading.Event()

    def slow_verify(*_args, **_kwargs):
        running.set()
        finish.wait(5.0)
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr(module.subprocess, "run", slow_verify)
    wiring = threading.Thread(target=session.run_wiring_test, daemon=True)
    wiring.start()
    assert running.wait(5.0)

    session.close()
    assert [hold[0] for hold in app.holds] == ["pause"]

    finish.set()
    wiring.join(5.0)
    assert app.holds[1:] == [("resume", session)]



def test_a_poll_while_the_stream_starts_opens_nothing(session, monkeypatch):
    # B3-15: the window's timer reopened the static counters between start()'s close
    # and the worker's claim, so the stream could fail with -50103.
    session.refresh()
    session._stream.is_starting = True
    session._static_levels = {"held": 1}
    monkeypatch.setattr(session, "_load_nidaqmx",
                        lambda: pytest.fail("a poll while starting opened a task"))

    assert session.poll_static_levels() == {"held": 1}


def test_the_wiring_test_stops_a_stream_that_is_still_starting(session, monkeypatch):
    # B3-16: only a running stream was stopped, so a starting one held the lines.
    stops = []
    session._stream.is_starting = True
    monkeypatch.setattr(session._stream, "stop", lambda: stops.append(True))
    monkeypatch.setattr(module.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout="done", stderr=""))

    ok, _output = session.run_wiring_test()

    assert ok and stops == [True]


def test_a_tone_that_raises_is_reported_not_raised():
    # B3-17: the tone's error escaped to the window.
    def play_tone(_frequency, _duration):
        raise RuntimeError("the board refused it")

    session = NidaqMonitorSession(_App(hardware=SimpleNamespace(play_tone=play_tone)))

    assert not session.play_tone(8000, 0.3)
    assert "the board refused it" in session.error_message
