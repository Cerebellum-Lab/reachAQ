import logging
import math
from unittest import mock

import pytest

import reachaq.behavior.pellet.pellet_machine
from reachaq.behavior import SystemState, PelletDeviceProtocol, BehaviorAlgorithm, \
    SystemMachine
from reachaq.behavior.pellet import PelletState
from reachaq.behavior.pellet.pellet_machine import PelletDeviceCommandFailed

from top_fixtures import MockSystemMachine, mock_system, get_current_simulate_perf_now, increase_simulate_perf_now


@pytest.mark.parametrize("cover_enabled", [False, True])
def test_cover_or_release_pellet_on_load_pellet(mock_system, machine, cover_enabled):
    pellet_m = machine.pellet
    algo = machine.algorithm

    algo.pellet_cover_enabled = cover_enabled
    pellet_m._covered_state = cover_enabled  # start already covered or released as desired

    # for start:
    pellet_m.state = PelletState.retract  # start from retract
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)

    assert machine.state == SystemState.ready
    assert not algo.is_in_session
    assert algo.pellet_recently_seen
    # assert pellet_m.state == PelletState.monitoring

    # 1st pellet missing:
    mock_system.mock_pose_response(pellet_seen=False)
    assert algo.session_pellet_loaded_count == 0
    assert pellet_m.state == PelletState.retract  # still
    assert algo.pellet_recently_seen  # still
    # now:
    mock_system.increment_perf_now(algo.pellet_missing_time)
    assert not algo.pellet_recently_seen  # now not recently seen
    mock_system.mock_pose_response(pellet_seen=False)
    assert not algo.pellet_recently_seen  # still ofc
    assert algo.session_pellet_loaded_count == 0
    assert pellet_m.state == PelletState.loading
    mock_system.mock_pose_response(pellet_seen=True)
    assert algo.pellet_recently_seen  # back !
    assert algo.session_pellet_loaded_count == 0
    mock_system.mock_pellet_ack()  # ack the load
    assert algo.session_pellet_loaded_count == 1  # here it is !
    mock_system.start_recording_session(set_recording_status=True)
    assert algo.session_pellet_loaded_count == 0  # back to 0 given new session/trial
    mock_system.mock_pose_response(pellet_seen=True)
    mock_system.mock_pellet_ack()  # ack the retract
    assert pellet_m.state == PelletState.sending
    mock_system.mock_pose_response(pellet_seen=True)
    mock_system.mock_pellet_ack()  # ack the sending
    assert pellet_m.state == PelletState.monitoring
    assert pellet_m.can_use_pellet_command()
    exp = [
        PelletState.retract,
        PelletState.loading,
    ]
    if cover_enabled:
        exp += [PelletState.covering, PelletState.retract]
    else:
        exp += [PelletState.retract, PelletState.releasing]
    exp += [PelletState.sending, PelletState.monitoring]
    assert mock_system.pellet_state_trans == exp
    mock_system.mock_pellet_ack()  # ack the send
    assert algo.can_cover_pellet() is (True if cover_enabled else False)
    assert algo.can_release_pellet() is (False if cover_enabled else True)
    mock_system.mock_pose_response(pellet_seen=True)
    assert algo.session_pellet_loaded_count == 0
    mock_system.mock_pose_response(pellet_seen=True)
    assert algo.session_pellet_loaded_count == 0  # still ofc, no new load-pellet


@pytest.mark.parametrize("cover_enabled", [False, True])
def test_send_pellet_after_load_when_triangle_not_seen(mock_system, machine, cover_enabled):
    pellet_m = machine.pellet
    algo = machine.algorithm

    algo.pellet_cover_enabled = cover_enabled
    pellet_m._covered_state = cover_enabled  # fake start already covered or released as desired

    # for start:
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)

    assert machine.state == SystemState.ready
    assert not algo.is_in_session
    assert algo.pellet_recently_seen
    # A missing pellet should trigger a load/cover cycle while no session is recording.
    mock_system.mock_pose_response(pellet_seen=False, triangle_seen=True)
    mock_system.mock_pellet_ack(until_none=True)
    assert algo.session_pellet_loaded_count == 0
    assert pellet_m.state == PelletState.retract  # still
    assert algo.pellet_recently_seen  # still
    assert algo.triangle_recently_seen

    mock_system.increment_perf_now(algo.pellet_missing_time / 2)
    mock_system.mock_pose_response(pellet_seen=False, triangle_seen=True)
    assert algo.pellet_recently_seen  # still
    assert pellet_m.state == PelletState.retract  # still

    mock_system.increment_perf_now(algo.pellet_missing_time / 2 + 1e-3)
    mock_system.mock_pose_response(pellet_seen=False, triangle_seen=False)
    assert pellet_m.state == PelletState.loading  # Now
    assert not algo.pellet_recently_seen  # now not recently seen
    assert algo.triangle_recently_seen  # but triangle yes
    mock_system.increment_perf_now(algo.pellet_missing_time)
    assert not algo.triangle_recently_seen  # and triangle snot anymore seen as well
    assert pellet_m.state == PelletState.loading  # still
    assert pellet_m._api_status_token is not None  # must be acked
    mock_system.mock_pose_response(pellet_seen=True, triangle_seen=True)
    mock_system.mock_pellet_ack(until_none=True)  # ack the cover
    # assert not algo.triangle_recently_seen  # still ofc
    assert algo.session_pellet_loaded_count == 1
    expected = [
        PelletState.retract,
        PelletState.loading,
    ]
    if cover_enabled:
        expected += [PelletState.covering, PelletState.retract]
    else:
        expected += [PelletState.retract, PelletState.releasing, PelletState.retract]
    assert mock_system.pellet_state_trans == expected
    #
    mock_system.mock_pose_response(pellet_seen=True, triangle_seen=False)
    assert algo.session_pellet_loaded_count == 1
    assert pellet_m.state == PelletState.retract


def test_uncover_when_record_aged_enough_with_no_pellet_hand_uncover_distance(mock_system, machine):
    pellet_m = machine.pellet
    algo = machine.algorithm
    algo.pellet_cover_enabled = True
    uncov_cfg = algo.active_config.pellet_uncover
    # algo.pellet_hand_uncover_distance = None
    uncov_cfg.min_y_dcs = -math.inf
    uncov_cfg.trigger_delay = 0
    pellet_m._covered_state = True  # fake already covered to simplify test
    #
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)
    assert pellet_m.state == PelletState.monitoring
    assert not algo.is_in_session

    algo.start_session(reason="manual")
    assert algo.is_in_session
    assert mock_system.pellet_state_trans == []

    mock_system.make_recording_aged_enough()
    algo.project.first_pellet_delivery_offset = 0

    uncov_ctx = algo.uncover_context
    uncov_ctx.y_dcs_valid = True
    uncov_ctx.start_y_dcs_valid_perf_c = get_current_simulate_perf_now()
    increase_simulate_perf_now(algo.active_config.pellet_uncover.trigger_delay)
    algo.update_pellet_seen(True)  # must still be present before env changed
    pellet_m.environment_changed()

    assert pellet_m.state == PelletState.monitoring
    # now:
    assert mock_system.pellet_state_trans == [
        PelletState.releasing,
        PelletState.monitoring,
    ]
    assert pellet_m._api_status_token is not None, "we wait the release"
    assert pellet_m._api_status_token is pellet_m._token_release_pellet


def test_uncover_when_hands_near_pellet_after_recording_aged_enough(mock_system, machine):
    pellet_m = machine.pellet
    algo = machine.algorithm
    algo.pellet_cover_enabled = True
    uncov_cfg = algo.active_config.pellet_uncover
    uncov_cfg.min_y_dcs = 5
    uncov_cfg.trigger_delay = 2.5
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)
    pellet_m._covered_state = True  # fake already covered to simplify test
    algo.start_session(reason="manual")
    assert algo.is_in_session
    #
    mock_system.make_recording_aged_enough()
    pellet_m.environment_changed()
    assert pellet_m.state == PelletState.monitoring
    assert mock_system.pellet_state_trans == [], "contrary to test_uncover_when_record_aged_enough"
    #
    # now make pellet-hands-min distance trigger:
    algo.pellet_hands_min_distance = algo.pellet_uncover_y_dcs / 2
    algo.uncover_context.y_dcs_valid = True
    algo.uncover_context.start_y_dcs_valid_perf_c = get_current_simulate_perf_now()
    algo.update_pellet_seen(True)
    pellet_m.environment_changed()
    #
    assert mock_system.pellet_state_trans == []  # not yet
    #
    increase_simulate_perf_now(uncov_cfg.trigger_delay)
    algo.update_pellet_seen(True)
    pellet_m.environment_changed()
    # and :
    assert pellet_m.state == PelletState.monitoring
    assert mock_system.pellet_state_trans == [
        PelletState.releasing,
        PelletState.monitoring,
    ]
    assert pellet_m._api_status_token is not None, "we wait the release ack"
    assert pellet_m._api_status_token is pellet_m._token_release_pellet, "current token must the one of release pellet"


@pytest.mark.skipif(True, reason="Session limits and associated logic currently on hold")
def test_session_limit(mock_system, machine):
    # TODO: Session limits and associated logic currently on hold.
    pass


@pytest.mark.skipif(True, reason="Disabled until day limit is implemented via reach detection.")
def test_day_limit(machine, mock_system):
    # TODO
    pass


def _pellet_commands(device):
    """The pellet commands sent to the device, in order."""
    names = {"send_home", "load_pellet", "send_pellet", "send_retract", "cover_pellet", "release_pellet"}
    return [name for name, _args, _kwargs in device.mock_calls if name in names]


@pytest.mark.parametrize("trigger_count", [1, 3])
def test_the_periodic_home_never_comes_between_a_load_and_its_send(machine, mock_system, monkeypatch, trigger_count):
    """B2-03: it used to home the stage with the pellet on the spoon, between a LOAD and its SEND."""
    pellet_m = machine.pellet
    monkeypatch.setattr(reachaq.behavior.pellet.pellet_machine,
                        "DEFAULT_LOAD_RETRACT_COUNT_FORCE_HOME", trigger_count)
    pellet_m.state = PelletState.monitoring
    for _ in range(4):
        pellet_m.load_pellet(force=True)
        mock_system.mock_pellet_ack(until_none=True)
        pellet_m.send_pellet(force=True)
        mock_system.mock_pellet_ack(until_none=True)
        pellet_m.move_retract(force=True)
        mock_system.mock_pellet_ack(until_none=True)

    assert "send_home" not in _pellet_commands(pellet_m._pellet_device), \
        "the operator's loads, sends and retracts never home by themselves"


def _wants_an_automatic_load(machine, monkeypatch):
    monkeypatch.setattr(machine.algorithm, "can_load_pellet", lambda **kwargs: True)
    machine.pellet.state = PelletState.monitoring


@pytest.mark.parametrize("trigger_count", [0, 1, 3])
def test_the_periodic_home_goes_after_a_trial_before_the_next_automatic_load(
    machine, mock_system, monkeypatch, trigger_count, caplog,
):
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    monkeypatch.setattr(reachaq.behavior.pellet.pellet_machine,
                        "DEFAULT_LOAD_RETRACT_COUNT_FORCE_HOME", trigger_count)
    for _ in range(max(trigger_count, 1)):  # earlier cycles
        pellet_m.load_pellet(force=True)
        mock_system.mock_pellet_ack(until_none=True)
    device.reset_mock()
    device.send_home.return_value = "home-1"
    device.load_pellet.return_value = "load-1"
    _wants_an_automatic_load(machine, monkeypatch)
    caplog.set_level(logging.INFO)

    pellet_m.environment_changed(caller="pose")

    if trigger_count == 0:
        assert _pellet_commands(device) == ["load_pellet"], "0 turns the periodic home off"
        return
    assert _pellet_commands(device) == ["send_home", "load_pellet"]
    assert pellet_m._token_move_home == "home-1", "the home's token is tracked"
    assert pellet_m._api_status_token == "load-1"
    assert pellet_m.state == PelletState.loading
    assert "Periodic pellet home" in caplog.text
    pellet_m._pellet_device_ack_received("home-1")
    assert pellet_m._token_move_home is None
    assert pellet_m._api_status_token == "load-1", "the load is still awaited"


def test_the_periodic_home_waits_for_the_motion_readiness(machine, mock_system, monkeypatch):
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    monkeypatch.setattr(reachaq.behavior.pellet.pellet_machine, "DEFAULT_LOAD_RETRACT_COUNT_FORCE_HOME", 1)
    pellet_m.load_pellet(force=True)
    mock_system.mock_pellet_ack(until_none=True)
    device.reset_mock()
    ready = [False]  # an active stop
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    _wants_an_automatic_load(machine, monkeypatch)

    for _ in range(20):
        pellet_m.environment_changed(caller="pose")
    assert _pellet_commands(device) == []

    ready[0] = True  # homed
    pellet_m.environment_changed(caller="pose")
    assert _pellet_commands(device) == ["send_home", "load_pellet"]


def test_a_refused_periodic_home_sends_no_load(machine, mock_system, monkeypatch):
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    monkeypatch.setattr(reachaq.behavior.pellet.pellet_machine, "DEFAULT_LOAD_RETRACT_COUNT_FORCE_HOME", 1)
    pellet_m.load_pellet(force=True)
    mock_system.mock_pellet_ack(until_none=True)
    device.reset_mock()
    device.send_home.return_value = None  # the host refused it (a stop)
    _wants_an_automatic_load(machine, monkeypatch)

    pellet_m.environment_changed(caller="pose")

    assert _pellet_commands(device) == ["send_home"]
    assert pellet_m._api_status_token is None and pellet_m._token_move_home is None


def test_the_drift_and_pause_homes_are_off_by_default():
    from reachaq.core.configuration.behavior_configuration import BehaviorConfiguration

    config = BehaviorConfiguration()
    assert config.home_on_excessive_drift_distance.enabled is False
    assert config.pellet_delivery.home_on_pause_enabled is False


@pytest.mark.parametrize("enabled", [False, True])
def test_a_pause_homes_the_stage_only_when_enabled(machine, enabled):
    algo = machine.algorithm
    device = machine.pellet._pellet_device
    algo.pellet_delivery_config.home_on_pause_enabled = enabled

    algo.algo_paused = True

    assert device.send_home.call_count == (1 if enabled else 0)


def test_a_drift_home_waits_for_the_motion_readiness(machine):
    pellet_m = machine.pellet
    pellet_m.set_motion_readiness_callback(lambda: False)

    assert pellet_m.can_move_home() is False
    assert pellet_m.can_move_home(force=True) is True


def test_move_home(machine, mock_system):
    pellet_m = machine.pellet
    algo = machine.algorithm
    algo.update_pellet_seen(True)
    assert pellet_m.state == PelletState.monitoring
    pellet_m.move_home()
    assert pellet_m._api_status_token is not None
    assert pellet_m.state == PelletState.home
    mock_system.mock_pellet_ack()
    mock_system.start_recording_session(set_recording_status=True)
    assert algo.is_in_session
    mock_system.mock_pellet_ack()
    mock_system.mock_pose_response(pellet_seen=True)
    assert pellet_m.state == PelletState.sending
    mock_system.mock_pellet_ack()
    assert pellet_m.state == PelletState.monitoring
    assert mock_system.pellet_state_trans == [
        PelletState.home,
        PelletState.covering,
        PelletState.retract,
        PelletState.sending,
        PelletState.monitoring,
    ]
    assert pellet_m._api_status_token is None


def test_can_cover_pellet_in_monitoring(machine, mock_system):
    pellet_m = machine.pellet
    algo = machine.algorithm
    #
    algo.pellet_cover_enabled = False
    assert pellet_m.can_cover_pellet() is False
    #
    algo.pellet_cover_enabled = True
    assert pellet_m.can_cover_pellet() is True
    assert pellet_m._api_status_token is None
    assert pellet_m.covered_state is None  # unknown on start
    assert pellet_m.state == PelletState.monitoring
    #
    pellet_m.cover_pellet()
    assert pellet_m.covered_state is True
    assert pellet_m._api_status_token is not None
    assert mock_system.pellet_state_trans == [
        PelletState.covering,
    ]
    # ensure pellet-seen:
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)
    # otherwise there would be a load-pellet executed.
    mock_system.mock_pellet_ack(until_none=True)
    #
    assert mock_system.pellet_state_trans == [
        PelletState.covering,
        PelletState.retract,
    ], "should be now covered + retract given pellet seen"
    assert pellet_m._api_status_token is None


def test_release_pellet(machine, mock_system):
    pellet_m = machine.pellet
    algo = machine.algorithm
    #
    algo.pellet_cover_enabled = False
    assert algo.can_release_pellet() is True
    assert pellet_m.covered_state is None  # on start
    assert pellet_m.state == PelletState.monitoring
    #
    pellet_m.release_pellet()
    assert pellet_m.covered_state is False
    assert pellet_m._api_status_token is not None
    assert mock_system.pellet_state_trans == [PelletState.releasing]
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)
    mock_system.mock_pellet_ack()
    assert mock_system.pellet_state_trans == [
        PelletState.releasing, PelletState.retract,
    ]
    mock_system.mock_pellet_ack()
    assert pellet_m._api_status_token is None


@pytest.mark.parametrize("pellet_dev_method", [
    "send_pellet",
    "load_pellet",
    ("move_home", "send_home"),
    ("move_retract", "send_retract"),
    "cover_pellet",
    "release_pellet"
])
def test_on_device_command_failed_get_exception(machine, mock_system, pellet_dev_method):
    algo = machine.algorithm
    pellet_m = machine.pellet
    pellet_dev = pellet_m._pellet_device
    if isinstance(pellet_dev_method, str):
        action = getattr(pellet_m, pellet_dev_method)
        dev_meth = getattr(pellet_dev, pellet_dev_method)
    else:
        action = getattr(pellet_m, pellet_dev_method[0])
        dev_meth = getattr(pellet_dev, pellet_dev_method[1])
    pellet_m.state = PelletState.monitoring  # is normally accepted for all actions
    dev_meth.return_value = None
    algo.update_triangle_seen(True)  # need triangle seen for can_load_pellet
    machine.algorithm.pellet_cover_enabled = action != pellet_m.release_pellet  # need for release_pellet
    with pytest.raises(PelletDeviceCommandFailed):
        if action == pellet_m.send_pellet:
            kw = dict(force=True)
        else:
            kw = {}
        action(**kw)


@pytest.mark.parametrize("before_state", list(PelletState))
@pytest.mark.parametrize("cover_enabled", [False, True])
def test_manual_send_pellet(machine, mock_system, before_state, cover_enabled):
    algo = machine.algorithm
    algo.pellet_delivery_enabled = True  # otherwise cannot send_pellet
    algo.pellet_cover_enabled = cover_enabled
    pellet_m = machine.pellet
    # pellet_m._covered_state = cover_enabled
    #
    pellet_m.state = before_state
    mock_system.pellet_state_trans.clear()
    #
    pellet_m.send_pellet(force=True)
    assert pellet_m._api_status_token is not None
    assert pellet_m.state == PelletState.sending
    mock_system.mock_pellet_ack()
    assert pellet_m._api_status_token is None
    assert pellet_m.state == PelletState.monitoring
    cover_state = PelletState.covering if cover_enabled else PelletState.releasing
    assert mock_system.pellet_state_trans == [
        *((cover_state,) if before_state != cover_state else ()),
        PelletState.sending,
        PelletState.monitoring,
    ]


@pytest.mark.parametrize("before_state", list(PelletState))
def test_manual_send_pellet_when_delivery_not_enabled(machine, mock_system, before_state):
    algo = machine.algorithm
    algo.pellet_delivery_enabled = False
    pellet_m = machine.pellet
    assert mock_system.pellet_state_trans == []
    #
    pellet_m.state = before_state
    mock_system.pellet_state_trans.clear()

    assert mock_system.pellet_state_trans == []
    pellet_m.send_pellet()
    assert pellet_m._api_status_token is None
    assert pellet_m.state == before_state
    assert mock_system.pellet_state_trans == []


def test_protocol_send_guard_blocks_before_hardware_dispatch(machine):
    pellet_m = machine.pellet
    pellet_m.set_send_preparation_callbacks(
        guard=lambda: (_ for _ in ()).throw(RuntimeError("not prepared")),
    )

    with pytest.raises(RuntimeError, match="not prepared"):
        pellet_m.send_pellet(force=True)

    assert pellet_m._token_pellet_send is None


def test_protocol_readiness_can_defer_automatic_send(machine, monkeypatch):
    pellet_m = machine.pellet
    monkeypatch.setattr(machine.algorithm, "can_send_pellet", lambda: True)
    pellet_m.set_send_preparation_callbacks(readiness=lambda: False)

    assert pellet_m.can_send_pellet() is False
    assert pellet_m.can_send_pellet(force=True) is True


def test_prepared_keep_current_cover_policy_is_not_overridden(machine, mock_system):
    pellet_m = machine.pellet
    machine.algorithm.pellet_cover_enabled = True
    pellet_m._covered_state = False
    pellet_m.prepare_cover_policy("keep_current")
    mock_system.pellet_state_trans.clear()

    pellet_m.send_pellet(force=True)

    assert mock_system.pellet_state_trans == [PelletState.sending]


def test_prepared_embedded_tone_is_bound_to_send_command(machine):
    pellet_m = machine.pellet
    pellet_m.prepare_embedded_tone(6000, 125)

    pellet_m.send_pellet(force=True)

    pellet_m._pellet_device.send_pellet.assert_called_with(
        embedded_tone=(6000, 125),
        pre_reveal_stimulus=None,
    )
    assert pellet_m._prepared_embedded_tone is None


def test_prepared_pre_reveal_stimulus_is_bound_once(machine):
    pellet_m = machine.pellet
    pellet_m.prepare_pre_reveal_stimulus(200, 1000)

    pellet_m.send_pellet(force=True)

    # No line given still means board STIM3, and the SEND data now says so.
    pellet_m._pellet_device.send_pellet.assert_called_with(
        embedded_tone=None,
        pre_reveal_stimulus=(200, 1000, 3),
    )
    assert pellet_m._prepared_pre_reveal_stimulus is None


def test_prepared_pre_reveal_stimulus_carries_the_trial_lasers_board_line(machine):
    # christielab10 laser 2 is wired to board STIM2.
    pellet_m = machine.pellet
    pellet_m.prepare_pre_reveal_stimulus(200, 1000, stim_line=2)

    pellet_m.send_pellet(force=True)

    pellet_m._pellet_device.send_pellet.assert_called_with(
        embedded_tone=None,
        pre_reveal_stimulus=(200, 1000, 2),
    )


@pytest.mark.parametrize("stim_line", [0, 1, 4])
def test_pre_reveal_stimulus_refuses_a_line_that_cannot_carry_a_stimulus(
    machine, stim_line,
):
    pellet_m = machine.pellet

    with pytest.raises(
        ValueError,
        match=f"Board STIM{stim_line} cannot carry a stimulus pulse; "
              "use board STIM2 or STIM3",
    ):
        pellet_m.prepare_pre_reveal_stimulus(200, 1000, stim_line=stim_line)

    assert pellet_m._prepared_pre_reveal_stimulus is None
    assert pellet_m._prepared_cover_policy is None


def test_pre_reveal_pulse_refusal_names_the_line(machine):
    with pytest.raises(ValueError, match="STIM2 pulse duration must be within"):
        machine.pellet.prepare_pre_reveal_stimulus(200, 99, stim_line=2)


def _refusal(token, error=-5):
    from reachaq.core import Motor, SystemCommandKind
    from reachaq.device import CommandRefusal, RefusedCommandClass

    return CommandRefusal(
        token=token, error=error, command=SystemCommandKind.SEND_PELLET,
        step="{'predefined': 'send'}", command_class=RefusedCommandClass.FIXED_XYZ,
        motors=(Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR),
    )


def test_a_refused_send_does_not_fire_pellet_sent_or_clear_the_wrong_token(machine):
    pellet_m = machine.pellet
    pellet_m._covered_state = False
    pellet_m.send_pellet(force=True)
    token = pellet_m._token_pellet_send
    assert token is not None and pellet_m._api_status_token == token
    pellet_m._token_cover_pellet = "another-command"
    sent, released = [], []
    pellet_m.events.pellet_sent += lambda **kwargs: sent.append(kwargs)
    pellet_m.events.pellet_released += lambda **kwargs: released.append(kwargs)

    # Through the message handler, as the device delivers it.
    pellet_m._message_handler.command_refused(token, perf_c=None, refusal=_refusal(token))

    assert sent == [] and released == []
    assert pellet_m._token_pellet_send is None
    assert pellet_m._api_status_token is None
    assert pellet_m._token_cover_pellet == "another-command"
    assert pellet_m.covered_state is None, "steps after the refusal did not run"


def test_a_refusal_of_a_token_the_machine_did_not_send_changes_nothing(machine):
    pellet_m = machine.pellet
    pellet_m._covered_state = True
    pellet_m._api_status_token = pellet_m._token_move_retract = "retract"

    pellet_m._pellet_device_command_refused("someone-else", refusal=_refusal("someone-else"))

    assert pellet_m._api_status_token == "retract"
    assert pellet_m.covered_state is True


def test_a_refused_release_wakes_prepare_cover_policy_without_waiting_for_the_timeout(machine):
    import threading
    import time

    pellet_m = machine.pellet
    machine.algorithm.pellet_cover_enabled = True
    pellet_m._covered_state = True
    outcome = []
    token = "release-1"
    pellet_m._pellet_device.release_pellet.return_value = token

    def prepare():
        started = time.monotonic()
        try:
            pellet_m.prepare_cover_policy("reveal", timeout=10.0)
        except Exception as error:
            outcome.append((error, time.monotonic() - started))
        else:
            outcome.append((None, time.monotonic() - started))

    waiter = threading.Thread(target=prepare, daemon=True)
    waiter.start()
    deadline = time.monotonic() + 5
    while pellet_m._token_release_pellet is None and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pellet_m._token_release_pellet == token

    pellet_m._pellet_device_command_refused(token, refusal=_refusal(token, -1))
    waiter.join(5)

    ((error, waited),) = outcome
    assert isinstance(error, PelletDeviceCommandFailed)
    assert "refused" in str(error)
    assert waited < 5
    assert pellet_m._prepared_cover_policy is None


def test_a_refusal_is_logged_below_error_so_the_footer_keeps_the_operator_notice(machine, caplog):
    pellet_m = machine.pellet
    pellet_m._api_status_token = pellet_m._token_move_home = "home-1"

    with caplog.at_level(logging.DEBUG, logger="reachaq.behavior.pellet.pellet_machine"):
        pellet_m._pellet_device_command_refused("home-1", refusal=_refusal("home-1"))

    refused = [r for r in caplog.records if "refused" in r.getMessage()]
    assert refused, "the refusal is still logged"
    assert all(r.levelno < logging.ERROR for r in refused)


def test_an_automatic_load_asks_the_motion_readiness_and_a_forced_one_does_not(machine, monkeypatch):
    pellet_m = machine.pellet
    monkeypatch.setattr(machine.algorithm, "can_load_pellet", lambda **kwargs: True)
    ready, asked = [False], []
    pellet_m.set_motion_readiness_callback(lambda: asked.append(1) or ready[0])

    assert pellet_m.can_load_pellet() is False
    assert pellet_m.can_load_pellet(force=True) is True
    ready[0] = True
    assert pellet_m.can_load_pellet() is True
    assert len(asked) == 2, "asked for each automatic load, never for a forced one"


@pytest.mark.parametrize("forced", [False, True])
def test_only_a_refused_automatic_cover_holds_automatic_covers_until_motion_readiness(machine, forced):
    pellet_m = machine.pellet
    ready = [True]
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    pellet_m._covered_state = None
    pellet_m.cover_pellet(force=forced)
    token = pellet_m._token_cover_pellet
    assert token is not None
    ready[0] = False  # the refusal says an axis needs a home

    pellet_m._pellet_device_command_refused(token, refusal=_refusal(token, -1))

    assert pellet_m.can_cover_pellet() is False, "nothing automatic goes while motion is not ready"
    assert pellet_m.can_cover_pellet(force=True) is True, "a forced command is never held"
    ready[0] = True  # an acknowledged home
    assert pellet_m.can_cover_pellet() is True, "readiness came back: the hold ends"
    ready[0] = False
    assert pellet_m.can_cover_pellet() is False, "not ready again"
    ready[0] = True
    assert pellet_m.can_cover_pellet() is True, "the hold ended with the home"


@pytest.mark.parametrize("forced", [False, True])
def test_only_an_automatic_covers_refusal_holds_while_motion_stays_ready(machine, forced):
    """A refusal that did not take readiness away (travel, say) still holds an automatic cover."""
    pellet_m = machine.pellet
    pellet_m.set_motion_readiness_callback(lambda: True)
    pellet_m._covered_state = None
    pellet_m.cover_pellet(force=forced)
    token = pellet_m._token_cover_pellet

    pellet_m._pellet_device_command_refused(token, refusal=_refusal(token, -1))

    assert pellet_m.can_cover_pellet() is forced


def test_a_forced_command_sent_after_an_automatic_cover_does_not_relabel_the_covers_refusal(machine):
    """A refusal is judged by its own command: the cover was automatic, the release after it was not."""
    pellet_m = machine.pellet
    pellet_m._pellet_device.cover_pellet.return_value = "cover-1"
    pellet_m._pellet_device.release_pellet.return_value = "release-1"
    ready = [True]
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    pellet_m._covered_state = None
    pellet_m.cover_pellet()
    assert pellet_m._token_cover_pellet == "cover-1"
    pellet_m.release_pellet(force=True)  # a manual release, sent while the cover is pending
    assert pellet_m._token_release_pellet == "release-1"
    ready[0] = False  # the refusal says an axis needs a home

    pellet_m._pellet_device_command_refused("cover-1", refusal=_refusal("cover-1", -1))
    pellet_m._api_status_token = None  # the release's ack would free the machine; it is not under test

    assert pellet_m.can_cover_pellet() is False, "the automatic cover's refusal holds, whatever went after it"
    assert pellet_m.can_cover_pellet(force=True) is True
    ready[0] = True  # an acknowledged home
    assert pellet_m.can_cover_pellet() is True


def test_a_refused_automatic_load_holds_neither_covers_nor_releases(machine, monkeypatch):
    """Only a refused cover or release holds, not any refused automatic command."""
    pellet_m = machine.pellet
    monkeypatch.setattr(machine.algorithm, "can_load_pellet", lambda **kwargs: True)
    monkeypatch.setattr(machine.algorithm, "can_release_pellet", lambda **kwargs: True)
    pellet_m._pellet_device.load_pellet.return_value = "load-1"
    ready = [True]
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    pellet_m.load_pellet()
    token = pellet_m._token_pellet_load
    assert token == "load-1"
    ready[0] = False  # the refusal says an axis needs a home

    pellet_m._pellet_device_command_refused(token, refusal=_refusal(token, -1))
    ready[0] = True  # homed; a hold would still stand, as readiness was never seen gone

    assert pellet_m.can_cover_pellet() is True
    assert pellet_m.can_release_pellet() is True


def test_a_refused_automatic_release_holds_automatic_covers_as_well(machine, monkeypatch):
    pellet_m = machine.pellet
    monkeypatch.setattr(machine.algorithm, "can_cover_pellet", lambda: True)
    monkeypatch.setattr(machine.algorithm, "can_release_pellet", lambda **kwargs: True)
    pellet_m._pellet_device.release_pellet.return_value = "release-1"
    ready = [True]
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    pellet_m._covered_state = None
    pellet_m.release_pellet()
    token = pellet_m._token_release_pellet
    assert token == "release-1"
    ready[0] = False  # the refusal says an axis needs a home

    pellet_m._pellet_device_command_refused(token, refusal=_refusal(token, -1))

    assert pellet_m.can_cover_pellet() is False, "the hold covers both kinds"
    assert pellet_m.can_release_pellet() is False
    ready[0] = True  # an acknowledged home
    assert pellet_m.can_cover_pellet() is True
    assert pellet_m.can_release_pellet() is True


@pytest.mark.parametrize("policy, command", [("cover", "cover_pellet"), ("reveal", "release_pellet")])
def test_a_protocol_cover_policy_is_sent_while_a_refused_cover_holds(machine, monkeypatch, policy, command):
    """The protocol's cover or release is forced, so no standing hold may stop it."""
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    # Let the algorithm permit an automatic release, so only the hold can stop one.
    monkeypatch.setattr(machine.algorithm, "can_release_pellet", lambda **kwargs: True)
    device.cover_pellet.return_value = "cover-1"
    device.release_pellet.return_value = "release-1"
    ready = [True]
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    pellet_m._covered_state = None
    pellet_m.cover_pellet()
    assert pellet_m._token_cover_pellet == "cover-1"
    ready[0] = False  # the refusal says an axis needs a home
    pellet_m._pellet_device_command_refused("cover-1", refusal=_refusal("cover-1", -1))
    assert pellet_m.can_cover_pellet() is False, "an automatic cover is held"
    assert pellet_m.can_release_pellet() is False, "and so is an automatic release"
    device.cover_pellet.reset_mock()
    device.release_pellet.reset_mock()

    # Sent, and then waited for: no ack comes here.
    with pytest.raises(TimeoutError, match=f"Timed out waiting for protocol cover policy {policy}"):
        pellet_m.prepare_cover_policy(policy, timeout=0.05)

    getattr(device, command).assert_called_once()


def _stopped(token, command, command_class):
    from reachaq.core import Motor
    from reachaq.device import CommandRefusal

    return CommandRefusal(
        token=token, error=-1, command=command, step=str(command), command_class=command_class,
        motors=(Motor.PELLET_X_MOTOR, Motor.PELLET_Y_MOTOR, Motor.PELLET_Z_MOTOR),
        estop_reason="SEND_TO_FIXED_XYZ was not acknowledged within 3 s",
    )


@pytest.mark.parametrize("attr, command, command_class", [
    ("_token_pellet_send", "SEND_PELLET", "FIXED_XYZ"),
    ("_token_pellet_load", "LOAD_PELLET", "STEPPER_MOVE"),
    ("_token_move_retract", "SEND_RETRACT", "STEPPER_MOVE"),
    ("_token_move_home", "SEND_HOME", "STEPPER_HOME"),
    ("_token_cover_pellet", "COVER_PELLET", "SERVO_MOVE"),
    ("_token_release_pellet", "RELEASE_PELLET", "SERVO_MOVE"),
])
def test_a_command_an_estop_stopped_clears_its_token_and_the_machine_is_free_again(
    machine, attr, command, command_class,
):
    from reachaq.core import SystemCommandKind
    from reachaq.device import RefusedCommandClass

    pellet_m = machine.pellet
    token = f"stopped-{attr}"
    setattr(pellet_m, attr, token)
    pellet_m._api_status_token = token
    if attr in ("_token_cover_pellet", "_token_release_pellet"):
        pellet_m._servo_token_forced[attr] = True
    assert not pellet_m.can_use_pellet_command()

    # Through the message handler, as CanDevice delivers an ESTOP's end of a command.
    pellet_m._message_handler.command_refused(token, perf_c=None, refusal=_stopped(
        token, getattr(SystemCommandKind, command), getattr(RefusedCommandClass, command_class)))

    assert getattr(pellet_m, attr) is None
    assert pellet_m._api_status_token is None
    assert pellet_m.can_use_pellet_command(), "the machine must not wedge after a stop"
    assert attr not in pellet_m._servo_token_forced


# -- B2-01: a command the hardware lost ends the machine's command --------------------------

@pytest.mark.parametrize("outcome", ["failed", "unknown", "timed_out", "cancelled", None])
def test_a_command_the_hardware_lost_ends_the_machines_command(machine, caplog, outcome):
    """B2-01: a lost LOAD kept its token, so no automatic cycle ran again after Refresh Hardware."""
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    device.load_pellet.return_value = "load-1"
    outcomes = {"load-1": "pending"}
    device.command_outcome.side_effect = lambda token: outcomes.get(token, "pending")
    pellet_m.load_pellet(force=True)
    pellet_m.environment_changed(caller="pose")
    assert pellet_m._api_status_token == "load-1", "still running"

    device.load_pellet.return_value = "load-2"  # any next load is still running
    outcomes["load-1"] = outcome  # None: a token the hardware no longer knows
    with caplog.at_level(logging.DEBUG, logger="reachaq.behavior.pellet.pellet_machine"):
        for _ in range(3):
            pellet_m.environment_changed(caller="pose")

    assert pellet_m._token_pellet_load is None
    assert pellet_m._api_status_token != "load-1"
    lost = [r for r in caplog.records if "ended without an acknowledgement" in r.getMessage()]
    assert len(lost) == 1 and lost[0].levelno == logging.WARNING


@pytest.mark.parametrize("outcome", ["pending", "acknowledged", "refused", "stopped"])
def test_an_outcome_its_own_event_reports_is_left_to_that_event(machine, outcome):
    """An ack or a refusal reaches the machine as an event, which fires pellet_sent and the holds."""
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    device.load_pellet.return_value = "load-1"
    device.command_outcome.side_effect = {"load-1": outcome}.get
    pellet_m.load_pellet(force=True)

    pellet_m.environment_changed(caller="pose")

    assert pellet_m._api_status_token == "load-1"


def test_a_lost_periodic_home_is_ended_as_well(machine):
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    device.command_outcome.side_effect = {"home-1": "unknown", "load-1": "pending"}.get
    pellet_m._token_move_home = "home-1"
    pellet_m._api_status_token = pellet_m._token_pellet_load = "load-1"
    pellet_m.state = PelletState.loading

    pellet_m.environment_changed(caller="pose")

    assert pellet_m._token_move_home is None
    assert pellet_m._api_status_token == "load-1"


# -- B2-02: nothing automatic is tried while motion is not ready ----------------------------

def _pose_frames(pellet_m, count=100):
    for _ in range(count):
        pellet_m.environment_changed(caller="pose")


@pytest.mark.parametrize("where", ["in session, cover unknown", "intersession", "ready"])
def test_while_motion_is_not_ready_no_automatic_cover_release_or_retract_is_tried(machine, caplog, where):
    """B2-02: under a STOP, every pose frame re-issued a refused RELEASE, COVER or RETRACT."""
    from reachaq.core.capture import CaptureProcessStatus

    pellet_m = machine.pellet
    algo = machine.algorithm
    device = pellet_m._pellet_device
    pellet_m.set_motion_readiness_callback(lambda: False)  # a stop holds
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)
    pellet_m.state = PelletState.monitoring
    pellet_m._covered_state = False
    if where == "in session, cover unknown":
        algo._is_in_session = True
        algo.capture_status = CaptureProcessStatus.RECORDING
        pellet_m._covered_state = None
    elif where == "intersession":
        algo.system_state = SystemState.intersession
    device.reset_mock()

    with caplog.at_level(logging.DEBUG, logger="reachaq.behavior.pellet.pellet_machine"):
        _pose_frames(pellet_m)

    assert _pellet_commands(device) == []
    held = [r for r in caplog.records if "Automatic pellet motion is held" in r.getMessage()]
    assert len(held) == 1, "one line when it stops, not one per frame"


def _wants(machine, command):
    """Set the machine up so that the automatic `command` is wanted in monitoring."""
    pellet_m = machine.pellet
    algo = machine.algorithm
    algo.update_pellet_seen(True)
    algo.update_triangle_seen(True)
    pellet_m.state = PelletState.monitoring
    delivery = algo.active_config.pellet_delivery
    if command == "send_retract":
        delivery.retract_enabled = True  # wanted whenever not in session
        algo.pellet_cover_enabled = False
        pellet_m._covered_state = False
    else:
        delivery.retract_enabled = False
        algo.pellet_cover_enabled = command == "cover_pellet"
        pellet_m._covered_state = command != "cover_pellet"


@pytest.mark.parametrize("command", ["release_pellet", "cover_pellet", "send_retract"])
def test_a_host_refused_automatic_command_holds_until_readiness_comes_back(machine, caplog, command):
    """B2-02: a host refusal (None) set no hold, so it was retried on every pose frame."""
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    ready = [True]
    pellet_m.set_motion_readiness_callback(lambda: ready[0])
    _wants(machine, command)
    device.reset_mock()
    getattr(device, command).return_value = None  # the host refused it (travel, a stop)

    with caplog.at_level(logging.DEBUG, logger="reachaq.behavior.pellet.pellet_machine"):
        _pose_frames(pellet_m)

    assert getattr(device, command).call_count == 1
    held = [r for r in caplog.records if "is held after" in r.getMessage()]
    assert len(held) == 1 and held[0].levelno == logging.WARNING
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    ready[0] = False  # stopped
    _pose_frames(pellet_m, 5)
    ready[0] = True  # homed
    _pose_frames(pellet_m, 5)
    assert getattr(device, command).call_count == 2, "tried once more after readiness came back"


def test_an_acknowledged_command_ends_the_hold(machine, mock_system):
    pellet_m = machine.pellet
    device = pellet_m._pellet_device
    pellet_m.set_motion_readiness_callback(lambda: True)
    _wants(machine, "release_pellet")
    device.release_pellet.return_value = None
    _pose_frames(pellet_m, 3)
    assert device.release_pellet.call_count == 1

    device.release_pellet.return_value = "release-1"
    device.load_pellet.return_value = "load-1"
    pellet_m.load_pellet(force=True)  # the operator's Load
    pellet_m._pellet_device_ack_received("load-1")

    assert device.release_pellet.call_count == 2


def test_an_intersession_retract_waits_for_the_command_in_flight(machine):
    pellet_m = machine.pellet
    algo = machine.algorithm
    device = pellet_m._pellet_device
    algo.system_state = SystemState.intersession
    pellet_m._api_status_token = pellet_m._token_pellet_load = "load-1"
    pellet_m.state = PelletState.loading
    device.reset_mock()

    _pose_frames(pellet_m, 3)

    assert device.send_retract.call_count == 0
    assert pellet_m._api_status_token == "load-1", "the load's token is not overwritten"


# -- B2-04: prepare_cover_policy on the algorithm's own thread ------------------------------

@pytest.fixture
def algorithm_thread(monkeypatch):
    """The behaviour algorithm's own handler thread, as the app runs it."""
    import threading

    monkeypatch.setattr(BehaviorAlgorithm, "_no_handler_thread", False)
    monkeypatch.setattr(BehaviorAlgorithm, "_handler_thread_queue", (threading.main_thread(), None, []))
    BehaviorAlgorithm._check_start_thread(thread_lock=threading.RLock())
    handler_thread = BehaviorAlgorithm._handler_thread_queue[0]
    assert handler_thread.name == "AlgoHandler" and handler_thread.is_alive()
    yield handler_thread
    BehaviorAlgorithm.close_algorithm_handler()


class _ServoDevice:
    def __init__(self, refuse=False):
        self.calls = []
        self.refuse = refuse

    def _token(self, name):
        import uuid

        token = None if self.refuse else uuid.uuid4()
        self.calls.append((name, token))
        return token

    def cover_pellet(self):
        return self._token("cover_pellet")

    def release_pellet(self):
        return self._token("release_pellet")


def _threaded_machine(device):
    from events import Events
    from reachaq.behavior.pellet.pellet_machine import PelletMachine

    handler = Events(("ack_received", "command_refused"))
    return PelletMachine(BehaviorAlgorithm(), handler, device), handler


@pytest.mark.parametrize("policy, command", [("cover", "cover_pellet"), ("reveal", "release_pellet")])
def test_prepare_cover_policy_waits_for_the_moves_ack_and_prepares(algorithm_thread, policy, command):
    """B2-04: the relayed trigger returns None, so the first call failed after queuing the move."""
    import threading
    import time

    device = _ServoDevice()
    pellet_m, handler = _threaded_machine(device)
    assert pellet_m.covered_state is None
    threading.Timer(0.3, lambda: handler.ack_received(device.calls[-1][1])).start()

    started = time.monotonic()
    pellet_m.prepare_cover_policy(policy, timeout=5)
    waited = time.monotonic() - started

    assert [name for name, _ in device.calls] == [command]
    assert waited >= 0.25, "it waited for the move's ack"
    assert pellet_m._prepared_cover_policy == policy
    assert pellet_m._api_status_token is None


def test_prepare_cover_policy_says_when_the_move_was_not_queued(algorithm_thread):
    device = _ServoDevice(refuse=True)
    pellet_m, _handler = _threaded_machine(device)

    with pytest.raises(PelletDeviceCommandFailed, match="Could not queue protocol cover policy cover"):
        pellet_m.prepare_cover_policy("cover", timeout=1)

    assert [name for name, _ in device.calls] == ["cover_pellet"]
    assert pellet_m._prepared_cover_policy is None


def test_a_lost_cover_ends_prepare_cover_policy_without_waiting_for_the_timeout(algorithm_thread):
    import time

    device = _ServoDevice()
    outcomes = {}
    device.command_outcome = outcomes.get
    pellet_m, _handler = _threaded_machine(device)
    original = device.cover_pellet

    def cover():
        token = original()
        outcomes[token] = "failed"  # the CAN command loop gave up on it
        return token

    device.cover_pellet = cover
    started = time.monotonic()
    with pytest.raises(PelletDeviceCommandFailed, match="ended without an acknowledgement"):
        pellet_m.prepare_cover_policy("cover", timeout=10)
    assert time.monotonic() - started < 5


def test_a_cap_opened_outside_the_machine_is_covered_again_when_asked(algorithm_thread):
    """Calibrate Coordinate System opens the cap with a servo move of its own."""
    import threading
    import time

    device = _ServoDevice()
    pellet_m, handler = _threaded_machine(device)
    pellet_m._covered_state = True
    pellet_m.cap_moved_externally(False)
    deadline = time.monotonic() + 5
    while pellet_m.covered_state is not False and time.monotonic() < deadline:
        time.sleep(0.01)  # it is relayed to the algorithm thread, without waiting
    assert pellet_m.covered_state is False

    def acknowledge_the_cover():
        deadline = time.monotonic() + 5
        while not device.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)  # the machine keeps the token once the device has returned it
        handler.ack_received(device.calls[-1][1])

    threading.Thread(target=acknowledge_the_cover, daemon=True).start()
    pellet_m.prepare_cover_policy("cover", timeout=10)
    assert [name for name, _ in device.calls] == ["cover_pellet"]
