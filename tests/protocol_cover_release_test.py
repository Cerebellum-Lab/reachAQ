"""A protocol trial that is stopped or abandoned during preparation leaves no
prepared cover policy behind for the next SEND.

The cover step (prepare_cover_policy) can wait seconds for the cover to move.
A Stop landing meanwhile cleared the prepared policy, then the step finished
and set it again; and a session that ended during preparation was cancelled
without clearing it at all. Either way the next SEND applied a cover policy
prepared for no trial (audit 1450 minors).
"""

import threading
from types import SimpleNamespace

from reachaq.app.model.app_model import AppModel
from reachaq.app.model.trial_action import (
    PreparedState,
    ToneProfile,
    TrialActionCompiler,
    TrialActionExecutor,
    TrialCompileContext,
)
from reachaq.app.model.trial_protocol_schedule import TrialProtocolRow
from reachaq.device import LaserSystemConfiguration


class _Pellet:
    """The pellet machine's prepared-policy state, as prepare_cover_policy sets it."""

    def __init__(self):
        self.prepared_cover_policy = None

    def prepare_cover_policy(self, policy):
        self.prepared_cover_policy = policy

    def cancel_prepared_cover_policy(self):
        self.prepared_cover_policy = None


def _recipe():
    compiler = TrialActionCompiler(
        tone_profiles={"cue": ToneProfile("cue", 1, 6000, 100)},
        laser_profiles={},
        laser_configuration=LaserSystemConfiguration.from_channels(()),
        dcs_to_motor=lambda values: tuple(values),
    )
    row = TrialProtocolRow(trial_id=1).with_updates({"enabled": True, "cover_policy": "cover"})
    context = TrialCompileContext(
        session_id="s1", session_generation=7, protocol_id="p", protocol_revision=1,
        logical_trial_id=1, attempt_id=1, session_seed=1,
        animal_base_dcs=(0.0, 0.0, 0.0), lane_offsets_dcs={"center": (0.0, 0.0, 0.0)},
    )
    return compiler.compile(row, context)


def _model(*, configure_cover, session_current=True):
    pellet = _Pellet()
    behavior = SimpleNamespace(system_machine=SimpleNamespace(pellet=pellet))
    executor = TrialActionExecutor(
        move_absolute=lambda target: None,
        configure_cover=lambda policy, recipe: configure_cover(executor, pellet, policy),
        play_tone=lambda profile, phase: None,
        prepare_laser=lambda profile, recipe: None,
        cancel_laser=lambda handle: None,
        # As AppModel wires it.
        release_cover=lambda: behavior.system_machine.pellet.cancel_prepared_cover_policy(),
    )
    errors = []
    model = SimpleNamespace(
        _compile_protocol_trial=lambda token, trial_id: _recipe(),
        _trial_action_executor=executor,
        _recording_session=SimpleNamespace(is_current=lambda token, statuses: session_current),
        _behavior=behavior,
        on_error=lambda title, message: errors.append((title, message)),
        _protocol_action_lock=threading.Lock(),
        _protocol_action_thread=None,
        _notify_trial_protocol_state=lambda: None,
        _persist_protocol_operation=lambda: None,
        _session_data_recorder=SimpleNamespace(
            latency_events=SimpleNamespace(record_can=lambda stage, fields: None)),
    )
    return model, executor, pellet, errors


def _dispatch(model):
    thread = threading.Thread(
        target=AppModel._prepare_and_dispatch_protocol_send,
        args=(model, SimpleNamespace(generation=7), 1, True),
    )
    thread.start()
    thread.join(5.0)
    assert not thread.is_alive(), "the dispatch did not return within 5 s"


def test_a_stop_during_the_cover_step_leaves_no_prepared_policy():
    def stopped_while_moving(executor, pellet, policy):
        # Stop: AppModel cancels the executor, then clears the policy itself.
        executor.cancel(generation=7, reason="operator stop")
        pellet.cancel_prepared_cover_policy()
        # ...and then the cover reaches its position and the step returns.
        pellet.prepare_cover_policy(policy)

    model, executor, pellet, errors = _model(configure_cover=stopped_while_moving)
    _dispatch(model)

    assert executor.operation.state is PreparedState.CANCELLED
    assert pellet.prepared_cover_policy is None
    assert errors == []


def test_a_session_that_ended_during_preparation_leaves_no_prepared_policy():
    model, executor, pellet, _errors = _model(
        configure_cover=lambda executor, pellet, policy: pellet.prepare_cover_policy(policy),
        session_current=False,
    )
    _dispatch(model)

    assert executor.operation.state is PreparedState.CANCELLED
    assert pellet.prepared_cover_policy is None


def test_the_app_model_executor_releases_the_pellet_machines_policy(app_model):
    pellet = app_model._behavior.system_machine.pellet
    pellet._prepared_cover_policy = "cover"

    app_model._trial_action_executor._release_cover()
    assert pellet._prepared_cover_policy is None

    # Nothing prepared: still fine.
    app_model._trial_action_executor._release_cover()
    assert pellet._prepared_cover_policy is None
