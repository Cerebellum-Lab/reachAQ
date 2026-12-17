import collections
import math
import os
import threading
import time
from functools import partial
from typing import Callable, Optional, get_type_hints, Protocol

from transitions import Machine

from reachaq.core.api import ApiEventKind

from reachaq.core import transitions_allow_functions, SystemMessageHandler, get_perf_now
from reachaq.core.logging import get_verbose_logger
from reachaq.core.pose_elements import SceneElement

from ..intersession import IntersessionState
from ..behavior_algorithm import BehaviorAlgorithm
from ..pellet_device_protocol import PelletDeviceProtocol
from ..state_machine import StateMachine, StateMachineEvents
from ..system_machine_state import SystemState

from . import PelletState

logger = get_verbose_logger(__name__)


# The periodic home: after this many loads and retracts, the next automatic LOAD is preceded
# by a home, between trials. 0 turns it off.
DEFAULT_LOAD_RETRACT_COUNT_FORCE_HOME = int(os.getenv("REACHAQ_LOAD_RETRACT_COUNT_FORCE_HOME", "12"))

# The machine's own command tokens.
_TOKEN_ATTRS = (
    "_token_pellet_send", "_token_pellet_load", "_token_cover_pellet",
    "_token_release_pellet", "_token_move_retract", "_token_move_home",
)
# Outcomes a command's own event reports to the machine (an ack or a refusal), or none yet.
# Any other outcome the hardware reports ends it without one: the command was lost.
_OUTCOMES_REPORTED_BY_EVENT = frozenset({"pending", "acknowledged", "refused", "stopped"})


class PelletLoadFailedEventT(Protocol):
    def __call__(self, *, consecutive: int):
        """Load failed event declaration"""


class PelletSentEventT(Protocol):
    def __call__(
        self,
        *,
        perf_c: Optional[float] = None,
        context: Optional[str] = None,
    ):
        """Pellet Sent event signature"""


class PelletSendingEventT(Protocol):
    def __call__(self, *, perf_c: float, context: str):
        """Pellet send dispatch event signature."""


class PelletReleasedEventT(Protocol):
    def __call__(self, *, perf_c: Optional[float]=None):
        """Pellet Released event signature"""


class PelletCycleCompletedEventT(Protocol):
    def __call__(self, *, perf_c: float):
        """Pellet became missing after presentation without starting a retry."""


class PelletMachineEvents(StateMachineEvents):

    pellet_loading: Callable[[], None]  # when a load-pellet is started executing
    pellet_sending: PelletSendingEventT
    pellet_loaded: Callable[[], None]  # when a load-pellet is finished executing AND a pellet is seen on it
    pellet_sent: PelletSentEventT  # when a send-pellet is finished executing
    pellet_load_failed: PelletLoadFailedEventT
    pellet_released: PelletReleasedEventT
    pellet_cycle_completed: PelletCycleCompletedEventT


class PelletDeviceCommandFailed(RuntimeError):
    """Dedicated"""


class PelletMachine(StateMachine):

    _events_class = PelletMachineEvents

    def __init__(
        self,
        algorithm: BehaviorAlgorithm,
        msg_handler: SystemMessageHandler,
        pellet_device: PelletDeviceProtocol,
    ):
        initial_state = PelletState.home

        super().__init__(initial_state=initial_state)

        # This is primarily for unit testing.  In general, algorithm should always be passed in from the parent
        # SystemMachine.
        if algorithm is None:
            algorithm = BehaviorAlgorithm()
        self._algorithm = algorithm

        self._message_handler = msg_handler
        if msg_handler is not None:
            msg_handler.ack_received += self._pellet_device_ack_received
            msg_handler.command_refused += self._pellet_device_command_refused

        self._pellet_device = pellet_device

        self._consecutive_failed_load = 0
        self._load_retract_current_count = 0  # for auto-home when count >= threshold
        self._api_status_token = None
        self._token_pellet_send = None
        self._token_pellet_load = None
        self._token_move_retract = None
        self._token_cover_pellet = None
        self._token_release_pellet = None
        self._token_move_home = None

        self._covered_state: Optional[bool] = None  # False == released ; True == covered ; None == unknown/none
        self._prev_can_cover: Optional[bool] = None
        self._prev_can_release: Optional[bool] = None
        self._prev_can_load: Optional[bool] = None
        self._prev_can_send: Optional[bool] = None
        self._prev_can_home: Optional[bool] = None
        self._send_begin_perf_c = -math.inf
        self._send_end_perf_c = -math.inf
        self._prev_pellet_load_perf_c = -math.inf
        self._prev_notify_loaded_perf_c = -math.inf
        self._prev_notify_load_failed_perf_c = -math.inf
        self._send_readiness_callback = None
        self._send_guard_callback = None
        self._motion_readiness_callback = None
        self._prepared_cover_policy: Optional[str] = None
        self._prepared_embedded_tone = None
        self._prepared_pre_reveal_stimulus = None
        self._command_ack_condition = threading.Condition(threading.RLock())
        # A refused automatic cover, release or retract holds all three until the motion
        # readiness comes back after going, or a command of this machine is acknowledged
        # (_servo_hold_allows); a forced one never holds.
        self._servo_reissue_held = False
        self._hold_saw_not_ready = False
        # Whether each pending cover, release or retract was sent forced, by its token's
        # attribute name. An entry lives exactly as long as its token, so a command sent
        # later cannot relabel an earlier one's refusal.
        self._servo_token_forced: dict = {}
        # The motion readiness last seen, so that a change is logged once, not per frame.
        self._motion_was_ready: Optional[bool] = None
        # For prepare_cover_policy: covers and releases sent, the last token of each, and
        # the commands that ended without an ack (refused, or lost), as (sequence, token, how).
        self._servo_sends = 0
        self._last_servo_token: dict = {}
        self._ended_unacknowledged = collections.deque(maxlen=32)
        self._ended_sequence = 0

        self.machine = Machine(
            model=[self],
            states=list(PelletState),
            transitions=self.transitions,
            auto_transitions=False,
            initial=initial_state,
            model_override=True,
        )

        # NB: must be done AFTER creation of previous `self.machine` instance
        algorithm.relay_transitions(self, wait=False)

    @property
    def events(self) -> PelletMachineEvents:
        return self._events

    @property
    def covered_state(self) -> Optional[bool]:
        """False == released, True == covered, None == unknown"""
        return self._covered_state

    @BehaviorAlgorithm.relay_func(wait=False)
    def cap_moved_externally(self, covered: Optional[bool]) -> None:
        """The cap was moved by a servo command that is not this machine's (Calibrate Coordinate
        System opens it). `covered` is as covered_state, None while it is unknown. Without this a
        later cover would find the pellet already covered and send nothing."""
        self._covered_state = covered

    # transitions

    def _before_move_home(self, *, force: bool=False):
        token = self._pellet_device.send_home()
        if token is None:
            raise PelletDeviceCommandFailed
        self._api_status_token = self._token_move_home = token
        self.post_event_content(ApiEventKind.pelletHomeBegin, data=dict(context=token))

    def _periodic_home(self):
        """Home the stage before this automatic LOAD, once the loads and retracts since the
        last periodic home reach the threshold: between trials, never between a LOAD and its
        SEND. Its token is tracked; the LOAD is queued after it and runs once it is done.
        A forced (operator's) LOAD is never preceded by one."""
        count = self._load_retract_current_count
        threshold = DEFAULT_LOAD_RETRACT_COUNT_FORCE_HOME
        if not 0 < threshold <= count:
            return
        logger.notice("Periodic pellet home before the next load: %s loads and retracts since the "
                      "last one (REACHAQ_LOAD_RETRACT_COUNT_FORCE_HOME=%s)", count, threshold)
        with self._algorithm.set_allow_reentrant(True):
            token = self._pellet_device.send_home()
        if token is None:
            raise PelletDeviceCommandFailed("the periodic pellet home was refused")
        self._token_move_home = token
        self._load_retract_current_count = 0
        self.post_event_content(ApiEventKind.pelletHomeReset, data=dict(cycles=count))
        self.post_event_content(ApiEventKind.pelletHomeBegin, data=dict(context=token))

    def _before_load_pellet(self, *, reason: str="NA", force: bool=False, use_any_cam: bool=False):
        logger.verbose("before_load_pellet: force=%s use_any_cam=%s reason=%s",
                       force, use_any_cam, reason)
        if not force:
            self._periodic_home()
        token = self._pellet_device.load_pellet()
        if token is None:
            raise PelletDeviceCommandFailed
        self._api_status_token = self._token_pellet_load = token
        self.events.pellet_loading()
        self._prev_pellet_load_perf_c = get_perf_now()
        self._covered_state = None
        self.post_event_content(ApiEventKind.pelletLoadBegin, data=dict(context=token))
        self._load_retract_current_count += 1

    def _before_send_pellet(self, *, force: bool=False):
        algo = self._algorithm

        guard = self._send_guard_callback
        if guard is not None:
            guard()

        # apply the pellet cover or release here right before sending
        # use can_cover which checks for both cover_pellet_enabled AND pellet_delivery_enabled:
        action, reason = (
            (None, f"prepared_{self._prepared_cover_policy}")
            if self._prepared_cover_policy is not None
            else self._check_cover_or_release()
        )
        if action is not None:
            logger.debug("doing %s prior to pellet-send", reason)
            with algo.set_allow_reentrant(True):
                action()
        token = self._pellet_device.send_pellet(
            embedded_tone=self._prepared_embedded_tone,
            pre_reveal_stimulus=self._prepared_pre_reveal_stimulus,
        )
        if token is None:
            raise PelletDeviceCommandFailed
        self._prepared_cover_policy = None
        self._prepared_embedded_tone = None
        self._prepared_pre_reveal_stimulus = None
        self._token_pellet_send = self._api_status_token = token
        self._send_begin_perf_c = get_perf_now()
        self.events.pellet_sending(
            perf_c=self._send_begin_perf_c,
            context=str(token),
        )
        self.post_event_content(ApiEventKind.pelletSendBegin, data=dict(context=token))

    def _before_cover_pellet(self, *, force: bool=False):
        token = self._pellet_device.cover_pellet()
        if token is None:
            self._hold_after_host_refusal("cover", force)
            raise PelletDeviceCommandFailed("the pellet cover was refused")
        self._servo_token_forced["_token_cover_pellet"] = bool(force)
        self._last_servo_token["_token_cover_pellet"] = token
        self._servo_sends += 1
        self._api_status_token = self._token_cover_pellet = token
        self._covered_state = True
        self.post_event_content(ApiEventKind.pelletCoverBegin, data=dict(context=token))

    def _before_release_pellet(self, *, force: bool=False):
        token = self._pellet_device.release_pellet()
        if token is None:
            self._hold_after_host_refusal("release", force)
            raise PelletDeviceCommandFailed("the pellet release was refused")
        self._servo_token_forced["_token_release_pellet"] = bool(force)
        self._last_servo_token["_token_release_pellet"] = token
        self._servo_sends += 1
        self._api_status_token = self._token_release_pellet = token
        self._covered_state = False
        self.post_event_content(ApiEventKind.pelletReleaseBegin, data=dict(context=token))

    def can_move_home(self, *, force: bool=False):
        # An automatic (drift) home waits for the motion readiness as well; the operator's does not.
        can = force or (self.can_use_pellet_command() and self._motion_ready())
        if can != self._prev_can_home:
            self._prev_can_home = can
        return can

    def can_load_pellet(self, *, reason: str="NA", force: bool=False, use_any_cam: bool = False):
        """Is more: *should* or *has to* load pellet"""
        can_use = self.can_use_pellet_command()
        can = force or (
            can_use
            and self._algorithm.can_load_pellet(pellet_state=self._state, use_any_cam=use_any_cam)
        )
        if can and not force:
            can = self._motion_ready()
        if can != self._prev_can_load:
            self._prev_can_load = can
        return can

    def can_send_pellet(self, *, force: bool=False):
        can = force or (
            self.can_use_pellet_command() and self._algorithm.can_send_pellet()
        )
        if can and not force and self._send_readiness_callback is not None:
            can = bool(self._send_readiness_callback())
        if can != self._prev_can_send:
            self._prev_can_send = can
        return can

    def set_send_preparation_callbacks(self, *, readiness=None, guard=None):
        """Install the application-owned protocol preparation boundary."""
        self._send_readiness_callback = readiness
        self._send_guard_callback = guard

    def set_motion_readiness_callback(self, readiness: Optional[Callable[[], bool]]) -> None:
        """Install the application-owned check that the board will accept automatic motion."""
        self._motion_readiness_callback = readiness

    def prepare_cover_policy(self, policy: str, *, timeout: float = 15.0) -> None:
        """Acknowledge an explicit one-shot cover policy before SEND."""
        policy = str(policy)
        if policy not in {"keep_current", "cover", "reveal"}:
            raise ValueError(f"Unknown pellet cover policy: {policy}")
        if policy == "keep_current":
            self._prepared_cover_policy = policy
            return
        expected = policy == "cover"
        if self._covered_state is expected:
            self._prepared_cover_policy = policy
            return
        trigger = self.cover_pellet if expected else self.release_pellet
        token_attr = "_token_cover_pellet" if expected else "_token_release_pellet"
        sends_before = self._servo_sends
        ended_before = self._ended_sequence
        # A relayed trigger returns None, whatever the transition did: run it to its end
        # on the algorithm's thread, then see whether it sent a command.
        with BehaviorAlgorithm.set_put_func_call_mode(True):
            trigger(force=True)
        token = self._last_servo_token.get(token_attr)
        if self._servo_sends == sends_before or token is None:
            raise PelletDeviceCommandFailed(
                f"Could not queue protocol cover policy {policy}"
            )
        deadline = time.monotonic() + float(timeout)
        with self._command_ack_condition:
            while getattr(self, token_attr) == token:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for protocol cover policy {policy}"
                    )
                self._command_ack_condition.wait(min(remaining, 0.1))
                self._end_lost_commands(only=token)
            ended = next((how for sequence, ended, how in self._ended_unacknowledged
                          if sequence > ended_before and ended == token), None)
            if ended == "refused":
                raise PelletDeviceCommandFailed(
                    f"Pellet board refused the protocol cover policy {policy}"
                )
            if ended is not None:
                raise PelletDeviceCommandFailed(
                    f"The protocol cover policy {policy} ended without an acknowledgement ({ended})"
                )
        self._prepared_cover_policy = policy

    def cancel_prepared_cover_policy(self) -> None:
        self._prepared_cover_policy = None
        self._prepared_embedded_tone = None
        self._prepared_pre_reveal_stimulus = None

    def prepare_embedded_tone(self, frequency_hz: int, duration_ms: int) -> None:
        frequency_hz, duration_ms = int(frequency_hz), int(duration_ms)
        if frequency_hz <= 0 or duration_ms <= 0:
            raise ValueError("Embedded tone frequency and duration must be positive")
        self._prepared_embedded_tone = (frequency_hz, duration_ms)

    def prepare_pre_reveal_stimulus(
        self,
        delay_ms: int,
        pulse_duration_us: int,
        stim_line: int = 3,
    ) -> None:
        """Bind a board-timed STIM pulse/reveal action to the next SEND.

        The pellet board pulses ``stim_line`` - the trial laser's own board
        STIM line, STIM2 or STIM3 - waits the requested interval, reveals the
        pellet, and only then continues the configured SEND sequence.  Keeping
        all three actions in the compound board command avoids a host timer.

        The line defaults to STIM3, the only line this pulsed before it was
        carried. Refused here as well as on the CAN device, because a refusal
        there comes after SEND and stops the CAN command handler.
        """
        delay_ms = int(delay_ms)
        pulse_duration_us = int(pulse_duration_us)
        stim_line = int(stim_line)
        # STIM0 and STIM1 carry the tone confirmations (the device package's
        # BOARD_STIM_LINE_OUTPUTS; this package does not depend on it).
        if stim_line not in (2, 3):
            raise ValueError(
                f"Board STIM{stim_line} cannot carry a stimulus pulse; use "
                "board STIM2 or STIM3"
            )
        if not 1 <= delay_ms <= 60_000:
            raise ValueError("Pre-reveal delay must be within 1..60000 ms")
        if not 100 <= pulse_duration_us <= 5_000_000:
            raise ValueError(
                f"STIM{stim_line} pulse duration must be within 100 us..5 s"
            )
        self._prepared_cover_policy = "reveal"
        self._prepared_pre_reveal_stimulus = (
            delay_ms,
            pulse_duration_us,
            stim_line,
        )

    def can_cover_pellet(self, *, force: bool=False):
        can = force or (
            self.can_use_pellet_command()
            and self._algorithm.can_cover_pellet()
        )
        if can and not force:
            can = self._servo_hold_allows()
        if can != self._prev_can_cover:
            self._prev_can_cover = can
        return can

    def can_release_pellet(self, *, force: bool=False):
        can = force or (
            self.can_use_pellet_command()
            and self._algorithm.can_release_pellet(pellet_state=self._state)
        )
        if can and not force:
            can = self._servo_hold_allows()
        if can != self._prev_can_release:
            self._prev_can_release = can
        return can

    def can_move_retract(self, *, force: bool=False):
        return force or self._servo_hold_allows()

    def can_use_pellet_command(self):
        return self._api_status_token is None

    def _motion_ready(self) -> bool:
        """The motion readiness (no stop, no axis needing a home), True when none is installed.

        A change is logged once: while it is gone, no automatic motion is tried at all.
        """
        readiness = self._motion_readiness_callback
        ready = True if readiness is None else bool(readiness())
        was_ready, self._motion_was_ready = self._motion_was_ready, ready
        if ready != was_ready and was_ready is not None or (was_ready is None and not ready):
            if ready:
                logger.info("Automatic pellet motion resumed: the stage is ready")
            else:
                logger.warning("Automatic pellet motion is held: the stage is stopped or an axis "
                               "needs a home. It resumes once the stage is homed")
        return ready

    def _servo_hold_allows(self) -> bool:
        """Whether an automatic cover, release or retract is free to go.

        Never while the motion readiness is gone. A refused one (by the board or the host)
        also holds all three until the readiness comes back after going (a home after a
        stop), or a command of this machine is acknowledged; at once when no readiness is
        installed.
        """
        ready = self._motion_ready()
        if not self._servo_reissue_held:
            return ready
        if not ready:
            self._hold_saw_not_ready = True
            return False
        if self._motion_readiness_callback is None or self._hold_saw_not_ready:
            self._end_reissue_hold("the stage is ready again")
            return True
        return False

    def _hold_reissue(self, why: str) -> None:
        if not self._servo_reissue_held:
            logger.warning("Automatic pellet cover, release and retract is held after %s. It resumes "
                           "after the stage is homed, or once a pellet command is acknowledged", why)
        self._servo_reissue_held = True
        self._hold_saw_not_ready = False

    def _end_reissue_hold(self, why: str) -> None:
        if self._servo_reissue_held:
            logger.info("Automatic pellet cover, release and retract resumed: %s", why)
        self._servo_reissue_held = False
        self._hold_saw_not_ready = False

    def _hold_after_host_refusal(self, what: str, force: bool) -> None:
        """The host refused an automatic cover, release or retract (the device returned None)."""
        if not force:
            self._hold_reissue(f"the host refused a {what}")

    def pellet_seen(self, seen: bool):
        self.environment_changed(seen, caller="pellet_seen", is_from_inference=True)

    # region Callbacks

    def _before_move_retract(self, *, force: bool=False):
        if self._algorithm.pellet_cover_enabled:
            if self._covered_state is not True:
                # A held cover is skipped on purpose: the board refuses the retract too.
                with self._algorithm.set_allow_reentrant(True):
                    self.cover_pellet()
        token = self._pellet_device.send_retract()
        if token is None:
            self._hold_after_host_refusal("retract", force)
            raise PelletDeviceCommandFailed("the pellet retract was refused")
        self._servo_token_forced["_token_move_retract"] = bool(force)
        self._api_status_token = self._token_move_retract = token
        self.post_event_content(ApiEventKind.pelletRetractBegin, data=dict(context=token))
        self._load_retract_current_count += 1

    @BehaviorAlgorithm.relay_func(wait=False)
    def _pellet_device_ack_received(self, token: Optional[str], *, perf_c: Optional[float]=None):
        if token is None:
            return
        logger.debug("pellet_ack_received: %s perf_c=%.3f", token, math.nan if perf_c is None else perf_c)

        perf_now = get_perf_now() if perf_c is None else perf_c
        api_evt = None

        if token == self._api_status_token:
            self._api_status_token = None
            was_api_token = True
        else:
            was_api_token = False

        if token == self._token_pellet_send:
            self._send_end_perf_c = perf_now
            self._token_pellet_send = None
            api_evt = ApiEventKind.pelletSendEnd
            self.events.pellet_sent(perf_c=perf_now, context=str(token))

        elif token == self._token_pellet_load:
            self._token_pellet_load = None
            api_evt = ApiEventKind.pelletLoadEnd

        elif token == self._token_cover_pellet:
            self._token_cover_pellet = None
            self._servo_token_forced.pop("_token_cover_pellet", None)
            api_evt = ApiEventKind.pelletCoverEnd

        elif token == self._token_release_pellet:
            self._token_release_pellet = None
            self._servo_token_forced.pop("_token_release_pellet", None)
            api_evt = ApiEventKind.pelletReleaseEnd
            self.events.pellet_released(perf_c=perf_now)

        elif token == self._token_move_retract:
            self._token_move_retract = None
            self._servo_token_forced.pop("_token_move_retract", None)
            api_evt = ApiEventKind.pelletRetractEnd

        elif token == self._token_move_home:
            self._token_move_home = None
            api_evt = ApiEventKind.pelletHomeEnd

        else:
            if not was_api_token:
                # External command while we are waiting for our own.  Track in case it is causing conflicts.
                # self.post_event_content(ApiEventKind.pelletExternalToken, context=token)
                logger.debug("ignoring pellet delivery token from external command. token=%r api_status=%r",
                             token, self._api_status_token)
                return

        if api_evt is not None:
            self.post_event_content(api_evt, data=dict(context=token))
        # The board took a command of this machine again.
        self._end_reissue_hold("a pellet command was acknowledged")

        with self._command_ack_condition:
            self._command_ack_condition.notify_all()

        # nb: in live we could bypass this call : it's anyway called with live-inference pellet-seen callback..
        self.environment_changed(
            # we might want to use:
            pellet_seen=self._algorithm.pellet_recently_seen,
            # so that pellet_seen is more accurately handled:
            # i.e: if this device-ack is/was for a load-pellet, and that the pellet missed to load,
            # we could possibly & erroneously acknowledge a successfully load-pellet...
            caller="pellet_device_ack_received",
        )

    @BehaviorAlgorithm.relay_func(wait=False)
    def _pellet_device_command_refused(self, token: Optional[str], *, perf_c: Optional[float]=None,
                                       refusal=None):
        """The board refused one of our commands: it ended, and will never be acknowledged.

        Its token is cleared without the events an ack fires: a refused send
        presented no pellet, a refused release revealed nothing. The command
        stopped part way, so a cover or release step may not have run.

        A refused automatic cover, release or retract also holds all three until the
        motion readiness comes back (_servo_hold_allows): under E-stop the board
        refuses every servo move, and the same command went out on each frame.
        """
        if token is None:
            return
        if not self._end_unacknowledged(token, "refused"):
            logger.debug("ignoring pellet refusal of an external command. token=%r", token)
            return
        # Below ERROR, which would land in the footer over the operator notice.
        logger.warning("pellet command refused: token=%s %s", token, getattr(refusal, "message", refusal))

    def _end_unacknowledged(self, token, how: str) -> bool:
        """End this machine's command of `token`, which will never be acknowledged.

        False when the token is none of this machine's.
        """
        attrs = [attr for attr in _TOKEN_ATTRS if getattr(self, attr) == token]
        was_api_token = token == self._api_status_token
        if not attrs and not was_api_token:
            return False
        with self._command_ack_condition:
            # Cleared under the lock with the record, so a waiter that sees its
            # token gone also sees how it ended.
            for attr in attrs:
                setattr(self, attr, None)
                # The command's own flag. None: not a cover, release or retract.
                forced = self._servo_token_forced.pop(attr, None)
                if forced is False:
                    self._hold_reissue(f"a {attr[len('_token_'):].replace('_', ' ')} was {how}")
            if was_api_token:
                self._api_status_token = None
            self._covered_state = None
            self._ended_sequence += 1
            self._ended_unacknowledged.append((self._ended_sequence, token, how))
            self._command_ack_condition.notify_all()
        return True

    def _end_lost_commands(self, *, only=None) -> None:
        """End the commands of this machine that the hardware gave up on (B2-01).

        A command lost to a CAN command-loop failure, a dead reader, a timeout or a
        teardown gets no ack and no refusal: without this, its token would hold the
        machine, and no automatic cycle would run again, after a reconnect too. Acks and
        refusals still come as events, which fire pellet_sent and the holds.
        """
        outcome_of = getattr(self._pellet_device, "command_outcome", None)
        if outcome_of is None:
            return
        tokens = {only} if only is not None else (
            {getattr(self, attr) for attr in _TOKEN_ATTRS} | {self._api_status_token})
        tokens.discard(None)
        for token in tokens:
            try:
                outcome = outcome_of(token)
            except Exception:
                logger.exception("Could not read the outcome of pellet command %s", token)
                continue
            if outcome is not None and not isinstance(outcome, str):
                continue  # not an outcome this machine understands
            if outcome in _OUTCOMES_REPORTED_BY_EVENT:
                continue
            how = outcome or "unknown to the hardware"
            if self._end_unacknowledged(token, how):
                logger.warning("Pellet command %s ended without an acknowledgement (%s): the pellet "
                               "machine no longer waits for it", token, how)

    @property
    def pellet_send_end_perf_c(self) -> float:
        return self._send_end_perf_c

    def get_pellet_send_begin_age(self, perf_now: float):
        return perf_now - self._send_begin_perf_c

    def get_pellet_send_end_age(self, perf_now: float):
        return perf_now - self._send_end_perf_c

    # endregion

    def _check_notify_pellet_loaded_ok(self, *, perf_now):
        algo = self._algorithm
        all_cams_ctx = algo.all_cams_scene_parts_presence_context
        recently_seen = all_cams_ctx.get_recently_seen(SceneElement.Pellet, algo.pellet_missing_time,
                                                       perf_now=perf_now)

        if recently_seen and self._prev_notify_loaded_perf_c < self._prev_pellet_load_perf_c:
            self._prev_notify_loaded_perf_c = perf_now
            logger.info("Notifying pellet loaded successfully")
            self._consecutive_failed_load = 0
            self.events.pellet_loaded()

    def _check_notify_pellet_load_failed(self, *, perf_now):
        if (
            self._prev_notify_loaded_perf_c < self._prev_pellet_load_perf_c
            and self._prev_notify_load_failed_perf_c < self._prev_pellet_load_perf_c
        ):
            self._consecutive_failed_load += 1
            self._prev_notify_load_failed_perf_c = perf_now
            logger.info("Notifying pellet load failed, consecutive=%s", self._consecutive_failed_load)
            self.events.pellet_load_failed(consecutive=self._consecutive_failed_load)

    @BehaviorAlgorithm.relay_func(wait=False)
    def environment_changed(
        self,
        pellet_seen: bool = True,
        must_release: bool = False,
        *,
        caller: str = "not-provided",
        is_from_inference: bool = False,
    ):
        # always use the thread lock, given this can be called from different threads at the same time,
        # so possibly completely intermixed/leaved, which we want to protect from, so:
        with self._algorithm.thread_lock:
            self.__try_next_state(pellet_seen, must_release,
                                  caller=caller, is_from_inference=is_from_inference)

    def _check_cover_or_release(self):
        action = reason = None
        can_release = self.can_release_pellet()
        can_cover = self.can_cover_pellet()
        if can_release:
            if self._covered_state is not False:
                reason = f"release_when_{self._state}"
                action = self.release_pellet
        elif can_cover:
            if self._covered_state is not True:
                reason = f"cover_when_{self._state}"
                action = self.cover_pellet
        return action, reason

    def _check_retract_or_cover_or_release(self):
        if self._algorithm.can_retract_pellet(pellet_state=self._state):
            action = self.move_retract
            reason = f"move_retract_when_{self._state}"
        else:
            action, reason = self._check_cover_or_release()
        return action, reason

    def _check_send_or_retract_or_cover_or_release(self):
        if self.can_send_pellet():
            action = self.send_pellet
            reason = f"send_pellet_when_{self._state}"
        else:
            action, reason = self._check_retract_or_cover_or_release()
        return action, reason

    def __try_next_state(
        self,
        pellet_seen: bool = True,
        must_release: bool = False,
        *,
        caller: str,
        is_from_inference: bool = False,
    ):
        # NB: pellet_seen is on any cam

        algo = self._algorithm
        reason: str = "unknown"

        def logit():
            logger.verbose(
                "try_next_state cur=%s from %s: %s -> from_inference=%s in_session=%s pellet_seen=%s recently=%s triangle_recently_seen=%s "
                "session_mouse_seen=%s session_pellet_count=%s must_release=%s "
                "algo_system_state=%s intersession_state=%s "
                "pellet_seen_age=%.1fsec covered_state=%s",
                cur_state, caller, reason, is_from_inference,
                algo.is_in_session, pellet_seen,
                algo.pellet_recently_seen, algo.triangle_recently_seen,
                algo.session_mouse_seen, algo.session_pellet_loaded_count, must_release,
                algo.system_state, algo.intersession_state, algo.pellet_presence_age, self._covered_state,
            )

        self._end_lost_commands()
        perf_now = get_perf_now()
        cur_state = self._state
        can_use_command = self.can_use_pellet_command()
        all_cams_ctx = algo.all_cams_scene_parts_presence_context
        any_cams_ctx = algo.any_cams_scene_parts_presence_context

        if can_use_command:  # wait no move in progress
            pellet_seen_all = all_cams_ctx.get_part_seen(SceneElement.Pellet)
            triangle_seen_any = any_cams_ctx.get_part_seen(SceneElement.Triangle)
            pellet_seen_any = any_cams_ctx.get_part_seen(SceneElement.Pellet)

            if pellet_seen_all:
                self._check_notify_pellet_loaded_ok(perf_now=perf_now)

            elif triangle_seen_any and not pellet_seen_any:
                self._check_notify_pellet_load_failed(perf_now=perf_now)

        if (algo.system_state == SystemState.intersession
            and cur_state != PelletState.retract
            and algo.can_retract_pellet(pellet_state=cur_state)
        ):
            if can_use_command:  # never over a command in flight: its token would be lost
                reason = "move_retract_when_intersession"
                self.__run_automatic(self.move_retract, reason)
            return

        if cur_state in {PelletState.loading, PelletState.retract, PelletState.home}:
            if not can_use_command:
                # always wait the previous movement is finished
                return
            if self.can_load_pellet(use_any_cam=True):
                reason = f"load_pellet_when_{cur_state}"
                def action():
                    self.load_pellet(use_any_cam=True, reason=reason)
            else:
                action, reason = self._check_send_or_retract_or_cover_or_release()

        elif cur_state == PelletState.sending:
            if not can_use_command:
                return
            reason = "always_monitor_when_sent"
            action = self.monitor_pellet

        elif cur_state in {PelletState.covering, PelletState.releasing}:
            if not can_use_command:
                return
            # NB: this is remains mainly for manual command.
            # In the normal algo-active & animal-in-training case,
            # the cover/release is already automatically done/included with the send_pellet trigger/command,
            # right before send_pellet is actually executed.
            # So in the non- algo-active & animal-in-training case, and if cover/release is executed with user command,
            # then the state will remains after, until another command/trigger/state-change is executed.
            action, reason = self._check_send_or_retract_or_cover_or_release()

        elif cur_state == PelletState.monitoring:
            if not can_use_command:
                return
            if algo.would_load_pellet(pellet_state=cur_state):
                self.events.pellet_cycle_completed(perf_c=perf_now)
                if algo.pellet_automation_stop_requested:
                    return
            if self.can_load_pellet():
                reason = "can_load_pellet_when_monitoring"
                action = partial(self.load_pellet, reason=reason)
            else:
                action, reason = self._check_retract_or_cover_or_release()

        else:
            logger.warning("unknown state: %s", cur_state)
            action = None

        if action is not None:
            logit()
            self.__run_automatic(action, reason)
            with algo.set_allow_reentrant(True):
                if self._state in {PelletState.covering, PelletState.releasing}:
                    self.state = cur_state
                    # put back immediatelly cur_state after cover/release,

    def __run_automatic(self, action, reason: str) -> None:
        """Run an automatic step. A refused one is logged once here, without a traceback: the
        refusal holds it (cover, release, retract) or the motion readiness does (load, send)."""
        with self._algorithm.set_allow_reentrant(True):
            try:
                action()
            except PelletDeviceCommandFailed as error:
                logger.warning("Automatic pellet step %s was not sent: %s", reason, error or "refused")

    # region State Machine Requirements
    # Methods required for model_override=True to work.

    # NB: keeping to not have warning from Machine transition parent class
    def trigger(self):
        """"""

    def may_trigger(self):
        """"""

    def move_home(self, *, force: bool=False):
        """Move home"""

    def may_move_home(self):
        """May move home"""

    def move_retract(self, *, force: bool=False):
        """Trigger a move to "retract" position"""

    def may_move_retract(self):
        """May move retract"""

    def load_pellet(self, *, reason: str="NA", force: bool=False, use_any_cam: bool=False):
        """Load pellet"""

    def may_load_pellet(self, *, reason: str="NA", force: bool=False, use_any_cam: bool=False):
        """May load pellet"""

    def send_pellet(self, *, force: bool=False):
        """Send pellet to deliver position"""

    def may_send_pellet(self):
        """May Send pellet to deliver position"""

    def release_pellet(self, *, force: bool = False):
        """Release pellet cover"""

    def may_release_pellet(self):
        """May Release pellet cover"""

    def cover_pellet(self, *, force: bool=False):
        """Cover pellet cover"""

    def may_cover_pellet(self):
        """May Cover pellet cover"""

    def monitor_pellet(self):
        """Monitor pellet"""

    def may_monitor_pellet(self):
        """May Monitor pellet"""

    def is_home(self):
        """is home"""

    def is_loading(self):
        """is loading"""

    def is_sending(self):
        """is sending"""

    def is_covering(self):
        """is covering"""

    def is_releasing(self):
        """is releasing"""

    def is_monitoring(self):
        """is monitoring"""

    def is_retract(self):
        """is retract"""

    # endregion

    # Note that transitions have conditions, where applicable.  What may appear to be unconditional calls to cover,
    # release, or otherwise perform pellet transitions will not succeed and perform those actions if these conditions
    # are met.
    transitions = transitions_allow_functions(
        [
            dict(
                trigger=load_pellet,
                source="*",
                dest=PelletState.loading,
                before=_before_load_pellet,
                conditions=can_load_pellet,
            ),
            dict(
                trigger=send_pellet,
                source="*",
                dest=PelletState.sending,
                before=_before_send_pellet,
                conditions=can_send_pellet,
            ),
            dict(
                trigger=cover_pellet,
                source="*",
                dest=PelletState.covering,
                before=_before_cover_pellet,
                conditions=can_cover_pellet,
            ),
            dict(
                trigger=release_pellet,
                source="*",
                dest=PelletState.releasing,
                before=_before_release_pellet,
                conditions=can_release_pellet,
            ),
            dict(
                trigger=monitor_pellet,
                source="*",
                dest=PelletState.monitoring,
            ),
            dict(
                trigger=move_home,
                source="*",
                dest=PelletState.home,
                before=_before_move_home,
                conditions=can_move_home,
            ),
            dict(
                trigger=move_retract,
                source="*",
                dest=PelletState.retract,
                before=_before_move_retract,
                conditions=can_move_retract,
            ),
        ]
    )


class PelletAutomationController(PelletMachine):
    """ReachAQ pellet-cycle controller built on the proven state machine.

    The subclass gives production code an explicit controller boundary while
    preserving PelletMachine for lower-level reuse and existing integrations.
    """
