"""Commands to one IO module: the requests sent and not yet answered, matched to the board's ACKs.

The pellet's commands are tracked by ``CanDevice``, which numbers them from ``CanInterface``'s
one class-level counter and treats a missing ACK as a CAN failure. An IO module's commands
are tracked here instead: each board has its own uuid pool, and a missing ACK is a result
(``ack_lost``) that the caller reads, not a failure of the bus.

A request is never sent again by this table. After a lost ACK the command may or may not have
taken effect; the caller decides what to do about it.

``IoModuleControl`` sends a module's commands through its table, after the host's own checks.
For the power outputs it also keeps what those commands leave behind: the duty the board last
accepted, when each output must be off by, the lease they need, and what the board has refused.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import threading
import time
from concurrent.futures import Future, InvalidStateError
from typing import TYPE_CHECKING, Callable, Deque, Dict, List, Optional, Tuple

from .device_interface import IoCommandResult
from .io_module_protocol import (PWM_DUTY_MAX_PERMYRIAD, PWM_PERIOD_MAX_US, PWM_PERIOD_MIN_US,
                                 TTL_PULSE_MAX_US, TTL_PULSE_MIN_US, IoChannelMap, IoRefusal,
                                 gpio_refusal, pwm_refusal)
from .socketcan_jerrycan import _exception_errno

if TYPE_CHECKING:
    from .io_module import IoModule
    from .io_module_heartbeat import HeartbeatLease

logger = logging.getLogger(__name__)

#: The uuids the board can echo: 8 bits, and 0 is no command.
_UUID_COUNT = 255

#: How long a non-zero duty waits for the module to answer the lease's HEARTBEAT, in seconds.
ECHO_WAIT_S = 0.5
#: Two of the module's answers further apart than this, in board time, and its 2 s timer may have
#: run out with nobody told: the outputs may be off.
ECHO_GAP_LIMIT_US = 1_900_000
#: New boots this close together, in seconds, are a storm. Also the most often it is logged.
RESET_WINDOW_S = 10.0

#: What ``IoModuleState.detail`` says of a module with ``board_fault`` when nothing else has gone wrong.
BOARD_FAULT_DETAIL = "board fault: its watchdog did not start"

#: The frames of one stop, and the seconds between them. The board acknowledges none and can drop
#: one when it is busy (README, Power outputs).
_ESTOP_FRAMES = 3
_ESTOP_FRAME_GAP_S = 0.020


@dataclasses.dataclass
class _InFlight:
    command: str
    channel: Optional[str]
    request: dict
    refusal_of: Callable[[int], Optional[IoRefusal]]
    future: Future
    deadline: float
    on_end: Optional[Callable[[IoCommandResult], None]]


class IoRequestTable:
    """The commands one IO module has been sent and has not yet answered.

    The caller sends after ``register``, so an ACK that comes back at once finds its entry.
    Called from the CAN reader thread (``on_ack``), the supervisor (``expire``) and whoever
    commands the board (``register``), so every change to the table is under one lock.
    A request's Future is resolved outside that lock.
    """

    def __init__(self, board_address: int, *, ack_timeout_s: float = 0.25,
                 now: Callable[[], float] = time.perf_counter):
        self.board_address = board_address
        self.ack_timeout_s = ack_timeout_s
        self._now = now
        self._lock = threading.Lock()
        self._last_uuid = 0
        self._in_flight: Dict[int, _InFlight] = {}

    def register(self, command: str, channel: Optional[str], request: dict,
                 refusal_of: Callable[[int], Optional[IoRefusal]], *,
                 future: Optional[Future] = None,
                 on_end: Optional[Callable[[IoCommandResult], None]] = None) -> Tuple[int, Future]:
        """Take an uuid for a command about to be sent, and the Future of its result.

        ``refusal_of`` reads the ACK's error: the refusal it means, or None when the board
        accepted the command. ``request`` is what was asked, kept for the result. ``future`` is
        for a command that has already handed its caller one. ``on_end`` sees the result before
        the Future does, on whichever thread ends the request, so that a caller woken by the
        Future finds the result already applied.
        """
        future = Future() if future is None else future
        with self._lock:
            uuid = self._next_uuid()
            self._in_flight[uuid] = _InFlight(
                command, channel, dict(request), refusal_of, future,
                self._now() + self.ack_timeout_s, on_end,
            )
        return uuid, future

    def on_ack(self, uuid: int, error: int) -> Optional[IoCommandResult]:
        """Match an ACK to its request. None for an uuid not in flight: it is ignored."""
        with self._lock:
            entry = self._in_flight.pop(int(uuid), None)
        if entry is None:
            return None
        refusal = entry.refusal_of(error)
        return self._end(
            int(uuid), entry, "ok" if refusal is None else "refused", int(error),
            None if refusal is None else refusal.value,
        )

    def send_failed(self, uuid: int, error: int) -> Optional[IoCommandResult]:
        """End a request whose frame did not go out, since no ACK can come for it. ``error`` is
        the sender's. None if the request has already ended: a send can block past its ACK's time.
        """
        with self._lock:
            entry = self._in_flight.pop(int(uuid), None)
        if entry is None:
            return None
        return self._end(int(uuid), entry, "send_failed", int(error), None)

    def expire(self) -> List[IoCommandResult]:
        """End every request whose ACK is overdue as ``ack_lost``, oldest first.

        Nothing is sent again, and nothing is raised: the result is all the host learns. Its
        ``error`` is 0, since there was no ACK to carry one.
        """
        now = self._now()
        with self._lock:
            lapsed = [(uuid, entry) for uuid, entry in self._in_flight.items()
                      if entry.deadline <= now]
            for uuid, _entry in lapsed:
                del self._in_flight[uuid]
        results = []
        for uuid, entry in lapsed:
            logger.warning(
                "IO module %d did not acknowledge %s (uuid %d) within %.2f s; "
                "it is not sent again, and whether it took effect is not known",
                self.board_address, entry.command, uuid, self.ack_timeout_s,
            )
            results.append(self._end(uuid, entry, "ack_lost", 0, None))
        return results

    def take_all(self) -> List[Tuple[int, _InFlight]]:
        """Take every request out of the table, oldest first, for ``close``. They are two steps so
        that a caller can do this one under its own lock: ``close`` runs each ``on_end``, which may
        want that lock."""
        with self._lock:
            taken = list(self._in_flight.items())
            self._in_flight.clear()
        return taken

    def close(self, taken: List[Tuple[int, _InFlight]], outcome: str) -> List[IoCommandResult]:
        """End what ``take_all`` took, each as ``outcome``, since no ACK can come for it now."""
        return [self._end(uuid, entry, outcome, 0, None) for uuid, entry in taken]

    def _next_uuid(self) -> int:
        """The next uuid of 1-255, wrapping, that is not in flight. Called with the lock held."""
        for _ in range(_UUID_COUNT):
            self._last_uuid = self._last_uuid % _UUID_COUNT + 1
            if self._last_uuid not in self._in_flight:
                return self._last_uuid
        raise RuntimeError(
            f"no free uuid for IO module {self.board_address}: all {_UUID_COUNT} are in flight"
        )

    def _end(self, uuid: int, entry: _InFlight, outcome: str, error: int,
             refusal: Optional[str]) -> IoCommandResult:
        result = IoCommandResult(
            board_address=self.board_address, command=entry.command, channel=entry.channel,
            uuid=uuid, outcome=outcome, error=error, refusal=refusal, request=entry.request,
        )
        try:
            if entry.on_end is not None:
                entry.on_end(result)
        finally:
            _resolve(entry.future, result)
        return result


def _resolve(future: Future, result: IoCommandResult) -> None:
    try:
        future.set_result(result)
    except InvalidStateError:
        pass  # the caller gave up on it; the result still goes to whoever called us


def _send_error(exc: Exception) -> int:
    """The negative errno of what the transport raised, or -1 if it carries none."""
    return -abs(_exception_errno(exc) or 1)


#: The instance of the IO module's GPIO pins in ``GPIO_WRITE`` and ``GPIO_PULSE``: it has one.
_GPIO_INSTANCE = 0


@dataclasses.dataclass(eq=False)
class _Deadline:
    """When a power output must be off by. Each send has its own, told apart by identity."""
    at: float
    #: The supervisor's offs for it all went unanswered, so the output may still be on. It goes with the
    #: deadline: an accepted off clears that, and a new boot replaces it.
    off_given_up: bool = False


@dataclasses.dataclass(eq=False)
class _PowerOn:
    """A non-zero ``PWM_SET``, from the call that asks for it to its result."""
    command: str
    channel: str
    pwm_channel: int
    duty: int
    #: How long it may stay on, counted from the send.
    on_s: float
    request: dict
    future: Future
    #: While it waits for the echo: when to give up.
    wait_until: float = 0.0
    #: From the send: the deadline it set, and the one it replaced.
    deadline: Optional[_Deadline] = None
    replaced: Optional[_Deadline] = None


class IoModuleControl:
    """The commands to one IO module, and the host's checks before each is sent.

    A call that cannot be right raises ``ValueError`` before anything is registered or sent: an
    output the module does not have, or a value outside the range the board accepts. A call that
    is right but not allowed does not raise: it returns a Future already holding a ``refused``
    result, which is also posted through the module's outbox. So does a command that ends here
    for any other reason: ``send_failed`` when its frame could not go out, ``superseded`` when a
    later off replaced it before it went, ``board_reset`` when the board reset before it was
    answered, ``disconnected`` when the supervisor has stopped. Every other result comes with the
    board's ACK, so a Future resolves when the ACK is read, or as ``ack_lost`` when
    ``expire_requests`` finds it overdue. No command is sent twice by this class: duty 0 may be, and
    the supervisor does that.

    ``commands_allowed`` starts False. Whatever qualifies the module (its firmware, its
    capabilities) sets it.

    A non-zero duty needs a live heartbeat, so it starts ``lease`` if need be and waits for the
    module to answer: ``PWM_SET`` (id 0x29) outranks ``HEARTBEAT`` (id 0x3F) on the bus and the
    two leave on different sockets, so a ``PWM_SET`` sent at once could beat the first HEARTBEAT
    and be refused. Each one that goes out sets its output's deadline, which the supervisor
    enforces with an off. The rule that keeps a valve from staying open is that an output that
    may be on has a deadline: only an accepted off clears one, and then only if nothing newer is
    in flight on that output, and a command that took no effect gives back what it replaced. While
    the supervisor has given up on the off of one, every non-zero is refused and no lease starts: its
    first HEARTBEAT would restart the board's 2 s timer, and keep that output on past its bound.

    The stored duties say what the board has confirmed, not what was asked for, so they change
    only on an ACK of 0, a refusal that says every output went off, a new boot, a gap in its
    heartbeat answers, or a stop, which ends the lease they need.

    Safe to call from any thread. ACKs arrive on the CAN reader's and ``service`` runs on the
    supervisor's. Frames and the lease are driven outside ``self._lock``, so the reader never waits
    for a socket. ``PWM_SET`` frames reach the socket in the order they were decided, so a blocked
    socket holds up every later one of this module and the supervisor with them: the lease then runs
    out, and the board switches its outputs off by itself. ``estop`` does not wait for that.
    """

    def __init__(self, board: IoModule, jc, channel_map: IoChannelMap, *, lease: HeartbeatLease,
                 max_on_cap_s: float, now: Callable[[], float] = time.perf_counter):
        self.board = board
        self.lease = lease
        #: The longest a power output may be left on, in seconds.
        self.max_on_cap_s = max_on_cap_s
        self.requests = IoRequestTable(board.address, now=now)
        self.commands_allowed = False
        self.commands_reason = "not yet qualified"
        #: Tells the supervisor there is something to do before its next tick. It sets this itself.
        self.wake_supervisor: Callable[[], None] = lambda: None
        self._jc = jc
        self._channel_map = channel_map
        self._now = now
        # Held from the decision to send a PWM_SET until its socket write returns, on every path, since
        # the last frame wins on the board and an off must not be overtaken by an earlier on. The reader
        # never takes it, nor does estop, and it is taken before self._lock, never inside it. Reentrant:
        # a command that ends under it resolves its Future, whose callback may command the board.
        self._send_lock = threading.RLock()
        # Everything below is under this lock. It is never held while a frame is sent or the lease driven.
        self._lock = threading.Lock()
        self._duties = [0] * len(channel_map.power)
        self._nonzero_in_flight = [0] * len(channel_map.power)
        self._deadlines: Dict[int, _Deadline] = {}
        self._awaiting_echo: Deque[_PowerOn] = collections.deque()
        self._period_us: Optional[int] = None
        self._board_fault = False
        self._estop_latched = False
        #: The latch is from this host's ``estop``, so only ``release_estop`` takes it off. Otherwise it
        #: came with a broadcast, the pellet's, and the pellet's release takes it off.
        self._estop_ordered = False
        #: A pellet stop is in force on this module, so only the pellet's release takes the latch off:
        #: ``release_estop`` ends the host's own stop and leaves this one.
        self._pellet_held = False
        # No supervisor is left to end a command: see end_pending.
        self._closed = False
        #: When each of the last new boots was seen, as far back as ``RESET_WINDOW_S``.
        self._recent_boots: Deque[float] = collections.deque()
        #: The failure a reset storm has set, and what to leave behind when the storm is over: that
        #: outputs were lost, if any boot since the last one on its own found them live.
        self._storm_failure = ""
        self._failure_after_storm = ""
        self._reset_logged_at: Optional[float] = None
        self._resets_not_logged = 0

    @property
    def duties(self) -> Tuple[int, ...]:
        """The duty the board last accepted for each output, in permyriad, by ``PWM_SET`` channel."""
        with self._lock:
            return tuple(self._duties)

    @property
    def pending_deadlines(self) -> Dict[int, float]:
        """When each output that may be on must be off by, by ``PWM_SET`` channel."""
        with self._lock:
            return {pwm_channel: deadline.at for pwm_channel, deadline in self._deadlines.items()}

    @property
    def period_us(self) -> Optional[int]:
        """The period the board last accepted from this host, or None if it has been sent none."""
        with self._lock:
            return self._period_us

    @property
    def outputs_quiet(self) -> bool:
        """No output is on, may be on, or is about to be: an output that may be on has a deadline."""
        with self._lock:
            return not (self._deadlines or self._awaiting_echo)

    @property
    def board_fault(self) -> bool:
        """The board has said its watchdog did not start, so it will refuse every non-zero duty."""
        return self._board_fault

    @property
    def estop_latched(self) -> bool:
        """Non-zero duties are refused here because the board is, or is meant to be, in ESTOP."""
        return self._estop_latched

    @property
    def reset_storm(self) -> bool:
        """The module has been resetting over and over, and ``RESET_WINDOW_S`` has not yet passed since."""
        return bool(self._storm_failure)

    @property
    def closed(self) -> bool:
        """The supervisor has stopped, so every command ends at once as ``disconnected`` until ``reopen``."""
        return self._closed

    def estop(self, reason: str) -> None:
        """Stop the power outputs, and refuse every non-zero duty until ``release_estop``. Every TTL
        output is written low too, after the first ESTOP frame: the board leaves them alone on an ESTOP.

        The frame is not acknowledged and can be lost, and the board then goes on as it was (README),
        so the lease stops as well: the outputs are off 2 s after the last HEARTBEAT whatever became
        of the frames, which is why the stored duties read 0 from then on. Their deadlines stay, in
        case an output is not off yet. Each step is free of the next: this takes neither of the control's
        locks, and the frames go on a short thread of their own, so a blocked socket cannot hold up the
        caller or the others. The supervisor then refuses what is waiting for the echo, without waiting
        for its tick.

        The frame is addressed to this module. A broadcast would also stop and latch the pellet's
        steppers, and only ``CanDevice`` may do that.
        """
        self._estop_ordered = True
        self._estop_latched = True
        self.lease.stop()
        self._duties = [0] * len(self._duties)  # one assignment, so it needs no lock
        self._start_estop_frames(ttl_low=True)
        logger.warning("IO module %d: ESTOP (%s). Its heartbeat is stopped, and none comes back until a "
                       "caller asks for an output after a release", self.board.address, reason)
        self.wake_supervisor()

    def release_estop(self) -> None:
        """Tell the board it may accept a non-zero duty again, once. This turns nothing on and starts
        no lease: the outputs stay off until a caller asks. A latch stays if the frame cannot go, and a
        module that had none does not get one: every module is released, stopped or not. Like the stop,
        it is addressed to this module, so it cannot release a pellet stage the host has stopped.

        What is still waiting for the echo was asked for before the stop, and no tick may have come
        since to refuse it, so it ends here: it must not go out after this. A frame already on its way
        goes first, while the board still refuses it. The latch goes before the frame, which ends the
        frames of a stop still going: a late one would undo this.

        While a pellet stop is in force this ends only the host's own stop: no frame goes, and the latch
        stays until the pellet's release (``note_broadcast_release``). A pellet stop that lands while the
        frame goes latches the module again.
        """
        waiting = []
        with self._send_lock:
            if self._pellet_held:
                self._estop_ordered = False
                logger.info("IO module %d: the host's ESTOP is over, but the pellet stop still holds it",
                            self.board.address)
                return
            was_latched, was_ordered = self._estop_latched, self._estop_ordered
            if was_latched:
                with self._lock:
                    waiting = list(self._awaiting_echo)
                    self._awaiting_echo.clear()
            self._estop_latched = self._estop_ordered = False
            if not self._send_estop(False) and was_latched:
                self._estop_latched = True
                self._estop_ordered = self._estop_ordered or was_ordered
            if self._pellet_held and not self._estop_latched:  # a pellet stop came meanwhile
                self._estop_latched = True
                self._start_estop_frames()
        for order in waiting:
            self._refuse(order.command, order.channel, order.request, IoRefusal.ESTOP_LATCHED, future=order.future)

    @property
    def estop_ordered(self) -> bool:
        """The latch is this host's ``estop``, which only ``release_estop`` takes off."""
        return self._estop_ordered

    @property
    def pellet_held(self) -> bool:
        """A pellet stop is in force on this module, which only the pellet's release takes off."""
        return self._pellet_held

    def note_pellet_stop(self) -> None:
        """The pellet was stopped, so this module stops too: every power output off, a non-zero duty
        refused, and its lease stopped, until the pellet's release. The board is sent its own ESTOP
        (STEPPER_STOP does not reach it), on a thread of its own, and every TTL output is written low.

        Called on the thread that stopped the pellet, after its frame. It takes neither of the
        control's locks and never waits for the bus.
        """
        self._pellet_held = True
        self._estop_latched = True
        self.lease.stop()
        self._duties = [0] * len(self._duties)  # one assignment, so it needs no lock
        self._start_estop_frames(ttl_low=True)
        logger.warning("IO module %d: stopped with the pellet. Its power outputs are off, and stay off after "
                       "the pellet's release until a caller asks", self.board.address)
        self.wake_supervisor()

    def forget_duties(self) -> None:
        """Read every output as off: its lease was stopped, so the board turns them off by itself. The
        deadlines stay, so the supervisor still sends the offs."""
        with self._lock:
            self._duties = [0] * len(self._duties)

    def note_broadcast_release(self) -> None:
        """The pellet's ESTOP release has gone out. It is a broadcast too, so this board has come out of
        ESTOP. Its outputs stay off (README), no lease starts, and what was asked for before ends refused.

        A module this host stopped with ``estop`` stays stopped: the board is told again at once. Until
        that frame lands the host's latch refuses every non-zero duty, and no lease runs.

        Called on the CAN command thread, which must not wait on a blocked send, so the send lock is not
        taken, as ``release_estop`` does. A non-zero decided before the stop can then still reach the
        board after the release. Its output is due off now, and the supervisor sends that behind it.
        """
        self._pellet_held = False
        if self._estop_ordered:
            self._start_estop_frames()
            return
        with self._lock:
            waiting = list(self._awaiting_echo) if self._estop_latched else []
            if self._estop_latched:
                self._awaiting_echo.clear()
                now = self._now()
                for pwm_channel, in_flight in enumerate(self._nonzero_in_flight):
                    if in_flight:
                        self._deadlines[pwm_channel] = _Deadline(now)
            self._estop_latched = False
        for order in waiting:
            self._refuse(order.command, order.channel, order.request, IoRefusal.ESTOP_LATCHED, future=order.future)
        if self._estop_ordered:  # an estop came meanwhile
            self._estop_latched = True
        logger.info("IO module %d: out of ESTOP with the pellet's release. Its outputs stay off until a "
                    "caller asks", self.board.address)
        self.wake_supervisor()

    def on_board_reset(self, boot_id: int) -> None:
        """The board has reset (to ``boot_id``). It boots with every output off and has forgotten
        everything else, ESTOP included (README, Fault safety), so what the host holds of the old
        boot is dropped. Nothing is turned back on: the caller decides.

        The one thing that stays is an output with a non-zero still in flight. The new boot may take
        that frame, with a HEARTBEAT on its way too, and the host would record as off an output that is
        on. So its deadline is now: the supervisor's next tick sends the off, which costs nothing.

        The lease stops before the failure is set, since a tick clears a failure while one runs.
        Called on the CAN reader's thread, which the ESTOP frames must not hold up either.
        """
        self.lease.stop()
        now = self._now()
        with self._lock:
            outputs_were_on = any(self._duties) or bool(self._deadlines)
            self._duties = [0] * len(self._duties)
            self._deadlines = {pwm_channel: _Deadline(now)
                               for pwm_channel, in_flight in enumerate(self._nonzero_in_flight) if in_flight}
            self._period_us = None
            self._board_fault = False
            self.board.forget_echo()
            waiting = list(self._awaiting_echo)
            self._awaiting_echo.clear()
            in_flight = self.requests.take_all()
            boots = self._note_boot(now)
            self._set_reset_failure(outputs_were_on, boots)
        self.board.outbox.extend(self.requests.close(in_flight, "board_reset"))
        for order in waiting:
            self._end_unsent(order.command, order.channel, order.request, "board_reset", future=order.future)
        self._log_reset(boot_id, outputs_were_on, boots, now)
        if self._estop_latched:
            self._start_estop_frames()
        self.wake_supervisor()

    def end_reset_storm(self) -> None:
        """Clear a reset storm's failure once ``RESET_WINDOW_S`` has passed with no new boot, leaving
        any other failure alone. The supervisor calls it each tick."""
        with self._lock:
            if not self._storm_failure or self._now() - self._recent_boots[-1] < RESET_WINDOW_S:
                return
            if self.board.failure == self._storm_failure:
                self.board.failure = self._failure_after_storm
            self._storm_failure = ""

    def clear_failure(self, posted: str) -> None:
        """A caller has gone on from the failure a state has carried, ``posted``. One set since is not that
        one, and stays for the supervisor to post. Under the lock the reader sets a failure under."""
        with self._lock:
            if self.board.failure == posted:
                self.board.failure = ""

    def judge_echo_gap(self, gap_us: int) -> None:
        """``gap_us`` of board time between two of the module's answers to the lease's HEARTBEATs.

        Too long, and the board may have switched everything off with no frame to say so: a stall
        can outlast the lease, and the HEARTBEATs then start again as if nothing had happened. The
        lease stops, so that if the outputs are not off they soon are, and the caller decides.
        """
        if gap_us <= ECHO_GAP_LIMIT_US:
            return
        with self._lock:
            if not any(self._duties):
                return
            self._duties = [0] * len(self._duties)
        self.lease.stop()
        failure = f"outputs may be off: {gap_us / 1e6:.2f} s between the board's heartbeat answers"
        with self._lock:
            self.board.failure = failure  # after the stop: a running lease clears a failure
        logger.error("IO module %d: %s. Its heartbeat is stopped, and no output is turned back on",
                     self.board.address, failure)

    def set_commands_allowed(self, allowed: bool, reason: str) -> None:
        """Allow or refuse commands to this module, and say why. Under the lock a power command is
        decided under, so that this lands before or after a decision and never inside it."""
        allowed = bool(allowed)
        with self._lock:
            changed = allowed != self.commands_allowed
            self.commands_reason = reason
            self.commands_allowed = allowed
        if changed:
            logger.info("IO module %d: commands %s (%s)", self.board.address,
                        "allowed" if allowed else "refused", reason)

    def set_ttl(self, channel: str, level: bool) -> Future:
        """Hold a TTL output high or low until it is written again. ``channel`` is its operator name."""
        gpio_idx = self._channel_map.ttl_index(channel)
        level = bool(level)
        return self._submit(
            "ttl", channel, {"gpio_idx": gpio_idx, "level": level},
            lambda uuid: self._jc.GPIOWrite(self.board.address, _GPIO_INSTANCE, gpio_idx, level, uuid),
        )

    def pulse_ttl(self, channel: str, duration_us: int) -> Future:
        """Drive a TTL output high for ``duration_us``, timed by the board, then low.

        The Future's result is the board's ACK, which says the pulse started, not that it ended:
        what follows is in the board's ``pulses`` tracker and the pulse statuses.
        """
        gpio_idx = self._channel_map.ttl_index(channel)
        duration_us = int(duration_us)
        if not TTL_PULSE_MIN_US <= duration_us <= TTL_PULSE_MAX_US:
            limits = f"{TTL_PULSE_MIN_US} us to {TTL_PULSE_MAX_US // 1_000_000} s"
            raise ValueError(f"TTL pulse of {duration_us} us is outside {limits}")

        def send(uuid: int) -> int:
            self.board.pulses.forget(uuid, gpio_idx)  # before the frame: its statuses can come at once
            return self._jc.GPIOPulse(self.board.address, _GPIO_INSTANCE, gpio_idx, duration_us, uuid)

        return self._submit("pulse", channel, {"gpio_idx": gpio_idx, "duration_us": duration_us}, send)

    def set_power(self, channel: str, duty_permyriad: int, *, max_on_s: Optional[float] = None) -> Future:
        """Set a power output's duty. ``channel`` is its operator name.

        A non-zero duty must say how long it may stay on: ``max_on_s``, up to ``max_on_cap_s``,
        counted from the send. Duty 0 is always sent, whatever the latches, the qualification and
        the lease say, and ends any request for this output still waiting for the echo.
        """
        pwm_channel = self._channel_map.power_channel(channel)
        duty = self._checked_duty(duty_permyriad)
        if duty == 0:
            return self._power_off(channel, pwm_channel)
        on_s = self._checked_on_time("max_on_s", max_on_s)
        return self._power_on(
            "pwm", channel, pwm_channel, duty, on_s,
            {"pwm_channel": pwm_channel, "duty_permyriad": duty, "period_us": 0, "max_on_s": on_s},
        )

    def pulse_power(self, channel: str, duty_permyriad: int, duration_s: float) -> Future:
        """Turn a power output on for ``duration_s``, up to ``max_on_cap_s``, counted from the send.

        Its off is its deadline: the supervisor sends it, so the host times this pulse, not the board.
        """
        pwm_channel = self._channel_map.power_channel(channel)
        duty = self._checked_duty(duty_permyriad)
        if duty == 0:
            raise ValueError("a power pulse needs a non-zero duty")
        on_s = self._checked_on_time("duration_s", duration_s)
        return self._power_on(
            "pwm_pulse", channel, pwm_channel, duty, on_s,
            {"pwm_channel": pwm_channel, "duty_permyriad": duty, "period_us": 0, "duration_s": on_s},
        )

    def set_power_period(self, period_us: int) -> Future:
        """Set the period the 4 outputs share, which needs them all off (README: a change is not
        atomic across the channels).

        It goes on channel 0 with duty 0. Unlike an off it is not a safety command, so it needs
        qualification. An output whose ACK was lost may be on, so a deadline refuses it too.
        """
        period_us = int(period_us)
        if not PWM_PERIOD_MIN_US <= period_us <= PWM_PERIOD_MAX_US:
            raise ValueError(
                f"power period of {period_us} us is outside {PWM_PERIOD_MIN_US} to {PWM_PERIOD_MAX_US} us"
            )
        request = {"pwm_channel": 0, "duty_permyriad": 0, "period_us": period_us}
        with self._send_lock:
            with self._lock:
                closed = self._closed
                refusal = None
                if not self.commands_allowed:
                    refusal = IoRefusal.NOT_QUALIFIED
                elif (any(self._duties) or any(self._nonzero_in_flight) or self._awaiting_echo
                      or self._deadlines):
                    refusal = IoRefusal.OUTPUTS_ON
                elif not closed:
                    uuid, future = self.requests.register(
                        "pwm_period", None, request, pwm_refusal,
                        on_end=functools.partial(self._power_off_ended, 0, period_us),
                    )
            if not closed and refusal is None:
                self._send(uuid, "pwm_period", None,
                           lambda uuid: self._jc.PwmSet(self.board.address, 0, 0, period_us, uuid))
                return future
        if closed:
            return self._end_unsent("pwm_period", None, request, "disconnected")
        return self._refuse("pwm_period", None, request, refusal)

    def all_power_off(self, reason: str) -> None:
        """Send duty 0 to every output, then stop the lease, so that an off the board never gets
        is still an off 2 s later. Every TTL output is written low too: neither the lease nor an ESTOP
        reaches them. It does not wait for the ACKs. Retrying is the supervisor's.

        All of it is one step to the other PWM paths, so a request cannot start the lease behind this
        stop, or send behind these offs: it comes before all of this or after it.
        """
        logger.info("IO module %d: all power outputs off (%s)", self.board.address, reason)
        with self._send_lock:
            for channel, pwm_channel in self._channel_map.power:
                try:
                    self._power_off(channel, pwm_channel)
                except Exception:  # the other outputs and the lease must not depend on this one
                    logger.exception("IO module %d: could not send the off to %s (%s)",
                                     self.board.address, channel, reason)
            self._write_ttl_low()
            self.lease.stop()

    def stop_lease_if_quiet(self) -> bool:
        """Stop the lease if no output is on, may be on, or is about to be. Whether it did. One step,
        since what makes an output not quiet is decided under the same lock: no send can land between
        the check and the stop."""
        with self._send_lock:
            if not self.outputs_quiet:
                return False
            self.lease.stop()
            return True

    def give_up_off(self, pwm_channel: int, due_at: float) -> None:
        """The supervisor's offs for the deadline ``due_at`` all went unanswered, so that output may still
        be on: every non-zero is refused while the deadline stands. Under the lock an ACK clears a deadline
        under, so an off answered just now, or a deadline since replaced, leaves nothing standing."""
        with self._lock:
            deadline = self._deadlines.get(pwm_channel)
            if deadline is not None and deadline.at == due_at:
                deadline.off_given_up = True

    def end_pending(self) -> None:
        """No tick will come for this module again, so nothing else would end what is still open, and a
        caller may be waiting on its Future. All of it ends as ``disconnected``, into the outbox, and so
        does every command from here until ``reopen``. What has gone out may have taken effect, so its
        deadline stands. A request that came in behind the last off may have started a lease, and with no
        supervisor left that stops too. With the lease stopped every output is off within 2 s, so the
        stored duties read 0, whatever became of the offs now closed.
        """
        with self._send_lock:
            with self._lock:
                self._closed = True
                self._duties = [0] * len(self._duties)
                waiting = list(self._awaiting_echo)
                self._awaiting_echo.clear()
                in_flight = self.requests.take_all()
            self.lease.stop()
        self.board.outbox.extend(self.requests.close(in_flight, "disconnected"))
        for order in waiting:
            self._end_unsent(order.command, order.channel, order.request, "disconnected", future=order.future)

    def reopen(self) -> None:
        """A new connection, with a supervisor of its own to end what is asked for: commands go again."""
        with self._lock:
            self._closed = False

    def service(self) -> None:
        """What no frame and no caller sets off: lost ACKs, and the requests waiting for the echo.
        The supervisor calls it each tick."""
        self.expire_requests()
        while True:
            with self._send_lock:
                next_up = self._next_awaiting_echo()
                if next_up is None:
                    return
                order, uuid, refusal = next_up
                if refusal is None:
                    self._send_power_on(uuid, order)
            if refusal is not None:
                self._refuse(order.command, order.channel, order.request, refusal, future=order.future)

    def on_ack(self, uuid: int, error: int) -> Optional[IoCommandResult]:
        """The board's ACK for ``uuid``: the result of that command, or None if no command is waiting for it."""
        result = self.requests.on_ack(uuid, error)
        if result is not None and result.command == "pulse" and result.outcome == "ok":
            self.board.pulses.started(result.uuid, result.request["gpio_idx"], result.request["duration_us"])
        return result

    def expire_requests(self) -> List[IoCommandResult]:
        """End every command whose ACK is overdue as ``ack_lost``, and post each through the outbox.

        Nothing returns these from a frame, since no frame came. A command is not sent again.
        """
        lost = self.requests.expire()
        self.board.outbox.extend(lost)
        return lost

    def _start_estop_frames(self, ttl_low: bool = False) -> None:
        threading.Thread(target=self._send_estop_frames, args=(ttl_low,),
                         name=f"IoModuleEstop-{self.board.address}", daemon=True).start()

    def _send_estop_frames(self, ttl_low: bool = False) -> None:
        """The ESTOP frames, and with ``ttl_low`` every TTL output written low behind the first: the power
        outputs go first. The TTL writes go even if a release ends the frames early."""
        for frame in range(_ESTOP_FRAMES):
            if frame:
                time.sleep(_ESTOP_FRAME_GAP_S)
            if not self._estop_latched:
                break
            self._send_estop(True)
            if ttl_low:
                self._write_ttl_low()
                ttl_low = False
        if ttl_low:
            self._write_ttl_low()

    def _write_ttl_low(self) -> None:
        """Write every TTL output low, with uuid 0, which is no command's: a stop does not wait for the
        answers, and the board's ACK then matches nothing. Never raises. Any one that fails is logged and
        the rest still go."""
        for channel, gpio_idx in self._channel_map.ttl:
            try:
                rc = self._jc.GPIOWrite(self.board.address, _GPIO_INSTANCE, gpio_idx, False, 0)
            except Exception as exc:  # the transport returns -errno, but python-can raises its own
                rc = _send_error(exc)
            if rc != 0:
                logger.error("IO module %d: %s was not written low (error %d)", self.board.address, channel, rc)

    def _send_estop(self, enable: bool) -> bool:
        """One ESTOP frame. Whether it went: it has no ACK, so nothing else will ever say."""
        try:
            rc = self._jc.EStop(enable, self.board.address)
        except Exception as exc:  # the transport returns -errno, but python-can raises its own
            rc = _send_error(exc)
        if rc != 0:
            logger.error("IO module %d: ESTOP(%d) was not sent (error %d)", self.board.address, enable, rc)
        return rc == 0

    def _note_boot(self, now: float) -> int:
        """How many new boots there have been in ``RESET_WINDOW_S``, this one included."""
        recent = self._recent_boots
        while recent and now - recent[0] >= RESET_WINDOW_S:
            recent.popleft()
        recent.append(now)
        return len(recent)

    def _set_reset_failure(self, outputs_were_on: bool, boots: int) -> None:
        """What a new boot leaves in ``IoModuleState.detail``. A fresh board has no other failure, but
        outputs lost in a storm stay lost when it ends: the boot they were lost on is often its first,
        and those after it find nothing on. Under ``self._lock``, as ``end_reset_storm`` is."""
        in_storm = boots >= 2
        lost = outputs_were_on or (in_storm and self._failure_after_storm)
        self._failure_after_storm = "board reset with outputs on" if lost else ""
        self._storm_failure = f"module reset {boots} times in {RESET_WINDOW_S:.0f} s" if in_storm else ""
        self.board.failure = self._storm_failure or self._failure_after_storm

    def _log_reset(self, boot_id: int, outputs_were_on: bool, boots: int, now: float) -> None:
        """Say that the board reset, with what that cost. A module can reset over and over (README,
        Fault safety), so the errors come at most once per ``RESET_WINDOW_S``, with a count. A reset
        with nothing on and none other near it is a warning, so a storm can begin with one of those.
        """
        if not outputs_were_on and boots < 2:
            logger.warning("IO module %d reset (boot %s) with no output on", self.board.address, boot_id)
            return
        self._resets_not_logged += 1
        if self._reset_logged_at is not None and now - self._reset_logged_at < RESET_WINDOW_S:
            return
        logger.error("IO module %d reset (boot %s) %s: %d in %.0f s (%d not logged since the last line). "
                     "No output is turned back on", self.board.address, boot_id,
                     "with outputs on" if outputs_were_on else "again", boots, RESET_WINDOW_S,
                     self._resets_not_logged - 1)
        self._reset_logged_at = now
        self._resets_not_logged = 0

    def _submit(self, command: str, channel: str, request: dict, send: Callable[[int], int]) -> Future:
        """Register a command with the table, then send it: an ACK that comes back at once finds its entry.
        Under the lock ``end_pending`` empties the table under, so that nothing is registered behind it."""
        with self._lock:
            closed, allowed = self._closed, self.commands_allowed
            if allowed and not closed:
                uuid, future = self.requests.register(command, channel, request, gpio_refusal)
        if closed:
            return self._end_unsent(command, channel, request, "disconnected")
        if not allowed:
            return self._refuse(command, channel, request, IoRefusal.NOT_QUALIFIED)
        self._send(uuid, command, channel, send)
        return future

    def _send(self, uuid: int, command: str, channel: Optional[str], send: Callable[[int], int]) -> None:
        """Send a registered command, once. If its frame cannot go out the command ends here as
        ``send_failed``: no ACK can come for it, and waiting for one would only say so later."""
        try:
            rc = send(uuid)
        except Exception as exc:  # the transport returns -errno, but python-can raises its own
            rc = _send_error(exc)
        if rc == 0:
            return
        logger.warning("IO module %d: %s on %s (uuid %d) was not sent (error %d)",
                       self.board.address, command, channel or "every output", uuid, rc)
        failed = self.requests.send_failed(uuid, rc)
        if failed is not None:
            self.board.outbox.append(failed)

    def _refuse(self, command: str, channel: Optional[str], request: dict, refusal: IoRefusal,
                future: Optional[Future] = None) -> Future:
        """A result for a command the host will not send."""
        reason = f" ({self.commands_reason})" if refusal is IoRefusal.NOT_QUALIFIED else ""
        logger.warning("IO module %d: %s on %s refused, %s%s", self.board.address, command,
                       channel or "every output", refusal.value, reason)
        return self._end_unsent(command, channel, request, "refused", refusal=refusal, future=future)

    def _end_unsent(self, command: str, channel: Optional[str], request: dict, outcome: str, *, error: int = 0,
                    refusal: Optional[IoRefusal] = None, future: Optional[Future] = None) -> Future:
        """The result of a command that never reached the table. It has no uuid and nothing waits on it."""
        result = IoCommandResult(
            board_address=self.board.address, command=command, channel=channel, uuid=0,
            outcome=outcome, error=error, refusal=None if refusal is None else refusal.value,
            request=dict(request),
        )
        self.board.outbox.append(result)
        future = Future() if future is None else future
        _resolve(future, result)
        return future

    @staticmethod
    def _checked_duty(duty_permyriad: int) -> int:
        duty = int(duty_permyriad)
        if not 0 <= duty <= PWM_DUTY_MAX_PERMYRIAD:
            raise ValueError(f"duty of {duty} permyriad is outside 0 to {PWM_DUTY_MAX_PERMYRIAD}")
        return duty

    def _checked_on_time(self, name: str, seconds: Optional[float]) -> float:
        # The comparison is written so that NaN, which compares False with everything, fails it.
        if seconds is None or not 0 < seconds <= self.max_on_cap_s:
            raise ValueError(
                f"a non-zero duty needs {name} above 0 and at most {self.max_on_cap_s} s, not {seconds}"
            )
        return float(seconds)

    def _power_on_refusal(self) -> Optional[IoRefusal]:
        """What stops a non-zero duty, in the firmware's order, then the host's own. The range has been checked
        by now. Called with ``self._lock`` held, so that the answer still stands when the send is decided."""
        if self._board_fault:
            return IoRefusal.BOARD_FAULT
        if self._estop_latched:
            return IoRefusal.ESTOP_LATCHED
        if not self.commands_allowed:
            return IoRefusal.NOT_QUALIFIED
        if any(deadline.off_given_up for deadline in self._deadlines.values()):
            return IoRefusal.NO_ECHO
        return None

    def _power_on(self, command: str, channel: str, pwm_channel: int, duty: int, on_s: float,
                  request: dict) -> Future:
        """A non-zero duty: sent now if the module is answering a lease, otherwise once it does."""
        order = _PowerOn(command, channel, pwm_channel, duty, on_s, request, Future())
        send_now = start_lease = False
        with self._send_lock:
            with self._lock:
                closed = self._closed
                refusal = None if closed else self._power_on_refusal()
                if refusal is None and not closed:
                    send_now = self.lease.active and self.board.echo_seen.is_set() and not self._awaiting_echo
                    if send_now:
                        uuid = self._prepare_send(order)
                    else:
                        # A lease nobody has answered may have run out in the kernel, so it is started
                        # again. Starting one that is running only renews it.
                        start_lease = not self.lease.active or not self._awaiting_echo
                        if start_lease:
                            # An echo left from an earlier lease says nothing about this one. Cleared before
                            # the start: the first HEARTBEAT goes at once, and its answer can beat start's return.
                            self.board.forget_echo()
                        order.wait_until = self._now() + ECHO_WAIT_S
                        self._awaiting_echo.append(order)
            if send_now:
                self._send_power_on(uuid, order)
            elif start_lease:
                self._start_lease_for(order)
        if closed:
            return self._end_unsent(command, channel, request, "disconnected")
        if refusal is not None:
            return self._refuse(command, channel, request, refusal)
        self.wake_supervisor()
        return order.future

    def _start_lease_for(self, order: _PowerOn) -> None:
        """Start the lease for a request already waiting for the echo, or end it as ``send_failed``. The
        lease is stopped again if a stop or a reset passed the request while it started."""
        try:
            self.lease.start()
        except Exception as exc:  # python-can raises CanOperationError, not OSError
            logger.warning("IO module %d: %s on %s was not sent: the heartbeat would not start (%s)",
                           self.board.address, order.command, order.channel, exc)
            with self._lock:
                still_waiting = order in self._awaiting_echo
                if still_waiting:
                    self._awaiting_echo.remove(order)
            if still_waiting:
                self._end_unsent(order.command, order.channel, order.request, "send_failed",
                                 error=_send_error(exc), future=order.future)
        else:
            with self._lock:
                closed = order not in self._awaiting_echo
            # A stop passed this request, and its lease.stop may have beaten that start. So may a reset's, and
            # a reset that closed the request has nothing left for a lease to serve: a tick clears the failure
            # it set while one runs. Only a reset can close it here: every other way takes the send lock.
            if self._estop_latched or closed:
                self.lease.stop()

    def _next_awaiting_echo(self) -> Optional[Tuple[_PowerOn, int, Optional[IoRefusal]]]:
        """Take the oldest request whose wait is over, with its uuid if it is to be sent or its
        refusal if not. None when none is. Everything is checked again, since time has passed.

        The wait is checked before the echo: an output must not come on late because the
        supervisor stalled, so an echo noticed after the 0.5 s does not save a request.
        """
        now = self._now()
        with self._lock:
            if not self._awaiting_echo:
                return None
            order = self._awaiting_echo[0]
            refusal = self._power_on_refusal()
            if refusal is None and (now >= order.wait_until or not self.lease.active):
                refusal = IoRefusal.NO_ECHO
            uuid = 0
            if refusal is None:
                if not self.board.echo_seen.is_set():
                    return None
                uuid = self._prepare_send(order)
            self._awaiting_echo.popleft()
        return order, uuid, refusal

    def _prepare_send(self, order: _PowerOn) -> int:
        """Register a non-zero duty and start its output's deadline, with ``self._lock`` held and
        before the frame goes, so that an output is never on without one and a lost ACK cannot
        extend it. It counts from here, not from the ACK."""
        uuid, _future = self.requests.register(
            order.command, order.channel, order.request, pwm_refusal, future=order.future,
            on_end=functools.partial(self._power_on_ended, order),
        )
        order.replaced = self._deadlines.get(order.pwm_channel)
        order.deadline = _Deadline(self._now() + order.on_s)
        self._deadlines[order.pwm_channel] = order.deadline
        self._nonzero_in_flight[order.pwm_channel] += 1
        return uuid

    def _send_power_on(self, uuid: int, order: _PowerOn) -> None:
        self._send(uuid, order.command, order.channel,
                   lambda uuid: self._jc.PwmSet(self.board.address, order.pwm_channel, order.duty, 0, uuid))

    def _power_off(self, channel: str, pwm_channel: int) -> Future:
        """Duty 0, which goes out whatever else is wrong. A request for this output still waiting for
        the echo was asked for before this, so it ends first: it must not turn the output on after the
        off, even if this one finds no uuid. Behind ``end_pending`` it goes too, with no uuid, since no
        tick would end its request, and it ends here as ``disconnected``."""
        request = {"pwm_channel": pwm_channel, "duty_permyriad": 0, "period_us": 0}
        with self._send_lock:
            with self._lock:
                closed = self._closed
                superseded = [order for order in self._awaiting_echo if order.pwm_channel == pwm_channel]
                for order in superseded:
                    self._awaiting_echo.remove(order)
            for order in superseded:
                self._end_unsent(order.command, order.channel, order.request, "superseded", future=order.future)
            if closed:
                return self._end_unsent("pwm", channel, request, "disconnected",
                                        error=self._send_off_with_no_uuid(pwm_channel))
            self.expire_requests()  # a lapsed command must not be what costs this off its uuid
            try:
                uuid, future = self.requests.register(
                    "pwm", channel, request, pwm_refusal,
                    on_end=functools.partial(self._power_off_ended, pwm_channel, 0),
                )
            except RuntimeError:  # all of them are in flight
                return self._send_untracked_off(channel, pwm_channel, request)
            self._send(uuid, "pwm", channel,
                       lambda uuid: self._jc.PwmSet(self.board.address, pwm_channel, 0, 0, uuid))
        return future

    def _send_untracked_off(self, channel: str, pwm_channel: int, request: dict) -> Future:
        """Duty 0 with every uuid in flight. It goes with uuid 0, which is no command's: the ACK for any
        other would end a command it does not belong to. The board's answer then matches nothing, so
        this is all the host learns: ``ack_lost``, with the deadline left for the supervisor's next try."""
        logger.error("IO module %d: all its uuids are in flight, so the off to %s goes with none",
                     self.board.address, channel)
        rc = self._send_off_with_no_uuid(pwm_channel)
        return self._end_unsent("pwm", channel, request, "ack_lost" if rc == 0 else "send_failed", error=rc)

    def _send_off_with_no_uuid(self, pwm_channel: int) -> int:
        """One duty 0 with uuid 0. 0, or the negative errno of why it did not go."""
        try:
            return self._jc.PwmSet(self.board.address, pwm_channel, 0, 0, 0)
        except Exception as exc:  # the transport returns -errno, but python-can raises its own
            return _send_error(exc)

    def _power_on_ended(self, order: _PowerOn, result: IoCommandResult) -> None:
        """A non-zero duty's result. With no answer the board has most likely acted, so its
        deadline stays. A refused or unsent one took no effect, so it gives back the deadline it
        replaced: what that belongs to may still be on, and a command that changed nothing must
        not take its time away."""
        pwm_channel = order.pwm_channel
        with self._lock:
            self._nonzero_in_flight[pwm_channel] -= 1
            if result.outcome == "ok":
                self._duties[pwm_channel] = order.duty
            elif result.outcome in ("refused", "send_failed") and self._deadlines.get(pwm_channel) is order.deadline:
                if order.replaced is None:
                    del self._deadlines[pwm_channel]
                else:
                    self._deadlines[pwm_channel] = order.replaced
        self._note_board_refusal(result)

    def _power_off_ended(self, pwm_channel: int, period_us: int, result: IoCommandResult) -> None:
        """A duty 0's result. Accepted, it clears the deadline, unless a non-zero sent since is
        still unanswered: that may be on by now, and its ACK may never come."""
        if result.outcome == "ok":
            with self._lock:
                self._duties[pwm_channel] = 0
                if not self._nonzero_in_flight[pwm_channel]:
                    self._deadlines.pop(pwm_channel, None)
                if period_us:
                    self._period_us = period_us
        self._note_board_refusal(result)

    def _note_board_refusal(self, result: IoCommandResult) -> None:
        """What a refusal says of the board rather than of the command (README, ``PWM_SET`` table).
        Nothing is sent or turned back on because of it: the caller decides."""
        stop_lease = False
        with self._lock:
            if result.refusal == IoRefusal.NO_HEARTBEAT or (
                    result.refusal == IoRefusal.PWM_DRIVER and result.request["period_us"]):
                self._duties = [0] * len(self._duties)
                stop_lease = result.refusal == IoRefusal.NO_HEARTBEAT
                meaning = "every power output is off, and none is turned back on"
            elif result.refusal == IoRefusal.PWM_DRIVER:
                meaning = "it was not stored, and the outputs are as they were"
            elif result.refusal == IoRefusal.BOARD_FAULT:
                self._board_fault = True
                stop_lease = True
                meaning = "non-zero duties are refused from now on"
            elif result.refusal == IoRefusal.ESTOP:
                self._estop_latched = True
                self._duties = [0] * len(self._duties)  # ESTOP sets every duty to 0 (README)
                meaning = "the board is in ESTOP, so every power output is off and non-zero duties are refused"
            else:
                return
        logger.error("IO module %d: %s on %s refused, %s: %s", self.board.address, result.command,
                     result.channel or "every output", result.refusal, meaning)
        if stop_lease:
            self.lease.stop()
        if result.refusal == IoRefusal.NO_HEARTBEAT:  # after the stop: a running lease clears a failure
            with self._lock:
                self.board.failure = "outputs may be off: the board said its heartbeat had timed out"
