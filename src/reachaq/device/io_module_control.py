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
    #: While it waits for the echo: when to give up, and whether its lease is still starting.
    wait_until: float = 0.0
    lease_starting: bool = False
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
    later off replaced it before it went. Every other result comes with the board's ACK, so a
    Future resolves when the ACK is read, or as ``ack_lost`` when ``expire_requests`` finds it
    overdue. No command is sent twice by this class: duty 0 may be, and the supervisor does that.

    ``commands_allowed`` starts False. Whatever qualifies the module (its firmware, its
    capabilities) sets it.

    A non-zero duty needs a live heartbeat, so it starts ``lease`` if need be and waits for the
    module to answer: ``PWM_SET`` (id 0x29) outranks ``HEARTBEAT`` (id 0x3F) on the bus and the
    two leave on different sockets, so a ``PWM_SET`` sent at once could beat the first HEARTBEAT
    and be refused. Each one that goes out sets its output's deadline, which the supervisor
    enforces with an off. The rule that keeps a valve from staying open is that an output that
    may be on has a deadline: only an accepted off clears one, and then only if nothing newer is
    in flight on that output, and a command that took no effect gives back what it replaced.

    The stored duties say what the board has confirmed, not what was asked for, so they change
    only on an ACK of 0, or on a refusal that says every output went off. Safe to call from any
    thread. ACKs arrive on the CAN reader's and ``service`` runs on the supervisor's. Frames and
    the lease are driven outside ``self._lock``, so a blocked socket holds up only its sender.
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
        # Everything below is under this lock. It is never held while a frame is sent or the lease driven.
        self._lock = threading.Lock()
        self._duties = [0] * len(channel_map.power)
        self._nonzero_in_flight = [0] * len(channel_map.power)
        self._deadlines: Dict[int, _Deadline] = {}
        self._awaiting_echo: Deque[_PowerOn] = collections.deque()
        self._period_us: Optional[int] = None
        self._board_fault = False
        self._estop_latched = False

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

    def set_commands_allowed(self, allowed: bool, reason: str) -> None:
        """Allow or refuse commands to this module, and say why."""
        allowed = bool(allowed)
        if allowed != self.commands_allowed:
            logger.info("IO module %d: commands %s (%s)", self.board.address,
                        "allowed" if allowed else "refused", reason)
        self.commands_reason = reason
        self.commands_allowed = allowed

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
        return self._submit(
            "pulse", channel, {"gpio_idx": gpio_idx, "duration_us": duration_us},
            lambda uuid: self._jc.GPIOPulse(self.board.address, _GPIO_INSTANCE, gpio_idx, duration_us, uuid),
        )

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
        if not self.commands_allowed:
            return self._refuse("pwm_period", None, request, IoRefusal.NOT_QUALIFIED)
        with self._lock:
            outputs_on = (any(self._duties) or any(self._nonzero_in_flight) or self._awaiting_echo
                          or self._deadlines)
            if not outputs_on:
                uuid, future = self.requests.register(
                    "pwm_period", None, request, pwm_refusal,
                    on_end=functools.partial(self._power_off_ended, 0, period_us),
                )
        if outputs_on:
            return self._refuse("pwm_period", None, request, IoRefusal.OUTPUTS_ON)
        self._send(uuid, "pwm_period", None,
                   lambda uuid: self._jc.PwmSet(self.board.address, 0, 0, period_us, uuid))
        return future

    def all_power_off(self, reason: str) -> None:
        """Send duty 0 to every output, then stop the lease, so that an off the board never gets
        is still an off 2 s later. It does not wait for the ACKs. Retrying is the supervisor's."""
        logger.info("IO module %d: all power outputs off (%s)", self.board.address, reason)
        for channel, pwm_channel in self._channel_map.power:
            try:
                self._power_off(channel, pwm_channel)
            except Exception:  # the other outputs and the lease must not depend on this one
                logger.exception("IO module %d: could not send the off to %s (%s)",
                                 self.board.address, channel, reason)
        self.lease.stop()

    def service(self) -> None:
        """What no frame and no caller sets off: lost ACKs, and the requests waiting for the echo.
        The supervisor calls it each tick."""
        self.expire_requests()
        while True:
            next_up = self._next_awaiting_echo()
            if next_up is None:
                return
            order, uuid, refusal = next_up
            if refusal is None:
                self._send_power_on(uuid, order)
            else:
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

    def _submit(self, command: str, channel: str, request: dict, send: Callable[[int], int]) -> Future:
        """Register a command with the table, then send it: an ACK that comes back at once finds its entry."""
        if not self.commands_allowed:
            return self._refuse(command, channel, request, IoRefusal.NOT_QUALIFIED)
        uuid, future = self.requests.register(command, channel, request, gpio_refusal)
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
        """What stops a non-zero duty, in the firmware's order. The range has been checked by now."""
        if self._board_fault:
            return IoRefusal.BOARD_FAULT
        if self._estop_latched:
            return IoRefusal.ESTOP_LATCHED
        if not self.commands_allowed:
            return IoRefusal.NOT_QUALIFIED
        return None

    def _power_on(self, command: str, channel: str, pwm_channel: int, duty: int, on_s: float,
                  request: dict) -> Future:
        """A non-zero duty: sent now if the module is answering a lease, otherwise once it does."""
        refusal = self._power_on_refusal()
        if refusal is not None:
            return self._refuse(command, channel, request, refusal)
        order = _PowerOn(command, channel, pwm_channel, duty, on_s, request, Future())
        with self._lock:
            send_now = self.lease.active and self.board.echo_seen.is_set() and not self._awaiting_echo
            if send_now:
                uuid = self._prepare_send(order)
            else:
                # A lease nobody has answered may have run out in the kernel, so it is started
                # again. Starting one that is running only renews it.
                order.lease_starting = not self.lease.active or not self._awaiting_echo
                if order.lease_starting:
                    # An echo left from an earlier lease says nothing about this one. Cleared before
                    # the start: the first HEARTBEAT goes at once, and its answer can beat start's return.
                    self.board.echo_seen.clear()
                order.wait_until = self._now() + ECHO_WAIT_S
                self._awaiting_echo.append(order)
        if send_now:
            self._send_power_on(uuid, order)
        elif order.lease_starting:
            self._start_lease_for(order)
        self.wake_supervisor()
        return order.future

    def _start_lease_for(self, order: _PowerOn) -> None:
        """Start the lease for a request already waiting for the echo, or end it as ``send_failed``."""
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
                order.lease_starting = False

    def _next_awaiting_echo(self) -> Optional[Tuple[_PowerOn, int, Optional[IoRefusal]]]:
        """Take the oldest request whose wait is over, with its uuid if it is to be sent or its
        refusal if not. None when none is. Everything is checked again, since time has passed.

        The wait is checked before the echo: an output must not come on late because the
        supervisor stalled, so an echo noticed after the 0.5 s does not save a request.
        """
        now = self._now()
        with self._lock:
            if not self._awaiting_echo or self._awaiting_echo[0].lease_starting:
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
        """Duty 0. A request for this output still waiting for the echo was asked for before this,
        so it ends here: it must not turn the output on after the off."""
        with self._lock:
            uuid, future = self.requests.register(
                "pwm", channel, {"pwm_channel": pwm_channel, "duty_permyriad": 0, "period_us": 0}, pwm_refusal,
                on_end=functools.partial(self._power_off_ended, pwm_channel, 0),
            )
            superseded = [order for order in self._awaiting_echo if order.pwm_channel == pwm_channel]
            for order in superseded:
                self._awaiting_echo.remove(order)
        for order in superseded:
            self._end_unsent(order.command, order.channel, order.request, "superseded", future=order.future)
        self._send(uuid, "pwm", channel,
                   lambda uuid: self._jc.PwmSet(self.board.address, pwm_channel, 0, 0, uuid))
        return future

    def _power_on_ended(self, order: _PowerOn, result: IoCommandResult) -> None:
        """A non-zero duty's result. After a lost ACK the board has most likely acted, so its
        deadline stays. A refused or unsent one took no effect, so it gives back the deadline it
        replaced: what that belongs to may still be on, and a command that changed nothing must
        not take its time away."""
        pwm_channel = order.pwm_channel
        with self._lock:
            self._nonzero_in_flight[pwm_channel] -= 1
            if result.outcome == "ok":
                self._duties[pwm_channel] = order.duty
            elif result.outcome != "ack_lost" and self._deadlines.get(pwm_channel) is order.deadline:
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
            if result.refusal == IoRefusal.NO_HEARTBEAT or result.refusal == IoRefusal.PWM_DRIVER:
                self._duties = [0] * len(self._duties)
                stop_lease = result.refusal == IoRefusal.NO_HEARTBEAT
                meaning = "every power output is off, and none is turned back on"
            elif result.refusal == IoRefusal.BOARD_FAULT:
                self._board_fault = True
                stop_lease = True
                meaning = "non-zero duties are refused from now on"
            elif result.refusal == IoRefusal.ESTOP:
                self._estop_latched = True
                meaning = "the board is in ESTOP, so non-zero duties are refused from now on"
            else:
                return
        logger.error("IO module %d: %s on %s refused, %s: %s", self.board.address, result.command,
                     result.channel or "every output", result.refusal, meaning)
        if stop_lease:
            self.lease.stop()
        if result.refusal == IoRefusal.NO_HEARTBEAT:  # after the stop: a running lease clears a failure
            self.board.failure = "outputs may be off: the board said its heartbeat had timed out"
