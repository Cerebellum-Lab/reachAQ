"""Commands to one IO module: the requests sent and not yet answered, matched to the board's ACKs.

The pellet's commands are tracked by ``CanDevice``, which numbers them from ``CanInterface``'s
one class-level counter and treats a missing ACK as a CAN failure. An IO module's commands
are tracked here instead: each board has its own uuid pool, and a missing ACK is a result
(``ack_lost``) that the caller reads, not a failure of the bus.

A request is never sent again by this table. After a lost ACK the command may or may not have
taken effect; the caller decides what to do about it.

``IoModuleControl`` sends a module's commands through its table, after the host's own checks.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from concurrent.futures import Future, InvalidStateError
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from .device_interface import IoCommandResult
from .io_module_protocol import (TTL_PULSE_MAX_US, TTL_PULSE_MIN_US, IoChannelMap, IoRefusal,
                                 gpio_refusal)

if TYPE_CHECKING:
    from .io_module import IoModule

logger = logging.getLogger(__name__)

#: The uuids the board can echo: 8 bits, and 0 is no command.
_UUID_COUNT = 255


@dataclasses.dataclass
class _InFlight:
    command: str
    channel: Optional[str]
    request: dict
    refusal_of: Callable[[int], Optional[IoRefusal]]
    future: Future
    deadline: float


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
                 refusal_of: Callable[[int], Optional[IoRefusal]]) -> Tuple[int, Future]:
        """Take an uuid for a command about to be sent, and the Future of its result.

        ``refusal_of`` reads the ACK's error: the refusal it means, or None when the board
        accepted the command. ``request`` is what was asked, kept for the result.
        """
        future: Future = Future()
        with self._lock:
            uuid = self._next_uuid()
            self._in_flight[uuid] = _InFlight(
                command, channel, dict(request), refusal_of, future,
                self._now() + self.ack_timeout_s,
            )
        return uuid, future

    def on_ack(self, uuid: int, error: int) -> Optional[IoCommandResult]:
        """Match an ACK to its request. None for an uuid not in flight: it is ignored."""
        with self._lock:
            entry = self._in_flight.pop(int(uuid), None)
        if entry is None:
            return None
        refusal = entry.refusal_of(error)
        result = self._result(
            int(uuid), entry, "ok" if refusal is None else "refused", int(error),
            None if refusal is None else refusal.value,
        )
        _resolve(entry.future, result)
        return result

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
            result = self._result(uuid, entry, "ack_lost", 0, None)
            _resolve(entry.future, result)
            results.append(result)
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

    def _result(self, uuid: int, entry: _InFlight, outcome: str, error: int,
                refusal: Optional[str]) -> IoCommandResult:
        return IoCommandResult(
            board_address=self.board_address, command=entry.command, channel=entry.channel,
            uuid=uuid, outcome=outcome, error=error, refusal=refusal, request=entry.request,
        )


def _resolve(future: Future, result: IoCommandResult) -> None:
    try:
        future.set_result(result)
    except InvalidStateError:
        pass  # the caller gave up on it; the result still goes to whoever called us


#: The instance of the IO module's GPIO pins in ``GPIO_WRITE`` and ``GPIO_PULSE``: it has one.
_GPIO_INSTANCE = 0


class IoModuleControl:
    """The commands to one IO module, and the host's checks before each is sent.

    A call that cannot be right raises ``ValueError`` before anything is registered or sent: an
    output the module does not have, or a pulse outside the range the board accepts. A call that
    is right but not allowed, because nothing has qualified the module, does not raise: it
    returns a Future already holding a ``refused`` result, which is also posted through the
    module's outbox. Every other result comes with the board's ACK, so a Future resolves when
    the ACK is read, or as ``ack_lost`` when ``expire_requests`` finds it overdue.

    ``commands_allowed`` starts False. Whatever qualifies the module (its firmware, its
    capabilities) sets it.
    """

    def __init__(self, board: IoModule, jc, channel_map: IoChannelMap, *, max_on_cap_s: float,
                 now: Callable[[], float] = time.perf_counter):
        self.board = board
        #: The longest a power output may be left on, in seconds.
        self.max_on_cap_s = max_on_cap_s
        self.requests = IoRequestTable(board.address, now=now)
        self.commands_allowed = False
        self.commands_reason = "not yet qualified"
        self._jc = jc
        self._channel_map = channel_map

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
        rc = send(uuid)
        if rc != 0:
            # The frame did not go out, but it is not taken back: the table ends it as ack_lost,
            # which is what the caller must be ready for from any command.
            logger.warning(
                "IO module %d: %s on %s (uuid %d) was not sent (error %d)",
                self.board.address, command, channel, uuid, rc,
            )
        return future

    def _refuse(self, command: str, channel: str, request: dict, refusal: IoRefusal) -> Future:
        """A result for a command the host will not send. It has no uuid and nothing waits on it."""
        result = IoCommandResult(
            board_address=self.board.address, command=command, channel=channel, uuid=0,
            outcome="refused", error=0, refusal=refusal.value, request=dict(request),
        )
        logger.warning("IO module %d: %s on %s refused, %s (%s)", self.board.address, command, channel,
                       refusal.value, self.commands_reason)
        self.board.outbox.append(result)
        future: Future = Future()
        future.set_result(result)
        return future
