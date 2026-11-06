"""Commands to one IO module: the requests sent and not yet answered, matched to the board's ACKs.

The pellet's commands are tracked by ``CanDevice``, which numbers them from ``CanInterface``'s
one class-level counter and treats a missing ACK as a CAN failure. An IO module's commands
are tracked here instead: each board has its own uuid pool, and a missing ACK is a result
(``ack_lost``) that the caller reads, not a failure of the bus.

A request is never sent again by this table. After a lost ACK the command may or may not have
taken effect; the caller decides what to do about it.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from concurrent.futures import Future, InvalidStateError
from typing import Callable, Dict, List, Optional, Tuple

from .device_interface import IoCommandResult
from .io_module_protocol import IoRefusal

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
