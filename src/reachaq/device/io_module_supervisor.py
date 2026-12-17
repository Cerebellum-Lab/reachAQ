"""The thread that keeps the IO modules' power outputs bounded while nothing else is watching them.

Each module's HEARTBEATs come from the kernel, on a lease this thread renews. It renews only while
the two CAN threads and the module are alive, so that when any of them is not the frames stop and
the board switches its outputs off by itself. It also enforces the output deadlines
(``IoModuleControl``), sends what no frame and no caller sets off, and posts what no frame returned.

Nothing here turns an output on or sends anything twice but duty 0. Whatever stops a lease stops it
for good: a new one comes only from a caller asking for an output.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Callable, Dict, Iterable, Optional

from .device_interface import IoModuleState, Source
from .io_module_control import BOARD_FAULT_DETAIL
from .io_module_protocol import HEARTBEAT_RENEW_S

if TYPE_CHECKING:
    from .io_module import IoModule, IoModuleBank

logger = logging.getLogger(__name__)

#: Seconds between ticks, when no deadline is nearer.
TICK_S = 0.1
#: A CAN thread whose stamp is this old is stale.
STALE_THREAD_S = 2.0
#: A module that has sent no frame for this long is silent.
MODULE_SILENT_S = 1.0
#: How long a lease outlives the last output to go off. A non-zero duty in this window needs no
#: new lease, so it goes at once instead of waiting for the echo.
IDLE_DISARM_S = 30.0
#: The longest a tick can come after the one before and still count towards a gate.
ON_TIME_TICK_S = 0.5

#: A tick sooner than this after the one before was brought by a wake or a deadline. It gives the
#: threads no time to run, so it is not the second of two ticks.
_GATE_TICK_MIN_S = TICK_S / 2
#: A module's silence is believed only if the reader has looped this recently. The reader's own
#: limit is too long for this: a reader 1.5 s behind would make every module look silent.
_READER_KEEPING_UP_S = 0.5
#: The most times a deadline's duty 0 is sent, and the seconds between them.
_OFF_TRIES = 3
_OFF_RETRY_S = 0.25
#: The floor under the thread's wait, so that no mistake about what is due can make it spin.
_MIN_WAIT_S = 0.001
#: Well inside the 3 s ``DeviceConnection.join`` gives the whole of a disconnect, which raises past that.
_THREAD_JOIN_S = 1.0

#: The most often it is logged that a consumer could not take what was posted, in seconds.
_DROPPED_POST_LOG_S = 10.0

_CAPABILITIES_RETRY_S = 1.0
#: Bit 1 of a module's capabilities: it answers ``TIME_SYNC_REQUEST``.
_CAPABILITY_TIME_SYNC = 0x2
_TIME_SYNC_DISCOVERY_EXCHANGES = 5
_TIME_SYNC_DISCOVERY_PERIOD_S = 1.0
_TIME_SYNC_PERIOD_S = 30.0


class _Gate:
    """A condition that keeps a lease from being renewed, once it has failed.

    It has failed only when it fails on 2 consecutive ticks, each on time. After a stall this
    thread can wake before the threads it is watching, and a tick that finds their stamps old
    says nothing about them, so a late tick starts the count again and the threads get to run.
    Until the gate has failed the lease goes on being renewed: the stall has used up the kernel's
    countdown too. It stays failed until the condition is seen to pass.
    """

    def __init__(self) -> None:
        self.failed = False
        self._failing_ticks = 0

    def observe(self, failing: bool, counts: bool) -> None:
        if not failing:
            self._failing_ticks = 0
            self.failed = False
        elif not counts:
            self._failing_ticks = 0
        else:
            self._failing_ticks += 1
            self.failed = self.failed or self._failing_ticks >= 2


@dataclasses.dataclass
class _OffTries:
    """The duty 0s sent for one deadline, told apart by when it was due."""
    due_at: float
    tries: int = 0
    next_at: float = -math.inf
    gave_up: bool = False


@dataclasses.dataclass
class _Watch:
    """What the supervisor remembers of one module from tick to tick."""
    silent: _Gate = dataclasses.field(default_factory=_Gate)
    next_renew_at: float = -math.inf
    idle_since: Optional[float] = None
    #: By ``PWM_SET`` channel.
    offs: Dict[int, _OffTries] = dataclasses.field(default_factory=dict)
    next_capabilities_at: float = -math.inf
    sync_boot_id: Optional[int] = None
    sync_exchanges: int = 0
    next_sync_at: float = -math.inf
    last_state: Optional[IoModuleState] = None


class IoModuleSupervisor:
    """One thread for every IO module on a bus. ``tick`` is one pass, and tests call it directly.

    ``reader_stamp`` and ``writer_stamp`` read when each CAN thread last went round its loop, on the
    same clock as ``now``. ``reader_stamp`` may be None until the reader is known, and a reader not
    known counts as stale. ``post`` is given what no frame returned. ``request_capabilities`` and
    ``request_clock_sync`` send one request to an address and say whether it went.
    """

    def __init__(self, bank: IoModuleBank, *, reader_stamp: Optional[Callable[[], float]],
                 writer_stamp: Callable[[], float], post: Callable[[Source], None],
                 request_capabilities: Callable[[int], bool], request_clock_sync: Callable[[int], bool],
                 now: Callable[[], float] = time.perf_counter):
        self.reader_stamp = reader_stamp
        self._bank = bank
        self._writer_stamp = writer_stamp
        self._post = post
        self._request_capabilities = request_capabilities
        self._request_clock_sync = request_clock_sync
        self._now = now
        self._power_names = {number: name for name, number in bank.channel_map.power}
        self._watches: Dict[int, _Watch] = {}
        self._reader_gate = _Gate()
        self._writer_gate = _Gate()
        self._last_gate_tick: Optional[float] = None
        self._next_due = math.inf
        self._tick_failing = False
        self._dropped_post_logged_at: Optional[float] = None
        self._posts_dropped = 0
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        """Its thread is up and has not been told to stop, so what waits on a tick will get one."""
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stopping.is_set()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="IoModuleSupervisor", daemon=True)
        self._thread.start()

    def stop(self, reason: str) -> None:
        """End the thread, with every output sent its off and every lease stopped. Acts once, never
        raises, and does not wait on the thread before the offs: it may be what has gone wrong. What
        is still open then ends and is posted, since no tick will come to end it."""
        if self._stopping.is_set():
            return
        self._stopping.set()
        self._bank.stop_all(reason)
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(_THREAD_JOIN_S)
            if thread.is_alive():
                logger.warning("IO module supervisor thread still alive: %s", thread)
        for board in self._bank.boards():
            try:
                board.control.end_pending()
            except Exception:  # the other modules must not depend on this one
                logger.exception("IO module %d: could not end what was still open", board.address)
        try:
            self._report(self._bank.boards())
        except Exception:
            logger.exception("Could not post the last state of the IO modules")

    def wake(self) -> None:
        """There is something to do before the next tick. Safe from any thread."""
        self._wake.set()

    def tick(self) -> None:
        """One pass over every module. A bug here must fail safe, so nothing is raised out of it."""
        self._next_due = math.inf  # a tick that fails partway must not leave an old time to wait for
        try:
            self._tick(self._now())
        except Exception as exc:
            self._fail_safe(exc)
        else:
            self._tick_failing = False

    def _run(self) -> None:
        logger.info("IO module supervisor running")
        try:
            wait_s = 0.0
            while True:
                self._wake.wait(wait_s)
                self._wake.clear()
                if self._stopping.is_set():
                    break
                self.tick()
                wait_s = self._next_wait_s()
        except BaseException:
            # tick() lets no Exception out, so this is the thread being ended. The kernel's
            # countdown would see to the leases in the end. This is sooner.
            logger.exception("IO module supervisor thread ended unexpectedly")
            self._bank.stop_all("IO module supervisor thread ended")
            raise
        logger.info("IO module supervisor exiting")

    def _next_wait_s(self) -> float:
        return max(_MIN_WAIT_S, min(TICK_S, self._next_due - self._now()))

    def _tick(self, now: float) -> None:
        boards = self._bank.boards()
        self._observe_gates(boards, now)
        for board in boards:
            self._tick_board(board, self._watch_of(board), now)
        self._next_due = min((self._due_of(board, now) for board in boards), default=math.inf)
        self._report(boards)

    def _watch_of(self, board: IoModule) -> _Watch:
        return self._watches.setdefault(board.address, _Watch())

    def _observe_gates(self, boards: Iterable[IoModule], now: float) -> None:
        last = self._last_gate_tick
        if last is not None and now - last < _GATE_TICK_MIN_S:
            return
        self._last_gate_tick = now
        on_time = last is None or now - last <= ON_TIME_TICK_S

        # Written so that NaN, which is what a stamp is once its thread is gone, counts as stale.
        stamp = self.reader_stamp
        reader_age = math.inf if stamp is None else now - stamp()
        self._reader_gate.observe(not reader_age < STALE_THREAD_S, on_time)
        self._writer_gate.observe(not now - self._writer_stamp() < STALE_THREAD_S, on_time)
        reader_keeping_up = reader_age < _READER_KEEPING_UP_S

        for board in boards:
            gate = self._watch_of(board).silent
            was_silent = gate.failed
            heard_at = board.last_frame_host_perf
            # A module that has never sent a frame is absent, which is not this.
            gate.observe(heard_at is not None and now - heard_at >= MODULE_SILENT_S, on_time and reader_keeping_up)
            if gate.failed != was_silent:
                if gate.failed:
                    logger.warning("IO module %d has sent nothing for %.1f s", board.address, now - heard_at)
                else:
                    logger.info("IO module %d is sending again", board.address)

    def _tick_board(self, board: IoModule, watch: _Watch, now: float) -> None:
        control = board.control
        control.wake_supervisor = self.wake
        self._stop_lease_if_gate_failed(board, watch)
        self._enforce_deadlines(board, watch, now)
        posted = self._post_failure(board, watch)
        control.end_reset_storm()
        if control.lease.active and not control.reset_storm:
            control.clear_failure(posted)  # whatever failed stopped the lease: a caller has decided to go on
        # After the gates: a request waiting for the echo is refused if its lease has just stopped.
        control.service()
        self._keep_lease(board, watch, now)
        self._ask_board(board, watch, now)

    def _post_failure(self, board: IoModule, watch: _Watch) -> str:
        """Post a failure no state has carried yet, before anything in the tick can clear it, and say what
        the last state posted carried. The reader can set one and a caller, woken by the same frame, start
        a lease on it between two ticks: a failure cleared unposted is lost to the operator and the session."""
        if board.failure and (watch.last_state is None or watch.last_state.detail != board.failure):
            self._report((board,))
        return "" if watch.last_state is None else watch.last_state.detail

    def _stop_lease_if_gate_failed(self, board: IoModule, watch: _Watch) -> None:
        lease = board.control.lease
        if not lease.active:
            return
        if self._reader_gate.failed:
            detail = ("the CAN reader's stamp is not set" if self.reader_stamp is None
                      else "the CAN reader thread is stale")
        elif self._writer_gate.failed:
            detail = "the CAN command thread is stale"
        elif watch.silent.failed:
            detail = "module silent"
        else:
            return
        lease.stop()
        board.control.forget_duties()  # off 2 s after its last HEARTBEAT, as on every other stop
        self._fail(board, detail)

    def _enforce_deadlines(self, board: IoModule, watch: _Watch, now: float) -> None:
        """An output past its deadline is sent duty 0 until the board answers, up to ``_OFF_TRIES``
        times. This goes on with the lease stopped and the stored duty 0: the board may not have
        had the off that says so. Then the lease stops, which the board will notice by itself, and the
        control refuses every non-zero until an off is answered or the board resets.
        """
        control = board.control
        pending = control.pending_deadlines
        for pwm_channel, off in list(watch.offs.items()):
            if pending.get(pwm_channel) != off.due_at:
                del watch.offs[pwm_channel]
        for pwm_channel, due_at in pending.items():
            if now < due_at:
                continue
            off = watch.offs.setdefault(pwm_channel, _OffTries(due_at))
            if off.gave_up or now < off.next_at:
                continue
            name = self._power_names[pwm_channel]
            if off.tries < _OFF_TRIES:
                off.tries += 1
                off.next_at = now + _OFF_RETRY_S
                logger.info("IO module %d: %s is past its deadline, sending its off (try %d of %d)",
                            board.address, name, off.tries, _OFF_TRIES)
                control.set_power(name, 0)
            else:
                off.gave_up = True
                control.give_up_off(pwm_channel, due_at)
                self._fail(board, f"{name} is past its deadline and {_OFF_TRIES} offs were not acknowledged")
        # That output may still be on. A lease started for another would keep it on past its bound.
        if control.lease.active and any(off.gave_up for off in watch.offs.values()):
            control.lease.stop()

    def _keep_lease(self, board: IoModule, watch: _Watch, now: float) -> None:
        """Renew an active lease, through the idle window too: the kernel does not know ``active``,
        and a non-zero sent after its countdown ran out would be refused for no good reason."""
        control = board.control
        lease = control.lease
        if not lease.active:
            watch.next_renew_at = -math.inf
            watch.idle_since = None
            return
        if not control.outputs_quiet:
            watch.idle_since = None
        elif watch.idle_since is None:
            watch.idle_since = now
        elif now - watch.idle_since >= IDLE_DISARM_S:
            if control.stop_lease_if_quiet():
                logger.info("IO module %d: every output has been off for %.0f s, stopping its heartbeat",
                            board.address, IDLE_DISARM_S)
                return
            watch.idle_since = None  # a caller got in first
        if now < watch.next_renew_at:
            return
        watch.next_renew_at = now + HEARTBEAT_RENEW_S
        try:
            lease.renew()
        except Exception as exc:  # python-can raises CanOperationError, not OSError
            lease.stop()
            self._fail(board, f"its heartbeat could not be renewed ({exc})")

    def _ask_board(self, board: IoModule, watch: _Watch, now: float) -> None:
        """What the host asks a module for by itself: its capabilities, then its clock if it has that."""
        capabilities = board.capabilities
        if capabilities is None:
            if now >= watch.next_capabilities_at:
                watch.next_capabilities_at = now + _CAPABILITIES_RETRY_S
                self._request_capabilities(board.address)
            return
        if not capabilities & _CAPABILITY_TIME_SYNC:
            return
        if watch.sync_boot_id != board.boot_id:  # a new boot is a new clock
            watch.sync_boot_id = board.boot_id
            watch.sync_exchanges = 0
            watch.next_sync_at = now
        if now >= watch.next_sync_at:
            if self._request_clock_sync(board.address):
                watch.sync_exchanges += 1
            watch.next_sync_at = now + (_TIME_SYNC_DISCOVERY_PERIOD_S
                                        if watch.sync_exchanges < _TIME_SYNC_DISCOVERY_EXCHANGES
                                        else _TIME_SYNC_PERIOD_S)

    def _due_of(self, board: IoModule, now: float) -> float:
        """The next time this module has something timed to do. A deadline past due is its tries'."""
        watch = self._watch_of(board)
        coming = [due_at for due_at in board.control.pending_deadlines.values() if due_at > now]
        coming += [off.next_at for off in watch.offs.values() if not off.gave_up]
        return min(coming, default=math.inf)

    def _report(self, boards: Iterable[IoModule]) -> None:
        """Post what each module has waiting, then its state if that changed. A source that a
        consumer cannot take is dropped, and costs neither the others, which may be all the host
        learns of a command, nor the tick: what keeps the outputs bounded does not depend on it."""
        for board in boards:
            watch = self._watch_of(board)
            sources = board.drain_outbox()
            state = self._state_of(board, watch)
            if state != watch.last_state:
                watch.last_state = state
                sources.append(state)
            for source in sources:
                try:
                    self._post(source)
                except Exception:
                    self._log_dropped_post(source)

    def _log_dropped_post(self, source: Source) -> None:
        """Called from the ``except``, for its traceback. A consumer that always raises must not
        write a line per source."""
        self._posts_dropped += 1
        now = self._now()
        if self._dropped_post_logged_at is not None and now - self._dropped_post_logged_at < _DROPPED_POST_LOG_S:
            return
        logger.exception("IO module supervisor: a consumer could not take an %s, so it is dropped "
                         "(%d dropped since the last line)", type(source).__name__, self._posts_dropped)
        self._dropped_post_logged_at = now
        self._posts_dropped = 0

    @staticmethod
    def _state_of(board: IoModule, watch: _Watch) -> IoModuleState:
        control = board.control
        analog_state, analog_stop_reason = board.analog.status
        return IoModuleState(
            board_address=board.address, boot_id=board.boot_id, capabilities=board.capabilities,
            wire_schema_version=board.wire_schema_version, commands_allowed=control.commands_allowed,
            heartbeat_active=control.lease.active, duties=control.duties, period_us=control.period_us,
            estop_latched=control.estop_latched, board_fault=control.board_fault,
            analog_state=analog_state, analog_stop_reason=analog_stop_reason,
            silent=watch.silent.failed,
            detail=board.failure or (BOARD_FAULT_DETAIL if control.board_fault else ""),
        )

    @staticmethod
    def _fail(board: IoModule, detail: str) -> None:
        if board.failure != detail:
            logger.error("IO module %d: %s. Its heartbeat is stopped, so the board switches its outputs "
                         "off by itself, and none is turned back on", board.address, detail)
        board.failure = detail

    def _fail_safe(self, exc: Exception) -> None:
        """A tick failed, so nothing it was meant to do can be counted on: every lease stops, and
        every off goes now so that nothing waits for the board's 2 s. A bug that fails every tick
        is logged once, and sends again only when a caller has started a lease since."""
        first = not self._tick_failing
        self._tick_failing = True
        if first:
            logger.exception("IO module supervisor: a tick failed, stopping every lease")
        try:
            boards = self._bank.boards()
            if first or any(board.control.lease.active for board in boards):
                self._bank.stop_all("supervisor tick failed")
            for board in boards:
                board.failure = f"supervisor error: {exc!r}"
            self._report(boards)
        except Exception:
            if first:
                logger.exception("IO module supervisor: could not finish failing safe")
