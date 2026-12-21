"""IO modules on the CAN bus: one object per board, and the entry point for their frames.

An IO module (board type 2, addresses 8-11) speaks the pellet's message types, so the pellet's
handlers cannot read its frames: an ACK matches by uuid alone, capabilities and pulse status
resolve their target through the pellet address. ``CanInterface`` hands every IO-address frame
to ``IoModuleBank.translate`` instead, which keeps what the board says to that board and
returns at most one Source per frame.

What a frame cannot return one-to-one (a status inferred from a later frame, a stop found by
silence) goes to the board's ``outbox``, and the supervisor posts it.
"""

from __future__ import annotations

import collections
import logging
import threading
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .device_interface import (IoAnalogBlock, IoAnalogStopped, IoCommandResult, IoDigitalState,
                               IoPulseStatus, Source)
from .io_module_control import IoModuleControl
from .io_module_heartbeat import HeartbeatLease
from .io_module_monitors import AnalogStop, AnalogStreamMonitor, PulseTracker
from .io_module_protocol import (IO_MODULE_ADDRESSES, IO_MODULE_BOARD_TYPE, NUCLEO_H1_CHANNEL_MAP,
                                 IoChannelMap, decode_analog_flags)
from .socketcan_jerrycan import JerryCANCmdType, JerryCANMsg, JerryCANTimestampKind

logger = logging.getLogger(__name__)

#: Bit 0 of the timing trailer's flags: the board merged several changes into this message.
_TIMING_FLAG_COALESCED = 0x01

#: ``GPIO_PULSE_STATUS.phase`` (``JERRYCAN_GPIO_PULSE_PHASE``). The SocketCAN decoder leaves it
#: a plain int.
_PULSE_PHASES = {0: "rejected", 1: "asserted", 2: "completed"}


def is_io_module_address(address: int) -> bool:
    """True for the addresses of IO modules, 8 to 11: board type 2 in bits 2-3, and bit 4 clear."""
    return int(address) in IO_MODULE_ADDRESSES


class IoModuleUnavailable(RuntimeError):
    """An IO module cannot be commanded now. The message says why."""


class IoModule:
    """What the host knows of one IO module from the frames it has sent.

    Written by the CAN reader thread and read by others: each field is one assignment, and
    ``outbox`` is a deque. ``control`` sends this module's commands and ``pulses`` follows the
    TTL pulses they start; each is safe to call from any thread.
    """

    def __init__(self, address: int, jc=None, channel_map: IoChannelMap = NUCLEO_H1_CHANNEL_MAP,
                 max_on_cap_s: float = 10.0):
        self.address = address
        self.boot_id: Optional[int] = None
        self.capabilities: Optional[int] = None
        self.wire_schema_version: Optional[int] = None
        #: Host time (``perf_counter`` seconds) the last frame carrying the board's timing
        #: arrived. The host's own frames are looped back to the reader without it, so they
        #: are no sign that the board is there.
        self.last_frame_host_perf: Optional[float] = None
        #: Board time (us) of that frame.
        self.last_board_us: Optional[int] = None
        #: Set when the board has answered a heartbeat of ours. A heartbeat frame without the
        #: board's timing is our own, looped back, and does not count.
        self.echo_seen = threading.Event()
        self.last_echo_board_us: Optional[int] = None
        #: Sources a frame could not return, for the supervisor to post.
        self.outbox: Deque[Source] = collections.deque()
        #: What went wrong that cost this module its heartbeat, for ``IoModuleState.detail``. Empty
        #: if nothing has. It stays until a caller starts a new lease or the board resets.
        self.failure = ""
        #: Follows each TTL pulse from its start to its end.
        self.pulses = PulseTracker(channel_map, board_address=address)
        #: Finds the analog stream stopped, by the board's flag or by silence in board time.
        self.analog = AnalogStreamMonitor(board_address=address)
        #: The commands to this module, and the lease on its heartbeat.
        self.control = IoModuleControl(self, jc, channel_map, lease=HeartbeatLease(jc, address),
                                       max_on_cap_s=max_on_cap_s)

    def note_frame(self, message: JerryCANMsg, host_perf: float) -> None:
        """Record what every frame from this board says of the board, before its handler reads it.
        Each is also evidence for the analog stream: a block runs it, and any other frame shows how
        long it has been silent."""
        if not message.board_timing_valid:
            return
        timing = message.timing
        previous_boot_id = self.boot_id
        self.last_frame_host_perf = host_perf
        self.boot_id = int(timing.boot_id)
        self.last_board_us = int(timing.board_time_us)
        if previous_boot_id is not None and previous_boot_id != self.boot_id:
            self.on_new_boot(self.boot_id)
        self._note_analog(message, host_perf)

    def _note_analog(self, message: JerryCANMsg, host_perf: float) -> None:
        """Tell the analog monitor what this frame says of the stream. Called for a frame with a timing trailer.

        A flagged stop is also returned by ``translate``, as its ``IoAnalogStopped``. A stop found by
        silence is on a frame that translates to something else, so it goes to the outbox.
        """
        boot_id, board_us = int(self.boot_id), int(self.last_board_us)
        if message.type != JerryCANCmdType.ANALOG_BLOCK:
            stop = self.analog.on_other_frame(boot_id, board_us, host_perf=host_perf)
            if stop is not None:
                self._log_analog_stop(stop)
                source = IoAnalogStopped(
                    board_address=self.address, reason_code=stop.reason_code, reason=stop.reason,
                    detected_by=stop.detected_by,
                )
                source.board_boot_id = stop.boot_id
                source.board_time_us = stop.board_us
                self.outbox.append(source)
            return
        flags = decode_analog_flags(message.analog_block.flags)
        if not flags.stopped:
            self.analog.on_block(boot_id, board_us)
            return
        stop = self.analog.on_stopped_flag(boot_id, board_us, flags.reason_code, flags.reason,
                                           host_perf=host_perf)
        if stop is not None:
            self._log_analog_stop(stop)

    def _log_analog_stop(self, stop: AnalogStop) -> None:
        logger.error(
            "IO module %d: its analog stream stopped (%s, found by %s at board time %d us). Only a reset "
            "of the board restarts it", self.address, stop.reason, stop.detected_by, stop.board_us,
        )

    def on_new_boot(self, boot_id: int) -> None:
        """The board has reset and forgotten what it was doing: close its pulses and its commands
        into the outbox, and start watching its analog stream again. What it said of itself was said by
        the last boot, so the supervisor asks it again. No output is turned back on: the caller decides."""
        self.capabilities = None
        self.wire_schema_version = None
        self.control.on_board_reset(boot_id)  # first: nothing that fails below may cost the outputs this
        self.outbox.extend(self.pulses.on_reset(boot_id))
        self.analog.on_new_boot(boot_id)

    def note_echo(self, board_us: int) -> None:
        previous = self.last_echo_board_us
        self.last_echo_board_us = board_us
        self.echo_seen.set()
        if previous is not None:
            self.control.judge_echo_gap(board_us - previous)
        # A request waiting for this answer goes on the tick this brings, not on the next timed one. Last,
        # so that the tick finds the lease as the gap left it.
        self.control.wake_supervisor()

    def forget_echo(self) -> None:
        """An answer says nothing of a lease or a boot that came after it, and neither does the gap
        to the next one."""
        self.echo_seen.clear()
        self.last_echo_board_us = None

    def drain_outbox(self) -> List[Source]:
        """Take everything in the outbox, oldest first. Safe against a concurrent append."""
        drained = []
        while True:
            try:
                drained.append(self.outbox.popleft())
            except IndexError:
                return drained


class IoModuleBank:
    """The IO modules on one bus, and the one place their frames are read."""

    def __init__(self, jc, channel_map: IoChannelMap = NUCLEO_H1_CHANNEL_MAP, max_on_cap_s: float = 10.0):
        # Handed to each module, whose control sends with them.
        self.jc = jc
        self.channel_map = channel_map
        self.max_on_cap_s = max_on_cap_s
        #: Set while a pellet stop is in force, for a module not yet heard from. The owner can replace
        #: it with one that outlives the connection.
        self.broadcast_estop = threading.Event()
        self._boards: Dict[int, IoModule] = {}
        self._boards_lock = threading.Lock()
        self._handlers: Dict[int, Callable[[IoModule, JerryCANMsg], Optional[Source]]] = {
            JerryCANCmdType.GPIO_READ: self._digital_state,
            JerryCANCmdType.ANALOG_BLOCK: self._analog_block,
            JerryCANCmdType.GPIO_PULSE_STATUS: self._pulse_status,
            JerryCANCmdType.ACKNOWLEDGE: self._acknowledge,
            JerryCANCmdType.HEARTBEAT: self._heartbeat,
            JerryCANCmdType.CAPABILITIES_RESPONSE: self._capabilities,
        }

    def board(self, address: int) -> IoModule:
        """The module at ``address``, made on first use."""
        if not is_io_module_address(address):
            raise ValueError(f"address {address} is not an IO module's")
        board = self._boards.get(address)
        if board is None:  # once per module; every later frame skips the lock
            with self._boards_lock:
                board = self._boards.setdefault(
                    address, IoModule(address, self.jc, self.channel_map, self.max_on_cap_s)
                )
            if self.broadcast_estop.is_set():
                board.control.note_pellet_stop()
        return board

    def boards(self) -> Tuple[IoModule, ...]:
        """The modules seen or asked for so far, by address."""
        with self._boards_lock:
            return tuple(self._boards[address] for address in sorted(self._boards))

    def stop_all(self, reason: str) -> None:
        """Every output of every module off and every lease stopped. It does not wait for the ACKs."""
        for board in self.boards():
            try:
                board.control.all_power_off(reason)
            except Exception:  # the other modules must not depend on this one
                logger.exception("IO module %d: could not turn its outputs off (%s)", board.address, reason)
                board.control.lease.stop()  # never raises, and then the board turns them off by itself

    def estop_all(self, reason: str) -> None:
        """Stop every module's power outputs, and refuse non-zero duties until ``release_estop_all``.
        Each is sent its own frame, never a broadcast, which would also stop the pellet's steppers.
        With none seen one frame still goes to each address a module can have, for one on the bus
        not yet heard from."""
        boards = self.boards()
        if not boards:
            self._estop_every_address(True)
        for board in boards:
            try:
                board.control.estop(reason)
            except Exception:  # the other modules must not depend on this one
                logger.exception("IO module %d: could not ESTOP it (%s)", board.address, reason)

    def release_estop_all(self) -> bool:
        """Tell every module it may accept a non-zero duty again. This turns nothing on. Whether it is
        done: no module is left latched (a frame that could not go leaves its latch), or, with none seen,
        the frame to each address went.

        It ends only the host's own stop. A pellet stop in force keeps its hold: a module it latched
        stays latched, no frame goes while none is seen, and ``broadcast_estop`` stays set, so that a module
        first seen later starts latched. Only the pellet's release (``note_pellet_release``) ends that, and
        a latch the pellet holds does not count against done."""
        boards = self.boards()
        sent = True
        if not boards and not self.broadcast_estop.is_set():
            sent = self._estop_every_address(False)
        for board in boards:
            try:
                board.control.release_estop()
            except Exception:  # the other modules must not depend on this one
                logger.exception("IO module %d: could not release its ESTOP", board.address)
        return sent and not any(board.control.estop_latched and not board.control.pellet_held
                                for board in boards)

    def follow_pellet_stop(self, reason: str) -> None:
        """The pellet was just stopped, with STOP or ESTOP: stop every module as well. Each is sent its own
        ESTOP, on a thread, so the caller never waits for the bus; with none heard from yet, every address a
        module can have is. Never raises: the pellet's stop must not depend on it."""
        self.broadcast_estop.set()
        boards = self.boards()
        if not boards:
            threading.Thread(target=self._estop_every_address, args=(True,), name="IoModuleEstop-all",
                             daemon=True).start()
        for board in boards:
            try:
                board.control.note_pellet_stop()
            except Exception:  # the other modules must not depend on this one
                logger.exception("IO module %d: could not follow the pellet stop (%s)", board.address, reason)

    def note_pellet_release(self) -> None:
        """The pellet's release, ESTOP(0), was written. It is a broadcast, so every module is out of ESTOP.
        Nothing turns on. Never raises."""
        self.broadcast_estop.clear()
        for board in self.boards():
            try:
                board.control.note_broadcast_release()
            except Exception:  # the other modules must not depend on this one
                logger.exception("IO module %d: could not follow the pellet's release", board.address)

    def _estop_every_address(self, enable: bool) -> bool:
        """One ESTOP frame to each address an IO module can have. Whether all went: it has no ACK, so nothing
        else will say."""
        sent = True
        for address in IO_MODULE_ADDRESSES:
            try:
                rc = self.jc.EStop(enable, address)
            except Exception:  # the transport returns -errno, but python-can raises its own
                logger.exception("ESTOP(%d) was not sent to address %d", enable, address)
                sent = False
                continue
            if rc != 0:
                logger.error("ESTOP(%d) was not sent to address %d (error %d)", enable, address, rc)
                sent = False
        return sent

    def translate(self, message: JerryCANMsg) -> Optional[Source]:
        """Read one frame from an IO module. Returns its Source, or None when it is consumed or ignored."""
        board = self.board(int(message.dst_id))
        board.note_frame(message, message.index / 1e9)
        handler = self._handlers.get(message.type)
        return None if handler is None else handler(board, message)

    @staticmethod
    def _digital_state(board: IoModule, message: JerryCANMsg) -> IoDigitalState:
        timed = message.board_timing_valid
        coalesced = timed and bool(message.timing.flags & _TIMING_FLAG_COALESCED)
        state = int(message.gpio_read.state)
        if timed and message.timing.kind == JerryCANTimestampKind.SAMPLED:
            # Only a sampled read is stamped with the time its pins were read, which is what shows
            # that a pulse is over. One frame returns one Source, so what it shows goes to the outbox.
            board.outbox.extend(board.pulses.on_sampled_state(state, int(message.timing.board_time_us)))
        return IoDigitalState(board_address=board.address, state=state, coalesced=coalesced)

    @staticmethod
    def _analog_block(board: IoModule, message: JerryCANMsg) -> Source:
        block = message.analog_block
        flags = decode_analog_flags(block.flags)
        if flags.stopped:
            # The board's last frame of a stream: no samples, only why it stopped.
            return IoAnalogStopped(
                board_address=board.address, reason_code=flags.reason_code, reason=flags.reason,
                detected_by="flag",
            )
        return IoAnalogBlock(
            board_address=board.address, instance=int(block.instance),
            channel_count=int(block.channel_count), scan_count=int(block.scan_count),
            scan_period_us=int(block.scan_period_us), samples=tuple(block.samples),
        )

    def _pulse_status(self, board: IoModule, message: JerryCANMsg) -> Optional[IoPulseStatus]:
        status = message.gpio_pulse_status
        phase = int(status.phase)
        pulse_status = IoPulseStatus(
            board_address=board.address, gpio_idx=int(status.gpio_idx),
            channel=self.channel_map.channel_of_index(int(status.gpio_idx)),
            uuid=int(message.uuid), duration_us=int(status.duration_us),
            phase=_PULSE_PHASES.get(phase, f"unknown_{phase}"), error=int(status.error),
        )
        if message.board_timing_valid:
            # The tracker pairs a pulse's two edges by these stamps. The interface copies them onto
            # every Source, but only after this returns.
            pulse_status.board_boot_id = int(message.timing.boot_id)
            pulse_status.board_time_us = int(message.timing.board_time_us)
        reported = board.pulses.on_status(pulse_status)
        board.outbox.extend(reported[1:])
        return reported[0] if reported else None

    @staticmethod
    def _acknowledge(board: IoModule, message: JerryCANMsg) -> Optional[IoCommandResult]:
        # Not an Acknowledge: the pellet's matches by uuid alone, and the IO module's belong to
        # its own requests. The Source is the result of the one it answers, if any is waiting.
        return board.control.on_ack(int(message.uuid), int(message.ack.error))

    @staticmethod
    def _heartbeat(board: IoModule, message: JerryCANMsg) -> None:
        if message.board_timing_valid:
            board.note_echo(int(message.timing.board_time_us))
        return None

    @staticmethod
    def _capabilities(board: IoModule, message: JerryCANMsg) -> None:
        response = message.capabilities_response
        board.capabilities = int(response.capabilities)
        board.wire_schema_version = int(response.wire_schema_version)
        return None
