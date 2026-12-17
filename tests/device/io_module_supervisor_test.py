"""The IO module supervisor: what keeps a lease renewed, what stops it, and what it does on time.

Almost everything here calls ``tick`` directly on a fake clock, with a fake lease and fake frames.
The rule most tests lean on: nothing from a late tick decides a gate, so a Python stall is not read
as dead CAN threads, and a lease that a real failure stops is not started again by this class.
That the kernel really stops sending is ``tests/io_module_bcm_canbus_test.py``'s.
"""

import logging
import math
import queue
import struct
import threading
import time
from unittest import mock

import pytest
from io_module_fakes import ack_frame, io_frame, sampled_gpio_read_frame

from reachaq.core.message import SystemStatusMessageKind
from reachaq.device import CanDevice, CanInterface, CanTransportConfiguration, DeviceApi, Target, can_device
from reachaq.device import io_module_control, io_module_supervisor
from reachaq.device.device_interface import IoCommandResult, IoModuleState
from reachaq.device.io_module import IoModuleBank
from reachaq.device.io_module_control import BOARD_FAULT_DETAIL, IoModuleControl
from reachaq.device.io_module_protocol import NUCLEO_H1_CHANNEL_MAP
from reachaq.device.io_module_supervisor import (
    IDLE_DISARM_S,
    MODULE_SILENT_S,
    ON_TIME_TICK_S,
    STALE_THREAD_S,
    IoModuleSupervisor,
)
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind

BOARD = 8
#: Most tests step in quarter seconds: unlike 0.1 they add up exactly, and they are all on time.
STEP_S = 0.25


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeJc:
    """The frames a control sends, recorded. 0 is what a frame that was queued returns."""

    def __init__(self):
        self.pwm = []
        self.writes = []
        self.time_syncs = []
        self.estops = []

    def EStop(self, enable, dst_id):
        self.estops.append((enable, dst_id))
        return 0

    def PwmSet(self, dst_id, channel, duty_permyriad, period_us, uuid):
        self.pwm.append((dst_id, channel, duty_permyriad, period_us, uuid))
        return 0

    def GPIOWrite(self, dst_id, instance, gpio_idx, state, uuid):
        self.writes.append((dst_id, instance, gpio_idx, state, uuid))
        return 0

    def TimeSync(self, dst_id, request_id, host_send_perf_ns):
        self.time_syncs.append(request_id)
        return 0


class FakeLease:
    """What the supervisor uses of a ``HeartbeatLease``. ``active`` is the host's intent, as in the
    real one, and a renew of a stopped lease does nothing."""

    def __init__(self, clock):
        self.clock = clock
        self.active = False
        self.starts = 0
        self.stops = 0
        self.renewed_at = []
        self.renew_error = None

    def start(self):
        self.starts += 1
        self.active = True

    def renew(self):
        if self.renew_error is not None:
            raise self.renew_error
        if self.active:
            self.renewed_at.append(self.clock())

    def stop(self):
        self.stops += 1
        self.active = False


class Rig:
    """One IO module in a bank, its supervisor, and all that the supervisor reads, on one clock."""

    def __init__(self, *, capabilities=0x37):
        self.clock = FakeClock()
        self.jc = FakeJc()
        self.lease = FakeLease(self.clock)
        self.bank = IoModuleBank(self.jc)
        self.board = self.bank.board(BOARD)
        self.control = IoModuleControl(self.board, self.jc, NUCLEO_H1_CHANNEL_MAP, lease=self.lease,
                                       max_on_cap_s=10.0, now=self.clock)
        self.board.control = self.control
        self.control.set_commands_allowed(True, "test")
        self.board.capabilities = capabilities
        self.reader_at = self.clock.now
        self.writer_at = self.clock.now
        self.posted = []
        self.capability_requests = []
        self.sync_requests = []
        self.sync_answer = True
        self.supervisor = IoModuleSupervisor(
            self.bank, reader_stamp=lambda: self.reader_at, writer_stamp=lambda: self.writer_at,
            post=self.posted.append, request_capabilities=self._capabilities_requested,
            request_clock_sync=self._sync_requested, now=self.clock,
        )

    def _capabilities_requested(self, address):
        self.capability_requests.append((address, self.clock.now))
        return True

    def _sync_requested(self, address):
        self.sync_requests.append((address, self.clock.now))
        return self.sync_answer

    def step(self, seconds=STEP_S, *, reader=True, writer=True, module=True):
        """``seconds`` pass with whatever is named still alive in them, and then one tick comes."""
        self.clock.now += seconds
        if reader:
            self.reader_at = self.clock.now
        if writer:
            self.writer_at = self.clock.now
        if module:
            self.board.last_frame_host_perf = self.clock.now
        self.supervisor.tick()

    def run(self, seconds, **alive):
        for _ in range(round(seconds / STEP_S)):
            self.step(**alive)

    def read(self, frame):
        """A frame read the way the CAN reader reads it, stamped on this clock."""
        frame.index = int(self.clock.now * 1e9)
        return self.bank.translate(frame)

    def ack(self, error=0):
        """The board's ACK for the last PWM_SET."""
        return self.read(ack_frame(self.jc.pwm[-1][-1], error))

    def armed(self):
        """The lease is running and the board has answered it, so a non-zero duty goes at once."""
        self.lease.active = True
        self.board.echo_seen.set()

    def turn_on(self, channel="PWR1", duty=2500, max_on_s=5.0):
        """An output the board has accepted."""
        self.armed()
        self.control.set_power(channel, duty, max_on_s=max_on_s)
        assert self.ack().outcome == "ok"

    @property
    def offs(self):
        return [frame for frame in self.jc.pwm if frame[2] == 0]

    @property
    def ons(self):
        return [frame for frame in self.jc.pwm if frame[2] != 0]

    @property
    def states(self):
        return [source for source in self.posted if isinstance(source, IoModuleState)]

    @property
    def state(self):
        return self.states[-1]

    def results(self, outcome):
        return [source for source in self.posted
                if isinstance(source, IoCommandResult) and source.outcome == outcome]


# --- Renewal ------------------------------------------------------------------------------------

def test_renews_every_second_while_any_output_is_on():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)

    rig.run(8.0)

    gaps = [later - earlier for earlier, later in zip(rig.lease.renewed_at, rig.lease.renewed_at[1:])]
    assert len(gaps) == 7 and set(gaps) == {1.0}
    assert rig.lease.active


def test_a_lease_is_renewed_on_sight_since_the_supervisor_may_have_been_stalled_when_it_began():
    rig = Rig()
    rig.turn_on()

    rig.step()

    assert len(rig.lease.renewed_at) == 1


def test_no_lease_means_no_renewal_and_none_is_started():
    rig = Rig()

    rig.run(3.0)

    assert rig.lease.renewed_at == [] and rig.lease.starts == 0


def test_renew_reaches_the_real_lease_and_never_brings_back_a_stopped_one():
    class Task:
        starts = 0

        def start(self):
            Task.starts += 1

        def stop(self):
            pass

    class Jc(FakeJc):
        def start_heartbeat_task(self, address, period_s, lease_s):
            return Task()

    bank = IoModuleBank(Jc())
    board = bank.board(BOARD)
    clock = FakeClock()
    supervisor = IoModuleSupervisor(bank, reader_stamp=clock, writer_stamp=clock, post=lambda s: None,
                                    request_capabilities=lambda a: True, request_clock_sync=lambda a: True,
                                    now=clock)
    board.control.lease.start()

    supervisor.tick()
    assert Task.starts == 1

    board.control.lease.stop()
    clock.now += 2.0
    supervisor.tick()
    assert Task.starts == 1 and not board.control.lease.active


def test_a_renew_that_raises_stops_the_lease_and_goes_failed():
    rig = Rig()
    rig.turn_on()
    rig.step()
    rig.lease.renew_error = OSError("the BCM socket is closed")

    rig.step(1.0)

    assert not rig.lease.active
    assert "renew" in rig.state.detail and "BCM socket" in rig.state.detail


# --- The two-tick rule --------------------------------------------------------------------------

def test_supervisor_stall_is_not_read_as_dead_threads():
    rig = Rig()
    rig.turn_on()
    rig.step()
    renewed = len(rig.lease.renewed_at)

    # The stall: this tick is the first to run, and finds every stamp 3 s old.
    rig.step(3.0, reader=False, writer=False, module=False)

    assert rig.lease.active and len(rig.lease.renewed_at) == renewed + 1

    rig.step(0.1)  # now the threads have run

    assert rig.lease.active
    assert rig.board.failure == ""
    assert all(state.detail == "" and not state.silent for state in rig.states)


def test_a_tick_late_after_a_stall_is_never_the_deciding_tick():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()

    stale = {"reader": False, "writer": False, "module": False}
    rig.step(3.0, **stale)  # late: it does not count
    rig.step(0.1, **stale)  # on time: the first
    assert rig.lease.active

    rig.step(0.1, **stale)  # on time: the second
    assert not rig.lease.active


def test_ticks_further_apart_than_on_time_never_decide():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.reader_at = rig.clock.now - 10.0

    for _ in range(5):
        rig.step(ON_TIME_TICK_S + 0.01, reader=False)

    assert rig.lease.active and rig.board.failure == ""


def test_ticks_exactly_on_time_decide():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.reader_at = rig.clock.now - 10.0

    rig.step(ON_TIME_TICK_S, reader=False)
    assert rig.lease.active
    rig.step(ON_TIME_TICK_S, reader=False)

    assert not rig.lease.active


def test_ticks_brought_early_by_a_wake_do_not_decide_a_gate():
    # Ticks a moment apart give the threads no time to run, so to a gate they are one tick.
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.reader_at = rig.clock.now - 10.0
    rig.step(0.1, reader=False)

    for _ in range(6):
        rig.step(0.001, reader=False)

    assert rig.lease.active

    rig.step(0.1, reader=False)
    assert not rig.lease.active


def test_a_gate_that_passes_between_two_failures_starts_its_count_again():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()

    for _ in range(4):
        rig.reader_at = rig.clock.now - STALE_THREAD_S
        rig.step(0.1, reader=False)  # fails
        rig.step(0.1)  # passes

    assert rig.lease.active


def test_a_late_tick_between_two_failures_starts_the_count_again():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.reader_at = rig.clock.now - 10.0

    rig.step(0.1, reader=False)  # the first
    rig.step(ON_TIME_TICK_S + 0.1, reader=False)  # late, so the threads may have been stalled too
    rig.step(0.1, reader=False)  # the first again

    assert rig.lease.active


def test_the_very_first_tick_counts_as_on_time():
    # Nothing came before it to be late after.
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.reader_at = rig.clock.now - 10.0

    rig.supervisor.tick()
    assert rig.lease.active
    rig.step(0.1, reader=False)

    assert not rig.lease.active


# --- What stops the lease -----------------------------------------------------------------------

def test_stale_reader_stops_the_lease_after_two_on_time_ticks():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.reader_at = rig.clock.now - 2.0

    rig.step(0.1, reader=False)  # 2.1 s old, and one tick is not enough
    assert rig.lease.active and rig.board.failure == ""

    rig.step(0.1, reader=False)

    assert not rig.lease.active
    assert "reader" in rig.state.detail
    assert rig.state.heartbeat_active is False


def test_stale_writer_stops_the_lease():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.writer_at = rig.clock.now - 2.0

    rig.step(0.1, writer=False)
    assert rig.lease.active

    rig.step(0.1, writer=False)

    assert not rig.lease.active
    assert "command" in rig.state.detail


def test_a_stamp_younger_than_the_limit_passes():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()

    for _ in range(3):
        rig.reader_at = rig.clock.now - (STALE_THREAD_S - 0.2)
        rig.writer_at = rig.reader_at
        rig.step(0.1, reader=False, writer=False)

    assert rig.lease.active


def test_a_nan_stamp_counts_as_stale():
    # DeviceConnection's reader stamp is NaN once its thread is gone.
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.reader_at = math.nan

    rig.step(0.1, reader=False)
    rig.step(0.1, reader=False)

    assert not rig.lease.active and "reader" in rig.state.detail


def test_an_unset_reader_stamp_fails_closed_with_a_log_line(caplog):
    rig = Rig()
    rig.supervisor.reader_stamp = None
    rig.turn_on(max_on_s=10.0)

    with caplog.at_level(logging.ERROR):
        rig.step(0.1)
        rig.step(0.1)
        rig.step(0.1)

    assert not rig.lease.active
    assert "reader" in rig.state.detail and "not set" in rig.state.detail
    assert len([r for r in caplog.records if "reader" in r.getMessage()]) == 1


def test_silent_module_stops_the_lease():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.board.last_frame_host_perf = rig.clock.now - MODULE_SILENT_S

    rig.step(0.1, module=False)
    assert rig.lease.active and not rig.state.silent

    rig.step(0.1, module=False)

    assert not rig.lease.active
    assert rig.state.silent and rig.state.detail == "module silent"
    # Its lease stopped, so the board turns the output off by itself; the deadline still sends the off.
    assert rig.control.duties == (0, 0, 0, 0)
    assert rig.control.pending_deadlines


def test_claps_alone_do_not_keep_a_module_from_going_silent():
    # A timekeeper whose thread has stopped can go on clapping from its timer: 12 s of lease, without this.
    rig = Rig()
    interface = CanInterface(required_targets=(Target.PELLET_DEVICE,),
                             can_transport=CanTransportConfiguration(kind="socketcan"))
    interface._io_modules = rig.bank
    rig.turn_on(max_on_s=10.0)
    rig.step()
    clap = io_frame(JerryCANCmdType.SYNC_CLAP, kind=JerryCANTimestampKind.TX_QUEUE)

    for _ in range(8):
        clap.index = int(rig.clock.now * 1e9)
        interface._translate(clap)
        rig.step(module=False)

    assert not rig.lease.active
    assert rig.state.silent and rig.state.detail == "module silent"


def test_silence_is_not_believed_while_the_reader_is_behind():
    # 1.5 s behind is under the reader's own limit, and every module would look silent.
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.board.last_frame_host_perf = rig.clock.now - 1.5
    rig.reader_at = rig.clock.now - 1.5

    rig.step(0.1, reader=False, module=False)
    rig.step(0.1, reader=False, module=False)

    assert rig.lease.active and rig.board.failure == "" and not rig.state.silent


def test_a_reader_back_from_a_stall_gets_two_ticks_to_read_what_it_missed():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.board.last_frame_host_perf = rig.clock.now - 1.5
    rig.reader_at = rig.clock.now - 1.5
    rig.step(0.1, reader=False, module=False)

    rig.step(0.1, module=False)  # looping again, and it has not reached a frame yet
    rig.step(0.1)  # now it has

    assert rig.lease.active and not rig.state.silent


def test_a_module_that_has_never_sent_a_frame_is_not_silent():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.board.last_frame_host_perf = None

    rig.run(3.0, module=False)

    assert rig.lease.active and not rig.state.silent and rig.state.detail == ""


def test_silence_with_no_lease_is_state_and_nothing_else():
    rig = Rig()
    rig.step()
    rig.board.last_frame_host_perf = rig.clock.now - MODULE_SILENT_S

    rig.step(0.1, module=False)
    rig.step(0.1, module=False)

    assert rig.state.silent and rig.state.detail == ""
    assert rig.lease.stops == 0

    rig.step(0.1)  # a frame comes

    assert not rig.state.silent


def test_gates_do_not_apply_without_a_lease():
    rig = Rig()
    rig.reader_at = rig.clock.now - 10.0
    rig.writer_at = rig.clock.now - 10.0

    rig.run(2.0, reader=False, writer=False)

    assert rig.board.failure == "" and rig.state.detail == "" and rig.lease.stops == 0


def test_a_lease_started_while_a_gate_is_failed_stops_at_the_next_tick():
    rig = Rig()
    rig.reader_at = rig.clock.now - 10.0
    rig.run(1.0, reader=False)

    future = rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.step(0.1, reader=False)

    assert not rig.lease.active
    assert "reader" in rig.state.detail
    assert future.result(timeout=0).refusal == "no_echo"
    assert rig.jc.pwm == []


def test_a_failure_stays_until_a_caller_starts_a_new_lease():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.board.last_frame_host_perf = rig.clock.now - MODULE_SILENT_S
    rig.step(0.1, module=False)
    rig.step(0.1, module=False)
    assert rig.state.detail == "module silent"

    rig.run(2.0)  # the module is back, and the outputs it lost stay lost
    assert not rig.state.silent and rig.state.detail == "module silent"
    assert rig.lease.starts == 0

    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.step()

    assert rig.lease.active and rig.state.detail == ""


def test_a_board_fault_is_in_the_states_detail_until_the_board_resets():
    # The recorder reads the detail, and the lease this cost stays stopped: every non-zero is refused from now on.
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=1000))
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.ack(-5)

    rig.step()

    assert rig.state.board_fault and rig.state.detail == BOARD_FAULT_DETAIL
    assert not rig.lease.active

    rig.read(sampled_gpio_read_frame(0, board_us=1000, boot_id=0xB008))
    rig.step()

    assert not rig.state.board_fault and rig.state.detail == ""


def test_the_board_saying_its_heartbeat_timed_out_is_outputs_may_be_off():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.control.set_power("PWR2", 2500, max_on_s=5.0)

    rig.ack(-116)
    rig.step()

    assert not rig.lease.active
    assert rig.control.duties == (0, 0, 0, 0)
    assert "outputs may be off" in rig.state.detail


# --- Deadlines ----------------------------------------------------------------------------------

def test_deadline_sends_off_then_stops_if_unacked():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)

    rig.run(4.75)
    assert rig.offs == []

    for tries in (1, 2, 3):
        rig.step()
        assert len(rig.offs) == tries and rig.lease.active

    rig.step()

    assert not rig.lease.active
    assert "PWR1" in rig.state.detail
    assert len(rig.offs) == 3
    assert [frame[1] for frame in rig.offs] == [0, 0, 0]


def test_after_giving_up_nothing_more_is_sent():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)

    rig.run(20.0)

    assert len(rig.offs) == 3 and len(rig.ons) == 1
    assert rig.lease.starts == 0


def test_the_tries_are_a_quarter_second_apart_however_often_it_ticks():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.run(1.0)
    assert len(rig.offs) == 1

    rig.step(0.125)
    assert len(rig.offs) == 1

    rig.step(0.125)
    assert len(rig.offs) == 2


def test_any_try_being_acked_ends_the_tries():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)
    rig.run(5.25)
    assert len(rig.offs) == 2

    rig.ack()
    rig.run(5.0)

    assert len(rig.offs) == 2
    assert rig.lease.active and rig.board.failure == ""


def _gave_up_on(rig, *channels):
    """Outputs the board has accepted and has then answered none of its offs for."""
    for channel in channels:
        rig.turn_on(channel, max_on_s=5.0)
    rig.run(6.0)
    assert not rig.lease.active
    assert len(rig.offs) == 3 * len(channels)


def test_no_lease_starts_while_an_off_stands_unanswered():
    # That output may still be on: its first HEARTBEAT would restart the board's 2 s timer, and keep it on
    # past its bound.
    rig = Rig()
    _gave_up_on(rig, "PWR1")

    result = rig.control.set_power("PWR2", 2500, max_on_s=5.0).result(timeout=0)

    assert (result.outcome, result.refusal, result.uuid) == ("refused", "no_echo", 0)
    assert rig.lease.starts == 0 and not rig.lease.active
    assert len(rig.ons) == 1
    rig.step()
    assert result in rig.posted
    assert "PWR1" in rig.state.detail


def test_an_off_the_board_answers_lifts_the_refusal():
    rig = Rig()
    _gave_up_on(rig, "PWR1")

    rig.control.set_power("PWR1", 0)
    rig.ack()
    future = rig.control.set_power("PWR2", 2500, max_on_s=5.0)  # with no tick since

    assert not future.done()
    assert rig.lease.starts == 1
    rig.step()
    assert rig.lease.active and rig.state.detail == ""


def test_a_new_boot_lifts_the_refusal():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=1000))  # the boot a later new boot differs from
    _gave_up_on(rig, "PWR1")

    rig.read(sampled_gpio_read_frame(0, board_us=1000, boot_id=0xB008))
    future = rig.control.set_power("PWR2", 2500, max_on_s=5.0)

    assert not future.done()
    assert rig.lease.starts == 1


def test_the_refusal_stands_until_every_output_given_up_on_is_answered():
    rig = Rig()
    _gave_up_on(rig, "PWR1", "PWR2")

    rig.control.set_power("PWR1", 0)
    rig.ack()

    assert rig.control.set_power("PWR3", 2500, max_on_s=5.0).result(timeout=0).refusal == "no_echo"
    rig.control.set_power("PWR2", 0)
    rig.ack()
    assert not rig.control.set_power("PWR3", 2500, max_on_s=5.0).done()


def test_an_off_lost_without_its_ack_does_not_lift_the_refusal():
    rig = Rig()
    _gave_up_on(rig, "PWR1")

    rig.control.set_power("PWR1", 0)  # no answer
    rig.run(1.0)

    assert rig.control.set_power("PWR2", 2500, max_on_s=5.0).result(timeout=0).refusal == "no_echo"
    assert rig.lease.starts == 0


def test_a_request_waiting_for_the_echo_when_the_tries_end_is_refused_and_sends_nothing():
    rig = Rig()
    rig.turn_on("PWR1", max_on_s=0.5)
    rig.run(0.75)
    assert len(rig.offs) == 2
    rig.board.forget_echo()
    waiting = rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    assert not waiting.done()

    rig.run(0.5)

    assert len(rig.offs) == 3 and "PWR1" in rig.board.failure
    assert waiting.result(timeout=0).refusal == "no_echo"
    assert len(rig.ons) == 1 and not rig.lease.active


def test_an_off_answered_just_before_it_was_given_up_on_leaves_nothing_standing():
    # The supervisor read the deadline, then the reader's ACK took it away.
    rig = Rig()
    rig.turn_on("PWR1", max_on_s=5.0)
    due_at = rig.control.pending_deadlines[0]
    rig.control.set_power("PWR1", 0)
    rig.ack()
    assert rig.control.pending_deadlines == {}

    rig.control.give_up_off(0, due_at)

    assert not rig.control.set_power("PWR2", 2500, max_on_s=5.0).done()


def test_giving_up_on_a_deadline_since_replaced_says_nothing_of_the_new_one():
    rig = Rig()
    rig.turn_on("PWR1", max_on_s=5.0)
    due_at = rig.control.pending_deadlines[0]
    rig.step()
    rig.turn_on("PWR1", max_on_s=5.0)

    rig.control.give_up_off(0, due_at)

    assert not rig.control.set_power("PWR2", 2500, max_on_s=5.0).done()


def test_deadline_off_acked_keeps_lease_for_idle():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)
    rig.run(5.0)
    assert len(rig.offs) == 1

    rig.ack()
    assert rig.control.duties == (0, 0, 0, 0) and rig.control.pending_deadlines == {}
    renewed = len(rig.lease.renewed_at)

    rig.run(IDLE_DISARM_S - STEP_S)
    assert rig.lease.active
    assert len(rig.lease.renewed_at) >= renewed + 29  # or a non-zero in the window finds no heartbeat

    rig.step()
    assert rig.lease.active

    rig.step()
    assert not rig.lease.active
    assert rig.board.failure == "" and rig.state.detail == ""


def test_idle_disarm_after_30_s_of_all_zero():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.control.set_power("PWR1", 0)
    rig.ack()
    rig.step()  # the first tick to see it all off

    rig.run(IDLE_DISARM_S - STEP_S)
    assert rig.lease.active

    rig.step()

    assert not rig.lease.active and rig.lease.stops == 1
    assert rig.state.detail == "" and rig.state.heartbeat_active is False
    assert rig.offs == [rig.jc.pwm[-1]]  # and nothing is sent for it


def test_idle_disarm_asks_the_control_to_check_and_stop_in_one_step():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.control.set_power("PWR1", 0)
    rig.ack()
    rig.run(IDLE_DISARM_S)
    rig.control.stop_lease_if_quiet = mock.Mock(return_value=False)  # a caller got in first

    rig.step()

    rig.control.stop_lease_if_quiet.assert_called_once_with()
    assert rig.lease.active  # and that caller's output starts the window again

    rig.run(IDLE_DISARM_S - STEP_S)
    rig.control.stop_lease_if_quiet.assert_called_once_with()


def test_an_output_coming_on_starts_the_idle_window_again():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.control.set_power("PWR1", 0)
    rig.ack()
    rig.run(IDLE_DISARM_S - 1.0)

    rig.turn_on(max_on_s=2.0)
    rig.run(1.75)
    rig.control.set_power("PWR1", 0)
    rig.ack()
    rig.run(IDLE_DISARM_S - 1.0)

    assert rig.lease.active


def test_a_request_waiting_for_the_echo_is_not_idle():
    # The lease it started must not be stopped under it, however long the idle window has run.
    rig = Rig()
    rig.armed()
    rig.board.echo_seen.clear()
    rig.run(IDLE_DISARM_S)

    rig.step(STEP_S / 2)
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert rig.control.outputs_quiet is False
    rig.step(STEP_S / 2)

    assert rig.lease.active


def test_an_output_whose_ack_was_lost_is_not_idle():
    # Its stored duty is 0, but it is most likely on.
    rig = Rig()
    rig.armed()
    rig.run(IDLE_DISARM_S)

    rig.step(STEP_S / 2)
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)  # no ACK comes
    rig.step(STEP_S / 2)

    assert rig.control.duties == (0, 0, 0, 0)
    assert rig.lease.active


def test_pulse_power_off_is_timed_by_deadline():
    rig = Rig()
    rig.armed()
    rig.control.pulse_power("PWR2", 5000, 1.0)
    rig.ack()

    rig.run(0.75)
    assert rig.offs == []

    rig.step()
    assert [(frame[1], frame[2]) for frame in rig.offs] == [(1, 0)]

    rig.ack()
    rig.run(2.0)
    assert len(rig.offs) == 1 and rig.control.pending_deadlines == {}


def test_a_later_on_with_a_later_deadline_starts_its_own_tries():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.run(1.0)
    assert len(rig.offs) == 1

    rig.turn_on(max_on_s=3.0)
    rig.run(2.75)
    assert len(rig.offs) == 1

    rig.run(0.75)
    assert len(rig.offs) == 4


def test_a_deadline_past_due_with_the_lease_stopped_still_sends_the_off():
    rig = Rig()
    rig.turn_on("PWR1", max_on_s=2.0)
    rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    rig.ack(-116)  # every duty 0, lease stopped, and PWR1 may not be off for all the host knows
    assert not rig.lease.active and rig.control.duties == (0, 0, 0, 0)

    rig.run(2.0)

    assert [frame[1] for frame in rig.offs] == [0]

    rig.ack()
    assert rig.control.pending_deadlines == {}


def test_deadline_is_not_put_off_by_a_stall():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.step()

    rig.step(3.0)

    assert len(rig.offs) == 1


# --- What no frame and no caller sets off -------------------------------------------------------

def test_awaiting_echo_request_sent_on_the_next_tick_after_echo():
    rig = Rig()
    future = rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.step(0.1)
    assert rig.jc.pwm == []

    rig.read(io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", kind=JerryCANTimestampKind.TX_QUEUE))
    assert rig.jc.pwm == []

    rig.step(0.1)

    assert [(frame[1], frame[2]) for frame in rig.jc.pwm] == [(0, 2500)]
    assert not future.done()


def test_a_request_never_answered_with_an_echo_is_refused_through_the_outbox():
    rig = Rig()
    future = rig.control.set_power("PWR1", 2500, max_on_s=5.0)

    rig.run(0.5)

    assert future.result(timeout=0).refusal == "no_echo"
    assert rig.results("refused") == [future.result(timeout=0)]


def test_a_lost_ack_reaches_post():
    rig = Rig()
    future = rig.control.set_ttl("TTL1", True)

    rig.step()
    rig.step()

    assert rig.results("ack_lost") == [future.result(timeout=0)]


def test_each_tick_wires_the_control_to_wake_it():
    rig = Rig()

    rig.step()

    assert rig.control.wake_supervisor == rig.supervisor.wake


def test_capabilities_retried_until_answered_and_on_new_boot():
    rig = Rig(capabilities=None)

    rig.run(3.0)

    assert [at - 100.0 for _, at in rig.capability_requests] == [0.25, 1.25, 2.25]
    assert all(address == BOARD for address, _ in rig.capability_requests)

    rig.read(io_frame(JerryCANCmdType.CAPABILITIES_RESPONSE, struct.pack("<BII", 1, 0x37, 0xB007),
                      kind=JerryCANTimestampKind.TX_QUEUE))
    assert rig.board.capabilities == 0x37
    asked = len(rig.capability_requests)

    rig.run(5.0)
    assert len(rig.capability_requests) == asked

    rig.read(sampled_gpio_read_frame(0, board_us=50, boot_id=0xB008))
    assert rig.board.capabilities is None and rig.board.wire_schema_version is None

    rig.step()

    assert len(rig.capability_requests) == asked + 1


def test_the_answer_that_tells_of_a_new_boot_is_kept():
    rig = Rig(capabilities=None)
    rig.read(sampled_gpio_read_frame(0, board_us=50))

    rig.read(io_frame(JerryCANCmdType.CAPABILITIES_RESPONSE, struct.pack("<BII", 1, 0x17, 0xB008),
                      kind=JerryCANTimestampKind.TX_QUEUE, boot_id=0xB008))

    assert rig.board.capabilities == 0x17 and rig.board.boot_id == 0xB008


def test_a_capabilities_request_that_does_not_go_is_tried_again_in_a_second():
    rig = Rig(capabilities=None)
    rig.supervisor._request_capabilities = lambda address: False

    rig.step()
    rig.supervisor._request_capabilities = rig._capabilities_requested
    rig.step()
    assert rig.capability_requests == []

    rig.run(1.0)

    assert len(rig.capability_requests) == 1


def test_time_sync_schedule_only_with_the_capability():
    rig = Rig(capabilities=None)
    rig.run(5.0)
    assert rig.sync_requests == []

    rig.board.capabilities = 0x15  # no bit 1
    rig.run(5.0)
    assert rig.sync_requests == []

    start = rig.clock.now + STEP_S
    rig.board.capabilities = 0x17
    rig.run(70.0)

    assert [at - start for _, at in rig.sync_requests] == [0.0, 1.0, 2.0, 3.0, 4.0, 34.0, 64.0]
    assert all(address == BOARD for address, _ in rig.sync_requests)


def test_time_sync_schedule_starts_over_on_a_new_boot():
    rig = Rig()
    rig.board.boot_id = 0xB007
    rig.run(40.0)
    assert len(rig.sync_requests) == 6

    rig.board.boot_id = 0xB008
    rig.run(5.0)

    assert len(rig.sync_requests) == 11


def test_a_time_sync_that_does_not_go_is_not_counted():
    rig = Rig()
    rig.sync_answer = False
    rig.run(10.0)
    assert len(rig.sync_requests) == 10

    rig.sync_answer = True
    rig.run(5.0)

    assert len(rig.sync_requests) == 15


def test_module_state_posted_on_change_only():
    rig = Rig()

    rig.run(2.0)
    assert len(rig.states) == 1
    assert rig.state.board_address == BOARD and rig.state.duties == (0, 0, 0, 0)

    rig.turn_on(duty=2500, max_on_s=10.0)
    rig.run(2.0)

    assert len(rig.states) == 2
    assert rig.state.duties == (2500, 0, 0, 0) and rig.state.heartbeat_active is True


def test_module_state_says_what_the_module_and_the_control_say():
    rig = Rig()
    rig.board.boot_id = 0xB007
    rig.board.wire_schema_version = 1
    rig.control.set_commands_allowed(False, "test")

    rig.step()

    state = rig.state
    assert (state.board_address, state.boot_id) == (BOARD, 0xB007)
    assert (state.capabilities, state.wire_schema_version) == (0x37, 1)
    assert (state.commands_allowed, state.heartbeat_active, state.period_us) == (False, False, None)
    assert (state.estop_latched, state.board_fault, state.silent, state.detail) == (False, False, False, "")


def test_outbox_is_posted_oldest_first_and_before_the_state():
    rig = Rig()
    first, second = IoCommandResult(board_address=BOARD, uuid=1), IoCommandResult(board_address=BOARD, uuid=2)
    rig.board.outbox.extend([first, second])

    rig.step()

    assert rig.posted == [first, second, rig.state]
    assert len(rig.board.outbox) == 0


def test_a_second_module_has_its_own_watch():
    rig = Rig()
    other = rig.bank.board(9)
    other.capabilities = 0x17
    other.last_frame_host_perf = rig.clock.now

    rig.turn_on(max_on_s=10.0)
    rig.step()
    other.last_frame_host_perf = rig.clock.now - MODULE_SILENT_S
    rig.step(0.1)
    rig.step(0.1)

    assert rig.lease.active
    assert {state.board_address: state.silent for state in rig.states} == {BOARD: False, 9: True}


# --- A bug in a tick ----------------------------------------------------------------------------

def test_tick_exceptions_stop_the_lease_and_are_logged(caplog):
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.control.service = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        rig.step()
        rig.step()
        rig.step()

    assert not rig.lease.active
    assert "supervisor" in rig.state.detail
    logged = [r for r in caplog.records if r.exc_info and r.exc_info[0] is ZeroDivisionError]
    assert len(logged) == 1  # not one a tick


def test_a_failing_tick_sends_the_offs_once_and_keeps_stopping_new_leases():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.control.service = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    rig.step()
    assert len(rig.offs) == 4  # every output, so that nothing waits the 2 s it need not

    rig.step()
    rig.step()
    assert len(rig.offs) == 4  # not four a tick

    future = rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.step()

    assert not rig.lease.active
    assert future.result(timeout=0).outcome == "superseded"


def test_a_failing_tick_sends_the_offs_with_no_lease_running_too():
    # The deadlines are what the bug may have stopped: an output on one may still be on.
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.lease.stop()
    rig.control.service = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    rig.step()

    assert len(rig.offs) == 4


def test_a_transient_tick_failure_does_not_stop_the_next_ticks():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.control.service = mock.Mock(side_effect=[ZeroDivisionError("a bug")])

    rig.step()
    del rig.control.service
    assert not rig.lease.active

    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.step()

    assert rig.lease.active and rig.state.detail == ""


def test_a_consumer_that_raises_costs_only_its_own_source(caplog):
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    first, second = IoCommandResult(board_address=BOARD, uuid=1), IoCommandResult(board_address=BOARD, uuid=2)
    rig.board.outbox.extend([first, second])
    seen = []

    def post(source):
        seen.append(source)
        if source is first:
            raise ValueError("a bug in a consumer")

    rig.supervisor._post = post

    with caplog.at_level(logging.ERROR):
        rig.step()

    assert seen[:2] == [first, second]
    assert rig.lease.active and rig.board.failure == ""  # a lost report leaves enforcement as it was
    assert rig.offs == []
    (logged,) = [r for r in caplog.records if r.exc_info and r.exc_info[0] is ValueError]
    assert "IoCommandResult" in logged.getMessage()


def test_a_consumer_that_always_raises_changes_nothing_but_what_it_is_told(caplog):
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.supervisor._post = mock.Mock(side_effect=ValueError("a bug in a consumer"))

    with caplog.at_level(logging.ERROR):
        rig.run(1.0)

    assert rig.supervisor._post.called
    assert rig.lease.active and rig.board.failure == ""
    assert [frame[1] for frame in rig.offs] == [0]  # the deadline still gets its off


def test_a_consumer_that_always_raises_is_logged_once_per_window_with_a_count(caplog):
    rig = Rig()
    rig.supervisor._post = mock.Mock(side_effect=ValueError("a bug in a consumer"))

    with caplog.at_level(logging.ERROR):
        for uuid in range(100):
            rig.board.outbox.append(IoCommandResult(board_address=BOARD, uuid=uuid))
            rig.step()  # 25 s

    logged = [r.getMessage() for r in caplog.records if r.exc_info and r.exc_info[0] is ValueError]
    assert len(logged) == 3
    # One a tick for 10 s, and the first tick's state, which came after its first line.
    assert "1 dropped" in logged[0] and "41 dropped" in logged[1]


def test_a_tick_survives_the_fail_safe_itself_failing():
    rig = Rig()
    rig.bank.boards = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    rig.step()
    rig.step()


# --- The thread ---------------------------------------------------------------------------------

def _threaded_rig():
    """A module on the real clock, whose stamps are always fresh, and a semaphore for each tick."""
    jc = FakeJc()
    jc.off_sent = threading.Event()
    send = jc.PwmSet

    def pwm_set(dst_id, channel, duty_permyriad, period_us, uuid):
        if duty_permyriad == 0:
            jc.off_sent.set()
        return send(dst_id, channel, duty_permyriad, period_us, uuid)

    jc.PwmSet = pwm_set
    bank = IoModuleBank(jc)
    board = bank.board(BOARD)
    lease = FakeLease(time.perf_counter)
    board.control = IoModuleControl(board, jc, NUCLEO_H1_CHANNEL_MAP, lease=lease, max_on_cap_s=10.0)
    board.control.set_commands_allowed(True, "test")
    board.capabilities = 0x15
    board.last_frame_host_perf = None
    posted = []
    supervisor = IoModuleSupervisor(bank, reader_stamp=time.perf_counter, writer_stamp=time.perf_counter,
                                    post=posted.append, request_capabilities=lambda a: True,
                                    request_clock_sync=lambda a: True)
    ticks = threading.Semaphore(0)
    tick = supervisor.tick

    def counted_tick():
        tick()
        ticks.release()

    supervisor.tick = counted_tick
    return supervisor, bank, board, jc, ticks, posted


def test_the_thread_is_a_named_daemon_and_stop_waits_for_it():
    supervisor, *_ = _threaded_rig()
    in_tick = threading.Event()

    def slow_tick():
        in_tick.set()
        time.sleep(0.1)

    supervisor.tick = slow_tick
    supervisor.start()
    thread = supervisor._thread
    assert in_tick.wait(timeout=5)

    supervisor.stop("test")

    assert not thread.is_alive()  # it was in a tick when it was told
    assert thread.name == "IoModuleSupervisor" and thread.daemon


def test_a_stuck_thread_does_not_hold_up_the_offs(caplog):
    supervisor, _bank, board, jc, _ticks, _posted = _threaded_rig()
    board.control.lease.active = True
    in_tick, release = threading.Event(), threading.Event()

    def stuck_tick():
        in_tick.set()
        release.wait(timeout=5)

    supervisor.tick = stuck_tick
    supervisor.start()
    assert in_tick.wait(timeout=5)
    thread = supervisor._thread

    try:
        with mock.patch.object(io_module_supervisor, "_THREAD_JOIN_S", 0.01), caplog.at_level(logging.WARNING):
            supervisor.stop("test")

        assert not board.control.lease.active
        assert sorted(frame[1] for frame in jc.pwm) == [0, 1, 2, 3]
        assert "still alive" in caplog.text
    finally:
        release.set()
        thread.join(timeout=5)


def test_a_stuck_thread_leaves_the_disconnect_its_budget(caplog):
    # ``DeviceConnection.join`` gives the whole disconnect 3 s, and the transport close raises past it.
    supervisor, _bank, _board, _jc, _ticks, _posted = _threaded_rig()
    in_tick, release = threading.Event(), threading.Event()

    def stuck_tick():
        in_tick.set()
        release.wait(timeout=10)

    supervisor.tick = stuck_tick
    supervisor.start()
    assert in_tick.wait(timeout=5)
    thread = supervisor._thread

    try:
        started = time.perf_counter()
        with caplog.at_level(logging.WARNING):
            supervisor.stop("test")
        assert time.perf_counter() - started < 2.0
        assert "still alive" in caplog.text
    finally:
        release.set()
        thread.join(timeout=5)


def test_the_answer_a_request_waits_for_sends_it_at_once():
    # With ticks a minute apart, only a wake from the answer can bring the frame.
    supervisor, _bank, board, jc, ticks, _posted = _threaded_rig()
    on_sent = threading.Event()
    send = jc.PwmSet

    def pwm_set(dst_id, channel, duty_permyriad, period_us, uuid):
        if duty_permyriad:
            on_sent.set()
        return send(dst_id, channel, duty_permyriad, period_us, uuid)

    jc.PwmSet = pwm_set
    with mock.patch.object(io_module_supervisor, "TICK_S", 60.0), mock.patch.object(
            io_module_control, "ECHO_WAIT_S", 60.0):
        supervisor.start()
        try:
            assert ticks.acquire(timeout=5)  # the first comes unasked
            board.control.set_power("PWR1", 2500, max_on_s=5.0)
            assert ticks.acquire(timeout=5)  # the one its wake brings, which finds no answer yet
            assert not on_sent.is_set()

            board.note_echo(1000)

            assert on_sent.wait(timeout=5)
        finally:
            supervisor.stop("test")


def test_wake_brings_a_tick_at_once():
    supervisor, _bank, _board, _jc, ticks, _posted = _threaded_rig()

    with mock.patch.object(io_module_supervisor, "TICK_S", 60.0):
        supervisor.start()
        try:
            assert ticks.acquire(timeout=5)  # the first comes unasked
            supervisor.wake()
            assert ticks.acquire(timeout=5)
        finally:
            supervisor.stop("test")


def test_a_deadline_is_timed_and_not_polled():
    # With ticks a minute apart, only the wait on the deadline can bring the off.
    supervisor, _bank, board, jc, ticks, _posted = _threaded_rig()
    board.control.lease.active = True
    board.echo_seen.set()

    with mock.patch.object(io_module_supervisor, "TICK_S", 60.0):
        supervisor.start()
        try:
            assert ticks.acquire(timeout=5)
            board.control.pulse_power("PWR1", 5000, 0.05)  # wakes it, and it learns of the deadline
            assert jc.off_sent.wait(timeout=5)
        finally:
            supervisor.stop("test")


def test_the_wait_is_short_of_the_tick_only_for_a_nearer_deadline():
    rig = Rig()
    rig.supervisor.tick()
    assert rig.supervisor._next_wait_s() == io_module_supervisor.TICK_S

    rig.turn_on(max_on_s=0.05)
    rig.supervisor.tick()

    assert rig.supervisor._next_wait_s() == pytest.approx(0.05)


def test_an_off_given_up_on_leaves_nothing_to_wait_for():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.run(2.0)
    assert not rig.lease.active and rig.control.pending_deadlines  # still pending, and past due

    assert rig.supervisor._next_wait_s() == io_module_supervisor.TICK_S


def test_a_tick_that_failed_leaves_nothing_to_wait_for():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.step()
    rig.control.service = mock.Mock(side_effect=ZeroDivisionError("a bug"))
    rig.clock.now += 5.0

    rig.supervisor.tick()

    assert rig.supervisor._next_wait_s() == io_module_supervisor.TICK_S


def test_stop_turns_everything_off_and_says_so():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.step()
    rig.board.outbox.append(IoCommandResult(board_address=BOARD, uuid=1))

    rig.supervisor.stop("test")

    assert not rig.lease.active
    assert [frame[1] for frame in rig.offs] == [0, 1, 2, 3]
    assert rig.state.heartbeat_active is False
    assert rig.board.failure == ""  # asked for, so not a failure
    assert len(rig.board.outbox) == 0


def test_stop_ends_what_is_still_open_and_posts_it():
    rig = Rig()
    rig.armed()
    ttl = rig.control.set_ttl("TTL1", True)
    on = rig.control.set_power("PWR1", 2500, max_on_s=5.0)

    rig.supervisor.stop("disconnect")

    # No tick will come to expire them, and a caller may be waiting.
    for future, command in ((ttl, "ttl"), (on, "pwm")):
        result = future.result(timeout=0)
        assert (result.outcome, result.command, result.refusal, result.error) == ("disconnected", command, None, 0)
        assert result in rig.posted
    assert len(rig.results("disconnected")) == 6  # with the four offs stop itself sent
    assert len(rig.board.outbox) == 0
    assert rig.control.requests.expire() == []


def test_stop_ends_a_request_that_came_in_behind_its_offs():
    rig = Rig()
    futures = []
    stop_all = rig.bank.stop_all

    def stop_all_with_a_caller_behind_it(reason):
        stop_all(reason)
        futures.append(rig.control.set_power("PWR1", 2500, max_on_s=5.0))

    rig.bank.stop_all = stop_all_with_a_caller_behind_it
    assert rig.lease.active is False

    rig.supervisor.stop("disconnect")

    result = futures[0].result(timeout=0)
    assert (result.outcome, result.uuid) == ("disconnected", 0)
    assert result in rig.posted
    assert not rig.lease.active  # what it started, with no supervisor left to renew or stop it
    assert rig.ons == []


def test_the_last_state_of_a_connection_reads_every_duty_off():
    # The offs of the stop end as ``disconnected``, so nothing else would say so, and a session's last row would
    # read the output on. The lease has stopped: it is off within 2 s.
    rig = Rig()
    rig.turn_on("PWR1", max_on_s=5.0)
    rig.step()
    assert rig.state.duties == (2500, 0, 0, 0)

    rig.supervisor.stop("disconnect")

    assert rig.state.duties == (0, 0, 0, 0)
    assert not rig.state.heartbeat_active
    assert set(rig.control.pending_deadlines) == {0}
    assert [result.command for result in rig.results("disconnected")].count("pwm") == 4


def test_a_request_behind_the_end_of_a_connection_is_not_left_open():
    rig = Rig()
    rig.supervisor.stop("disconnect")

    result = rig.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0)

    assert (result.outcome, result.uuid) == ("disconnected", 0)
    assert rig.lease.starts == 0 and rig.ons == []


def test_stop_goes_on_past_a_module_it_cannot_close(caplog):
    rig = Rig()
    other = rig.bank.board(9)
    other.control.set_commands_allowed(True, "test")
    open_on_the_other = other.control.set_ttl("TTL1", True)
    rig.control.end_pending = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        rig.supervisor.stop("disconnect")

    assert open_on_the_other.result(timeout=0).outcome == "disconnected"
    assert "IO module 8" in caplog.text


def test_stop_acts_once():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)

    rig.supervisor.stop("test")
    rig.supervisor.stop("test")

    assert len(rig.offs) == 4


def test_stop_never_raises():
    rig = Rig()
    rig.supervisor._post = mock.Mock(side_effect=ValueError("a bug in a consumer"))
    rig.board.outbox.append(IoCommandResult(board_address=BOARD, uuid=1))

    rig.supervisor.stop("test")


def test_stop_from_the_supervisors_own_thread_does_not_join_itself(caplog):
    supervisor, _bank, board, _jc, _ticks, posted = _threaded_rig()
    board.outbox.append(IoCommandResult(board_address=BOARD, uuid=1))
    supervisor._post = lambda source: supervisor.stop("a consumer shut the device down")

    with caplog.at_level(logging.ERROR):
        supervisor.start()
        thread = supervisor._thread
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert "dropped" not in caplog.text  # a thread joining itself raises, and that post would have been lost


def test_an_exception_in_the_thread_does_not_end_it():
    supervisor, _bank, board, _jc, ticks, _posted = _threaded_rig()
    board.control.lease.active = True
    board.control.service = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    supervisor.start()
    try:
        assert ticks.acquire(timeout=5)
        assert ticks.acquire(timeout=5)
        assert supervisor._thread.is_alive()
        assert not board.control.lease.active
    finally:
        supervisor.stop("test")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_the_thread_dying_stops_every_lease():
    supervisor, bank, board, _jc, _ticks, _posted = _threaded_rig()
    board.control.lease.active = True
    supervisor.tick = mock.Mock(side_effect=SystemExit)

    supervisor.start()
    supervisor._thread.join(timeout=5)

    assert not supervisor._thread.is_alive()
    assert not board.control.lease.active


# --- The bank -----------------------------------------------------------------------------------

def test_stop_all_runs_on_every_board_and_one_failing_does_not_stop_the_rest(caplog):
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    other = rig.bank.board(9)
    rig.control.all_power_off = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        rig.bank.stop_all("test")

    rig.control.all_power_off.assert_called_once_with("test")
    assert not rig.lease.active  # the offs are one way to an output off, and this is the other
    assert [frame[0] for frame in rig.jc.pwm if frame[0] == other.address] == [9, 9, 9, 9]
    assert "IO module 8" in caplog.text


def test_estop_all_latches_every_board_and_one_failing_does_not_stop_the_rest(caplog):
    rig = Rig()
    other = rig.bank.board(9)
    other.control.lease = FakeLease(rig.clock)
    other.control.lease.active = True
    rig.control.estop = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        rig.bank.estop_all("test")

    rig.control.estop.assert_called_once_with("test")
    assert other.control.estop_latched
    assert not other.control.lease.active
    assert "IO module 8" in caplog.text


def test_estop_all_with_no_board_seen_sends_a_frame_to_each_address_a_module_can_have():
    jc = FakeJc()

    IoModuleBank(jc).estop_all("test")

    assert jc.estops == [(True, 8), (True, 9), (True, 10), (True, 11)]


def test_estop_all_with_no_board_seen_says_if_the_frame_did_not_go(caplog):
    jc = mock.Mock()
    jc.EStop.side_effect = OSError("no buffer space")
    with caplog.at_level(logging.ERROR):
        IoModuleBank(jc).estop_all("test")
    assert "ESTOP" in caplog.text

    caplog.clear()
    jc.EStop.side_effect = None
    jc.EStop.return_value = -105
    with caplog.at_level(logging.ERROR):
        IoModuleBank(jc).estop_all("test")
    assert "ESTOP" in caplog.text


def test_release_estop_all_releases_every_board():
    rig = Rig()
    other = rig.bank.board(9)
    rig.control.estop("test")
    other.control.estop("test")
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2)
    rig.jc.estops.clear()

    rig.bank.release_estop_all()

    assert not rig.control.estop_latched and not other.control.estop_latched
    assert rig.jc.estops == [(False, 8), (False, 9)]


def test_release_estop_all_with_no_board_seen_sends_a_frame_to_each_address():
    jc = FakeJc()

    IoModuleBank(jc).release_estop_all()

    assert jc.estops == [(False, 8), (False, 9), (False, 10), (False, 11)]


def test_release_estop_all_with_no_board_seen_says_if_the_frame_went():
    # It has no ACK and no board's latch to show it, so the answer is the caller's only word.
    jc = mock.Mock()
    jc.EStop.return_value = 0
    assert IoModuleBank(jc).release_estop_all() is True

    jc.EStop.return_value = -105
    assert IoModuleBank(jc).release_estop_all() is False

    jc.EStop.side_effect = OSError("no buffer space")
    assert IoModuleBank(jc).release_estop_all() is False


def test_release_estop_all_says_if_a_board_kept_its_latch():
    rig = Rig()
    other = rig.bank.board(9)
    rig.control.estop("test")
    other.control.estop("test")
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2)

    assert rig.bank.release_estop_all() is True

    rig.control.estop("test")
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2)
    rig.jc.EStop = mock.Mock(return_value=-105)

    assert rig.bank.release_estop_all() is False
    assert rig.control.estop_latched  # its frame could not go


def test_release_estop_all_goes_on_past_a_board_that_fails(caplog):
    rig = Rig()
    other = rig.bank.board(9)
    other.control.estop("test")
    rig.control.release_estop = mock.Mock(side_effect=ZeroDivisionError("a bug"))

    with caplog.at_level(logging.ERROR):
        rig.bank.release_estop_all()

    assert not other.control.estop_latched
    assert "IO module 8" in caplog.text


# --- CanDevice ----------------------------------------------------------------------------------

def _device(api=None, **kwargs):
    """A CanDevice with IO modules on SocketCAN, not open, whose modules send to a fake."""
    device = CanDevice(api=api, can_transport=CanTransportConfiguration(kind="socketcan"),
                       io_module_enabled=True, **kwargs)
    device.io_modules.jc = FakeJc()
    return device


class RecordingSupervisor:
    """Stands in for the real class, to see what ``CanDevice`` gives it and when."""
    instances = []

    def __init__(self, bank, **kwargs):
        self.bank = bank
        self.kwargs = kwargs
        self.reader_stamp = kwargs["reader_stamp"]
        RecordingSupervisor.instances.append(self)

    def start(self):
        RecordingSupervisor.events.append(("start", RecordingSupervisor.device._commands_handler_thread is not None))

    def stop(self, reason):
        device = RecordingSupervisor.device
        RecordingSupervisor.events.append(
            ("stop", reason, device._want_exit.is_set(), device._commands_handler_thread is not None))


@pytest.fixture
def recording(monkeypatch):
    RecordingSupervisor.instances = []
    RecordingSupervisor.events = []
    monkeypatch.setattr(can_device, "IoModuleSupervisor", RecordingSupervisor)
    return RecordingSupervisor


def test_connect_starts_it_after_the_command_thread_and_disconnect_stops_it_before_anything(recording):
    device = _device()
    recording.device = device

    device.connect()
    device.disconnect()

    assert recording.events == [("start", True), ("stop", "disconnect", False, True)]


def test_connect_forgets_when_the_modules_were_last_heard_before_its_supervisor_starts(recording, monkeypatch):
    # On the last connection's stamps a new supervisor would call every module silent, for no reason.
    device = _device()
    recording.device = device
    board = device.io_modules.board(BOARD)
    board.last_frame_host_perf = 1.0
    heard_at_start = []
    monkeypatch.setattr(recording, "start", lambda self: heard_at_start.append(board.last_frame_host_perf))

    device.connect()
    device.disconnect()

    assert heard_at_start == [None]


def test_connect_opens_what_the_last_connection_closed_before_its_supervisor_starts(recording, monkeypatch):
    # An off past its deadline is the new supervisor's first act, and it must be able to follow it.
    device = _device()
    recording.device = device
    board = device.io_modules.board(BOARD)
    board.control.end_pending()
    closed_at_start = []
    monkeypatch.setattr(recording, "start", lambda self: closed_at_start.append(board.control.closed))

    device.connect()
    device.disconnect()

    assert closed_at_start == [False]


def test_disconnect_twice_stops_it_once(recording):
    device = _device()
    recording.device = device

    device.connect()
    device.disconnect()
    device.disconnect()

    assert len([event for event in recording.events if event[0] == "stop"]) == 1


def test_reconnecting_makes_a_new_one(recording):
    device = _device()
    recording.device = device

    device.connect()
    device.connect()
    device.disconnect()

    assert len(recording.instances) == 2
    assert [event[0] for event in recording.events] == ["start", "stop", "start", "stop"]


def test_the_device_hands_it_its_stamps_its_requests_and_a_way_to_post(recording):
    received = []
    device = _device(DeviceApi(message_callback=lambda kind, message: received.append((kind, message))))
    recording.device = device
    stamp = lambda: 1.0  # noqa: E731

    device.set_reader_watchdog(stamp)
    device.connect()
    try:
        supervisor = recording.instances[0]
        interface = device.device_interface
        assert supervisor.bank is device.io_modules
        assert supervisor.reader_stamp is stamp
        assert supervisor.kwargs["writer_stamp"]() == device.writer_watchdog_perf_c
        assert supervisor.kwargs["request_capabilities"] == interface.request_capabilities
        assert supervisor.kwargs["request_clock_sync"] == interface.request_clock_sync
        state = IoModuleState(board_address=BOARD)
        supervisor.kwargs["post"](state)
        assert received == [(SystemStatusMessageKind.IO_MODULE_STATE, state)]
    finally:
        device.disconnect()


def test_a_reader_watchdog_set_after_connect_reaches_it(recording):
    device = _device()
    recording.device = device
    device.connect()
    stamp = lambda: 1.0  # noqa: E731

    device.set_reader_watchdog(stamp)

    assert recording.instances[0].reader_stamp is stamp
    device.disconnect()


@pytest.mark.parametrize("make", [
    lambda: CanDevice(force_emulation=True, required_targets=(Target.PELLET_DEVICE,)),
    lambda: CanDevice(can_transport=CanTransportConfiguration(kind="socketcan")),
])
def test_no_supervisor_without_io_modules(recording, make):
    device = make()
    recording.device = device

    device.set_reader_watchdog(lambda: 1.0)
    device.connect()
    device.disconnect()

    assert recording.instances == [] and recording.events == []


def _next_result(received, outcome):
    """The next IO command result with ``outcome`` the API is given, in real time."""
    deadline = time.perf_counter() + 5.0
    while True:
        kind, message = received.get(timeout=max(0.0, deadline - time.perf_counter()))
        if kind == SystemStatusMessageKind.IO_COMMAND_RESULT and message.outcome == outcome:
            return message


def test_io_ack_timeout_raises_no_can_failure():
    # The real path: a real CanDevice with its real supervisor thread takes a lost ACK from the
    # request table, through the outbox, to the API. The pellet must not notice.
    failures, shutdowns = [], []
    received = queue.Queue()
    device = _device(DeviceApi(message_callback=lambda kind, message: received.put((kind, message))),
                     failure_callback=failures.append, shutdown_callback=shutdowns.append)
    board = device.io_modules.board(BOARD)
    board.control.set_commands_allowed(True, "test")
    device.set_reader_watchdog(time.perf_counter)
    pellet_uuid = CanInterface.uuid()

    device.connect()
    try:
        future = board.control.set_ttl("TTL1", True)
        result = _next_result(received, "ack_lost")

        assert result is future.result(timeout=0)
        assert (result.board_address, result.command, result.channel) == (BOARD, "ttl", "TTL1")
        assert failures == [] and shutdowns == []
        assert CanInterface.uuid() == pellet_uuid
        for pending in device._boards_pending_ctx.values():
            assert pending.uuid is None and not pending.uuid_ack_timeout_engaged
        assert device._commands_handler_thread.is_alive()
    finally:
        device.disconnect()

    assert failures == [] and shutdowns == []


def test_disconnect_turns_the_outputs_off_on_the_real_thread():
    device = _device()
    board = device.io_modules.board(BOARD)
    jc = device.io_modules.jc
    board.control.lease = FakeLease(time.perf_counter)
    board.control.lease.active = True
    device.set_reader_watchdog(time.perf_counter)

    device.connect()
    thread = device._io_supervisor._thread
    assert thread.name == "IoModuleSupervisor" and thread.is_alive()

    device.disconnect()

    assert not thread.is_alive()
    assert not board.control.lease.active
    assert sorted(frame[1] for frame in jc.pwm if frame[2] == 0) == [0, 1, 2, 3]


def test_io_supervisor_running_is_true_from_connect_to_disconnect():
    device = _device()
    assert device.io_supervisor_running is False

    device.connect()
    assert device.io_supervisor_running is True

    supervisor = device._io_supervisor
    device.disconnect()
    assert device.io_supervisor_running is False
    assert supervisor.running is False


def test_io_supervisor_running_is_false_once_it_is_stopping():
    device = _device()
    device.connect()
    supervisor = device._io_supervisor
    assert supervisor.running

    supervisor.stop("test")

    assert device.io_supervisor_running is False
    device.disconnect()


def test_io_supervisor_running_is_false_from_the_moment_it_is_told_to_stop():
    # A request taken while it stops could wait for a thread about to end.
    device = _device()
    device.connect()
    supervisor = device._io_supervisor
    seen = []
    stop_all = device.io_modules.stop_all
    device.io_modules.stop_all = lambda reason: (
        seen.append((supervisor._thread.is_alive(), supervisor.running)), stop_all(reason))

    device.disconnect()

    assert seen == [(True, False)]


def test_io_supervisor_running_is_false_if_its_thread_has_ended():
    device = _device()
    device.connect()
    supervisor = device._io_supervisor
    thread = supervisor._thread
    supervisor._thread = mock.Mock(is_alive=lambda: False)
    try:
        assert device.io_supervisor_running is False
    finally:
        supervisor._thread = thread
        device.disconnect()


def test_a_device_with_no_modules_has_no_supervisor_running():
    device = CanDevice(can_transport=CanTransportConfiguration(kind="socketcan"))

    device.connect()
    try:
        assert device.io_supervisor_running is False
    finally:
        device.disconnect()


# --- ESTOP, resets and the echo gap, as the ticks see them ----------------------------------------

def _new_boot(rig, boot_id=0xB008):
    rig.read(sampled_gpio_read_frame(0, board_us=50, boot_id=boot_id))


def _echo(board_us):
    return io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", kind=JerryCANTimestampKind.TX_QUEUE, board_us=board_us)


def test_a_stop_stays_stopped_through_the_ticks_and_the_deadline_is_still_enforced():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)

    rig.control.estop("operator")
    rig.run(1.5)

    assert not rig.lease.active and rig.lease.starts == 0
    assert rig.state.estop_latched and not rig.state.heartbeat_active
    assert len(rig.offs) >= 1  # an off costs nothing, and the ESTOP frames have no ACK
    assert len(rig.ons) == 1

    rig.ack()
    rig.step()

    assert rig.state.duties == (0, 0, 0, 0)


def test_a_stop_ends_a_request_waiting_for_the_echo_on_the_next_tick():
    rig = Rig()
    future = rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.control.estop("operator")
    rig.read(_echo(1_000))
    rig.step()

    assert future.result(timeout=0).refusal == "estop_latched"
    assert rig.ons == []
    assert not rig.lease.active


def test_a_release_leaves_the_lease_stopped_through_the_ticks():
    rig = Rig()
    rig.turn_on(max_on_s=1.0)
    rig.control.estop("operator")

    rig.control.release_estop()
    rig.run(1.0)

    assert not rig.state.estop_latched
    assert not rig.lease.active and rig.lease.starts == 0
    assert len(rig.ons) == 1


def test_a_reset_with_outputs_on_stays_failed_until_a_caller_starts_a_lease():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)

    _new_boot(rig)
    rig.run(20.0)

    assert rig.state.detail == "board reset with outputs on"
    assert rig.state.duties == (0, 0, 0, 0) and not rig.state.heartbeat_active
    assert rig.lease.starts == 0
    assert len(rig.jc.pwm) == 1  # no off for the deadline it forgot, and nothing turned back on

    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.step()

    assert rig.state.detail == ""


def test_a_clean_reset_clears_what_a_board_had_failed_on():
    rig = Rig()
    rig.board.failure = "module silent"
    rig.read(sampled_gpio_read_frame(0, board_us=50))

    _new_boot(rig)
    rig.step()

    assert rig.state.detail == ""


def test_a_new_boot_lifts_the_hold_of_an_off_given_up_on():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)
    rig.run(6.0)
    assert not rig.lease.active and "PWR1" in rig.state.detail

    _new_boot(rig)
    rig.step()
    rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    rig.step()

    assert rig.lease.active and rig.state.detail == ""


def test_commands_closed_by_a_reset_reach_post():
    rig = Rig()
    rig.armed()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)

    _new_boot(rig)
    rig.step()

    (closed,) = rig.results("board_reset")
    assert closed.channel == "PWR1"
    assert rig.results("ack_lost") == []  # its ACK is not waited for any longer


def test_a_reset_storm_stays_until_10_s_pass_with_no_new_boot():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    _new_boot(rig, 0xC001)
    rig.step(1.0)
    _new_boot(rig, 0xC002)
    rig.step()
    assert rig.state.detail == "module reset 2 times in 10 s"

    rig.run(9.5)
    assert rig.state.detail == "module reset 2 times in 10 s"  # 9.75 s

    rig.step()
    assert rig.state.detail == ""


def test_a_new_boot_starts_the_10_s_of_a_storm_again():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    _new_boot(rig, 0xC001)
    _new_boot(rig, 0xC002)

    rig.run(9.0)
    _new_boot(rig, 0xC003)
    rig.run(9.0)

    assert rig.state.detail == "module reset 3 times in 10 s"

    rig.run(1.0)

    assert rig.state.detail == ""


def test_a_lease_started_in_a_storm_does_not_clear_it():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    _new_boot(rig, 0xC001)
    _new_boot(rig, 0xC002)

    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.step()
    assert rig.lease.active
    assert rig.state.detail == "module reset 2 times in 10 s"

    rig.run(9.5)
    assert rig.lease.active
    assert rig.state.detail == "module reset 2 times in 10 s"  # 9.75 s

    rig.step()
    assert rig.state.detail == ""  # the 10 s have passed, and a caller has gone on


def test_a_storm_that_ended_on_outputs_on_goes_on_saying_so():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    _new_boot(rig, 0xC001)
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)

    _new_boot(rig, 0xC002)
    rig.step()
    assert rig.state.detail == "module reset 2 times in 10 s"
    rig.read(ack_frame(rig.offs[-1][-1], 0, boot_id=0xC002))  # the off its reset left it due

    rig.run(12.0)

    assert rig.state.detail == "board reset with outputs on"

    rig.control.set_power("PWR1", 2500, max_on_s=5.0)  # the storm is over, so a caller can go on as ever
    rig.step()

    assert rig.state.detail == ""


def test_a_storm_that_began_with_outputs_on_goes_on_saying_so():
    # A crash loop that starts with an output on is the normal case, and its later boots find nothing on.
    rig = Rig()
    rig.turn_on(max_on_s=5.0)

    _new_boot(rig, 0xC001)
    assert rig.board.failure == "board reset with outputs on"
    rig.clock.now += 1.0
    _new_boot(rig, 0xC002)
    rig.step()
    assert rig.state.detail == "module reset 2 times in 10 s"

    rig.run(11.0)

    assert rig.state.detail == "board reset with outputs on"
    assert rig.state.duties == (0, 0, 0, 0) and len(rig.ons) == 1

    rig.run(30.0)
    assert rig.state.detail == "board reset with outputs on"  # until a caller goes on

    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.step()
    assert rig.state.detail == ""


def test_a_boot_with_outputs_on_in_the_middle_of_a_storm_is_not_forgotten_by_the_next():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    _new_boot(rig, 0xC001)
    _new_boot(rig, 0xC002)
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert rig.read(ack_frame(rig.jc.pwm[-1][-1], 0, boot_id=0xC002)).outcome == "ok"
    rig.read(sampled_gpio_read_frame(0, board_us=50, boot_id=0xC003))
    rig.read(sampled_gpio_read_frame(0, board_us=50, boot_id=0xC004))
    rig.step()
    assert rig.state.detail == "module reset 4 times in 10 s"

    rig.run(11.0)

    assert rig.state.detail == "board reset with outputs on"


def test_a_lone_boot_long_after_a_storm_starts_afresh():
    # Ten seconds on it is not part of the storm, and it is a fresh board with nothing on.
    rig = Rig()
    rig.turn_on(max_on_s=5.0)
    _new_boot(rig, 0xC001)
    _new_boot(rig, 0xC002)
    rig.run(11.0)
    assert rig.state.detail == "board reset with outputs on"

    _new_boot(rig, 0xC003)
    rig.step()

    assert rig.state.detail == ""


def test_a_non_zero_in_flight_at_a_reset_gets_an_off_on_the_next_tick_and_no_on():
    rig = Rig()
    rig.armed()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    rig.control.set_power("PWR2", 2500, max_on_s=5.0)  # no ACK comes
    rig.control.set_power("PWR3", 1000, max_on_s=5.0)
    assert rig.read(ack_frame(rig.jc.pwm[-1][-1], 0)).outcome == "ok"  # acknowledged: nothing to do for this one

    _new_boot(rig)
    assert rig.offs == []

    rig.step()

    assert [frame[1] for frame in rig.offs] == [1]
    assert len(rig.ons) == 2
    assert rig.read(ack_frame(rig.offs[-1][-1], 0, boot_id=0xB008)).outcome == "ok"
    assert rig.control.pending_deadlines == {}

    rig.run(8.0)

    assert len(rig.offs) == 1 and len(rig.ons) == 2  # nothing more, and nothing turned back on
    assert rig.state.detail == "board reset with outputs on"
    assert not rig.lease.active and rig.lease.starts == 0


def test_a_non_zero_in_flight_at_a_reset_goes_on_being_sent_its_off_like_any_deadline():
    rig = Rig()
    rig.armed()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)

    _new_boot(rig)
    rig.run(1.0)

    assert len(rig.offs) == 3 and len(rig.ons) == 1  # no ACK came, so it has given up, and said so
    assert "PWR1" in rig.state.detail


def test_the_end_of_a_storm_leaves_another_failure_alone():
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    _new_boot(rig, 0xC001)
    _new_boot(rig, 0xC002)
    rig.step()
    rig.board.failure = "its heartbeat could not be renewed"

    rig.run(12.0)

    assert rig.state.detail == "its heartbeat could not be renewed"


def _details(rig):
    return [state.detail for state in rig.states]


def test_a_lease_restarted_before_the_tick_still_posts_the_board_timing_out():
    # The reader sets the failure, the caller woken by the same refusal starts a lease, and only then a tick comes.
    rig = Rig()
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.ack(-116)
    failure = rig.board.failure
    assert failure.startswith("outputs may be off") and not rig.lease.active
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.step()

    assert _details(rig) == [failure, ""]
    assert rig.board.failure == "" and rig.lease.active


def test_a_lease_restarted_before_the_tick_still_posts_an_echo_gap():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.read(_echo(1_000_000))
    rig.read(_echo(4_000_000))
    failure = rig.board.failure
    assert failure.startswith("outputs may be off: 3.00 s")
    rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.step()

    assert _details(rig) == [failure, ""]


def test_a_retry_from_the_future_a_reset_ends_still_posts_the_reset():
    # The reset ends its requests before its wake, on the reader's thread, so a caller can have a lease up before any tick.
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    rig.turn_on("PWR1", max_on_s=5.0)
    in_flight = rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    retried = []
    in_flight.add_done_callback(lambda _: retried.append(rig.control.set_power("PWR3", 2500, max_on_s=5.0)))

    _new_boot(rig, 0xC001)

    assert retried and rig.lease.active
    assert rig.board.failure == "board reset with outputs on"

    rig.step()

    assert _details(rig) == ["board reset with outputs on", ""]
    assert rig.board.failure == ""


def test_what_a_storm_leaves_is_posted_before_a_running_lease_clears_it():
    # The outputs were lost on its first boot. Its end leaves that in the detail, and the same tick must not take it away.
    rig = Rig()
    rig.read(sampled_gpio_read_frame(0, board_us=50))
    rig.turn_on("PWR1", max_on_s=5.0)
    _new_boot(rig, 0xC001)
    _new_boot(rig, 0xC002)
    rig.step()
    rig.control.set_power("PWR2", 2500, max_on_s=5.0)
    assert rig.lease.active

    rig.run(11.0)

    details = _details(rig)
    assert [detail for earlier, detail in zip([None, *details], details) if detail != earlier] == [
        "module reset 2 times in 10 s", "board reset with outputs on", ""]


def test_a_failure_set_while_the_last_is_posted_is_not_cleared_unposted():
    rig = Rig()
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.ack(-116)
    first = rig.board.failure
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    post = rig.posted.append

    def post_and_the_reader_sets_another(source):
        post(source)
        if isinstance(source, IoModuleState) and source.detail == first:
            rig.board.failure = "the reader set this"

    rig.supervisor._post = post_and_the_reader_sets_another

    rig.step()

    assert _details(rig) == [first, "the reader set this"]
    assert rig.board.failure == "the reader set this"

    rig.step()

    assert _details(rig) == [first, "the reader set this", ""]


def test_a_tick_with_no_failure_posts_nothing_extra():
    rig = Rig()
    rig.turn_on(max_on_s=5.0)

    rig.step()
    assert len(rig.states) == 1

    rig.step()
    assert len(rig.states) == 1


def test_a_failure_with_no_lease_to_clear_it_is_posted_once():
    rig = Rig()
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.ack(-116)

    rig.step()
    rig.step()

    assert _details(rig) == [rig.board.failure]


def test_a_failure_already_posted_is_not_posted_again_before_it_is_cleared():
    rig = Rig()
    rig.armed()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)
    rig.ack(-116)
    failure = rig.board.failure
    rig.step()
    rig.control.set_power("PWR1", 2500, max_on_s=5.0)

    rig.step()

    assert _details(rig) == [failure, ""]


def test_an_echo_gap_is_failed_and_a_tick_does_not_clear_it():
    rig = Rig()
    rig.turn_on(max_on_s=10.0)

    rig.read(_echo(1_000_000))
    rig.read(_echo(3_000_000))
    rig.run(1.0)

    assert not rig.lease.active and rig.lease.starts == 0
    assert rig.state.duties == (0, 0, 0, 0)
    assert rig.state.detail.startswith("outputs may be off: ")
    assert len(rig.ons) == 1


def test_a_stall_that_outlives_the_lease_shows_as_an_echo_gap():
    # The kernel's countdown ran out in the stall, and nothing tells the host. The board's stamps do.
    rig = Rig()
    rig.turn_on(max_on_s=10.0)
    rig.read(_echo(1_000_000))

    rig.step(4.0)  # the stall. This late tick decides nothing, so it goes on renewing
    assert rig.lease.active
    rig.read(_echo(5_000_000))
    rig.step()

    assert not rig.lease.active
    assert "outputs may be off" in rig.state.detail


# --- The time-sync request id, which now has a second caller --------------------------------------

class _SlowToAdd(int):
    """An int that gives up the GIL while it is being incremented, so a race does not rely on luck."""

    def __add__(self, other):
        time.sleep(0.001)
        return _SlowToAdd(int(self) + other)

    def __and__(self, other):
        return _SlowToAdd(int(self) & other)


def test_two_threads_never_share_a_time_sync_request_id():
    interface = CanInterface(required_targets=(Target.PELLET_DEVICE,),
                             can_transport=CanTransportConfiguration(kind="socketcan"))
    interface._jc = FakeJc()
    interface._next_time_sync_request_id = _SlowToAdd(1)

    def ask():
        for _ in range(5):
            assert interface.request_clock_sync(BOARD)

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(interface._jc.time_syncs) == list(range(1, 21))
