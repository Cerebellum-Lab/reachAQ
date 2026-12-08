"""The request table of one IO module: its own uuid pool, and what becomes of each ACK.

A command's outcome is data here, never a CAN failure: the table has no send path and no
route to the pellet's failure handling, so a lost ACK ends as an ``ack_lost`` result and
nothing else.

Below the table, ``IoModuleControl`` sends the TTL commands through it: operator names in,
host checks before anything is sent, and the board's ACK as the result. Its power outputs add
what the ACK means for the host: a stored duty, a deadline for each output, a lease, and latches.
"""

import logging
import random
import struct
import threading
import time
import types
from concurrent.futures import Future
from unittest import mock

import pytest
from io_module_fakes import ack_frame, io_frame, pulse_status_frame, sampled_gpio_read_frame

from reachaq.device import (
    CanInterface,
    IoCommandResult,
)
from reachaq.device.device_interface import IoDigitalState, IoPulseStatus
from reachaq.device.io_module import IoModule, IoModuleBank
from reachaq.device.io_module_control import IoModuleControl, IoRequestTable
from reachaq.device.io_module_heartbeat import HeartbeatLease
from reachaq.device.io_module_monitors import PulseTracker
from reachaq.device.io_module_protocol import (
    HEARTBEAT_LEASE_S,
    HEARTBEAT_PERIOD_S,
    NUCLEO_H1_CHANNEL_MAP,
    gpio_refusal,
    pwm_refusal,
)
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind, SocketCanJerryCAN

BOARD = 8


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


def _pwm(table, **request):
    return table.register("pwm", "PWR1", request, pwm_refusal)


def test_register_hands_out_an_uuid_and_a_pending_future():
    table = IoRequestTable(BOARD)

    uuid, future = _pwm(table, duty_permyriad=2500)

    assert 1 <= uuid <= 255
    assert isinstance(future, Future) and not future.done()


def test_io_uuid_pool_leaves_pellet_counter_alone():
    table = IoRequestTable(BOARD)
    before = CanInterface.uuid()

    with mock.patch.object(CanInterface, "next_uuid", side_effect=AssertionError("pellet pool")):
        for _ in range(300):
            uuid, _future = _pwm(table)
            table.on_ack(uuid, 0)

    assert CanInterface.uuid() == before


def test_uuid_skips_zero_and_anything_in_flight():
    table = IoRequestTable(BOARD)
    held, _future = _pwm(table)  # never answered
    seen = []

    for _ in range(600):  # more than two trips round the pool
        uuid, _future = _pwm(table)
        seen.append(uuid)
        table.on_ack(uuid, 0)

    assert 0 not in seen and held not in seen
    assert set(seen) == set(range(1, 256)) - {held}

    table.on_ack(held, 0)  # answered at last, so it is free again

    assert held in [_pwm(table)[0] for _ in range(255)]


def test_a_full_pool_refuses_to_reuse_an_uuid_in_flight():
    table = IoRequestTable(BOARD)
    in_flight = [_pwm(table)[0] for _ in range(255)]

    assert sorted(in_flight) == list(range(1, 256))
    with pytest.raises(RuntimeError, match="no free uuid"):
        _pwm(table)

    table.on_ack(in_flight[0], 0)

    assert _pwm(table)[0] == in_flight[0]


@pytest.mark.parametrize("refusal_of,error,outcome,refusal", [
    (pwm_refusal, 0, "ok", None),
    (pwm_refusal, -116, "refused", "no_heartbeat"),
    (pwm_refusal, -1, "refused", "estop"),
    (pwm_refusal, -22, "refused", "out_of_range"),
    (pwm_refusal, -5, "refused", "board_fault"),
    (pwm_refusal, -19, "refused", "pwm_driver"),
    (gpio_refusal, -16, "refused", "busy"),  # the same -16 is a driver refusal for a PWM_SET
    (gpio_refusal, -2, "refused", "unknown_channel"),
])
def test_ack_resolves_the_future_with_outcome_and_refusal(refusal_of, error, outcome, refusal):
    table = IoRequestTable(BOARD)
    uuid, future = table.register("pwm", "PWR3", {"duty_permyriad": 2500}, refusal_of)

    result = table.on_ack(uuid, error)

    assert isinstance(result, IoCommandResult)
    assert (result.outcome, result.refusal, result.error) == (outcome, refusal, error)
    assert (result.board_address, result.command, result.channel) == (BOARD, "pwm", "PWR3")
    assert result.uuid == uuid
    assert result.request == {"duty_permyriad": 2500}
    assert future.result(timeout=0) is result


def test_ack_takes_the_refusal_from_the_function_given_at_register():
    table = IoRequestTable(BOARD)
    uuid, _future = table.register("pwm", "PWR1", {}, pwm_refusal)
    other, _future = table.register("pulse", "TTL1", {}, gpio_refusal)

    assert table.on_ack(uuid, -16).refusal == "pwm_driver"
    assert table.on_ack(other, -16).refusal == "busy"


def test_unknown_uuid_ack_is_ignored():
    table = IoRequestTable(BOARD)
    uuid, future = _pwm(table)

    assert table.on_ack(uuid + 1, 0) is None
    assert table.on_ack(0, 0) is None
    assert not future.done()

    first = table.on_ack(uuid, -116)
    assert table.on_ack(uuid, 0) is None  # a second ACK for one command changes nothing
    assert future.result(timeout=0) is first


def test_lost_ack_expires_as_ack_lost_and_is_not_resent():
    clock = FakeClock()
    table = IoRequestTable(BOARD, now=clock)
    uuid, future = table.register("pulse", "TTL2", {"duration_us": 500}, gpio_refusal)

    clock.now += 0.125
    assert table.expire() == []
    assert not future.done()

    clock.now += 0.125  # the default 0.25 s are up
    (lost,) = table.expire()

    assert (lost.outcome, lost.refusal, lost.error) == ("ack_lost", None, 0)
    assert (lost.board_address, lost.command, lost.channel, lost.uuid) == (BOARD, "pulse", "TTL2", uuid)
    assert lost.request == {"duration_us": 500}
    assert future.result(timeout=0) is lost
    assert table.expire() == []  # reported once
    assert table.on_ack(uuid, 0) is None  # a late ACK is not a second result
    assert future.result(timeout=0) is lost


def test_expire_reports_only_the_lapsed_oldest_first():
    clock = FakeClock()
    table = IoRequestTable(BOARD, ack_timeout_s=0.5, now=clock)
    first, _future = _pwm(table)
    clock.now += 0.125
    second, later = _pwm(table)
    clock.now += 0.125
    third, _future = _pwm(table)

    clock.now = 100.625  # the first two have had 0.5 s, the third 0.375 s
    assert [r.uuid for r in table.expire()] == [first, second]

    assert table.on_ack(third, 0).outcome == "ok"
    assert later.result(timeout=0).outcome == "ack_lost"


def test_a_cancelled_future_does_not_stop_the_result_being_reported():
    clock = FakeClock()
    table = IoRequestTable(BOARD, now=clock)
    answered, answered_future = _pwm(table)
    lost, lost_future = _pwm(table)
    assert answered_future.cancel() and lost_future.cancel()

    assert table.on_ack(answered, 0).outcome == "ok"
    clock.now += 1.0
    assert [r.outcome for r in table.expire()] == ["ack_lost"]


# That a lost ACK reaches no CAN failure takes the supervisor, which carries it out of this table:
# io_module_supervisor_test.py, test_io_ack_timeout_raises_no_can_failure.


# --- TTL write and pulse ------------------------------------------------------------------

REJECTED, ASSERTED, COMPLETED = 0, 1, 2  # GPIO_PULSE_STATUS.phase on the wire
TTL1, TTL2 = 14, 15  # GPIO indexes of the first two TTL outputs


class FakeJc:
    """The requests a control sends, recorded. 0 is what a frame that was queued returns."""

    def __init__(self):
        self.writes = []
        self.pulses = []
        self.pwm = []
        self.estops = []
        self.on_estop = None

    def EStop(self, enable, dst_id):
        return SocketCanJerryCAN.EStop(self, enable, dst_id)  # the real one says where the frame goes

    def SendMessage(self, message, dst_id):
        self.estops.append((dst_id, message.type, message.estop.rsvd))
        if self.on_estop is not None:
            self.on_estop()
        return 0

    def GPIOWrite(self, dst_id, instance, gpio_idx, state, uuid):
        self.writes.append((dst_id, instance, gpio_idx, state, uuid))
        return 0

    def GPIOPulse(self, dst_id, instance, gpio_idx, duration_us, uuid):
        self.pulses.append((dst_id, instance, gpio_idx, duration_us, uuid))
        return 0

    def PwmSet(self, dst_id, channel, duty_permyriad, period_us, uuid):
        self.pwm.append((dst_id, channel, duty_permyriad, period_us, uuid))
        return 0


class FakeLease:
    """What the control uses of a ``HeartbeatLease``, each call recorded. ``active`` is the host's
    intent, as in the real one. ``on_start`` runs inside ``start``, before it returns."""

    def __init__(self):
        self.active = False
        self.calls = []
        self.start_error = None
        self.on_start = None

    def start(self):
        self.calls.append("start")
        if self.start_error is not None:
            raise self.start_error
        if self.on_start is not None:
            self.on_start()
        self.active = True

    def renew(self):
        self.calls.append("renew")

    def stop(self):
        self.calls.append("stop")
        self.active = False


def _module(*, qualified=True):
    """An IO module in a bank, as ``CanInterface`` builds it, and the requests it has sent."""
    jc = FakeJc()
    bank = IoModuleBank(jc)
    board = bank.board(BOARD)
    if qualified:
        board.control.set_commands_allowed(True, "test")
    return bank, board, jc


def _module_on_a_clock(clock):
    """The same without the bank, and with its request table on ``clock`` so that an ACK can be overdue."""
    jc = FakeJc()
    board = IoModule(BOARD, jc)
    board.control = IoModuleControl(board, jc, NUCLEO_H1_CHANNEL_MAP, lease=FakeLease(), max_on_cap_s=10.0, now=clock)
    board.control.set_commands_allowed(True, "test")
    return board, jc


def test_the_module_builds_its_own_control_and_tracker():
    jc = object()
    bank = IoModuleBank(jc, max_on_cap_s=4.0)

    board = bank.board(9)

    assert isinstance(board.control, IoModuleControl) and isinstance(board.pulses, PulseTracker)
    assert board.control.board is board
    assert board.control.max_on_cap_s == 4.0
    assert board.control.commands_allowed is False  # until something qualifies the module
    assert bank.board(10).control is not board.control
    assert isinstance(board.control.lease, HeartbeatLease)
    assert board.control.lease.address == 9 and not board.control.lease.active


@pytest.mark.parametrize("duration_us,ok", [(99, False), (100, True), (5_000_000, True), (5_000_001, False)])
def test_pulse_duration_limits_before_anything_is_sent(duration_us, ok):
    _bank, board, jc = _module()

    if ok:
        board.control.pulse_ttl("TTL1", duration_us)
        assert [pulse[3] for pulse in jc.pulses] == [duration_us]
    else:
        with pytest.raises(ValueError, match="100 us to 5 s"):
            board.control.pulse_ttl("TTL1", duration_us)
        assert jc.pulses == []
        assert len(board.outbox) == 0  # a bad call is the caller's error, not a result


def test_ttl_names_are_operator_names():
    _bank, board, jc = _module()
    control = board.control

    control.pulse_ttl("TTL1", 100)
    control.set_ttl("TTL8", True)

    (pulse,) = jc.pulses
    (write,) = jc.writes
    assert pulse[:4] == (BOARD, 0, TTL1, 100)
    assert write[:4] == (BOARD, 0, 21, True)
    for name in ("DI1", "PWR1", "ttl1", "TTL9", "TTL0", "14"):
        with pytest.raises(ValueError, match="TTL output"):
            control.pulse_ttl(name, 100)
        with pytest.raises(ValueError, match="TTL output"):
            control.set_ttl(name, True)
    assert len(jc.pulses) == 1 and len(jc.writes) == 1


def test_ttl_refused_until_qualified():
    _bank, board, jc = _module(qualified=False)
    control = board.control

    assert control.commands_allowed is False
    pulse = control.pulse_ttl("TTL1", 100)
    write = control.set_ttl("TTL2", False)

    for future, command, channel in ((pulse, "pulse", "TTL1"), (write, "ttl", "TTL2")):
        result = future.result(timeout=0)  # at once: nothing is waiting on the board
        assert isinstance(result, IoCommandResult)
        assert (result.outcome, result.refusal, result.command, result.channel) == (
            "refused", "not_qualified", command, channel)
        assert (result.board_address, result.error) == (BOARD, 0)
    assert jc.pulses == [] and jc.writes == []
    assert board.drain_outbox() == [pulse.result(), write.result()]  # nothing returns them, so they are posted

    control.set_commands_allowed(True, "firmware qualified")
    control.pulse_ttl("TTL1", 100)
    assert len(jc.pulses) == 1 and len(board.outbox) == 0

    control.set_commands_allowed(False, "firmware changed")
    assert control.commands_reason == "firmware changed"
    assert control.pulse_ttl("TTL1", 100).result(timeout=0).refusal == "not_qualified"
    assert len(jc.pulses) == 1


def test_a_refused_command_is_not_waited_for():
    clock = FakeClock()
    board, _jc = _module_on_a_clock(clock)
    board.control.set_commands_allowed(False, "test")
    board.control.pulse_ttl("TTL1", 100)

    clock.now += 10.0

    assert board.control.expire_requests() == []  # no ACK is due for a command that was never sent
    assert len(board.outbox) == 1  # the refusal itself


def test_lost_pulse_ack_is_never_resent():
    clock = FakeClock()
    board, jc = _module_on_a_clock(clock)
    future = board.control.pulse_ttl("TTL2", 500)
    (_, _, _, _, uuid) = jc.pulses[0]

    clock.now += 0.2
    assert board.control.expire_requests() == []
    clock.now += 0.1
    (lost,) = board.control.expire_requests()  # the default 0.25 s are up

    assert (lost.outcome, lost.refusal, lost.command, lost.channel, lost.uuid) == (
        "ack_lost", None, "pulse", "TTL2", uuid)
    assert lost.request == {"gpio_idx": TTL2, "duration_us": 500}
    assert future.result(timeout=0) is lost
    assert board.drain_outbox() == [lost]  # nothing returns it, so the supervisor posts it
    clock.now += 60.0
    assert board.control.expire_requests() == []
    assert len(jc.pulses) == 1  # the board has most likely pulsed; the caller decides what to do about it


def test_gpio_write_ack_is_the_result():
    bank, board, jc = _module()
    accepted = board.control.set_ttl("TTL1", True)
    unknown = board.control.set_ttl("TTL2", True)
    (_, _, _, _, accepted_uuid), (_, _, _, _, unknown_uuid) = jc.writes

    result = bank.translate(ack_frame(accepted_uuid, 0))

    assert result is accepted.result(timeout=0)
    assert isinstance(result, IoCommandResult)
    assert (result.outcome, result.refusal, result.error) == ("ok", None, 0)
    assert (result.command, result.channel, result.uuid) == ("ttl", "TTL1", accepted_uuid)
    assert result.request == {"gpio_idx": TTL1, "level": True}

    result = bank.translate(ack_frame(unknown_uuid, -2))

    assert result is unknown.result(timeout=0)
    assert (result.outcome, result.refusal, result.error) == ("refused", "unknown_channel", -2)
    assert bank.translate(ack_frame(unknown_uuid, 0)) is None  # a second ACK for it belongs to nothing
    assert len(board.outbox) == 0


def test_a_pulse_comes_back_in_the_wire_order():
    bank, board, jc = _module()
    future = board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]

    # ASSERTED, a read, the ACK (which says the pulse started, not that it ended), a read, COMPLETED.
    returned = [bank.translate(frame) for frame in (
        pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000),
        sampled_gpio_read_frame(1 << TTL1, board_us=10_001),
        ack_frame(uuid, 0, board_us=10_050),
        sampled_gpio_read_frame(0, board_us=10_100),
        pulse_status_frame(TTL1, COMPLETED, uuid=uuid, board_us=10_100),
    )]

    assert [type(item) for item in returned] == [
        IoPulseStatus, IoDigitalState, IoCommandResult, IoDigitalState, IoPulseStatus]
    assert [(item.phase, item.channel, item.uuid) for item in (returned[0], returned[4])] == [
        ("asserted", "TTL1", uuid), ("completed", "TTL1", uuid)]
    assert returned[2] is future.result(timeout=0) and returned[2].outcome == "ok"
    assert board.pulses.width_us(uuid, TTL1) == 100
    assert board.pulses.in_flight == ()
    assert len(board.outbox) == 0


def test_a_short_pulse_whose_completed_beats_its_asserted_still_has_its_width():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]

    for frame in (
        pulse_status_frame(TTL1, COMPLETED, uuid=uuid, board_us=10_100),
        pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000),
        ack_frame(uuid, 0, board_us=10_150),
    ):
        bank.translate(frame)

    assert board.pulses.width_us(uuid, TTL1) == 100
    assert board.pulses.in_flight == ()  # the ACK that came last did not reopen it


def test_concurrent_pulses_on_two_outputs_close_each_by_its_own_key():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 2_000)
    board.control.pulse_ttl("TTL2", 300)
    (_, _, _, _, uuid1), (_, _, _, _, uuid2) = jc.pulses
    for uuid, gpio_idx, duration_us, board_us in ((uuid1, TTL1, 2_000, 10_000), (uuid2, TTL2, 300, 10_020)):
        bank.translate(pulse_status_frame(gpio_idx, ASSERTED, uuid=uuid, duration_us=duration_us, board_us=board_us))
        bank.translate(ack_frame(uuid, 0))
    assert board.pulses.in_flight == ((uuid1, TTL1), (uuid2, TTL2))

    bank.translate(pulse_status_frame(TTL2, COMPLETED, uuid=uuid2, duration_us=300, board_us=10_321))
    assert board.pulses.in_flight == ((uuid1, TTL1),)
    bank.translate(pulse_status_frame(TTL1, COMPLETED, uuid=uuid1, duration_us=2_000, board_us=12_002))

    assert board.pulses.in_flight == ()
    assert (board.pulses.width_us(uuid1, TTL1), board.pulses.width_us(uuid2, TTL2)) == (2_002, 301)


def test_second_pulse_same_output_reports_busy_and_first_is_untouched():
    bank, board, jc = _module()
    first = board.control.pulse_ttl("TTL1", 1_000_000)
    (_, _, _, _, first_uuid) = jc.pulses[0]
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=first_uuid, duration_us=1_000_000, board_us=10_000))
    bank.translate(ack_frame(first_uuid, 0))
    assert first.result(timeout=0).outcome == "ok"
    second = board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, second_uuid) = jc.pulses[1]

    rejected = bank.translate(pulse_status_frame(TTL1, REJECTED, uuid=second_uuid, board_us=20_000, error=-16))
    refused = bank.translate(ack_frame(second_uuid, -16))

    assert (rejected.phase, rejected.uuid, rejected.error) == ("rejected", second_uuid, -16)
    assert refused is second.result(timeout=0)
    assert (refused.outcome, refused.refusal, refused.error) == ("refused", "busy", -16)
    assert board.pulses.in_flight == ((first_uuid, TTL1),)

    bank.translate(pulse_status_frame(TTL1, COMPLETED, uuid=first_uuid, duration_us=1_000_000, board_us=1_010_002))

    assert board.pulses.in_flight == ()
    assert board.pulses.width_us(first_uuid, TTL1) == 1_000_002


def test_a_completed_that_never_came_is_posted_from_the_second_sampled_read():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000))
    bank.translate(ack_frame(uuid, 0))

    still_high = bank.translate(sampled_gpio_read_frame(1 << TTL1, board_us=10_000 + 100 + 5_000))
    assert isinstance(still_high, IoDigitalState) and len(board.outbox) == 0

    bank.translate(sampled_gpio_read_frame(0, board_us=110_000))
    assert len(board.outbox) == 0  # its COMPLETED can be right behind this read
    read = bank.translate(sampled_gpio_read_frame(0, board_us=210_000))

    # One frame returns one Source; what it only implies goes to the outbox.
    assert isinstance(read, IoDigitalState)
    (inferred,) = board.drain_outbox()
    assert isinstance(inferred, IoPulseStatus)
    assert (inferred.phase, inferred.uuid, inferred.channel, inferred.board_time_us) == (
        "completed_inferred", uuid, "TTL1", 210_000)
    assert board.pulses.in_flight == ()


def test_a_pulse_on_an_uuid_that_came_round_again_starts_clean():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000))
    bank.translate(pulse_status_frame(TTL1, COMPLETED, uuid=uuid, board_us=10_100))
    bank.translate(ack_frame(uuid, 0))
    assert board.pulses.width_us(uuid, TTL1) == 100
    board.control.requests._last_uuid = uuid - 1  # as if 254 other commands had gone since
    send = jc.GPIOPulse
    width_at_send = []
    jc.GPIOPulse = lambda *args: (width_at_send.append(board.pulses.width_us(uuid, TTL1)), send(*args))[1]

    board.control.pulse_ttl("TTL1", 100)

    assert jc.pulses[1][-1] == uuid
    assert width_at_send == [None]  # before the frame goes, or what it sets off could be forgotten

    bank.translate(ack_frame(uuid, 0))  # its ASSERTED was lost

    assert board.pulses.in_flight == ((uuid, TTL1),)
    assert board.pulses.width_us(uuid, TTL1) is None


def test_a_ttl_write_leaves_the_tracker_alone():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000))
    bank.translate(pulse_status_frame(TTL1, COMPLETED, uuid=uuid, board_us=10_100))
    bank.translate(ack_frame(uuid, 0))
    board.control.requests._last_uuid = uuid - 1

    board.control.set_ttl("TTL1", True)

    assert jc.writes[0][-1] == uuid
    assert board.pulses.width_us(uuid, TTL1) == 100


def test_a_new_boot_closes_the_pulses_into_the_outbox():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 5_000_000)
    (_, _, _, _, uuid) = jc.pulses[0]
    bank.translate(ack_frame(uuid, 0))
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=uuid, duration_us=5_000_000, board_us=10_000))
    bank.translate(sampled_gpio_read_frame(1 << TTL1, board_us=200_000))
    assert len(board.outbox) == 0 and board.pulses.in_flight == ((uuid, TTL1),)

    read = bank.translate(sampled_gpio_read_frame(0, board_us=500, boot_id=0xB008))

    assert isinstance(read, IoDigitalState)
    assert board.boot_id == 0xB008
    (closed,) = board.drain_outbox()
    assert isinstance(closed, IoPulseStatus)
    assert (closed.phase, closed.uuid, closed.gpio_idx, closed.channel, closed.board_address) == (
        "board_reset", uuid, TTL1, "TTL1", BOARD)
    assert board.pulses.in_flight == ()


def test_the_first_frame_of_a_module_is_not_a_new_boot():
    bank, board, _jc = _module()
    board.pulses.started(1, TTL1, 100)

    bank.translate(sampled_gpio_read_frame(0, board_us=1_000, boot_id=0xB007))
    bank.translate(sampled_gpio_read_frame(0, board_us=2_000, boot_id=0xB007))

    assert board.pulses.in_flight == ((1, TTL1),)
    assert len(board.outbox) == 0


def test_only_a_sampled_read_can_show_a_pulse_over():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000))
    bank.translate(ack_frame(uuid, 0))

    # A change of a digital input reads every pin too, but is stamped when the input changed.
    bank.translate(io_frame(
        JerryCANCmdType.GPIO_READ, struct.pack("<BI", 0, 0), kind=JerryCANTimestampKind.OBSERVED, board_us=200_000,
    ))

    assert len(board.outbox) == 0
    assert board.pulses.in_flight == ((uuid, TTL1),)


def test_a_pulse_that_could_not_be_queued_is_not_sent_again(caplog):
    clock = FakeClock()
    board, jc = _module_on_a_clock(clock)
    jc.GPIOPulse = mock.Mock(return_value=-105)  # the socket had no room: SocketCanJerryCAN returns -errno

    with caplog.at_level(logging.WARNING):
        future = board.control.pulse_ttl("TTL1", 100)

    assert "was not sent" in caplog.text
    result = future.result(timeout=0)  # at once: no ACK can come for a frame that never left
    assert (result.outcome, result.error, result.refusal) == ("send_failed", -105, None)
    assert board.drain_outbox() == [result]
    clock.now += 1.0
    assert board.control.expire_requests() == []
    assert jc.GPIOPulse.call_count == 1


# --- Power outputs ------------------------------------------------------------------------

ALL_OFF = (0, 0, 0, 0)


def _power_module(*, armed=True, qualified=True):
    """An IO module in a bank, on a fake clock with a fake lease, and everything a test reaches for.

    ``armed`` means its lease is running and the board has answered it, so a non-zero duty goes
    out from the caller's thread at once.
    """
    clock = FakeClock()
    jc = FakeJc()
    lease = FakeLease()
    bank = IoModuleBank(jc)
    board = bank.board(BOARD)
    board.control = IoModuleControl(board, jc, NUCLEO_H1_CHANNEL_MAP, lease=lease, max_on_cap_s=10.0, now=clock)
    if qualified:
        board.control.set_commands_allowed(True, "test")
    if armed:
        lease.active = True
        board.echo_seen.set()
    return types.SimpleNamespace(clock=clock, jc=jc, lease=lease, bank=bank, board=board, control=board.control)


def _ack_last(module, error=0):
    """The board's ACK for the last PWM_SET, read the way the CAN reader reads it."""
    return module.bank.translate(ack_frame(module.jc.pwm[-1][-1], error))


def _turned_on(module, channel="PWR1", duty=2500, max_on_s=5.0):
    """An output the board has accepted."""
    module.control.set_power(channel, duty, max_on_s=max_on_s)
    assert _ack_last(module).outcome == "ok"


def _answered_with(module, *errors):
    """Non-zero duties all sent before the first answer comes, then each answered with its error."""
    sent = len(module.jc.pwm)
    for _ in errors:
        module.control.set_power("PWR1", 2500, max_on_s=5.0)
    for frame, error in zip(module.jc.pwm[sent:], errors):
        module.bank.translate(ack_frame(frame[-1], error))


def _echo(board_us=1000, boot_id=0xB007):
    """The board's answer to a HEARTBEAT. It carries a trailer; our own, looped back, does not."""
    return io_frame(JerryCANCmdType.HEARTBEAT, b"\xff", kind=JerryCANTimestampKind.TX_QUEUE, board_us=board_us,
                    boot_id=boot_id)


@pytest.mark.parametrize("error,refusal", [
    (-116, "no_heartbeat"), (-1, "estop"), (-22, "out_of_range"), (-5, "board_fault"),
])
def test_pwm_refusals_are_reported_distinctly(error, refusal):
    module = _power_module()
    future = module.control.set_power("PWR2", 2500, max_on_s=5.0)

    result = _ack_last(module, error)

    assert result is future.result(timeout=0)
    assert isinstance(result, IoCommandResult)
    assert (result.outcome, result.refusal, result.error) == ("refused", refusal, error)
    assert (result.command, result.channel) == ("pwm", "PWR2")
    assert result.request == {"pwm_channel": 1, "duty_permyriad": 2500, "period_us": 0, "max_on_s": 5.0}
    assert module.control.duties == ALL_OFF
    assert module.control.pending_deadlines == {}  # it never came on, so nothing is due to go off
    assert len(module.jc.pwm) == 1  # not sent again


def test_a_driver_refusal_of_a_duty_leaves_the_stored_duties(caplog):
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    _turned_on(module, "PWR3", 7000)
    assert module.control.duties == (2500, 0, 7000, 0)

    module.control.set_power("PWR2", 100, max_on_s=5.0)
    with caplog.at_level(logging.ERROR):
        result = _ack_last(module, -19)

    # README row 5: the request is not stored. Only a request that changed the period sets every output to 0.
    assert (result.outcome, result.refusal, result.error) == ("refused", "pwm_driver", -19)
    assert module.control.duties == (2500, 0, 7000, 0)
    assert not module.control.board_fault and not module.control.estop_latched
    assert len(module.jc.pwm) == 3
    assert set(module.control.pending_deadlines) == {0, 2}  # PWR2 never came on, so nothing is due for it
    assert "pwm_driver" in caplog.text and "every power output is off" not in caplog.text


def test_a_driver_refusal_of_an_off_leaves_it_counted_on():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)

    module.control.set_power("PWR1", 0)
    assert _ack_last(module, -19).refusal == "pwm_driver"

    assert module.control.duties == (2500, 0, 0, 0)
    assert set(module.control.pending_deadlines) == {0}  # so the supervisor still sends its off


def test_a_driver_refusal_of_a_period_change_means_all_outputs_off(caplog):
    module = _power_module()
    module.control.set_power_period(2000)
    period_uuid = module.jc.pwm[-1][-1]
    _turned_on(module, "PWR1", 2500)  # sent after it, and answered first, so that a duty is stored for it to zero

    with caplog.at_level(logging.ERROR):
        result = module.bank.translate(ack_frame(period_uuid, -19))

    # README row 5: the channels may already be on the new period, so every output is set to 0.
    assert (result.outcome, result.refusal, result.error) == ("refused", "pwm_driver", -19)
    assert module.control.duties == ALL_OFF
    assert module.control.period_us is None
    assert set(module.control.pending_deadlines) == {0}  # an off the board does not need costs nothing
    assert "every power output is off" in caplog.text


def test_board_fault_latches_blocks_nonzero_and_allows_off():
    module = _power_module()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert not module.control.board_fault

    _ack_last(module, -5)

    assert module.control.board_fault
    assert module.lease.calls == ["stop"] and not module.lease.active
    sent = len(module.jc.pwm)

    refused = module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0)

    assert (refused.outcome, refused.refusal, refused.uuid) == ("refused", "board_fault", 0)
    assert len(module.jc.pwm) == sent
    assert module.lease.calls == ["stop"]  # and no lease for it either
    assert module.board.drain_outbox() == [refused]

    module.control.set_power("PWR1", 0)

    assert module.jc.pwm[-1][:4] == (BOARD, 0, 0, 0)
    assert _ack_last(module).outcome == "ok"
    assert module.control.board_fault  # still: only a new boot clears it


def test_etimedout_stops_lease_and_reports_outputs_off():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.control.set_power("PWR2", 100, max_on_s=5.0)

    result = _ack_last(module, -116)

    assert (result.outcome, result.refusal) == ("refused", "no_heartbeat")
    assert module.control.duties == ALL_OFF  # the board switched them all off when the HEARTBEATs stopped
    assert module.lease.calls == ["stop"] and not module.lease.active
    assert len(module.jc.pwm) == 2  # and nothing is turned back on: the caller decides
    assert set(module.control.pending_deadlines) == {0}  # a frame already sent after this one may yet land


def test_eperm_latches_host_estop():
    module = _power_module()  # a host that restarted, and cannot know the board kept its ESTOP
    assert not module.control.estop_latched
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert _ack_last(module, -1).refusal == "estop"

    assert module.control.estop_latched
    assert module.lease.calls == []
    refused = module.control.set_power("PWR2", 2500, max_on_s=5.0).result(timeout=0)
    assert (refused.outcome, refused.refusal) == ("refused", "estop_latched")
    assert len(module.jc.pwm) == 1
    module.control.set_power("PWR2", 0)
    assert module.jc.pwm[-1][:4] == (BOARD, 1, 0, 0)


@pytest.mark.parametrize("channel,duty", [("PWR5", 2500), ("PWR0", 2500), ("TTL1", 2500), ("PWR1", 10001), ("PWR1", -1)])
def test_host_range_check_raises_before_sending(channel, duty):
    module = _power_module()

    with pytest.raises(ValueError):
        module.control.set_power(channel, duty, max_on_s=5.0)
    with pytest.raises(ValueError):
        module.control.pulse_power(channel, duty, 1.0)

    assert module.jc.pwm == [] and module.lease.calls == []
    assert len(module.board.outbox) == 0  # a bad call is the caller's error, not a result


def test_power_names_are_operator_names():
    module = _power_module()

    for name, number in (("PWR1", 0), ("PWR2", 1), ("PWR3", 2), ("PWR4", 3)):
        module.control.set_power(name, 10000, max_on_s=1.0)
        assert module.jc.pwm[-1][:4] == (BOARD, number, 10000, 0)


@pytest.mark.parametrize("max_on_s", [None, 11, 10.001, 0, -1, float("nan"), float("inf")])
def test_max_on_is_required_and_capped(max_on_s):
    module = _power_module()

    with pytest.raises(ValueError, match="max_on_s"):
        module.control.set_power("PWR1", 1, max_on_s=max_on_s)

    assert module.jc.pwm == [] and module.lease.calls == [] and len(module.board.outbox) == 0
    module.control.set_power("PWR1", 1, max_on_s=10)  # the cap itself is allowed
    assert len(module.jc.pwm) == 1
    module.control.set_power("PWR1", 0)  # and off needs none
    assert len(module.jc.pwm) == 2


def test_duty_zero_is_always_sent():
    module = _power_module()
    _answered_with(module, -1, -5)
    module.control.set_commands_allowed(False, "test")
    assert module.control.estop_latched and module.control.board_fault
    assert not module.control.commands_allowed and not module.lease.active
    module.lease.calls.clear()

    future = module.control.set_power("PWR3", 0)

    assert module.jc.pwm[-1][:4] == (BOARD, 2, 0, 0)
    assert module.lease.calls == []  # off needs no lease and starts none
    assert not future.done()  # it is a command like any other: its ACK is the result
    assert _ack_last(module).outcome == "ok" and future.done()


def test_nonzero_refused_until_qualified():
    module = _power_module(armed=False, qualified=False)

    refused = module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0)

    assert (refused.outcome, refused.refusal, refused.command, refused.channel) == (
        "refused", "not_qualified", "pwm", "PWR1")
    assert module.jc.pwm == [] and module.lease.calls == []  # not even a HEARTBEAT
    assert module.control.pending_deadlines == {}
    assert module.board.drain_outbox() == [refused]

    module.control.set_commands_allowed(True, "firmware qualified")
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.lease.calls == ["start"]


@pytest.mark.parametrize("errors,refusal", [
    ((-1, -5), "board_fault"), ((-1,), "estop_latched"), ((), "not_qualified"),
])
def test_power_checks_run_in_the_firmwares_order(errors, refusal):
    module = _power_module()
    _answered_with(module, *errors)
    module.control.set_commands_allowed(False, "test")

    # The range comes before all of them.
    with pytest.raises(ValueError):
        module.control.set_power("PWR1", 10001, max_on_s=5.0)

    assert module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0).refusal == refusal


def test_first_nonzero_waits_for_the_real_echo():
    module = _power_module(armed=False)
    woken = []
    module.control.wake_supervisor = lambda: woken.append(True)
    module.board.echo_seen.set()  # left from an earlier lease: it says nothing about this one

    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.lease.calls == ["start"] and module.lease.active
    assert not module.board.echo_seen.is_set()
    assert woken
    assert module.jc.pwm == [] and not future.done()
    assert module.control.pending_deadlines == {}  # it has not been sent, so no time is running

    module.control.service()
    assert module.jc.pwm == []

    module.bank.translate(io_frame(JerryCANCmdType.HEARTBEAT, b"\xff"))  # our own, looped back
    module.control.service()
    assert module.jc.pwm == []

    module.bank.translate(_echo())
    assert module.jc.pwm == []  # the reader only notes it

    module.control.service()
    (frame,) = module.jc.pwm
    assert frame[:4] == (BOARD, 0, 2500, 0)  # period_us 0: keep the period

    module.control.service()
    assert len(module.jc.pwm) == 1
    assert _ack_last(module) is future.result(timeout=0)
    assert module.control.duties == (2500, 0, 0, 0)
    assert module.lease.calls == ["start"]


def test_an_echo_that_beats_the_lease_start_returning_still_counts():
    module = _power_module(armed=False)
    module.lease.on_start = module.board.echo_seen.set

    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    module.control.service()

    assert len(module.jc.pwm) == 1


def test_a_request_is_left_waiting_while_its_lease_is_still_starting():
    module = _power_module(armed=False)
    in_start, finish_start = _stall_the_lease_start(module)
    futures = []
    caller = _in_thread(lambda: futures.append(module.control.set_power("PWR1", 2500, max_on_s=5.0)))
    assert in_start.wait(5.0)

    tick = _in_thread(module.control.service)  # the supervisor's tick lands while start() runs
    tick.join(0.05)
    assert tick.is_alive()  # or it would find no lease, and refuse the request as no_echo

    finish_start.set()
    _join(caller, tick)
    assert not futures[0].done()
    module.bank.translate(_echo())
    module.control.service()
    assert len(module.jc.pwm) == 1


def test_no_echo_fails_the_command():
    module = _power_module(armed=False)
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.clock.now += 0.25
    module.control.service()
    assert not future.done()

    module.clock.now += 0.25  # the 0.5 s are up
    module.control.service()

    result = future.result(timeout=0)
    assert (result.outcome, result.refusal, result.uuid, result.command) == ("refused", "no_echo", 0, "pwm")
    assert module.jc.pwm == [] and module.control.pending_deadlines == {}
    assert module.board.drain_outbox() == [result]

    module.bank.translate(_echo())  # too late, and nothing is waiting for it
    module.control.service()
    assert module.jc.pwm == []


def test_an_echo_seen_only_after_the_wait_does_not_send_the_stale_request():
    module = _power_module(armed=False)
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.bank.translate(_echo())
    module.clock.now += 2.0  # the supervisor stalled: a valve must not open 2 s after it was asked
    module.control.service()

    assert future.result(timeout=0).refusal == "no_echo"
    assert module.jc.pwm == []


def test_later_nonzero_requests_wait_behind_the_first():
    module = _power_module(armed=False)
    module.control.set_power("PWR1", 1000, max_on_s=5.0)
    module.control.set_power("PWR2", 2000, max_on_s=5.0)
    module.bank.translate(_echo())
    module.control.set_power("PWR3", 3000, max_on_s=5.0)  # the echo is in, but it must not overtake them

    assert module.jc.pwm == []
    assert module.lease.calls == ["start"]

    module.control.service()

    assert [frame[1:3] for frame in module.jc.pwm] == [(0, 1000), (1, 2000), (2, 3000)]


def test_after_no_echo_the_next_request_tries_the_lease_again():
    module = _power_module(armed=False)
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    module.clock.now += 0.5
    module.control.service()
    assert module.lease.active  # the host's intent, though the kernel's countdown may have run out

    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.lease.calls == ["start", "start"]
    assert module.jc.pwm == []
    module.bank.translate(_echo())
    module.control.service()
    assert len(module.jc.pwm) == 1


def test_duty_zero_supersedes_a_request_waiting_for_the_echo():
    module = _power_module(armed=False)
    on = module.control.set_power("PWR1", 2500, max_on_s=5.0)
    other = module.control.set_power("PWR2", 2500, max_on_s=5.0)

    module.control.set_power("PWR1", 0)

    result = on.result(timeout=0)  # the caller's off came after it, so it must never go out
    assert (result.outcome, result.refusal, result.uuid) == ("superseded", None, 0)
    assert module.board.drain_outbox() == [result]
    assert not other.done()

    module.bank.translate(_echo())
    module.control.service()

    assert [frame[1:3] for frame in module.jc.pwm] == [(0, 0), (1, 2500)]


@pytest.mark.parametrize("error,refusal", [(-5, "board_fault"), (-1, "estop_latched")])
def test_a_latch_stops_a_request_waiting_for_the_echo(error, refusal):
    module = _power_module()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)  # answered below
    module.lease.stop()
    waiting = module.control.set_power("PWR2", 2500, max_on_s=5.0)
    sent = len(module.jc.pwm)

    _ack_last(module, error)
    module.bank.translate(_echo())
    module.control.service()

    assert waiting.result(timeout=0).refusal == refusal
    assert len(module.jc.pwm) == sent


def test_losing_qualification_stops_a_request_waiting_for_the_echo():
    module = _power_module(armed=False)
    waiting = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.control.set_commands_allowed(False, "firmware changed")
    module.bank.translate(_echo())
    module.control.service()

    assert waiting.result(timeout=0).refusal == "not_qualified"
    assert module.jc.pwm == []


def test_a_stopped_lease_stops_a_request_waiting_for_the_echo():
    module = _power_module(armed=False)
    waiting = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.lease.stop()
    module.bank.translate(_echo())  # an answer to the HEARTBEAT before the stop
    module.control.service()

    assert waiting.result(timeout=0).refusal == "no_echo"
    assert module.jc.pwm == []


@pytest.mark.parametrize("command,send", [
    ("ttl", lambda control: control.set_ttl("TTL1", True)),
    ("pulse", lambda control: control.pulse_ttl("TTL1", 100)),
    ("pwm", lambda control: control.set_power("PWR1", 2500, max_on_s=5.0)),
    ("pwm_pulse", lambda control: control.pulse_power("PWR1", 2500, 1.0)),
    ("pwm", lambda control: control.set_power("PWR1", 0)),
    ("pwm_period", lambda control: control.set_power_period(1000)),
])
@pytest.mark.parametrize("failure,error", [
    ({"return_value": -105}, -105),  # the socket had no room: SocketCanJerryCAN returns -errno
    ({"side_effect": OSError(19, "No such device")}, -19),
])
def test_a_send_that_fails_ends_the_command_at_once(command, send, failure, error, caplog):
    module = _power_module()
    sender = mock.Mock(**failure)
    module.jc.GPIOWrite = module.jc.GPIOPulse = module.jc.PwmSet = sender

    with caplog.at_level(logging.WARNING):
        future = send(module.control)

    assert "was not sent" in caplog.text
    result = future.result(timeout=0)
    assert (result.outcome, result.error, result.refusal, result.command) == ("send_failed", error, None, command)
    assert result.uuid != 0
    assert module.board.drain_outbox() == [result]
    assert module.control.pending_deadlines == {} and module.control.duties == ALL_OFF

    module.clock.now += 1.0
    module.control.service()

    assert sender.call_count == 1  # never sent again
    assert len(module.board.outbox) == 0  # and it does not end a second time as ack_lost


def test_a_waiting_request_whose_send_fails_is_send_failed():
    module = _power_module(armed=False)
    module.jc.PwmSet = mock.Mock(return_value=-105)
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.bank.translate(_echo())
    module.control.service()

    assert future.result(timeout=0).outcome == "send_failed"
    assert module.control.pending_deadlines == {}


def test_a_send_that_outlives_its_ack_timeout_ends_only_once():
    module = _power_module()

    def slow_send(dst_id, channel, duty_permyriad, period_us, uuid):
        module.clock.now += 1.0
        module.control.expire_requests()  # the supervisor's tick, while the socket blocks
        return -105

    module.jc.PwmSet = slow_send
    result = module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0)

    assert result.outcome == "ack_lost"
    assert module.board.drain_outbox() == [result]


class CanOperationError(Exception):
    """python-can's. It is not an OSError, and it carries its errno as ``error_code``."""

    def __init__(self, message, error_code=None):
        super().__init__(message)
        self.error_code = error_code


@pytest.mark.parametrize("exception,error", [
    (OSError(107, "CAN transport is not open"), -107),
    (CanOperationError("Couldn't send CAN BCM frame", 100), -100),
    (CanOperationError("Couldn't send CAN BCM frame"), -1),
])
def test_a_lease_that_will_not_start_is_send_failed_at_once(exception, error):
    module = _power_module(armed=False)
    module.lease.start_error = exception

    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    result = future.result(timeout=0)
    assert (result.outcome, result.error, result.refusal, result.uuid) == ("send_failed", error, None, 0)
    assert module.board.drain_outbox() == [result]
    assert module.jc.pwm == [] and module.control.pending_deadlines == {}

    module.lease.active = True  # nothing stays behind to go out later
    module.bank.translate(_echo())
    module.control.service()
    assert module.jc.pwm == []


def test_the_real_lease_is_started_for_a_nonzero_duty():
    jc = FakeJc()
    jc.start_heartbeat_task = mock.Mock()
    board = IoModuleBank(jc).board(BOARD)
    board.control.set_commands_allowed(True, "test")

    board.control.set_power("PWR1", 2500, max_on_s=5.0)

    jc.start_heartbeat_task.assert_called_once_with(BOARD, HEARTBEAT_PERIOD_S, HEARTBEAT_LEASE_S)
    assert board.control.lease.active and jc.pwm == []


def test_stored_duty_changes_only_on_ack_zero():
    module = _power_module()

    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert module.control.duties == ALL_OFF  # sent, not answered

    _ack_last(module)
    assert module.control.duties == (2500, 0, 0, 0)

    module.control.set_power("PWR1", 4000, max_on_s=5.0)
    _ack_last(module, -22)  # refused: changes nothing on the board
    assert module.control.duties == (2500, 0, 0, 0)

    module.control.set_power("PWR1", 0)
    assert module.control.duties == (2500, 0, 0, 0)  # may still be on until the board says so

    _ack_last(module)
    assert module.control.duties == ALL_OFF


def test_lost_duty_zero_ack_leaves_the_output_counted_on():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    deadlines = module.control.pending_deadlines

    module.control.set_power("PWR1", 0)
    module.clock.now += 0.25
    module.control.service()

    assert module.control.duties == (2500, 0, 0, 0)
    assert module.control.pending_deadlines == deadlines  # so the supervisor still sends its off


@pytest.mark.parametrize("error,duties", [(0, (2500, 0, 0, 0)), (-116, ALL_OFF)])
def test_a_result_reaches_the_state_before_the_future(error, duties):
    module = _power_module()
    seen = []
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)
    future.add_done_callback(lambda _future: seen.append((module.control.duties, module.lease.active)))

    _ack_last(module, error)

    assert seen == [(duties, error == 0)]


def test_an_ack_that_comes_back_inside_the_send_finds_everything_in_place():
    module = _power_module()
    frames = []

    def answered_at_once(dst_id, channel, duty_permyriad, period_us, uuid):
        frames.append(module.control.pending_deadlines)
        module.bank.translate(ack_frame(uuid, 0))
        return 0

    module.jc.PwmSet = answered_at_once
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert frames == [{0: 105.0}]  # an output is never on without a deadline
    assert future.result(timeout=0).outcome == "ok"
    assert module.control.duties == (2500, 0, 0, 0)


def test_frames_and_the_lease_are_driven_outside_the_lock():
    module = _power_module(armed=False)
    locked = []
    module.lease.on_start = lambda: locked.append(module.control._lock.locked())
    stop = module.lease.stop
    module.lease.stop = lambda: (locked.append(module.control._lock.locked()), stop())

    def send(dst_id, channel, duty_permyriad, period_us, uuid):
        locked.append(module.control._lock.locked())
        return 0

    module.jc.PwmSet = send

    module.control.set_power("PWR1", 2500, max_on_s=5.0)  # lease.start
    module.bank.translate(_echo())
    module.control.service()  # sent by the supervisor
    module.control.set_power("PWR2", 2500, max_on_s=5.0)  # sent by the caller
    module.control.set_power("PWR2", 0)
    module.control.all_power_off("test")  # 4 frames, and lease.stop

    assert locked == [False] * 9


def test_deadline_counts_from_the_send_not_the_ack():
    module = _power_module()
    woken = []
    module.control.wake_supervisor = lambda: woken.append(True)

    module.control.set_power("PWR2", 2500, max_on_s=5.0)

    assert module.control.pending_deadlines == {1: 105.0}
    assert woken  # it may fall due before the supervisor's next tick

    module.clock.now += 0.125
    _ack_last(module)

    assert module.control.pending_deadlines == {1: 105.0}


def test_lost_ack_cannot_extend_the_deadline_and_is_not_sent_again():
    module = _power_module()
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.clock.now += 0.25
    module.control.service()

    result = future.result(timeout=0)
    assert (result.outcome, result.command, result.channel) == ("ack_lost", "pwm", "PWR1")
    assert module.board.drain_outbox() == [result]  # nothing returns it, so the supervisor posts it
    assert module.control.pending_deadlines == {0: 105.0}  # the board has most likely turned it on
    assert module.control.duties == ALL_OFF  # the host has not been told so
    assert len(module.jc.pwm) == 1


def test_deadline_of_a_request_that_waited_counts_from_its_send():
    module = _power_module(armed=False)
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    module.clock.now += 0.25
    module.bank.translate(_echo())
    assert module.control.pending_deadlines == {}

    module.control.service()

    assert module.control.pending_deadlines == {0: 105.25}


def test_duty_zero_ack_clears_the_deadline():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    _turned_on(module, "PWR2", 2500)

    module.control.set_power("PWR1", 0)
    assert set(module.control.pending_deadlines) == {0, 1}  # until the board has said so

    _ack_last(module)

    assert set(module.control.pending_deadlines) == {1}


def test_duty_zero_ack_keeps_the_deadline_of_a_later_nonzero():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.control.set_power("PWR1", 0)
    off_uuid = module.jc.pwm[-1][-1]
    module.clock.now += 1.0
    module.control.set_power("PWR1", 4000, max_on_s=3.0)

    module.bank.translate(ack_frame(off_uuid, 0))

    assert module.control.pending_deadlines == {0: 104.0}  # whether or not the second one's ACK comes
    assert module.control.duties == ALL_OFF

    _ack_last(module)

    assert module.control.pending_deadlines == {0: 104.0}
    assert module.control.duties == (4000, 0, 0, 0)


def test_refused_nonzero_gives_back_the_deadline_it_replaced():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.clock.now += 1.0
    module.control.set_power("PWR1", 4000, max_on_s=9.0)
    assert module.control.pending_deadlines == {0: 110.0}

    _ack_last(module, -22)  # "changes nothing": PWR1 is still on at 2500, and must not lose its deadline

    assert module.control.pending_deadlines == {0: 105.0}
    assert module.control.duties == (2500, 0, 0, 0)


def test_unsent_nonzero_gives_back_the_deadline_it_replaced():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.jc.PwmSet = mock.Mock(return_value=-105)
    module.clock.now += 1.0

    module.control.set_power("PWR1", 4000, max_on_s=9.0)

    assert module.control.pending_deadlines == {0: 105.0}


def test_refusal_of_an_earlier_nonzero_leaves_the_deadline_of_a_later_one():
    module = _power_module()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    earlier_uuid = module.jc.pwm[-1][-1]
    module.clock.now += 1.0
    module.control.set_power("PWR1", 4000, max_on_s=3.0)

    module.bank.translate(ack_frame(earlier_uuid, -22))

    assert module.control.pending_deadlines == {0: 104.0}
    _ack_last(module)
    assert module.control.pending_deadlines == {0: 104.0}


def test_a_host_refusal_leaves_the_deadline_of_an_output_already_on():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)

    module.control.set_commands_allowed(False, "firmware changed")
    assert module.control.set_power("PWR1", 4000, max_on_s=9.0).result(timeout=0).refusal == "not_qualified"

    assert module.control.pending_deadlines == {0: 105.0}


@pytest.mark.parametrize("seed", range(40))
def test_an_output_that_may_be_on_always_has_a_deadline(seed):
    """Whatever order the commands, answers and losses come in, the supervisor can still switch it off.

    This plays the board: ``wire`` holds the frames it has not read, ``on_board`` what it has done
    with those it has. Each frame's fate is one of the board's answers, a lost ACK or a lost frame.
    A frame can sit on the wire past its ACK's time, but not for the 255 commands it would take
    its uuid to come round again: a stale ACK matched to a new command is a different problem.
    """
    rng = random.Random(seed)
    module = _power_module(armed=False)
    control = module.control
    wire = []
    on_board = list(ALL_OFF)

    def send(dst_id, channel, duty_permyriad, period_us, uuid):
        if rng.random() < 0.1:
            return -105
        wire.append((channel, duty_permyriad, period_us, uuid, module.clock.now))
        return 0

    module.jc.PwmSet = send

    def the_board_reads_a_frame():
        channel, duty, period_us, uuid, _sent_at = wire.pop(0)
        fate = rng.choice((0, 0, 0, "ack_lost", "frame_lost", -22, -19, -116))
        if fate == "frame_lost":
            return
        if duty == 0 and fate in (-22, -116):
            fate = 0  # the board accepts duty 0 whatever else is wrong
        if fate == -116 or (fate == -19 and period_us):
            on_board[:] = ALL_OFF  # README row 5: a driver refusal of a duty alone is not stored and changes nothing
        elif fate in (0, "ack_lost"):
            on_board[channel] = duty
        if fate != "ack_lost":
            module.bank.translate(ack_frame(uuid, fate))

    def frames_swap_on_the_way_to_the_board():
        # The send-order lock keeps two of this host's frames from swapping at the socket. This is harder than that.
        if len(wire) >= 2 and wire[-1][4] == wire[-2][4]:
            wire[-1], wire[-2] = wire[-2], wire[-1]

    def tick():
        module.clock.now += 0.125
        while wire and module.clock.now - wire[0][4] >= 1.0:
            the_board_reads_a_frame()
        control.service()

    channels = [name for name, _number in NUCLEO_H1_CHANNEL_MAP.power]
    steps = (
        lambda: control.set_power(rng.choice(channels), rng.randint(1, 10000), max_on_s=rng.choice((1.0, 5.0))),
        lambda: control.set_power(rng.choice(channels), 0),
        lambda: control.all_power_off("test"),
        lambda: control.set_power_period(rng.randint(10, 6553)),
        lambda: wire and the_board_reads_a_frame(),
        lambda: wire and the_board_reads_a_frame(),
        lambda: wire and the_board_reads_a_frame(),
        frames_swap_on_the_way_to_the_board,
        lambda: module.bank.translate(_echo()),
        tick,
    )

    for _ in range(600):
        rng.choice(steps)()

        may_be_on = {channel for channel, duty in enumerate(on_board) if duty}
        may_be_on |= {channel for channel, duty, _period_us, _uuid, _sent_at in wire if duty}
        may_be_on |= {channel for channel, duty in enumerate(control.duties) if duty}
        assert may_be_on <= set(control.pending_deadlines)


def test_period_change_refused_while_any_output_on():
    module = _power_module()
    _turned_on(module, "PWR3", 2500)
    sent = len(module.jc.pwm)

    refused = module.control.set_power_period(2000).result(timeout=0)

    assert (refused.outcome, refused.refusal, refused.command, refused.channel) == (
        "refused", "outputs_on", "pwm_period", None)
    assert refused.request == {"pwm_channel": 0, "duty_permyriad": 0, "period_us": 2000}
    assert len(module.jc.pwm) == sent
    assert module.board.drain_outbox() == [refused]

    module.control.set_power("PWR3", 0)
    _ack_last(module)
    future = module.control.set_power_period(2000)

    assert module.jc.pwm[-1][:4] == (BOARD, 0, 0, 2000)  # channel 0 with duty 0: one call for all four
    assert _ack_last(module) is future.result(timeout=0)
    assert future.result().outcome == "ok"


def test_period_change_refused_while_a_nonzero_is_in_flight():
    module = _power_module()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.control.set_power_period(2000).result(timeout=0).refusal == "outputs_on"
    assert len(module.jc.pwm) == 1


def test_period_change_refused_while_a_nonzero_waits_for_the_echo():
    module = _power_module(armed=False)
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.control.set_power_period(2000).result(timeout=0).refusal == "outputs_on"
    assert module.jc.pwm == []


def test_period_change_refused_after_a_lost_ack():
    module = _power_module()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    module.clock.now += 0.25
    module.control.service()
    assert module.control.duties == ALL_OFF  # but the board has most likely turned it on

    assert module.control.set_power_period(2000).result(timeout=0).refusal == "outputs_on"
    assert len(module.jc.pwm) == 1


def test_period_change_refused_until_qualified():
    module = _power_module(armed=False, qualified=False)

    assert module.control.set_power_period(2000).result(timeout=0).refusal == "not_qualified"
    assert module.jc.pwm == []


@pytest.mark.parametrize("period_us,ok", [(0, False), (9, False), (10, True), (6553, True), (6554, False)])
def test_period_limits_before_anything_is_sent(period_us, ok):
    module = _power_module()

    if ok:
        module.control.set_power_period(period_us)
        assert [frame[3] for frame in module.jc.pwm] == [period_us]
    else:
        with pytest.raises(ValueError, match="10 to 6553"):
            module.control.set_power_period(period_us)
        assert module.jc.pwm == [] and len(module.board.outbox) == 0


def test_period_is_stored_when_the_board_accepts_it():
    module = _power_module()
    assert module.control.period_us is None  # the host has not set one

    module.control.set_power_period(2000)
    assert module.control.period_us is None
    _ack_last(module, -19)  # the README's row 5: "at the previous period"
    assert module.control.period_us is None

    module.control.set_power_period(2000)
    _ack_last(module)
    assert module.control.period_us == 2000


def test_pulse_power_schedules_its_own_off():
    module = _power_module()

    future = module.control.pulse_power("PWR2", 5000, 0.25)

    assert module.jc.pwm[-1][:4] == (BOARD, 1, 5000, 0)
    assert module.control.pending_deadlines == {1: 100.25}
    assert len(module.jc.pwm) == 1  # the off comes from the supervisor, at the deadline

    result = _ack_last(module)

    assert result is future.result(timeout=0)
    assert (result.command, result.channel, result.outcome) == ("pwm_pulse", "PWR2", "ok")
    assert result.request == {"pwm_channel": 1, "duty_permyriad": 5000, "period_us": 0, "duration_s": 0.25}
    assert module.control.duties == (0, 5000, 0, 0)
    assert module.control.pending_deadlines == {1: 100.25}


def test_pulse_power_goes_through_the_same_checks():
    module = _power_module(armed=False, qualified=False)
    assert module.control.pulse_power("PWR1", 5000, 0.25).result(timeout=0).refusal == "not_qualified"

    module.control.set_commands_allowed(True, "test")
    module.control.pulse_power("PWR1", 5000, 0.25)
    assert module.lease.calls == ["start"] and module.jc.pwm == []  # waits for the echo too

    module.clock.now += 0.25
    module.bank.translate(_echo())
    module.control.service()
    assert module.control.pending_deadlines == {0: 100.5}  # the time on starts at the send


@pytest.mark.parametrize("duration_s", [0, -0.25, 10.001, float("nan"), float("inf")])
def test_pulse_power_duration_limits(duration_s):
    module = _power_module()

    with pytest.raises(ValueError, match="duration_s"):
        module.control.pulse_power("PWR1", 5000, duration_s)

    assert module.jc.pwm == []
    module.control.pulse_power("PWR1", 5000, 10.0)  # the cap itself is allowed
    assert len(module.jc.pwm) == 1


def test_pulse_power_needs_a_duty():
    module = _power_module()

    with pytest.raises(ValueError, match="duty"):
        module.control.pulse_power("PWR1", 0, 1.0)

    assert module.jc.pwm == []


def test_all_power_off_sends_zero_everywhere_then_stops_the_lease():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    _turned_on(module, "PWR4", 7000)
    module.jc.pwm.clear()
    frames_at_stop = []
    stop = module.lease.stop
    module.lease.stop = lambda: (frames_at_stop.append(len(module.jc.pwm)), stop())

    module.control.all_power_off("session ended")

    assert [frame[:4] for frame in module.jc.pwm] == [(BOARD, number, 0, 0) for number in range(4)]
    assert frames_at_stop == [4] and not module.lease.active
    assert module.control.duties == (2500, 0, 0, 7000)  # it does not wait: only the ACKs move these

    for frame in module.jc.pwm:
        module.bank.translate(ack_frame(frame[-1], 0))

    assert module.control.duties == ALL_OFF
    assert module.control.pending_deadlines == {}


def test_all_power_off_supersedes_every_request_waiting_for_the_echo():
    module = _power_module(armed=False)
    first = module.control.set_power("PWR1", 2500, max_on_s=5.0)
    second = module.control.set_power("PWR2", 2500, max_on_s=5.0)

    module.control.all_power_off("session ended")
    module.bank.translate(_echo())
    module.lease.active = True  # even if something starts the lease again
    module.control.service()

    assert first.result(timeout=0).outcome == "superseded"
    assert second.result(timeout=0).outcome == "superseded"
    assert [frame[2] for frame in module.jc.pwm] == [0, 0, 0, 0]


def test_all_power_off_goes_on_past_an_output_it_cannot_switch_off(caplog):
    module = _power_module()
    register = module.control.requests.register
    attempts = []

    def a_bug_on_the_first_call(*args, **kwargs):
        attempts.append(args[1])
        if len(attempts) == 1:
            raise ZeroDivisionError("a bug")
        return register(*args, **kwargs)

    module.control.requests.register = a_bug_on_the_first_call
    frames = []

    def send(dst_id, channel, duty_permyriad, period_us, uuid):
        frames.append(channel)
        return -105 if channel == 1 else 0

    module.jc.PwmSet = send

    with caplog.at_level(logging.ERROR):
        module.control.all_power_off("safety shutdown")

    assert attempts == ["PWR1", "PWR2", "PWR3", "PWR4"]
    assert frames == [1, 2, 3]
    assert "PWR1" in caplog.text
    assert not module.lease.active


def test_all_power_off_is_not_stopped_by_latches_or_qualification():
    module = _power_module()
    _answered_with(module, -1, -5)
    module.control.set_commands_allowed(False, "test")
    module.jc.pwm.clear()

    module.control.all_power_off("safety shutdown")

    assert [frame[1:3] for frame in module.jc.pwm] == [(number, 0) for number in range(4)]


def test_all_power_off_sends_zero_to_every_output_and_stops_the_lease():
    module = _power_module()  # in ESTOP, the state the operator most wants to be sure of
    _turned_on(module, "PWR2", 2500)
    module.control.estop("operator")
    _estop_frames_done()
    module.lease.active = True  # had anything started it since
    module.jc.pwm.clear()

    module.control.all_power_off("session ended")

    assert [frame[:4] for frame in module.jc.pwm] == [(BOARD, number, 0, 0) for number in range(4)]
    assert not module.lease.active


# --- The order frames reach the socket ------------------------------------------------------------

def _in_thread(target, *args, **kwargs):
    thread = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread


def _join(*threads):
    for thread in threads:
        thread.join(5.0)
        assert not thread.is_alive()


def _stall_a_frame(module, is_it=lambda duty_permyriad, period_us: duty_permyriad != 0):
    """The first frame ``is_it`` picks out stalls on its way to the socket, as a full socket would hold
    it, until the second event is set. Everything that does reach the socket is in ``module.jc.pwm``."""
    entered, unblock = threading.Event(), threading.Event()
    send = module.jc.PwmSet

    def stalled(dst_id, channel, duty_permyriad, period_us, uuid):
        if is_it(duty_permyriad, period_us) and not entered.is_set():
            entered.set()
            assert unblock.wait(5.0)
        return send(dst_id, channel, duty_permyriad, period_us, uuid)

    module.jc.PwmSet = stalled
    return entered, unblock


def _stall_the_lease_start(module):
    """``lease.start`` holds until the second event is set. The first says it has begun."""
    entered, finish = threading.Event(), threading.Event()

    def stalled():
        entered.set()
        assert finish.wait(5.0)

    module.lease.on_start = stalled
    return entered, finish


def _frames(module):
    return [frame[1:4] for frame in module.jc.pwm]


def test_an_off_issued_during_a_send_reaches_the_socket_after_it():
    module = _power_module()
    entered, unblock = _stall_a_frame(module)
    on = _in_thread(module.control.set_power, "PWR1", 2500, max_on_s=5.0)
    assert entered.wait(5.0)

    off = _in_thread(module.control.set_power, "PWR1", 0)
    off.join(0.05)

    assert off.is_alive() and module.jc.pwm == []  # decided second, so it goes second

    unblock.set()
    _join(on, off)

    assert _frames(module) == [(0, 2500, 0), (0, 0, 0)]  # the last frame wins on the board


def test_an_on_whose_ack_lapsed_during_its_send_cannot_land_after_the_off():
    # The trace from the Task 7 review: without the order, this off is acked and clears the deadline,
    # and then the on lands, with nothing left to end it.
    module = _power_module()
    entered, unblock = _stall_a_frame(module)
    on = _in_thread(module.control.set_power, "PWR1", 10000, max_on_s=1.0)
    assert entered.wait(5.0)
    module.clock.now += 0.3
    module.control.expire_requests()  # what a tick does first, and it does not wait for the send
    assert module.board.drain_outbox()[0].outcome == "ack_lost"

    off = _in_thread(module.control.set_power, "PWR1", 0)
    off.join(0.05)
    assert off.is_alive()
    unblock.set()
    _join(on, off)

    assert _frames(module) == [(0, 10000, 0), (0, 0, 0)]
    assert _ack_last(module).outcome == "ok"
    assert module.control.pending_deadlines == {}


def test_an_off_issued_while_a_tick_sends_a_waiting_request_goes_after_it():
    # The other trace: no stall is needed, only an off between service()'s decision and its frame.
    module = _power_module(armed=False)
    module.control.set_power("PWR1", 10000, max_on_s=10.0)
    module.bank.translate(_echo())
    entered, unblock = _stall_a_frame(module)
    tick = _in_thread(module.control.service)
    assert entered.wait(5.0)

    off = _in_thread(module.control.set_power, "PWR1", 0)
    off.join(0.05)
    assert off.is_alive()
    unblock.set()
    _join(tick, off)

    assert _frames(module) == [(0, 10000, 0), (0, 0, 0)]
    for frame in module.jc.pwm:
        module.bank.translate(ack_frame(frame[-1], 0))
    assert module.control.duties == ALL_OFF and module.control.pending_deadlines == {}


def test_all_power_off_issued_during_a_send_goes_after_it_and_all_at_once():
    module = _power_module()
    entered, unblock = _stall_a_frame(module)
    on = _in_thread(module.control.set_power, "PWR2", 2500, max_on_s=5.0)
    assert entered.wait(5.0)

    off = _in_thread(module.control.all_power_off, "test")
    off.join(0.05)
    assert off.is_alive()
    unblock.set()
    _join(on, off)

    assert _frames(module) == [(1, 2500, 0), (0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    assert not module.lease.active


def test_a_nonzero_issued_during_a_period_change_goes_after_it():
    module = _power_module()
    entered, unblock = _stall_a_frame(module, lambda duty_permyriad, period_us: period_us != 0)
    period = _in_thread(module.control.set_power_period, 2000)
    assert entered.wait(5.0)

    on = _in_thread(module.control.set_power, "PWR2", 2500, max_on_s=5.0)
    on.join(0.05)
    assert on.is_alive()
    unblock.set()
    _join(period, on)

    assert _frames(module) == [(0, 0, 2000), (1, 2500, 0)]


def test_a_blocked_send_does_not_hold_up_the_reader_or_a_stop():
    module = _power_module()
    _turned_on(module, "PWR2", 2500)
    entered, unblock = _stall_a_frame(module)
    on = _in_thread(module.control.set_power, "PWR1", 2500, max_on_s=5.0)
    assert entered.wait(5.0)
    (on_uuid,) = module.control.requests._in_flight
    off = _in_thread(module.control.set_power, "PWR1", 0)  # waiting for the send, as a later sender would

    try:
        reader = _in_thread(lambda: [module.bank.translate(frame) for frame in (
            ack_frame(on_uuid, -116),  # which stops the lease
            _echo(board_us=1_000_000),
            _echo(board_us=4_000_000),  # an echo gap
            sampled_gpio_read_frame(0, board_us=500, boot_id=0xB008),  # a new boot
        )])
        reader.join(2.0)
        assert not reader.is_alive()
        expiry = _in_thread(module.control.expire_requests)
        expiry.join(2.0)
        assert not expiry.is_alive()
        stop = _in_thread(module.control.estop, "operator")
        stop.join(2.0)
        assert not stop.is_alive()
        assert module.control.estop_latched and not module.lease.active
    finally:
        unblock.set()
        _join(on, off)
        _estop_frames_done()


def test_qualification_is_read_where_the_send_is_decided():
    module = _power_module()
    held = []
    refusal = module.control._power_on_refusal
    module.control._power_on_refusal = lambda: (held.append(module.control._lock.locked()), refusal())[1]

    module.control.set_power("PWR1", 2500, max_on_s=5.0)  # the direct path
    module.lease.stop()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)  # the one that waits for the echo
    module.bank.translate(_echo())
    module.control.service()

    assert held == [True, True, True]


def test_losing_qualification_cannot_land_inside_a_decision():
    module = _power_module()

    with module.control._lock:
        setter = _in_thread(module.control.set_commands_allowed, False, "firmware changed")
        setter.join(0.05)
        assert setter.is_alive()

    _join(setter)
    assert not module.control.commands_allowed


def test_a_period_change_reads_qualification_where_it_decides():
    module = _power_module()
    held = []

    class Control(IoModuleControl):
        @property
        def commands_allowed(self):
            held.append(self._lock.locked())
            return True

        @commands_allowed.setter
        def commands_allowed(self, value):
            pass

    control = Control(module.board, module.jc, NUCLEO_H1_CHANNEL_MAP, lease=module.lease, max_on_cap_s=10.0)

    control.set_power_period(2000)

    assert held == [True]


def _fill_the_pool(module):
    return [module.control.requests.register("ttl", "TTL1", {}, gpio_refusal)[0] for _ in range(255)]


def test_an_off_goes_out_with_the_pool_full_of_commands_still_in_flight(caplog):
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    in_flight = _fill_the_pool(module)
    assert sorted(in_flight) == list(range(1, 256))

    with caplog.at_level(logging.ERROR):
        future = module.control.set_power("PWR1", 0)

    # Uuid 0 belongs to no command: every other one would answer for a command it did not send.
    assert module.jc.pwm[-1] == (BOARD, 0, 0, 0, 0)
    result = future.result(timeout=0)  # no ACK can be matched to it, so it is over now
    assert (result.outcome, result.error, result.uuid, result.channel) == ("ack_lost", 0, 0, "PWR1")
    assert module.board.drain_outbox() == [result]
    assert "PWR1" in caplog.text

    # Whether the board took it is not known, so the supervisor's retries still have their deadline.
    assert module.control.duties == (2500, 0, 0, 0)
    assert set(module.control.pending_deadlines) == {0}
    assert module.bank.translate(ack_frame(0, 0)) is None  # its ACK belongs to nothing
    assert module.control.duties == (2500, 0, 0, 0)


def test_an_off_with_the_pool_full_supersedes_first():
    module = _power_module(armed=False)
    on = module.control.set_power("PWR1", 2500, max_on_s=5.0)
    _fill_the_pool(module)

    module.control.set_power("PWR1", 0)
    module.bank.translate(_echo())
    module.control.service()

    assert on.result(timeout=0).outcome == "superseded"
    assert [frame[1:3] for frame in module.jc.pwm] == [(0, 0)]


def test_an_off_expires_what_has_lapsed_before_it_needs_an_uuid():
    module = _power_module()
    in_flight = _fill_the_pool(module)
    module.clock.now += 0.25

    future = module.control.set_power("PWR1", 0)

    uuid = module.jc.pwm[-1][-1]
    assert uuid in in_flight  # it has one of its own, so its ACK is its result
    assert len([result for result in module.board.drain_outbox() if result.outcome == "ack_lost"]) == 255
    assert module.bank.translate(ack_frame(uuid, 0)) is future.result(timeout=0)
    assert future.result().outcome == "ok"


def test_an_off_with_the_pool_full_says_if_it_could_not_be_sent():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    _fill_the_pool(module)
    module.jc.PwmSet = mock.Mock(side_effect=OSError(19, "No such device"))

    result = module.control.set_power("PWR1", 0).result(timeout=0)

    assert (result.outcome, result.error, result.uuid) == ("send_failed", -19, 0)
    assert module.board.drain_outbox() == [result]


def test_all_power_off_reaches_every_output_with_the_pool_full():
    module = _power_module()
    _fill_the_pool(module)

    module.control.all_power_off("safety shutdown")

    assert module.jc.pwm == [(BOARD, number, 0, 0, 0) for number in range(4)]
    assert not module.lease.active


def test_a_nonzero_with_the_pool_full_is_still_the_callers_error():
    module = _power_module()
    _fill_the_pool(module)

    with pytest.raises(RuntimeError, match="no free uuid"):
        module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.jc.pwm == [] and module.control.pending_deadlines == {}


def test_a_lease_start_racing_all_power_off_does_not_leave_the_lease_running():
    module = _power_module(armed=False)
    in_start, finish_start = _stall_the_lease_start(module)
    futures = []
    caller = _in_thread(lambda: futures.append(module.control.set_power("PWR1", 2500, max_on_s=5.0)))
    assert in_start.wait(5.0)

    off = _in_thread(module.control.all_power_off, "session ended")
    off.join(0.05)
    assert off.is_alive()  # its stop must come after that start, or the start would undo it
    finish_start.set()
    _join(caller, off)

    assert not module.lease.active
    assert module.lease.calls == ["start", "stop"]
    assert futures[0].result(timeout=0).outcome == "superseded"


def test_a_request_cannot_send_behind_the_stop_of_all_power_off():
    module = _power_module()
    futures = []
    callers = []
    stop = module.lease.stop

    def stop_with_a_caller_arriving():
        callers.append(_in_thread(lambda: futures.append(module.control.set_power("PWR1", 2500, max_on_s=5.0))))
        callers[0].join(0.05)
        stop()

    module.lease.stop = stop_with_a_caller_arriving

    module.control.all_power_off("session ended")
    _join(*callers)

    assert [frame[2] for frame in module.jc.pwm] == [0, 0, 0, 0]  # it found the lease stopped, so it waits for an echo
    assert module.lease.calls == ["stop", "start"] and module.lease.active
    assert not futures[0].done()


def test_a_request_after_all_power_off_starts_a_lease_of_its_own():
    module = _power_module(armed=False)
    module.control.all_power_off("session ended")

    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.lease.active and not future.done()  # a caller going on, not a race


def test_stop_lease_if_quiet_stops_only_a_quiet_lease():
    module = _power_module()
    assert module.control.stop_lease_if_quiet() is True
    assert not module.lease.active

    module.lease.active = True
    module.board.echo_seen.set()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)  # its deadline runs until its off is acked

    assert module.control.stop_lease_if_quiet() is False
    assert module.lease.active


def test_stop_lease_if_quiet_leaves_a_request_waiting_for_the_echo_its_lease():
    module = _power_module(armed=False)
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.control.stop_lease_if_quiet() is False
    assert module.lease.active


def test_no_send_can_land_between_the_quiet_check_and_the_stop():
    module = _power_module()
    futures = []
    callers = []
    stop = module.lease.stop

    def stop_with_a_caller_arriving():
        callers.append(_in_thread(lambda: futures.append(module.control.set_power("PWR1", 2500, max_on_s=5.0))))
        callers[0].join(0.05)
        stop()

    module.lease.stop = stop_with_a_caller_arriving

    assert module.control.stop_lease_if_quiet() is True
    _join(*callers)

    assert module.jc.pwm == []  # it found the lease stopped, so it waits for an echo of a new one
    assert module.lease.calls == ["stop", "start"] and module.lease.active
    assert not futures[0].done()


# --- ESTOP --------------------------------------------------------------------------------------

# To the module alone: the pellet obeys a broadcast one too, and would stop and latch its stage.
ESTOP_ON = (8, JerryCANCmdType.ESTOP, 1)
ESTOP_OFF = (8, JerryCANCmdType.ESTOP, 0)


def _estop_frames_done():
    """The frames of a stop go on a thread of their own. This waits for it, so that a test sees them all."""
    for thread in threading.enumerate():
        if thread.name.startswith("IoModuleEstop"):
            thread.join(2.0)


def test_estop_order_is_latch_then_lease_then_frames():
    module = _power_module()
    seen = []
    stop = module.lease.stop

    def recording_stop():
        seen.append(("lease stop", module.control.estop_latched))
        stop()

    module.lease.stop = recording_stop
    module.jc.on_estop = lambda: seen.append(("frame", module.control.estop_latched, module.lease.active))

    module.control.estop("operator")
    _estop_frames_done()

    assert seen == [("lease stop", True)] + [("frame", True, False)] * 3
    assert module.jc.estops == [ESTOP_ON] * 3


def test_estop_frames_go_20_ms_apart():
    module = _power_module()
    sent_at = []
    module.jc.on_estop = lambda: sent_at.append(time.perf_counter())

    module.control.estop("operator")
    _estop_frames_done()

    assert [later - earlier >= 0.020 for earlier, later in zip(sent_at, sent_at[1:])] == [True, True]


def test_estop_does_not_wait_for_a_blocked_send():
    module = _power_module()
    entered, unblock = threading.Event(), threading.Event()
    senders = []

    def blocked(enable, dst_id):
        senders.append(threading.current_thread())
        entered.set()
        unblock.wait(5.0)
        return 0

    module.jc.EStop = blocked
    try:
        started = time.perf_counter()
        module.control.estop("operator")
        elapsed = time.perf_counter() - started

        assert elapsed < 2.5  # the fake holds its send for 5 s, so this is plenty of room on a busy host
        assert module.control.estop_latched and not module.lease.active
        assert entered.wait(1.0)
        assert senders[0].daemon and senders[0] is not threading.current_thread()
    finally:
        unblock.set()
        _estop_frames_done()


def test_estop_refuses_arming_until_released():
    module = _power_module()
    module.control.estop("operator")
    _estop_frames_done()
    module.lease.calls.clear()

    refused = module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0)

    assert (refused.outcome, refused.refusal, refused.uuid) == ("refused", "estop_latched", 0)
    assert module.jc.pwm == [] and module.lease.calls == []

    module.control.release_estop()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert not module.control.estop_latched
    assert module.lease.calls == ["start"]


def test_release_sends_zero_and_turns_nothing_on():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.control.estop("operator")
    _estop_frames_done()
    module.control.set_power("PWR1", 0)  # what the supervisor sends at the deadline
    _ack_last(module)
    module.jc.estops.clear()
    module.lease.calls.clear()
    sent = len(module.jc.pwm)

    module.control.release_estop()
    module.control.service()

    assert module.jc.estops == [ESTOP_OFF]
    assert not module.control.estop_latched
    assert not module.lease.active and module.lease.calls == []
    assert module.control.duties == ALL_OFF
    assert len(module.jc.pwm) == sent


def test_release_with_no_latch_still_sends_it():
    # A host that restarted cannot know the board kept its ESTOP.
    module = _power_module()

    module.control.release_estop()

    assert module.jc.estops == [ESTOP_OFF]
    assert module.lease.active  # and it has nothing to do with the lease


def test_estop_zeroes_the_stored_duties_once_the_lease_has_stopped():
    # With the lease stopped they are off within 2 s whatever became of the frames, which have no
    # ACK. The deadline stands, so if they are not off yet the supervisor's off still goes.
    module = _power_module()
    _turned_on(module, "PWR1", 2500, max_on_s=5.0)
    duties_at_stop = []
    stop = module.lease.stop
    module.lease.stop = lambda: (duties_at_stop.append(module.control.duties), stop())

    module.control.estop("operator")
    _estop_frames_done()

    assert duties_at_stop == [(2500, 0, 0, 0)]
    assert module.control.duties == ALL_OFF
    assert module.control.pending_deadlines == {0: 105.0}


def test_estop_frames_that_fail_do_not_stop_the_rest_and_are_logged(caplog):
    module = _power_module()
    tries = []

    def failing(enable, dst_id):
        tries.append(enable)
        if len(tries) == 1:
            return -105
        if len(tries) == 2:
            raise OSError(5, "python-can raises its own")
        return 0

    module.jc.EStop = failing

    with caplog.at_level(logging.ERROR):
        module.control.estop("operator")
        _estop_frames_done()

    assert tries == [True, True, True]
    assert caplog.text.count("was not sent") == 2
    assert module.control.estop_latched and not module.lease.active


def test_a_request_from_before_a_stop_is_never_sent_after_the_release():
    # All within one tick, so nothing else has refused it, and the second request's echo would send it.
    module = _power_module(armed=False)
    before = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.control.estop("operator")
    _estop_frames_done()
    module.control.release_estop()

    result = before.result(timeout=0)
    assert (result.outcome, result.refusal, result.uuid) == ("refused", "estop_latched", 0)
    assert module.board.drain_outbox() == [result]

    module.control.set_power("PWR2", 1000, max_on_s=5.0)
    module.bank.translate(_echo())
    module.control.service()

    assert [frame[1:3] for frame in module.jc.pwm] == [(1, 1000)]


def test_a_release_with_no_latch_leaves_a_request_waiting():
    # The release goes to every module, so one can be released that was never stopped. Nothing refused this one.
    module = _power_module(armed=False)
    waiting = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.control.release_estop()

    assert not waiting.done()
    module.bank.translate(_echo())
    module.control.service()
    assert [frame[1:3] for frame in module.jc.pwm] == [(0, 2500)]


def test_a_release_waits_for_a_frame_already_on_its_way():
    # Decided before the stop: it must reach the board while the board is still stopped, not after the release.
    module = _power_module()
    entered, unblock = _stall_a_frame(module)
    on = _in_thread(module.control.set_power, "PWR1", 2500, max_on_s=5.0)
    assert entered.wait(5.0)
    module.control.estop("operator")
    _estop_frames_done()
    module.jc.estops.clear()

    release = _in_thread(module.control.release_estop)
    release.join(0.05)
    assert release.is_alive() and module.jc.estops == []

    unblock.set()
    _join(on, release)

    assert module.jc.estops == [ESTOP_OFF]
    assert len(module.jc.pwm) == 1


def test_a_stop_wakes_the_supervisor():
    # What it has to do is refuse the requests waiting for the echo.
    module = _power_module()
    woken = []
    module.control.wake_supervisor = lambda: woken.append(True)

    module.control.estop("operator")
    _estop_frames_done()

    assert woken


def test_a_release_that_cannot_be_sent_makes_no_latch_that_was_not_there(caplog):
    module = _power_module()
    _turned_on(module)
    module.jc.EStop = lambda enable, dst_id: -105

    with caplog.at_level(logging.ERROR):
        module.control.release_estop()

    assert not module.control.estop_latched  # the board was not in ESTOP, as far as the host knows
    assert "was not sent" in caplog.text
    assert module.lease.active
    assert module.control.set_power("PWR2", 1000, max_on_s=5.0).done() is False


def test_a_release_that_cannot_be_sent_does_not_clear_a_stop_that_came_during_it():
    module = _power_module()
    sends = []

    def fails_with_a_stop_arriving(enable, dst_id):
        sends.append(enable)
        if len(sends) == 1:
            module.control.estop("operator")
            return -105
        return 0

    module.jc.EStop = fails_with_a_stop_arriving

    module.control.release_estop()
    _estop_frames_done()

    assert module.control.estop_latched


def test_a_release_that_cannot_be_sent_keeps_the_latch(caplog):
    module = _power_module()
    module.control.estop("operator")
    _estop_frames_done()
    module.jc.EStop = lambda enable, dst_id: -105

    with caplog.at_level(logging.ERROR):
        module.control.release_estop()

    assert module.control.estop_latched  # the board has not been told, so it will still refuse
    assert "was not sent" in caplog.text


def test_a_release_ends_the_frames_of_a_stop_still_going():
    # A late ESTOP(1) would undo the release, and only a refused PWM_SET would show it.
    module = _power_module()
    gap = threading.Event()
    first_frame = threading.Event()
    latch_at_frame = []

    def frame_sent():
        latch_at_frame.append(module.control.estop_latched)
        first_frame.set()

    module.jc.on_estop = frame_sent

    with mock.patch("reachaq.device.io_module_control.time.sleep", lambda _seconds: gap.wait(2.0)):
        module.control.estop("operator")
        assert first_frame.wait(1.0)

        module.control.release_estop()
        gap.set()
        _estop_frames_done()

    assert module.jc.estops == [ESTOP_ON, ESTOP_OFF]
    assert latch_at_frame == [True, False]  # gone before ESTOP(0), or a frame could still follow it


def test_estop_takes_no_lock():
    # Whatever is holding the control's lock, the latch and the lease's stop must not wait for it.
    module = _power_module()
    _turned_on(module, "PWR1", 2500)

    with module.control._lock:
        thread = threading.Thread(target=module.control.estop, args=("operator",), daemon=True)
        thread.start()
        thread.join(1.0)

        assert not thread.is_alive()
        assert module.control.estop_latched and not module.lease.active

    assert module.control.duties == ALL_OFF
    _estop_frames_done()


def test_a_stop_during_a_lease_start_does_not_leave_the_lease_running():
    # The request passed the latch before the stop, so the start can land after the stop's lease.stop.
    module = _power_module(armed=False)
    module.lease.on_start = lambda: module.control.estop("operator")

    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)
    _estop_frames_done()

    assert not module.lease.active
    assert module.lease.calls == ["start", "stop", "stop"]

    module.bank.translate(_echo())
    module.control.service()

    assert future.result(timeout=0).refusal == "estop_latched"
    assert module.jc.pwm == []


def test_eperm_zeroes_the_stored_duties():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.control.set_power("PWR2", 100, max_on_s=5.0)

    assert _ack_last(module, -1).refusal == "estop"

    # README: ESTOP sets every duty to 0, and this is the board saying it is in ESTOP.
    assert module.control.duties == ALL_OFF
    assert set(module.control.pending_deadlines) == {0}  # an off the board does not need costs nothing
    assert len(module.jc.pwm) == 2


# --- A new boot ---------------------------------------------------------------------------------

def _new_boot(module, boot_id=0xB008):
    """The first frame of the board's next boot."""
    module.bank.translate(sampled_gpio_read_frame(0, board_us=500, boot_id=boot_id))


def _heard_from(module):
    """A first frame, which is what makes the next boot id a new boot rather than the first one seen."""
    module.bank.translate(sampled_gpio_read_frame(0, board_us=500))


def test_reset_while_estopped_resends_estop():
    module = _power_module()
    _turned_on(module)
    module.control.estop("operator")
    _estop_frames_done()
    module.jc.estops.clear()
    module.jc.pwm.clear()
    module.lease.calls.clear()

    _new_boot(module)
    _estop_frames_done()

    assert module.jc.estops == [ESTOP_ON] * 3  # a reset forgets it (README)
    assert module.control.estop_latched
    assert not module.lease.active and "start" not in module.lease.calls
    assert module.jc.pwm == []


def test_reset_with_no_estop_sends_no_estop():
    module = _power_module()
    _turned_on(module)

    _new_boot(module)
    _estop_frames_done()

    assert module.jc.estops == []


def test_reset_forgets_duties_and_never_reasserts():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    _turned_on(module, "PWR3", 7000)
    module.jc.pwm.clear()

    _new_boot(module)
    module.control.service()

    assert module.control.duties == ALL_OFF
    assert module.control.pending_deadlines == {}
    assert not module.lease.active and module.lease.calls == ["stop"]
    assert module.jc.pwm == []
    assert module.board.failure == "board reset with outputs on"


def test_a_reset_sets_its_failure_after_the_lease_has_stopped():
    # A tick clears the failure while a lease runs, so the other order could lose it.
    module = _power_module()
    _turned_on(module)
    failure_at_stop = []
    stop = module.lease.stop
    module.lease.stop = lambda: (failure_at_stop.append(module.board.failure), stop())

    _new_boot(module)

    assert failure_at_stop == [""]
    assert module.board.failure == "board reset with outputs on"


def test_a_reset_during_a_lease_start_does_not_leave_the_lease_running():
    # The request was waiting for the echo when the reset closed it, and the start lands after the reset's
    # lease.stop. A lease nothing waits on would be running, and a tick clears the failure while one runs.
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.lease.stop()
    module.lease.calls.clear()
    module.lease.on_start = lambda: _new_boot(module)

    future = module.control.set_power("PWR2", 1000, max_on_s=5.0)

    assert future.result(timeout=0).outcome == "board_reset"
    assert module.board.failure == "board reset with outputs on"
    assert not module.lease.active
    assert module.lease.calls == ["start", "stop", "stop"]  # the start, the reset's stop, and this one
    assert len(module.jc.pwm) == 1  # PWR1's. Nothing was sent for the request the reset closed


def test_a_lease_start_with_nothing_in_the_way_leaves_the_lease_running():
    module = _power_module(armed=False)

    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.lease.active
    assert module.lease.calls == ["start"]


def test_reset_with_nothing_on_stops_an_idle_lease_and_is_no_failure():
    module = _power_module()
    _heard_from(module)
    assert module.lease.active

    _new_boot(module)

    assert not module.lease.active
    assert module.board.failure == ""


def test_reset_with_only_a_deadline_live_counts_as_outputs_on():
    # Its ACK was lost: the stored duty is 0, and the output may well have been on.
    module = _power_module()
    _heard_from(module)
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    module.clock.now += 1.0
    module.control.expire_requests()
    assert module.control.duties == ALL_OFF and module.control.pending_deadlines

    _new_boot(module)

    assert module.board.failure == "board reset with outputs on"
    assert module.control.pending_deadlines == {}


def test_reset_clears_what_the_old_boot_left():
    module = _power_module()
    _turned_on(module)
    module.control.set_power("PWR2", 100, max_on_s=5.0)
    _ack_last(module, -5)
    module.board.failure = "module silent"
    assert module.control.board_fault

    _new_boot(module)

    assert not module.control.board_fault
    assert module.control.pending_deadlines == {}
    assert module.board.failure == "board reset with outputs on"

    module.clock.now += 20.0
    module.board.failure = "module silent"
    _new_boot(module, 0xB009)

    assert module.board.failure == ""  # nothing was on this time, and a fresh board has no failure


def test_reset_keeps_the_hosts_estop_latch_and_refuses_as_before():
    module = _power_module()
    _heard_from(module)
    module.control.estop("operator")
    _estop_frames_done()

    _new_boot(module)
    _estop_frames_done()
    refused = module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0)

    assert refused.refusal == "estop_latched"


def test_reset_forgets_the_period():
    module = _power_module()
    _heard_from(module)
    module.control.set_power_period(2000)
    _ack_last(module)
    assert module.control.period_us == 2000

    _new_boot(module)

    assert module.control.period_us is None  # the board is back on its own, and has been sent none


def test_reset_closes_the_commands_of_the_old_boot():
    module = _power_module()
    jc = module.jc
    futures = [
        module.control.set_power("PWR1", 2500, max_on_s=5.0),
        module.control.set_power("PWR2", 0),
        module.control.set_ttl("TTL1", True),
        module.control.pulse_ttl("TTL2", 1000),
    ]
    module.bank.translate(pulse_status_frame(TTL2, ASSERTED, uuid=jc.pulses[0][-1], duration_us=1000, board_us=100))
    uuids = [jc.pwm[0][-1], jc.pwm[1][-1], jc.writes[0][-1], jc.pulses[0][-1]]

    _new_boot(module)

    results = [future.result(timeout=0) for future in futures]
    assert [(result.command, result.outcome, result.uuid, result.refusal) for result in results] == [
        ("pwm", "board_reset", uuids[0], None), ("pwm", "board_reset", uuids[1], None),
        ("ttl", "board_reset", uuids[2], None), ("pulse", "board_reset", uuids[3], None),
    ]
    outbox = module.board.drain_outbox()
    assert all(result in outbox for result in results)
    assert [status.phase for status in outbox if isinstance(status, IoPulseStatus)] == ["board_reset"]
    assert module.control.requests.expire() == []

    sent = len(jc.pwm)
    assert module.bank.translate(ack_frame(uuids[0], 0, boot_id=0xB008)) is None  # not a command of this boot
    assert module.control.duties == ALL_OFF
    assert len(jc.pwm) == sent


def test_a_non_zero_closed_by_a_reset_leaves_nothing_counted():
    module = _power_module()
    _heard_from(module)
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    _new_boot(module)
    module.control.set_power("PWR1", 0)  # what the supervisor sends on its next tick
    module.bank.translate(ack_frame(module.jc.pwm[-1][-1], 0, boot_id=0xB008))
    # With nothing on, in flight or due, the period is free to change.
    module.control.set_power_period(2000)

    assert module.jc.pwm[-1][2:4] == (0, 2000)


def test_a_non_zero_in_flight_at_a_reset_is_due_an_off_at_once():
    # The new boot may have taken that frame: a HEARTBEAT was on its way too. The host would record it as off.
    module = _power_module()
    _heard_from(module)
    module.control.set_power("PWR2", 2500, max_on_s=5.0)
    woken = []
    module.control.wake_supervisor = lambda: woken.append(True)
    module.jc.pwm.clear()
    module.clock.now += 1.0

    _new_boot(module)

    assert module.control.pending_deadlines == {1: 101.0}
    assert module.control.duties == ALL_OFF
    assert module.jc.pwm == []  # the reader sends nothing: the off is the supervisor's
    assert woken
    assert not module.control.outputs_quiet


@pytest.mark.parametrize("left_behind", [
    lambda module: _turned_on(module, "PWR1"),  # acknowledged, so the board that had it is gone
    lambda module: module.control.set_power("PWR1", 0),  # an off in flight turns nothing on
    lambda module: (module.control.set_power("PWR1", 2500, max_on_s=5.0),
                    setattr(module.clock, "now", module.clock.now + 0.25),
                    module.control.expire_requests()),  # 0.25 s old, and no longer on its way
])
def test_only_a_non_zero_in_flight_at_a_reset_is_due_an_off(left_behind):
    module = _power_module()
    _heard_from(module)
    left_behind(module)

    _new_boot(module)

    assert module.control.pending_deadlines == {}


def test_a_reset_runs_the_safety_path_before_anything_that_can_fail():
    module = _power_module()
    _turned_on(module)
    module.board.pulses.on_reset = mock.Mock(side_effect=ZeroDivisionError("a bug in the pulse tracker"))

    with pytest.raises(ZeroDivisionError):
        _new_boot(module)

    assert not module.lease.active
    assert module.control.duties == ALL_OFF
    assert module.board.failure == "board reset with outputs on"


def test_reset_closes_requests_waiting_for_the_echo_and_never_sends_them():
    module = _power_module(armed=False)
    _heard_from(module)
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)
    assert not future.done() and module.lease.active

    _new_boot(module)
    module.bank.translate(_echo(boot_id=0xB008))  # the new board answers a HEARTBEAT still on its way
    module.control.service()

    result = future.result(timeout=0)
    assert (result.outcome, result.uuid, result.refusal) == ("board_reset", 0, None)
    assert module.board.drain_outbox() == [result]
    assert module.jc.pwm == []
    assert module.board.failure == ""  # it never went out, so nothing was on


def test_after_a_reset_a_non_zero_needs_a_new_lease_and_this_boots_echo():
    module = _power_module()
    _turned_on(module)
    assert module.board.echo_seen.is_set()

    _new_boot(module)
    module.lease.calls.clear()
    sent = len(module.jc.pwm)
    future = module.control.set_power("PWR1", 2500, max_on_s=5.0)

    assert module.lease.calls == ["start"]
    assert len(module.jc.pwm) == sent and not future.done()

    module.bank.translate(_echo(boot_id=0xB008))
    module.control.service()

    assert module.jc.pwm[-1][1:3] == (0, 2500)


def test_two_boots_within_10_s_are_a_storm():
    module = _power_module()
    _heard_from(module)

    _new_boot(module, 0xC001)
    assert module.board.failure == ""

    module.clock.now += 9.9
    _new_boot(module, 0xC002)
    assert module.board.failure == "module reset 2 times in 10 s"

    module.clock.now += 9.9
    _new_boot(module, 0xC003)
    assert module.board.failure == "module reset 2 times in 10 s"  # the first is out of the 10 s by now

    module.clock.now += 0.05
    _new_boot(module, 0xC004)
    assert module.board.failure == "module reset 3 times in 10 s"


def test_boots_10_s_apart_are_not_a_storm():
    module = _power_module()
    _heard_from(module)

    for boot in range(3):
        module.clock.now += 10.0
        _new_boot(module, 0xC000 + boot)

    assert module.board.failure == ""


def test_a_lone_boot_ends_a_storm_that_no_tick_has_ended():
    module = _power_module()
    _heard_from(module)
    _new_boot(module, 0xC001)
    _new_boot(module, 0xC002)
    assert module.control.reset_storm

    module.clock.now += 10.0
    _new_boot(module, 0xC003)

    assert not module.control.reset_storm
    assert module.board.failure == ""


@pytest.mark.parametrize("output_on_at_first,warnings", [(True, 0), (False, 1)])
def test_reset_storm_reports_once_per_window_and_never_reasserts(caplog, output_on_at_first, warnings):
    module = _power_module()
    if output_on_at_first:
        _turned_on(module)
    else:
        _heard_from(module)
    module.jc.pwm.clear()

    with caplog.at_level(logging.WARNING, logger="reachaq.device.io_module_control"):
        for boot in range(20):
            module.clock.now += 1.0
            _new_boot(module, 0xC000 + boot)

    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 2  # one in each 10 s
    assert "10 in 10 s" in errors[1] and "9 not logged" in errors[1]
    # The first reset's own line, before it was a storm: two at most in those first 10 s.
    assert len([record for record in caplog.records if record.levelno == logging.WARNING]) == warnings
    assert module.jc.pwm == [] and module.jc.estops == []
    assert not module.lease.active
    assert module.board.failure == "module reset 10 times in 10 s"


def test_a_storm_while_estopped_keeps_resending_and_stays_stopped():
    module = _power_module()
    _heard_from(module)
    module.control.estop("operator")
    _estop_frames_done()
    module.jc.estops.clear()

    for boot in range(3):
        module.clock.now += 1.0
        _new_boot(module, 0xC000 + boot)
        _estop_frames_done()

    assert module.jc.estops == [ESTOP_ON] * 9
    assert not module.lease.active and module.jc.pwm == []


# --- The end of a connection ----------------------------------------------------------------------

def test_a_nonzero_open_at_the_end_keeps_its_deadline():
    # The board has most likely acted on it, and the host has not been told: it is an ACK lost, not a refusal.
    module = _power_module()
    _turned_on(module, "PWR1", 2500, max_on_s=5.0)
    module.clock.now += 1.0
    module.control.set_power("PWR1", 4000, max_on_s=9.0)

    module.control.end_pending()

    assert module.control.pending_deadlines == {0: 110.0}


def test_an_off_open_at_the_end_leaves_its_deadline():
    module = _power_module()
    _turned_on(module, "PWR1", 2500, max_on_s=5.0)
    module.control.set_power("PWR1", 0)

    module.control.end_pending()

    assert set(module.control.pending_deadlines) == {0}


def test_the_end_of_a_connection_reads_every_duty_off():
    # The lease is stopped with it, so they are off within 2 s. A session's last state row must not say otherwise.
    module = _power_module()
    _turned_on(module, "PWR1", 2500, max_on_s=5.0)
    _turned_on(module, "PWR3", 4000, max_on_s=5.0)
    assert module.control.duties == (2500, 0, 4000, 0)

    module.control.end_pending()

    assert module.control.duties == ALL_OFF
    assert not module.lease.active


_COMMANDS_AFTER_THE_END = {
    "set_ttl": lambda control: control.set_ttl("TTL1", True),
    "pulse_ttl": lambda control: control.pulse_ttl("TTL1", 1000),
    "set_power": lambda control: control.set_power("PWR1", 2500, max_on_s=5.0),
    "pulse_power": lambda control: control.pulse_power("PWR1", 2500, 1.0),
    "set_power_period": lambda control: control.set_power_period(2000),
}


@pytest.mark.parametrize("command", _COMMANDS_AFTER_THE_END)
def test_a_command_behind_the_end_of_a_connection_ends_at_once_as_disconnected(command):
    # A caller past the gate on the supervisor: no tick will come to end what it registers.
    module = _power_module(armed=False)
    module.control.end_pending()
    module.lease.calls.clear()

    future = _COMMANDS_AFTER_THE_END[command](module.control)

    result = future.result(timeout=0)
    assert (result.outcome, result.uuid, result.refusal) == ("disconnected", 0, None)
    assert result in module.board.outbox
    assert module.jc.pwm == [] and module.jc.writes == [] and module.jc.pulses == []
    assert module.lease.calls == []  # a stopped lease stays stopped
    assert module.control.requests.take_all() == []


def test_disconnected_comes_before_any_other_refusal():
    module = _power_module(qualified=False)
    module.control.end_pending()

    assert module.control.set_ttl("TTL1", True).result(timeout=0).outcome == "disconnected"
    assert module.control.set_power("PWR1", 2500, max_on_s=5.0).result(timeout=0).outcome == "disconnected"
    assert module.control.set_power_period(2000).result(timeout=0).outcome == "disconnected"


def test_an_off_behind_the_end_of_a_connection_still_goes():
    # Duty 0 is never held back. It takes no uuid, since nothing is left to end a request.
    module = _power_module()
    _turned_on(module, "PWR2", 2500, max_on_s=5.0)
    module.control.end_pending()
    module.jc.pwm.clear()

    result = module.control.set_power("PWR2", 0).result(timeout=0)

    assert module.jc.pwm == [(BOARD, 1, 0, 0, 0)]
    assert (result.outcome, result.uuid, result.error) == ("disconnected", 0, 0)
    assert result in module.board.outbox
    assert module.control.requests.take_all() == []
    assert set(module.control.pending_deadlines) == {1}  # it is not known to have landed


def test_an_off_behind_the_end_of_a_connection_that_cannot_go_says_why_and_does_not_raise():
    module = _power_module()
    module.control.end_pending()
    module.jc.PwmSet = mock.Mock(side_effect=OSError(107, "gone"))

    result = module.control.set_power("PWR1", 0).result(timeout=0)

    assert (result.outcome, result.error) == ("disconnected", -107)


def test_all_power_off_behind_the_end_of_a_connection_sends_every_off():
    module = _power_module()
    module.control.end_pending()

    module.control.all_power_off("test")

    assert sorted(frame[1] for frame in module.jc.pwm) == [0, 1, 2, 3]
    assert all(frame[2] == 0 and frame[4] == 0 for frame in module.jc.pwm)


def test_a_new_connection_lets_commands_go_again():
    module = _power_module()
    module.control.end_pending()
    assert module.control.closed

    module.control.reopen()

    assert not module.control.closed
    module.control.set_ttl("TTL1", True)
    assert len(module.jc.writes) == 1
    module.lease.active = True
    module.board.echo_seen.set()
    _turned_on(module, "PWR1", 2500, max_on_s=5.0)
    assert module.control.duties == (2500, 0, 0, 0)


def test_end_pending_leaves_nothing_counted_in_flight():
    module = _power_module()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)

    module.control.end_pending()

    assert module.control._nonzero_in_flight == [0, 0, 0, 0]
    assert module.bank.translate(ack_frame(module.jc.pwm[-1][-1], 0)) is None  # an ACK that comes after is nothing


def test_end_pending_waits_for_a_send_in_progress():
    module = _power_module()
    entered, unblock = _stall_a_frame(module)
    on = _in_thread(module.control.set_power, "PWR1", 2500, max_on_s=5.0)
    assert entered.wait(5.0)

    ending = _in_thread(module.control.end_pending)
    ending.join(0.05)
    assert ending.is_alive()

    unblock.set()
    _join(on, ending)


# --- The echo gap -------------------------------------------------------------------------------

def test_the_boards_answer_wakes_the_supervisor():
    # A request waiting for it goes on the tick this brings, not the next timed one.
    module = _power_module(armed=False)
    woken = []
    module.control.wake_supervisor = lambda: woken.append(module.board.echo_seen.is_set())

    module.bank.translate(_echo())

    assert woken == [True]


def test_our_own_heartbeat_looped_back_does_not_wake_the_supervisor():
    module = _power_module(armed=False)
    woken = []
    module.control.wake_supervisor = lambda: woken.append(True)

    module.bank.translate(io_frame(JerryCANCmdType.HEARTBEAT, b"\xff"))

    assert woken == []


def test_a_wake_comes_after_the_gap_is_judged():
    # The tick it brings must find the lease that gap stopped already stopped.
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.bank.translate(_echo(board_us=10_000_000))
    leases = []
    module.control.wake_supervisor = lambda: leases.append(module.lease.active)

    module.bank.translate(_echo(board_us=13_000_000))

    assert leases == [False]


@pytest.mark.parametrize("gap_us,fails", [(1_800_000, False), (1_900_000, False), (1_900_001, True)])
def test_echo_gap_over_1900_ms_reports_outputs_may_be_off(gap_us, fails):
    module = _power_module()
    _turned_on(module, "PWR1", 2500)

    module.bank.translate(_echo(board_us=10_000_000))
    module.bank.translate(_echo(board_us=10_000_000 + gap_us))

    if fails:
        assert module.control.duties == ALL_OFF
        assert not module.lease.active
        assert module.board.failure.startswith("outputs may be off: ")
    else:
        assert module.control.duties == (2500, 0, 0, 0)
        assert module.lease.active
        assert module.board.failure == ""
    assert len(module.jc.pwm) == 1  # either way nothing is sent because of it


def test_an_echo_gap_sets_its_failure_after_the_lease_has_stopped():
    module = _power_module()
    _turned_on(module)
    failure_at_stop = []
    stop = module.lease.stop
    module.lease.stop = lambda: (failure_at_stop.append(module.board.failure), stop())

    module.bank.translate(_echo(board_us=1_000_000))
    module.bank.translate(_echo(board_us=4_000_000))

    assert failure_at_stop == [""]
    assert "outputs may be off" in module.board.failure


def test_an_echo_gap_leaves_the_deadline_standing():
    # The board has not said so: if the outputs are on after all, this still ends them.
    module = _power_module()
    _turned_on(module, "PWR1", 2500, max_on_s=5.0)

    module.bank.translate(_echo(board_us=1_000_000))
    module.bank.translate(_echo(board_us=4_000_000))

    assert module.control.pending_deadlines == {0: 105.0}


def test_an_echo_gap_with_no_duty_on_is_nothing():
    module = _power_module()

    module.bank.translate(_echo(board_us=1_000_000))
    module.bank.translate(_echo(board_us=9_000_000))

    assert module.lease.active and module.board.failure == ""


def test_the_echo_gap_is_counted_afresh_when_a_lease_starts():
    # A stopped lease leaves a gap on purpose. The duty is still stored: only an ACK of 0 moves it.
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.bank.translate(_echo(board_us=1_000_000))
    module.lease.stop()

    module.control.set_power("PWR2", 2500, max_on_s=5.0)
    module.bank.translate(_echo(board_us=9_000_000))

    assert module.lease.active and module.board.failure == ""
    assert module.control.duties == (2500, 0, 0, 0)


def test_the_echo_gap_is_judged_only_within_one_boot():
    module = _power_module()
    module.bank.translate(_echo(board_us=1_000_000))

    _new_boot(module)  # no lease has started since, so only the boot can have reset the reference
    module.lease.active = True
    module.board.echo_seen.set()
    module.control.set_power("PWR1", 2500, max_on_s=5.0)
    module.bank.translate(ack_frame(module.jc.pwm[-1][-1], 0, boot_id=0xB008))
    module.bank.translate(_echo(board_us=5_000_000, boot_id=0xB008))

    assert module.lease.active and module.board.failure == ""
    assert module.control.duties == (2500, 0, 0, 0)


def test_the_frame_that_shows_a_new_boot_can_be_the_echo_itself():
    module = _power_module()
    _turned_on(module, "PWR1", 2500)
    module.bank.translate(_echo(board_us=1_000_000))

    module.bank.translate(_echo(board_us=5_000_000, boot_id=0xB008))

    assert module.board.failure == "board reset with outputs on"
    assert module.board.echo_seen.is_set()
