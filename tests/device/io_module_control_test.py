"""The request table of one IO module: its own uuid pool, and what becomes of each ACK.

A command's outcome is data here, never a CAN failure: the table has no send path and no
route to the pellet's failure handling, so a lost ACK ends as an ``ack_lost`` result and
nothing else.

Below the table, ``IoModuleControl`` sends the TTL commands through it: operator names in,
host checks before anything is sent, and the board's ACK as the result.
"""

import logging
import struct
from concurrent.futures import Future
from unittest import mock

import pytest
from io_module_fakes import ack_frame, io_frame, pulse_status_frame, sampled_gpio_read_frame

from reachaq.device import (
    CanDevice,
    CanInterface,
    DeviceApi,
    IoCommandResult,
    Target,
)
from reachaq.device.device_interface import IoDigitalState, IoPulseStatus
from reachaq.device.io_module import IoModule, IoModuleBank
from reachaq.device.io_module_control import IoModuleControl, IoRequestTable
from reachaq.device.io_module_monitors import PulseTracker
from reachaq.device.io_module_protocol import NUCLEO_H1_CHANNEL_MAP, gpio_refusal, pwm_refusal
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind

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
    send = mock.Mock()
    uuid, future = table.register("pulse", "TTL2", {"duration_us": 500}, gpio_refusal)
    send(uuid)  # the caller sends once, after register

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
    assert send.call_count == 1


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


def test_io_ack_timeout_raises_no_can_failure():
    reported = []
    device = CanDevice(
        api=DeviceApi(message_callback=lambda kind, response: None),
        force_emulation=True,
        required_targets=(Target.PELLET_DEVICE,),
        failure_callback=reported.append,
    )
    clock = FakeClock()
    table = IoRequestTable(BOARD, now=clock)
    uuid, future = _pwm(table, duty_permyriad=2500)

    clock.now += 1.0
    results = table.expire()

    assert [r.uuid for r in results] == [uuid]
    assert future.result(timeout=0).outcome == "ack_lost"
    assert reported == []
    for board in device._boards_pending_ctx.values():
        assert board.uuid is None and not board.uuid_ack_timeout_engaged


# --- TTL write and pulse ------------------------------------------------------------------

REJECTED, ASSERTED, COMPLETED = 0, 1, 2  # GPIO_PULSE_STATUS.phase on the wire
TTL1, TTL2 = 14, 15  # GPIO indexes of the first two TTL outputs


class FakeJc:
    """The two TTL requests, recorded. 0 is what a frame that was queued returns."""

    def __init__(self):
        self.writes = []
        self.pulses = []

    def GPIOWrite(self, dst_id, instance, gpio_idx, state, uuid):
        self.writes.append((dst_id, instance, gpio_idx, state, uuid))
        return 0

    def GPIOPulse(self, dst_id, instance, gpio_idx, duration_us, uuid):
        self.pulses.append((dst_id, instance, gpio_idx, duration_us, uuid))
        return 0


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
    board.control = IoModuleControl(board, jc, NUCLEO_H1_CHANNEL_MAP, max_on_cap_s=10.0, now=clock)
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


def test_a_completed_that_never_came_is_posted_from_the_next_sampled_read():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 100)
    (_, _, _, _, uuid) = jc.pulses[0]
    bank.translate(pulse_status_frame(TTL1, ASSERTED, uuid=uuid, board_us=10_000))
    bank.translate(ack_frame(uuid, 0))

    still_high = bank.translate(sampled_gpio_read_frame(1 << TTL1, board_us=10_000 + 100 + 5_000))
    assert isinstance(still_high, IoDigitalState) and len(board.outbox) == 0

    read = bank.translate(sampled_gpio_read_frame(0, board_us=110_000))

    # One frame returns one Source; what it only implies goes to the outbox.
    assert isinstance(read, IoDigitalState)
    (inferred,) = board.drain_outbox()
    assert isinstance(inferred, IoPulseStatus)
    assert (inferred.phase, inferred.uuid, inferred.channel, inferred.board_time_us) == (
        "completed_inferred", uuid, "TTL1", 110_000)
    assert board.pulses.in_flight == ()


def test_a_new_boot_closes_the_pulses_into_the_outbox():
    bank, board, jc = _module()
    board.control.pulse_ttl("TTL1", 5_000_000)
    (_, _, _, _, uuid) = jc.pulses[0]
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
    jc.GPIOPulse = lambda *args: -105  # the socket had no room: SocketCanJerryCAN returns -errno

    with caplog.at_level(logging.WARNING):
        future = board.control.pulse_ttl("TTL1", 100)

    assert "was not sent" in caplog.text
    assert not future.done()  # like any command, it ends when its ACK is overdue
    clock.now += 1.0
    (result,) = board.control.expire_requests()
    assert result.outcome == "ack_lost" and future.result(timeout=0) is result
