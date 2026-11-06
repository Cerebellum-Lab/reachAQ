"""The request table of one IO module: its own uuid pool, and what becomes of each ACK.

A command's outcome is data here, never a CAN failure: the table has no send path and no
route to the pellet's failure handling, so a lost ACK ends as an ``ack_lost`` result and
nothing else.
"""

from concurrent.futures import Future
from unittest import mock

import pytest

from reachaq.device import (
    CanDevice,
    CanInterface,
    DeviceApi,
    IoCommandResult,
    Target,
)
from reachaq.device.io_module_control import IoRequestTable
from reachaq.device.io_module_protocol import gpio_refusal, pwm_refusal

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
