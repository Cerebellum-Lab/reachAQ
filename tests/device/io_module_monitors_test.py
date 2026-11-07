"""The pulse tracker: each TTL pulse followed from its start to its end, by (uuid, gpio_idx).

The board's statuses are matched by what they say and the stamps they carry, never by the order
they arrive in: for a pulse of a few hundred microseconds ``COMPLETED`` is queued from the
interrupt before the thread that sends ``ASSERTED`` has run.
"""

import logging

from reachaq.device.device_interface import IoPulseStatus
from reachaq.device.io_module_monitors import PulseTracker
from reachaq.device.io_module_protocol import NUCLEO_H1_CHANNEL_MAP

BOARD = 8
TTL1, TTL2 = 14, 15  # GPIO indexes of the first two TTL outputs


def _tracker():
    return PulseTracker(NUCLEO_H1_CHANNEL_MAP, board_address=BOARD)


def _status(phase, *, uuid=1, gpio_idx=TTL1, duration_us=100, board_us=None, error=0, boot_id=0xB007):
    """A status as ``IoModuleBank`` hands it over: the board's stamp already on it."""
    status = IoPulseStatus(
        board_address=BOARD, gpio_idx=gpio_idx, channel=NUCLEO_H1_CHANNEL_MAP.channel_of_index(gpio_idx),
        uuid=uuid, duration_us=duration_us, phase=phase, error=error,
    )
    status.board_boot_id = boot_id
    status.board_time_us = board_us
    return status


def test_a_status_comes_back_as_it_arrived():
    tracker = _tracker()
    asserted = _status("asserted", board_us=10_000)

    assert tracker.on_status(asserted) == [asserted]
    assert tracker.on_status(asserted) == [asserted]  # a repeat is the board's, not ours to drop


def test_width_is_the_two_edges_stamps():
    tracker = _tracker()

    tracker.on_status(_status("asserted", board_us=10_000))
    assert tracker.in_flight == ((1, TTL1),)
    assert tracker.width_us(1, TTL1) is None

    tracker.on_status(_status("completed", board_us=10_103))

    assert tracker.in_flight == ()
    assert tracker.width_us(1, TTL1) == 103


def test_completed_before_asserted_keeps_width_from_stamps():
    tracker = _tracker()
    completed = _status("completed", board_us=10_100)
    asserted = _status("asserted", board_us=10_000)

    # A 100 us pulse ends before the thread that sends ASSERTED runs, so COMPLETED arrives first.
    assert tracker.on_status(completed) == [completed]
    assert tracker.in_flight == ()  # it has ended; only its start is yet to come
    assert tracker.on_status(asserted) == [asserted]

    assert tracker.width_us(1, TTL1) == completed.board_time_us - asserted.board_time_us == 100
    assert tracker.in_flight == ()


def test_the_ack_after_both_statuses_opens_nothing():
    tracker = _tracker()
    tracker.on_status(_status("completed", board_us=10_100))
    tracker.on_status(_status("asserted", board_us=10_000))

    tracker.started(1, TTL1, 100)  # the ACK follows the statuses of a short pulse

    assert tracker.in_flight == ()
    assert tracker.width_us(1, TTL1) == 100


def test_started_is_kept_when_the_asserted_status_follows():
    tracker = _tracker()

    tracker.started(1, TTL1, 5_000)
    assert tracker.in_flight == ((1, TTL1),)
    tracker.on_status(_status("asserted", duration_us=5_000, board_us=10_000))
    tracker.started(1, TTL1, 5_000)  # a second call changes nothing

    assert tracker.in_flight == ((1, TTL1),)
    tracker.on_status(_status("completed", duration_us=5_000, board_us=15_004))
    assert tracker.in_flight == ()
    assert tracker.width_us(1, TTL1) == 5_004


def test_concurrent_pulses_on_two_outputs_tracked_apart():
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=3, gpio_idx=TTL1, duration_us=1_000, board_us=10_000))
    tracker.on_status(_status("asserted", uuid=4, gpio_idx=TTL2, duration_us=200, board_us=10_050))
    assert tracker.in_flight == ((3, TTL1), (4, TTL2))

    # TTL2's is the shorter and ends first, whatever order they were started in.
    tracker.on_status(_status("completed", uuid=4, gpio_idx=TTL2, duration_us=200, board_us=10_252))
    assert tracker.in_flight == ((3, TTL1),)
    assert tracker.width_us(4, TTL2) == 202
    assert tracker.width_us(3, TTL1) is None

    tracker.on_status(_status("completed", uuid=3, gpio_idx=TTL1, duration_us=1_000, board_us=11_003))
    assert tracker.in_flight == ()
    assert (tracker.width_us(3, TTL1), tracker.width_us(4, TTL2)) == (1_003, 202)


def test_a_status_for_another_output_closes_nothing_of_this_one():
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=7, gpio_idx=TTL1, board_us=10_000))

    tracker.on_status(_status("completed", uuid=7, gpio_idx=TTL2, board_us=10_100))  # same uuid, other output
    tracker.on_status(_status("completed", uuid=8, gpio_idx=TTL1, board_us=10_100))  # same output, other uuid

    assert tracker.in_flight == ((7, TTL1),)
    assert tracker.width_us(7, TTL1) is None


def test_a_rejected_status_touches_no_pulse():
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=1, duration_us=1_000_000, board_us=10_000))
    rejected = _status("rejected", uuid=2, duration_us=100, board_us=20_000, error=-16)
    same_uuid = _status("rejected", uuid=1, duration_us=100, board_us=20_001, error=-16)

    assert tracker.on_status(rejected) == [rejected]
    assert tracker.on_status(same_uuid) == [same_uuid]  # uuid 1 came round again for the busy output

    assert tracker.in_flight == ((1, TTL1),)


def test_completed_lost_is_inferred_from_sampled_state():
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=5, duration_us=100, board_us=10_000))
    due = 10_000 + 100 + 5_000

    assert tracker.on_sampled_state(0, due - 1) == []  # not yet 5 ms past the end
    assert tracker.on_sampled_state(1 << TTL1, due) == []  # the bit is still high
    assert tracker.on_sampled_state((1 << TTL1) | (1 << TTL2), due + 100_000) == []
    assert tracker.in_flight == ((5, TTL1),)

    (inferred,) = tracker.on_sampled_state(1 << TTL2, due)  # another output's bit says nothing about this one

    assert isinstance(inferred, IoPulseStatus)
    assert (inferred.board_address, inferred.gpio_idx, inferred.channel, inferred.uuid, inferred.duration_us,
            inferred.phase, inferred.error) == (BOARD, TTL1, "TTL1", 5, 100, "completed_inferred", 0)
    assert (inferred.board_boot_id, inferred.board_time_us, inferred.board_timestamp_kind) == (0xB007, due, "sampled")
    assert tracker.in_flight == ()
    assert tracker.on_sampled_state(0, due + 100_000) == []  # said once


def test_a_pulse_with_no_start_stamp_is_never_inferred():
    tracker = _tracker()
    tracker.started(1, TTL1, 100)  # acknowledged, but ASSERTED never came

    assert tracker.on_sampled_state(0, 10_000_000) == []
    assert tracker.in_flight == ((1, TTL1),)


def test_a_late_completed_after_an_inference_is_passed_on_and_opens_nothing():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)
    late = _status("completed", board_us=10_100)

    assert tracker.on_status(late) == [late]

    assert tracker.in_flight == ()
    assert tracker.on_reset(0xB008) == []


def test_a_stale_completion_is_not_paired_with_the_next_pulse():
    tracker = _tracker()
    tracker.on_status(_status("completed", board_us=10_100))  # its ASSERTED was lost

    tracker.on_status(_status("asserted", board_us=50_000))  # the uuid has come round again

    assert tracker.in_flight == ((1, TTL1),)
    assert tracker.width_us(1, TTL1) is None
    tracker.on_status(_status("completed", board_us=50_100))
    assert tracker.width_us(1, TTL1) == 100


def test_failsafe_completed_reports_etime(caplog):
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=9, gpio_idx=TTL2, duration_us=1_000, board_us=10_000))
    failsafe = _status("completed", uuid=9, gpio_idx=TTL2, duration_us=1_000, board_us=31_000, error=-62)

    with caplog.at_level(logging.WARNING):
        assert tracker.on_status(failsafe) == [failsafe]

    assert failsafe.phase == "completed" and failsafe.error == -62
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "failsafe" in errors[0].getMessage() and "TTL2" in errors[0].getMessage()
    assert tracker.in_flight == ()
    assert tracker.width_us(9, TTL2) == 21_000  # the line was held 20 ms past its time


def test_an_ordinary_completed_is_not_logged_as_a_failure(caplog):
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))

    with caplog.at_level(logging.DEBUG):
        tracker.on_status(_status("completed", board_us=10_100))

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_reset_mid_pulse_closes_it_as_board_reset(caplog):
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=1, gpio_idx=TTL1, duration_us=5_000_000, board_us=10_000))
    tracker.on_status(_status("asserted", uuid=2, gpio_idx=TTL2, duration_us=1_000_000, board_us=20_000))
    tracker.on_status(_status("completed", uuid=3, gpio_idx=16, duration_us=100, board_us=30_000))  # nothing to close

    with caplog.at_level(logging.WARNING):
        closed = tracker.on_reset(0xB008)

    assert [(s.uuid, s.gpio_idx, s.channel, s.duration_us, s.phase, s.error, s.board_address) for s in closed] == [
        (1, TTL1, "TTL1", 5_000_000, "board_reset", 0, BOARD),
        (2, TTL2, "TTL2", 1_000_000, "board_reset", 0, BOARD),
    ]
    assert all(s.board_boot_id == 0xB007 and s.board_time_us is None for s in closed)  # the old boot's pulses
    assert tracker.in_flight == ()
    assert tracker.on_reset(0xB009) == []
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_nothing_of_the_old_boot_survives_a_reset():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_status(_status("completed", uuid=2, board_us=20_000))
    tracker.on_reset(0xB008)

    assert tracker.width_us(1, TTL1) is None
    # The new boot's clock starts again: this ASSERTED is not paired with the old COMPLETED.
    tracker.on_status(_status("asserted", uuid=2, board_us=1_000, boot_id=0xB008))
    assert tracker.in_flight == ((2, TTL1),)


def test_an_ack_after_an_inference_opens_nothing():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)

    tracker.started(1, TTL1, 100)  # held up behind the read that found the pulse over

    assert tracker.in_flight == ()


def test_a_uuid_that_comes_round_again_starts_a_new_pulse():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_status(_status("completed", board_us=10_100))
    assert tracker.width_us(1, TTL1) == 100

    tracker.on_status(_status("asserted", board_us=60_000))

    assert tracker.in_flight == ((1, TTL1),)
    assert tracker.width_us(1, TTL1) is None
    tracker.on_status(_status("completed", board_us=60_250))
    assert tracker.width_us(1, TTL1) == 250
