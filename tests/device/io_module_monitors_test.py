"""The monitors: what the host works out about an IO module from its frames, beyond what one frame says.

The pulse tracker follows each TTL pulse from its start to its end, by (uuid, gpio_idx). The
board's statuses are matched by what they say and the stamps they carry, never by the order
they arrive in: for a pulse of a few hundred microseconds ``COMPLETED`` is queued from the
interrupt before the thread that sends ``ASSERTED`` has run.

The analog stream monitor finds the stream stopped, by the board's flag or by silence. Silence is
judged in board time, from the trailers, so a host that reads late cannot raise a false alarm.
"""

import dataclasses
import logging
import struct
from unittest import mock

from io_module_fakes import io_frame

from reachaq.core import SystemStatusMessageKind
from reachaq.device import CanDevice, CanTransportConfiguration, DeviceApi
from reachaq.device.device_interface import IoAnalogStopped, IoPulseStatus
from reachaq.device.io_module import IoModuleBank
from reachaq.device.io_module_monitors import AnalogStop, AnalogStreamMonitor, PulseTracker
from reachaq.device.io_module_protocol import NUCLEO_H1_CHANNEL_MAP
from reachaq.device.io_module_supervisor import IoModuleSupervisor
from reachaq.device.socketcan_jerrycan import JerryCANCmdType, JerryCANTimestampKind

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

    # Another output's bit says nothing about this one. One read low past the margin is not enough.
    assert tracker.on_sampled_state(1 << TTL2, due + 200_000) == []
    assert tracker.in_flight == ((5, TTL1),)

    (inferred,) = tracker.on_sampled_state(1 << TTL2, due + 300_000)

    assert isinstance(inferred, IoPulseStatus)
    assert (inferred.board_address, inferred.gpio_idx, inferred.channel, inferred.uuid, inferred.duration_us,
            inferred.phase, inferred.error) == (BOARD, TTL1, "TTL1", 5, 100, "completed_inferred", 0)
    assert (inferred.board_boot_id, inferred.board_time_us, inferred.board_timestamp_kind) == (
        0xB007, due + 300_000, "sampled")
    assert tracker.in_flight == ()
    assert tracker.on_sampled_state(0, due + 400_000) == []  # said once


def test_a_read_high_between_two_low_reads_starts_the_count_again():
    tracker = _tracker()
    tracker.on_status(_status("asserted", duration_us=100, board_us=10_000))

    assert tracker.on_sampled_state(0, 20_000) == []
    assert tracker.on_sampled_state(1 << TTL1, 30_000) == []
    assert tracker.on_sampled_state(0, 40_000) == []
    assert tracker.in_flight == ((1, TTL1),)

    assert len(tracker.on_sampled_state(0, 50_000)) == 1


def test_a_new_start_on_the_key_ends_what_a_low_read_armed():
    tracker = _tracker()
    tracker.on_status(_status("asserted", duration_us=100, board_us=10_000))
    assert tracker.on_sampled_state(0, 20_000) == []

    tracker.on_status(_status("asserted", duration_us=100, board_us=60_000))  # the uuid has come round again

    assert tracker.on_sampled_state(0, 70_000) == []  # the first low read of this pulse
    assert len(tracker.on_sampled_state(0, 80_000)) == 1


def test_a_read_stamped_no_later_than_the_low_one_does_not_confirm_it():
    # Reads are sampled on two contexts, so they can arrive out of order. Only time passing confirms anything.
    tracker = _tracker()
    tracker.on_status(_status("asserted", duration_us=100, board_us=10_000))

    assert tracker.on_sampled_state(0, 30_000) == []
    assert tracker.on_sampled_state(0, 30_000) == []
    assert tracker.on_sampled_state(0, 20_000) == []
    assert tracker.in_flight == ((1, TTL1),)


def test_a_failsafe_pulse_in_wire_order_is_not_inferred(caplog):
    # README: the failsafe forces the line low 20 ms late, and the firmware queues GPIO_READ, then COMPLETED.
    tracker = _tracker()
    tracker.on_status(_status("asserted", uuid=9, gpio_idx=TTL2, duration_us=1_000, board_us=10_000))
    end = 10_000 + 1_000
    failsafe = _status("completed", uuid=9, gpio_idx=TTL2, duration_us=1_000, board_us=end + 20_000, error=-62)

    with caplog.at_level(logging.WARNING):
        assert tracker.on_sampled_state(0, end + 20_000) == []
        assert tracker.on_status(failsafe) == [failsafe]

    assert tracker.in_flight == ()
    assert tracker.width_us(9, TTL2) == 21_000
    assert tracker.on_sampled_state(0, end + 120_000) == []
    assert "no COMPLETED came" not in caplog.text


def test_a_pulse_with_no_start_stamp_is_never_inferred():
    tracker = _tracker()
    tracker.started(1, TTL1, 100)  # acknowledged, but ASSERTED never came

    assert tracker.on_sampled_state(0, 10_000_000) == []
    assert tracker.in_flight == ((1, TTL1),)


def test_a_late_completed_after_an_inference_is_passed_on_and_gives_the_width():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)
    assert len(tracker.on_sampled_state(0, 30_000)) == 1
    assert tracker.width_us(1, TTL1) is None
    late = _status("completed", board_us=10_100)

    assert tracker.on_status(late) == [late]

    assert tracker.width_us(1, TTL1) == 100
    assert tracker.in_flight == ()
    assert tracker.on_reset(0xB008) == []


def test_a_completed_stamped_before_the_inferred_start_is_another_pulses():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)
    tracker.on_sampled_state(0, 30_000)

    tracker.on_status(_status("completed", board_us=9_000))
    assert tracker.width_us(1, TTL1) is None
    assert tracker.in_flight == ()

    tracker.on_status(_status("completed", board_us=10_100))
    assert tracker.width_us(1, TTL1) == 100


def test_a_new_start_ends_what_an_inference_kept():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)
    tracker.on_sampled_state(0, 30_000)

    tracker.on_status(_status("asserted", board_us=60_000))  # the uuid has come round again
    tracker.on_status(_status("completed", board_us=60_250))

    assert tracker.width_us(1, TTL1) == 250


def test_a_reset_ends_what_an_inference_kept():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)
    tracker.on_sampled_state(0, 30_000)

    tracker.on_reset(0xB008)
    tracker.on_status(_status("completed", board_us=10_100, boot_id=0xB008))

    assert tracker.width_us(1, TTL1) is None  # this boot's clock started again: nothing to pair it with


def test_a_closed_use_of_a_key_is_forgotten_for_the_next():
    # ASSERTED lost, so only the ACK says the second use has begun, and it must not read as the first one's end.
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_status(_status("completed", board_us=10_100))
    assert tracker.width_us(1, TTL1) == 100

    tracker.forget(1, TTL1)
    tracker.started(1, TTL1, 100)

    assert tracker.in_flight == ((1, TTL1),)
    assert tracker.width_us(1, TTL1) is None


def test_a_hidden_completed_of_an_earlier_use_is_forgotten_for_the_next():
    tracker = _tracker()
    tracker.on_status(_status("completed", board_us=10_100))  # its ASSERTED was lost, so it waits for one

    tracker.forget(1, TTL1)
    tracker.started(1, TTL1, 100)

    assert tracker.in_flight == ((1, TTL1),)
    tracker.on_status(_status("asserted", board_us=50_000))
    tracker.on_status(_status("completed", board_us=50_100))
    assert tracker.width_us(1, TTL1) == 100


def test_an_inferred_use_of_a_key_is_forgotten_for_the_next():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))
    tracker.on_sampled_state(0, 20_000)
    tracker.on_sampled_state(0, 30_000)

    tracker.forget(1, TTL1)
    tracker.started(1, TTL1, 100)
    tracker.on_status(_status("completed", board_us=10_100))  # the first use's, come at last

    assert tracker.width_us(1, TTL1) is None


def test_forget_leaves_a_pulse_still_running():
    tracker = _tracker()
    tracker.on_status(_status("asserted", board_us=10_000))

    tracker.forget(1, TTL1)

    assert tracker.in_flight == ((1, TTL1),)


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
    tracker.on_sampled_state(0, 30_000)

    tracker.started(1, TTL1, 100)  # held up behind the reads that found the pulse over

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


# --- the analog stream monitor ---------------------------------------------------------------

BOOT, NEXT_BOOT = 0xB007, 0xB008
T = 1_000_000  # board time of a sample block, in us
SILENCE_US = 250_000


def test_silence_with_other_frames_flowing_raises_once():
    monitor = AnalogStreamMonitor()
    assert monitor.state == "waiting"
    monitor.on_block(BOOT, T)
    assert monitor.state == "running"

    assert monitor.on_other_frame(BOOT, T + SILENCE_US - 1, host_perf=5.0) is None  # one us short
    stop = monitor.on_other_frame(BOOT, T + SILENCE_US, host_perf=5.25)

    assert stop == AnalogStop(BOOT, T + SILENCE_US, 0, "unknown", "silence", 5.25)
    assert (monitor.state, monitor.stop_reason) == ("stopped", "unknown")
    assert monitor.on_other_frame(BOOT, T + SILENCE_US + 100_000) is None  # said once
    assert monitor.stops == (stop,)


def test_silence_is_measured_from_the_last_block_and_the_limit_can_be_set():
    monitor = AnalogStreamMonitor(silence_us=10_000)
    for n in range(5):
        monitor.on_block(BOOT, T + n * 2_000)
        assert monitor.on_other_frame(BOOT, T + n * 2_000 + 9_999) is None  # the blocks keep coming

    assert monitor.on_other_frame(BOOT, T + 4 * 2_000 + 10_000).detected_by == "silence"


def test_late_batch_after_a_host_stall_is_no_alarm():
    # Two seconds of frames in board order, as the board sent them: a block every 2 ms, a GPIO_READ every 100 ms.
    frames = [(T + n * 2_000, "block") for n in range(1_000)]
    frames += [(T + n * 100_000, "other") for n in range(20)]
    monitor = AnalogStreamMonitor()
    stops = []

    for board_us, kind in sorted(frames):  # all delivered at once, 30 s late
        if kind == "block":
            monitor.on_block(BOOT, board_us)
        else:
            stops.append(monitor.on_other_frame(BOOT, board_us, host_perf=30.0))

    assert stops == [None] * 20
    assert (monitor.state, monitor.stops) == ("running", ())


def test_flag_then_silence_is_one_stop_with_the_reason():
    monitor = AnalogStreamMonitor()
    monitor.on_block(BOOT, T)

    flagged = monitor.on_stopped_flag(BOOT, T + 1_200, 1, "adc_overrun", host_perf=7.5)

    assert flagged == AnalogStop(BOOT, T + 1_200, 1, "adc_overrun", "flag", 7.5)
    assert (monitor.state, monitor.stop_reason) == ("stopped", "adc_overrun")
    assert monitor.on_other_frame(BOOT, T + 100_000) is None
    assert monitor.on_other_frame(BOOT, T + 400_000) is None  # the silence that follows is the stop it announced
    assert monitor.on_stopped_flag(BOOT, T + 500_000, 2, "dma_error") is None
    assert monitor.stops == (flagged,)


def test_flag_before_any_block_is_a_stop():
    monitor = AnalogStreamMonitor()

    stop = monitor.on_stopped_flag(BOOT, T, 2, "dma_error")

    assert (stop.reason_code, stop.reason, stop.detected_by) == (2, "dma_error", "flag")
    assert monitor.state == "stopped"


def test_lost_flag_is_still_caught():
    monitor = AnalogStreamMonitor()
    for n in range(500):
        monitor.on_block(BOOT, T + n * 2_000)
    last_block_us = T + 499 * 2_000
    # The stopped frame was dropped by a full TX queue. The periodic GPIO_READ goes on every 100 ms.
    reads = [monitor.on_other_frame(BOOT, last_block_us + 40_000 + n * 100_000) for n in range(4)]

    assert reads[:3] == [None, None, None]  # 40, 140 and 240 ms after the last block
    assert reads[3] == AnalogStop(BOOT, last_block_us + 340_000, 0, "unknown", "silence", None)
    assert monitor.state == "stopped"


def test_analog_never_starting_is_caught():
    monitor = AnalogStreamMonitor()

    assert monitor.on_other_frame(BOOT, T) is None  # the first frame of this boot
    assert monitor.state == "waiting"
    assert monitor.on_other_frame(BOOT, T + SILENCE_US - 1) is None
    stop = monitor.on_other_frame(BOOT, T + SILENCE_US)

    assert (stop.reason_code, stop.reason, stop.detected_by) == (0, "never_started", "silence")
    assert (monitor.state, monitor.stop_reason) == ("stopped", "never_started")
    assert monitor.on_other_frame(BOOT, T + 2 * SILENCE_US) is None


def test_analog_stream_that_starts_inside_the_window_is_not_a_stop():
    monitor = AnalogStreamMonitor()
    monitor.on_other_frame(BOOT, T)

    monitor.on_block(BOOT, T + 100_000)

    assert monitor.state == "running"
    assert monitor.on_other_frame(BOOT, T + SILENCE_US) is None  # 150 ms since the block, not 250 since the boot
    assert monitor.stops == ()


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def test_a_block_after_a_silence_stop_shows_it_was_a_gap(caplog):
    monitor = AnalogStreamMonitor(board_address=BOARD)
    monitor.on_block(BOOT, T)
    stop = monitor.on_other_frame(BOOT, T + SILENCE_US)
    assert stop.resumed_board_us is None

    # The board says a real stop lasts until it resets, so this stream never stopped: 125 blocks were lost.
    with caplog.at_level(logging.WARNING):
        monitor.on_block(BOOT, T + SILENCE_US + 2_000)
        monitor.on_block(BOOT, T + SILENCE_US + 4_000)

    assert (monitor.state, monitor.stop_reason) == ("running", None)
    assert monitor.stops == (dataclasses.replace(stop, resumed_board_us=T + SILENCE_US + 2_000),)
    (warning,) = _warnings(caplog)
    assert f"IO module {BOARD}" in warning and "gap" in warning


def test_silence_after_a_gap_is_watched_from_the_block_that_ended_it():
    monitor = AnalogStreamMonitor()
    monitor.on_block(BOOT, T)
    first = monitor.on_other_frame(BOOT, T + SILENCE_US)
    resumed_at = T + SILENCE_US + 2_000
    monitor.on_block(BOOT, resumed_at)

    assert monitor.on_other_frame(BOOT, resumed_at + SILENCE_US - 1) is None
    second = monitor.on_other_frame(BOOT, resumed_at + SILENCE_US)

    assert second.detected_by == "silence" and second.resumed_board_us is None
    assert monitor.stops == (dataclasses.replace(first, resumed_board_us=resumed_at), second)


def test_a_block_after_never_started_shows_that_was_a_gap_too():
    monitor = AnalogStreamMonitor()
    monitor.on_other_frame(BOOT, T)
    stop = monitor.on_other_frame(BOOT, T + SILENCE_US)
    assert stop.reason == "never_started"

    monitor.on_block(BOOT, T + SILENCE_US + 2_000)

    assert (monitor.state, monitor.stop_reason) == ("running", None)
    assert monitor.stops[0].resumed_board_us == T + SILENCE_US + 2_000


def test_a_flagged_stop_holds_and_a_block_after_it_warns_once_per_boot(caplog):
    monitor = AnalogStreamMonitor(board_address=BOARD)
    monitor.on_block(BOOT, T)
    flagged = monitor.on_stopped_flag(BOOT, T + 1_000, 1, "adc_overrun")

    with caplog.at_level(logging.WARNING):
        for n in range(3):
            monitor.on_block(BOOT, T + 2_000 + n * 2_000)

    assert (monitor.state, monitor.stop_reason) == ("stopped", "adc_overrun")
    assert monitor.stops == (flagged,)
    (warning,) = _warnings(caplog)
    assert f"IO module {BOARD}" in warning and "adc_overrun" in warning

    # The next boot starts again, and it has a warning of its own to give.
    monitor.on_stopped_flag(NEXT_BOOT, 1_000, 2, "dma_error")
    monitor.on_block(NEXT_BOOT, 2_000)
    monitor.on_block(NEXT_BOOT, 4_000)
    assert len(_warnings(caplog)) == 2


def test_frames_stamped_before_the_last_block_ahead_of_a_delayed_block_are_no_alarm():
    # The frames do not all queue alike, so a block can arrive after a frame stamped later than it.
    monitor = AnalogStreamMonitor()
    last_block_us = T + 300_000
    monitor.on_block(BOOT, last_block_us)

    assert monitor.on_other_frame(BOOT, T) is None  # stamped before that block: silence below zero
    assert monitor.on_other_frame(BOOT, last_block_us + SILENCE_US - 1) is None
    monitor.on_block(BOOT, last_block_us + 2_000)  # the block that frame overtook
    assert monitor.on_other_frame(BOOT, last_block_us + SILENCE_US) is None

    assert (monitor.state, monitor.stops) == ("running", ())


def test_status_is_the_state_and_its_reason_at_one_moment():
    monitor = AnalogStreamMonitor()
    assert monitor.status == ("waiting", None)

    monitor.on_block(BOOT, T)
    assert monitor.status == ("running", None)

    monitor.on_other_frame(BOOT, T + SILENCE_US)
    assert monitor.status == ("stopped", "unknown")

    monitor.on_block(BOOT, T + SILENCE_US + 2_000)
    assert monitor.status == ("running", None)


def test_new_boot_clears_the_state_and_keeps_the_record():
    monitor = AnalogStreamMonitor()
    monitor.on_block(BOOT, T)
    old = monitor.on_other_frame(BOOT, T + SILENCE_US)

    monitor.on_new_boot(NEXT_BOOT)

    assert (monitor.state, monitor.stop_reason) == ("waiting", None)
    assert monitor.stops == (old,)
    monitor.on_block(NEXT_BOOT, 3_000)
    assert monitor.state == "running"
    new = monitor.on_stopped_flag(NEXT_BOOT, 9_000, 4, "dma_position_out_of_range")
    assert monitor.stops == (old, new)


def test_a_frame_of_another_boot_is_not_judged_against_the_old_boots_clock():
    monitor = AnalogStreamMonitor()
    monitor.on_block(BOOT, T)  # the board has run for 1 s

    # It reset without the monitor being told, and its clock starts again: this frame is 1 s "before" the
    # last block, which says nothing of the new boot's stream.
    assert monitor.on_other_frame(NEXT_BOOT, 1_000) is None

    assert monitor.state == "waiting"
    assert monitor.on_other_frame(NEXT_BOOT, SILENCE_US) is None  # 249 ms into the new boot
    assert monitor.on_other_frame(NEXT_BOOT, 1_000 + SILENCE_US).reason == "never_started"


# --- the monitor in the module, and what it posts ------------------------------------------------

def _analog_block(*, flags=0, scan_count=2):
    return struct.pack("<BBBBH16H", 0, 8, scan_count, flags, 1000, *([0] * 16))


def _block_frame(board_us, **kwargs):
    return io_frame(
        JerryCANCmdType.ANALOG_BLOCK, _analog_block(), kind=JerryCANTimestampKind.SAMPLED, board_us=board_us,
        **kwargs,
    )


def _stopped_frame(board_us, **kwargs):
    """The board's last block: STREAM_STOPPED with reason 1 (ADC overrun), no scans, stamped TX_QUEUE."""
    return io_frame(
        JerryCANCmdType.ANALOG_BLOCK, _analog_block(flags=0x11, scan_count=0),
        kind=JerryCANTimestampKind.TX_QUEUE, board_us=board_us, **kwargs,
    )


def _gpio_read_frame(board_us, *, timed=True, **kwargs):
    kind = JerryCANTimestampKind.SAMPLED if timed else None
    return io_frame(JerryCANCmdType.GPIO_READ, struct.pack("<BI", 0, 0), kind=kind, board_us=board_us, **kwargs)


def test_analog_frames_without_a_trailer_do_not_count():
    bank = IoModuleBank(jc=None)
    board = bank.board(BOARD)

    # Only the board stamps its frames: one without a trailer says nothing of board time.
    bank.translate(io_frame(JerryCANCmdType.ANALOG_BLOCK, _analog_block()))
    bank.translate(_gpio_read_frame(0, timed=False))
    assert board.analog.state == "waiting"

    # They are not the first frame of the boot either: the window starts with this one.
    assert bank.translate(_gpio_read_frame(300_000)) is not None
    assert board.drain_outbox() == []
    bank.translate(_gpio_read_frame(300_000 + SILENCE_US - 1))
    assert board.drain_outbox() == []
    bank.translate(_gpio_read_frame(300_000 + SILENCE_US))
    (stop,) = board.drain_outbox()
    assert (stop.reason, stop.detected_by) == ("never_started", "silence")

    # And once the stream runs, a frame without a trailer cannot be what finds it stopped.
    other = bank.board(9)
    bank.translate(_block_frame(T, address=9))
    bank.translate(_gpio_read_frame(T + 10 * SILENCE_US, timed=False, address=9))
    assert (other.analog.state, other.drain_outbox()) == ("running", [])


def test_a_new_boot_of_the_module_starts_its_analog_stream_again():
    bank = IoModuleBank(jc=None)
    board = bank.board(BOARD)
    bank.translate(_block_frame(T))
    bank.translate(_gpio_read_frame(T + SILENCE_US))
    assert board.analog.state == "stopped"
    (old,) = board.drain_outbox()

    board.on_new_boot(NEXT_BOOT)  # what note_frame does when a trailer names another boot

    assert board.analog.state == "waiting"
    assert [stop.reason for stop in board.analog.stops] == [old.reason]  # the record of the old boot stays
    bank.translate(_block_frame(2_000, boot_id=NEXT_BOOT))
    assert (board.analog.state, board.boot_id) == ("running", NEXT_BOOT)
    assert board.drain_outbox() == []


class _AnalogRig:
    """A module read the way the CAN reader reads it, its supervisor on a fake clock, and what reaches the API."""

    def __init__(self):
        self.now = 100.0
        self.received = []
        self.device = CanDevice(
            api=DeviceApi(message_callback=lambda kind, message: self.received.append((kind, message))),
            can_transport=CanTransportConfiguration(kind="socketcan"), io_module_enabled=True,
        )
        self.interface = self.device.device_interface
        self.interface._get_index = lambda item: item.index
        self.interface._get_timestamp_ns = lambda item: item.timestamp_ns
        self.board = self.device.io_modules.board(BOARD)
        self.supervisor = IoModuleSupervisor(
            self.device.io_modules, reader_stamp=lambda: self.now, writer_stamp=lambda: self.now,
            post=lambda source: self.device.notify_data([source]),
            request_capabilities=lambda address: True, request_clock_sync=lambda address: True,
            now=lambda: self.now,
        )

    def read(self, frame):
        frame.index = int(self.now * 1e9)
        source = self.interface._translate(frame)
        if source is not None:
            self.device.notify_data([source])
        return source

    def tick(self):
        self.now += 0.25
        self.supervisor.tick()
        assert self.board.failure == ""  # a tick that failed says so here

    def of_kind(self, kind):
        return [message for k, message in self.received if k == kind]

    @property
    def stopped(self):
        return self.of_kind(SystemStatusMessageKind.IO_ANALOG_STOPPED)

    @property
    def last_state(self):
        return self.of_kind(SystemStatusMessageKind.IO_MODULE_STATE)[-1]


def test_stop_posts_analog_stopped_once_for_the_flag():
    rig = _AnalogRig()
    rig.read(_block_frame(T))
    rig.tick()
    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("running", None)

    flagged = rig.read(_stopped_frame(T + 2_000))
    for n in range(1, 8):  # the module goes on talking for more than the silence limit
        rig.read(_gpio_read_frame(T + n * 100_000))
        rig.tick()

    assert isinstance(flagged, IoAnalogStopped)
    assert rig.stopped == [flagged]
    assert (flagged.reason_code, flagged.reason, flagged.detected_by) == (1, "adc_overrun", "flag")
    assert len(rig.board.outbox) == 0  # the flag's stop is not also in the outbox
    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("stopped", "adc_overrun")
    assert [stop.detected_by for stop in rig.board.analog.stops] == ["flag"]


def test_stop_posts_analog_stopped_once_for_silence():
    rig = _AnalogRig()
    rig.read(_block_frame(T))
    finding_frame = None
    for n in range(1, 8):
        frame = _gpio_read_frame(T + n * 100_000)
        # The read that shows the silence is still a read: its stop goes to the outbox, not in its place.
        assert not isinstance(rig.read(frame), IoAnalogStopped)
        if finding_frame is None and len(rig.board.outbox):
            finding_frame = frame
        rig.tick()

    (stopped,) = rig.stopped
    assert finding_frame.timing.board_time_us == T + 300_000  # 100 and 200 ms were not enough
    assert (stopped.board_address, stopped.reason_code, stopped.reason, stopped.detected_by) == (
        BOARD, 0, "unknown", "silence")
    assert (stopped.board_boot_id, stopped.board_time_us) == (BOOT, T + 300_000)
    assert rig.board.analog.stops[0].host_perf == finding_frame.index / 1e9
    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("stopped", "unknown")


def test_a_silence_stop_that_was_a_gap_goes_back_to_running_in_the_posted_state(caplog):
    rig = _AnalogRig()
    rig.read(_block_frame(T))
    rig.read(_gpio_read_frame(T + SILENCE_US))
    rig.tick()
    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("stopped", "unknown")

    with caplog.at_level(logging.WARNING):
        rig.read(_block_frame(T + SILENCE_US + 2_000))
        rig.tick()

    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("running", None)
    assert len(rig.stopped) == 1  # what was posted stands, and the state says what became of it
    assert rig.board.analog.stops[0].resumed_board_us == T + SILENCE_US + 2_000
    assert f"IO module {BOARD}" in caplog.text


def test_the_posted_state_reads_the_analog_stream_in_one_step():
    # Read apart, a stop that clears in between would post "stopped" with no reason.
    rig = _AnalogRig()
    rig.board.analog = mock.Mock(status=("stopped", "adc_overrun"))

    rig.tick()

    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("stopped", "adc_overrun")


def test_analog_state_returns_to_waiting_with_the_new_boot_in_the_posted_state():
    rig = _AnalogRig()
    rig.read(_block_frame(T))
    rig.read(_gpio_read_frame(T + SILENCE_US))
    rig.tick()
    assert rig.last_state.analog_state == "stopped"

    rig.read(_gpio_read_frame(1_000, boot_id=NEXT_BOOT))
    rig.tick()

    assert (rig.last_state.analog_state, rig.last_state.analog_stop_reason) == ("waiting", None)
    assert len(rig.stopped) == 1  # the old boot's stop was posted once and is not posted again
