"""NidaqStreamClock: whether the input stream's sample clock runs, across processes."""

import multiprocessing
import time

import pytest

from reachaq.device import nidaq_stream_clock
from reachaq.device.nidaq_stream_clock import DIED, FAILED, STOPPED, NidaqStreamClock


@pytest.fixture
def clock():
    return NidaqStreamClock(multiprocessing.get_context("spawn"))


def _running(clock, **kwargs):
    generation = clock.begin(**kwargs)
    clock.mark_read(generation)
    return generation


def test_a_stream_runs_only_once_its_worker_has_stamped_it(clock):
    assert clock.running() is None
    assert "has not been started" in clock.refusal()
    generation = clock.begin()
    assert clock.running() is None
    assert "not started yet" in clock.refusal()
    clock.mark_read(generation)
    assert clock.running() == generation
    assert clock.refusal() == "" == clock.lost(generation)


@pytest.mark.parametrize("why, said", [
    (STOPPED, "stopped or restarted"), (FAILED, "failed"), (DIED, "worker process")])
def test_an_ended_stream_says_why_and_a_late_read_does_not_revive_it(clock, why, said):
    generation = _running(clock)
    clock.mark_ended(generation, why)
    clock.mark_read(generation)
    clock.mark_ended(generation, STOPPED)
    assert clock.running() is None
    assert said in clock.lost(generation)


def test_a_stream_that_stops_stamping_is_lost(clock, monkeypatch):
    monkeypatch.setattr(nidaq_stream_clock, "STALLED_AFTER_S", 0.05)
    generation = _running(clock)
    assert clock.lost(generation) == ""
    time.sleep(0.08)
    assert "no samples" in clock.lost(generation)


def test_a_stream_with_long_reads_is_given_as_long(clock, monkeypatch):
    monkeypatch.setattr(nidaq_stream_clock, "STALLED_AFTER_S", 0.01)
    generation = _running(clock, read_seconds=1.0)
    time.sleep(0.05)
    assert clock.lost(generation) == ""


def test_a_restart_loses_the_old_generation_and_an_old_worker_cannot_stamp_the_new(clock):
    old = _running(clock)
    new = clock.begin()
    assert "restarted" in clock.lost(old)
    clock.mark_read(old)
    assert clock.running() is None
    clock.mark_read(new)
    assert clock.running() == new
