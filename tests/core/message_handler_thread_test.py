"""The pellet message thread outlives a bad message, and closing it is bounded.

In MessageHandler.run the ACK and refusal unpacks and the firmware-version
property change sat outside the per-callback try: an exception there ended the
thread, every later status, ACK and refusal was dropped, and wait_terminated -
which joined with a timeout and then called queue.join() with none - hung app
close for ever. With a slow callback it overran its timeout (audit B6-04).
"""

import queue
import threading
import time

import pytest

from reachaq.core.message.system_message_handler import SystemMessageHandler
from reachaq.core.message.system_status_message import SystemStatusMessageKind as Kind


class _Handler:
    def __init__(self):
        self.queue = queue.Queue()
        self.handler = SystemMessageHandler(self.queue)
        self.acks = []
        self.refused = []
        self.handler.ack_received += lambda token, perf_c=None: self.acks.append(token)
        self.handler.command_refused += (
            lambda token, perf_c=None, refusal=None: self.refused.append(token))
        self.handler.start()
        self.thread = self.handler._current_thread

    def send(self, kind, data):
        self.queue.put((kind, data))

    def settle(self, seconds=0.5):
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline and self.queue.unfinished_tasks:
            time.sleep(0.01)

    def close_within(self, timeout, limit):
        """Run request_terminate + wait_terminated(timeout) and return how long it took, or None."""
        done = threading.Event()
        took = []

        def close():
            started = time.perf_counter()
            self.handler.request_terminate()
            self.handler.wait_terminated(timeout=timeout)
            took.append(time.perf_counter() - started)
            done.set()

        threading.Thread(target=close, daemon=True).start()
        return took[0] if done.wait(limit) else None


@pytest.fixture
def rig():
    made = _Handler()
    yield made
    if made.handler._current_thread is not None:
        made.handler.request_terminate()


def _firmware_listener_raises(name, _value, _old):
    if name == SystemMessageHandler.FIRMWARE_VERSION_PROPERTY:
        raise RuntimeError("listener bug")


@pytest.mark.parametrize("kind, data", [
    (Kind.FIRMWARE_VERSION, "pellet 2.4.0"),
    (Kind.ACKNOWLEDGE, None),            # an ACK that does not unpack
    (Kind.COMMAND_REFUSED, ("tok",)),    # a refusal that does not unpack
])
def test_the_thread_outlives_a_message_that_raises(rig, kind, data):
    rig.handler.property_changed += _firmware_listener_raises
    rig.send(kind, data)
    rig.send(Kind.ACKNOWLEDGE, ("tok-1", 1.0))
    rig.send(Kind.COMMAND_REFUSED, ("tok-2", 2.0, "refused"))
    rig.settle()

    assert rig.thread.is_alive()
    assert rig.acks == ["tok-1"]
    assert rig.refused == ["tok-2"]


def test_close_after_a_message_that_raised_returns(rig):
    rig.handler.property_changed += _firmware_listener_raises
    rig.send(Kind.FIRMWARE_VERSION, "pellet 2.4.0")
    rig.settle()

    took = rig.close_within(timeout=1, limit=5)

    assert took is not None, "wait_terminated hung"
    assert not rig.thread.is_alive()


def test_close_with_a_slow_callback_keeps_to_its_timeout(rig):
    rig.handler.property_changed += lambda *_: time.sleep(4)
    rig.send(Kind.PELLET_X, 1.0)
    time.sleep(0.1)

    took = rig.close_within(timeout=1, limit=5)

    assert took is not None and took < 1.5, took


def test_close_still_handles_what_was_queued_before_it(rig):
    for n in range(20):
        rig.send(Kind.ACKNOWLEDGE, (f"tok-{n}", 1.0))

    assert rig.close_within(timeout=3, limit=5) is not None
    assert rig.acks == [f"tok-{n}" for n in range(20)]
