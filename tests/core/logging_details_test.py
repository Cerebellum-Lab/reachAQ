"""Logging and timer details from audit batch 6 (B6-15, B6-17)."""
import logging
import queue
import threading
import types

from reachaq.core import logging as reachaq_logging
from reachaq.core.logging import WithThreadIdQueueListener, thread_exception_hook
from reachaq.core import multiproc
from reachaq.core.multiproc import DaemonTimer, make_daemon_timer


class _Recorder(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record.getMessage())


def test_a_record_waits_while_the_handlers_are_swapped():
    # B6-15: a record must not reach a file handler while it is being closed.
    handler = _Recorder()
    listener = WithThreadIdQueueListener(queue.Queue(), handler, respect_handler_level=True)
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "late", None, None)
    done = threading.Event()
    with listener.handlers_lock:
        threading.Thread(target=lambda: (listener._handle(record), done.set()), daemon=True).start()
        assert not done.wait(0.2)
        listener.handlers = ()
    assert done.wait(2)
    assert handler.records == []


def test_a_thread_that_exits_with_system_exit_is_not_a_fatal_error(monkeypatch):
    calls = []
    monkeypatch.setattr(reachaq_logging, "_notify_fatal_exception", lambda *args: calls.append(args))
    arg = types.SimpleNamespace(exc_type=SystemExit, exc_value=SystemExit(0), exc_traceback=None,
                                thread=threading.current_thread())
    thread_exception_hook(arg)
    assert calls == []


def test_a_daemon_timer_passes_its_arguments(monkeypatch):
    # The test session replaces DaemonTimer; this module imported the real one.
    monkeypatch.setattr(multiproc, "DaemonTimer", DaemonTimer)
    got = []
    timer = make_daemon_timer(0, lambda *args, **kwargs: got.append((args, kwargs)), 1, 2, key="v")
    timer.start()
    timer.join(2)
    assert got == [((1, 2), {"key": "v"})]
