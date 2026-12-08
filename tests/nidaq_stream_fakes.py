"""Stand-ins for the NI-DAQ worker and discovery, for stream lifecycle tests.

A module of its own, with nothing heavy imported, because the stream worker
runs in a forkserver child that imports whatever module its target lives in.
Kept beside a test file, the child would import the whole application to
reach one function, and a slow import there reads as a worker that never
became ready.
"""

import os
import time

from reachaq.app.model.nidaq_discovery import NidaqDevicePorts


def discover_dev1():
    return (NidaqDevicePorts(name="Dev1"),), None


def discover_dev1_and_dev2():
    return (NidaqDevicePorts(name="Dev1"), NidaqDevicePorts(name="Dev2")), None


def idle_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                stop_event, _log_dict_config):
    """Come up, then hold the stream open until asked to stop."""
    message_queue.put(("ready", None))
    stop_event.wait(60.0)
    message_queue.put(("stopped", None))


def reading_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                   stop_event, stamps):
    """Read until asked to stop, stamping each read as the real worker does."""
    stamps.read()
    message_queue.put(("ready", None))
    while not stop_event.wait(0.01):
        stamps.read()
    message_queue.put(("stopped", None))


def read_error_then_hung_close_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                                      stop_event, stamps):
    """Read for 0.5 s, fail, and then hang closing the tasks."""
    stamps.read()
    message_queue.put(("ready", None))
    ends = time.monotonic() + 0.5
    while time.monotonic() < ends:
        stamps.read()
        time.sleep(0.01)
    stamps.failed()
    message_queue.put(("error", "the read failed"))
    time.sleep(60.0)


def crashing_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                    stop_event, stamps):
    """Read for 0.5 s, then die without a word, as a driver crash does."""
    stamps.read()
    message_queue.put(("ready", None))
    ends = time.monotonic() + 0.5
    while time.monotonic() < ends:
        stamps.read()
        time.sleep(0.01)
    os._exit(23)


def silent_worker(_configuration, _timing_plan, _message_queue, _sample_ring,
                  stop_event, _log_dict_config):
    """Never become ready, as a worker hung loading the driver does."""
    stop_event.wait(60.0)


def failing_worker(_configuration, _timing_plan, message_queue, _sample_ring,
                   _stop_event, _log_dict_config):
    """Fail before becoming ready, as a driver refusing the task does."""
    message_queue.put(("error", "the task was refused"))
    message_queue.put(("stopped", None))


def failing_as_stopped_worker(_configuration, _timing_plan, message_queue,
                              _sample_ring, stop_event, _log_dict_config):
    """Come up, then report an error as it is stopped, as a driver's teardown can."""
    message_queue.put(("ready", None))
    stop_event.wait(60.0)
    message_queue.put(("error", "the old task failed as it was stopped"))
    message_queue.put(("stopped", None))
