"""A stand-in for the parts of nidaqmx the laser controller uses.

Nothing here touches a driver or a board. The fake records what is done to
each task and every write that happens, with the thread that made it. It
refuses a channel another started or committed task reserves (-50103), and
a timed analog output buffer of an odd number of samples, as the PXI-6713
does at -200692, whether it is a list or a numpy array, and an analog output
write laid out as nidaqmx 1.6.0 refuses one: -200524 for another number of
channels, TypeError for an array that is not C-contiguous. It records the
terminals routed, and each write's data as lists. A task name still in use is
refused (-200089). With FakeDaqmx.external_clock set, an analog output clocked
from a terminal runs on that clock, which can stop, and holds the sample it
had reached (FakeSampleClock).

It is shared by the controller's own tests and by the application's close-path
tests. Those load it by path, because tests/ and tests/device are
separate import roots.
"""

import threading
import time
import warnings
from types import SimpleNamespace

import numpy

from reachaq.device import (
    LaserChannelConfiguration,
    LaserChannelId,
    LaserSystemConfiguration,
)


class FakeDaqError(RuntimeError):
    """A DAQmx error as nidaqmx raises one: its status code on error_code."""

    def __init__(self, error_code, message):
        super().__init__(f"DAQmx {error_code}: {message}")
        self.error_code = error_code


class FakeDaqWarning(UserWarning):
    """A DAQmx warning, which nidaqmx issues through warnings.warn."""


#: nidaqmx's text for the warning an abort of a running task gives (H8a).
ABORT_WARNING_TEXT = (
    "\nWarning 200010 occurred.\n\nFinite acquisition or generation has been "
    "stopped before the requested number of samples were acquired or generated.")

#: DAQmx's text for -200692, as christielab10's PXI-6713 gave it (2026-10-01).
ODD_AO_WRITE_TEXT = (
    "Number of samples per channel to write multiplied by the number of "
    "channels in the task cannot be an odd number for this device.")

#: DAQmx's description of -200524, WRITE_NUM_CHANS_MISMATCH, the code nidaqmx
#: 1.6.0 raises for a write laid out for another number of channels. No test
#: compares the text.
CHANNEL_MISMATCH_TEXT = (
    "Write cannot be performed, because the number of channels in the data "
    "written does not match the number of channels in the task. When writing, "
    "supply data for all channels in the task. Alternatively, modify the task "
    "to contain only as many channels as are in the data written.")


def _refuse_an_analog_write_by_its_layout(task, data):
    """nidaqmx 1.6.0's refusals of an analog output write before the board's.

    From its Task.write (task/_task.py), as the task 4-5 review read it on
    christielab10:
    - one channel takes a 1-D array, or a list of samples; several take
      (channels, samples), a 2-D array or a list of lists, with as many rows
      as the task has channels. Another layout is -200524;
    - the array goes to the driver as a ctypes argument that takes only a
      C-contiguous one: a strided view or a transposed array raises TypeError.
    A scalar is not laid out, and is not refused.
    """
    channels = len(task.channels)
    if isinstance(data, numpy.ndarray):
        if data.ndim == 0:
            return
        wrong = data.ndim != 1 if channels == 1 else data.shape[0] != channels
    elif isinstance(data, (list, tuple)) and data:
        wrong = (isinstance(data[0], (list, tuple)) if channels == 1
                 else len(data) != channels)
    else:
        return
    if wrong:
        raise FakeDaqError(-200524, CHANNEL_MISMATCH_TEXT)
    if isinstance(data, numpy.ndarray) and not data.flags["C_CONTIGUOUS"]:
        raise TypeError("array must have flags ['C_CONTIGUOUS']")


def _sample_count(data):
    """Samples in a write: per channel times channels, or 1 for a scalar."""
    if isinstance(data, numpy.ndarray):
        # nidaqmx's layouts: one channel's samples as a 1-D array, or
        # (channels, samples) as a 2-D one. Either way every sample is counted.
        # An array is not a list, so it fell through to the scalar's 1 below:
        # odd, and refused whatever its length.
        return data.size
    if not isinstance(data, (list, tuple)):
        return 1
    if data and isinstance(data[0], (list, tuple)):
        return sum(len(samples) for samples in data)
    return len(data)


class FakeSampleClock:
    """The input stream's sample clock, and the edge that triggers an output on it.

    The output holds the sample it had reached when the clock stopped. That is
    the worst case, not a measurement: nobody has tested what the PXI-6713
    does when its external clock stops.
    """

    def __init__(self, rate_hz):
        self.rate_hz = float(rate_hz)
        self.triggered_at = None
        self.stopped_at = None

    def trigger(self):
        self.triggered_at = time.monotonic()

    def stop(self):
        self.stopped_at = time.monotonic()

    def restart(self):
        self.triggered_at = self.stopped_at = None

    def samples(self, total):
        """How many of a `total`-sample output have been generated."""
        if self.triggered_at is None:
            return 0
        until = time.monotonic() if self.stopped_at is None else self.stopped_at
        return max(0, min(total, int((until - self.triggered_at) * self.rate_hz)))


class _FakeOutStream:
    """The one property of nidaqmx's Task.out_stream the controller reads."""

    def __init__(self, task):
        self._task = task

    @property
    def total_samp_per_chan_generated(self):
        task = self._task
        task.daq.position_reads += 1
        if task.daq.external_clock is None or not task.daq.position_supported:
            raise FakeDaqError(
                -200452, "Specified property is not supported by the device or is "
                f"not applicable to the task ({task.label})")
        return task.generated()


class FakeTask:
    def __init__(self, daq, name):
        self.daq = daq
        #: The name the task was made with, as the fake and the tests read
        #: it; `name` is nidaqmx's, a driver query.
        self.label = name
        self.channels = []
        self.timing_kwargs = None
        #: Each write's data as a list (a numpy array as its tolist()), which
        #: is what the tests compare against.
        self.writes = []
        #: The same writes, as the controller passed them: the array or the
        #: list itself, for a test of what the driver is given.
        self.write_types = []
        self.started = False
        self.closed = False
        self.aborted = threading.Event()
        #: The thread in wait_until_done, and set whenever none is: a stop()
        #: from another thread waits for it (FakeDaqmx, stop from another
        #: thread).
        self._waiter = None
        self._wait_over = threading.Event()
        self._wait_over.set()
        #: Set while an abort of a task never started is under way.
        self._aborting_unstarted = False
        #: Set once the task is closed, for an abort to wait on.
        self._closed_event = threading.Event()
        self.ao_channels = SimpleNamespace(add_ao_voltage_chan=self._add_ao)
        self.ao_channels_added = False
        self.ai_channels = SimpleNamespace(add_ai_voltage_chan=self._add_ai)
        #: Each analog input channel added, as (physical channel, kwargs).
        self.ai_added = []
        self.do_channels = SimpleNamespace(add_do_chan=self._add_do)
        self.do_channels_added = False
        self.timing = SimpleNamespace(cfg_samp_clk_timing=self._timing)
        #: The digital edge start trigger, as (source, edge), or None.
        self.start_trigger = None
        self.triggers = SimpleNamespace(start_trigger=SimpleNamespace(
            cfg_dig_edge_start_trig=self._start_trigger))
        self.out_stream = _FakeOutStream(self)

    @property
    def externally_clocked(self):
        return (self.daq.external_clock is not None and self.ao_channels_added
                and bool((self.timing_kwargs or {}).get("source")))

    def generated(self):
        """Samples an externally clocked output has generated; 0 before its start."""
        if not (self.externally_clocked and self.started):
            return 0
        return self.daq.external_clock.samples(self.timing_kwargs["samps_per_chan"])

    def _hold_level(self):
        """Leave each output on the last sample generated, as the 6713 does."""
        count = self.generated()
        if count:
            rows = self.writes[-1]
            rows = rows if isinstance(rows[0], list) else [rows]
            for channel, row in zip(self.channels, rows):
                self.daq.levels[channel] = row[count - 1]

    @property
    def name(self):
        # nidaqmx's Task.name asks the driver, and a task already cleared
        # answers -200088 (christielab10, H8c: read after an abort the
        # pulse's own thread had closed the task within).
        if self.closed:
            raise FakeDaqError(-200088, "Task specified is invalid or does not exist")
        return self.label

    def _refuse_channel(self):
        if self.daq.failing_adds and self.label.endswith(tuple(self.daq.failing_adds)):
            raise FakeDaqError(-200220, f"Device identifier is invalid ({self.label})")

    def _add_ao(self, channel, **_kwargs):
        self._refuse_channel()
        self.ao_channels_added = True
        self.channels.append(channel)

    def _add_ai(self, channel, **kwargs):
        self._refuse_channel()
        self.ai_added.append((channel, kwargs))
        self.channels.append(channel)

    def _note(self, event, data=None):
        """On the fake's timeline: when, on which thread, what, to which task."""
        self.daq.timeline.append(SimpleNamespace(
            time=time.monotonic(), thread=threading.current_thread(),
            event=event, task=self.label, data=data))

    def _add_do(self, channel, **_kwargs):
        self._refuse_channel()
        self.do_channels_added = True
        self.channels.append(channel)

    def _timing(self, **kwargs):
        self.timing_kwargs = kwargs

    def _start_trigger(self, source, trigger_edge=None):
        if self.do_channels_added and not self.daq.do_takes_start_trigger:
            # As christielab10's PXI-6221 and PXI-6713 answer: do_trig_usage
            # is empty, and TASK_VERIFY refuses a clocked DO start trigger.
            raise RuntimeError(
                "DAQmx -200452: Specified property is not supported by the "
                f"device or is not applicable to the task ({self.label})")
        self.start_trigger = (source, trigger_edge)

    def _reserve(self):
        for channel in self.channels:
            holder = self.daq.reserved.get(channel)
            if holder is not None and holder is not self:
                raise RuntimeError(
                    f"DAQmx -50103: {channel} is reserved by {holder.label}")
        for channel in self.channels:
            self.daq.reserved[channel] = self

    def _release(self):
        for channel in self.channels:
            if self.daq.reserved.get(channel) is self:
                del self.daq.reserved[channel]

    def write(self, data, auto_start=False):
        if self.daq.failing_write and self.label.endswith(self.daq.failing_write):
            # As DAQmx refuses an on-demand write to a line another task holds.
            raise FakeDaqError(-50103, f"The specified resource is reserved ({self.label})")
        if self.ao_channels_added:
            # Python's, before the board is reached: its layout is checked
            # before its count.
            _refuse_an_analog_write_by_its_layout(self, data)
        if self.ao_channels_added and self.timing_kwargs is not None and _sample_count(data) % 2:
            # As christielab10's PXI-6713 refused Run Pulse's 105,741-sample
            # buffer (2026-10-01): a timed analog output write of an odd
            # number of samples per channel times channels. An on-demand
            # write is not timed: the command reset's one sample is taken.
            raise FakeDaqError(-200692, ODD_AO_WRITE_TEXT)
        if auto_start:
            # An on-demand write reserves its lines only for the write, and a
            # refused one (-50103) writes nothing.
            self._reserve()
            self._release()
            if len(self.channels) == 1:
                self.daq.levels[self.channels[0]] = data
        recorded = data.tolist() if isinstance(data, numpy.ndarray) else data
        self.writes.append(recorded)
        self.write_types.append(data)
        self._note("write", recorded)
        # Every write that happened, in order and whoever made it. Asking for
        # a task by name finds only the last one of that name, and each
        # command reset makes a task of the same name, so the last write
        # alone cannot tell whose it was.
        self.daq.writes.append(SimpleNamespace(
            task=self.label,
            channels=tuple(self.channels),
            data=recorded,
            thread=threading.current_thread(),
        ))

    def start(self):
        if self.daq.before_start is not None:
            self.daq.before_start(self)
        self.daq.fail_start(self)
        # An abort before a start is a no-op: the task starts and runs as if
        # none had been made (christielab10, H5c).
        self.aborted.clear()
        self._reserve()
        self.started = True
        self.daq.starts.append(self.label)
        self.daq.log.append(("start", self.label))
        self._note("start")

    def wait_until_done(self, timeout):
        self._waiter = threading.current_thread()
        self._wait_over.clear()
        try:
            if self.externally_clocked:
                total = self.timing_kwargs["samps_per_chan"]
                deadline = time.monotonic() + timeout
                while self.generated() < total and not self.aborted.is_set():
                    if time.monotonic() >= deadline:
                        raise FakeDaqError(
                            -200560, "Wait Until Done did not indicate done")
                    time.sleep(0.001)
            elif self.daq.block_wait:
                # Without hold_waits, the wait times out at `timeout`, as the
                # hardware's does. With it, the wait holds past its timeout,
                # until the test releases it: a hung driver's, or a stand-in
                # for a train long enough to outlast the test.
                limit = self.daq.held_wait_limit if self.daq.hold_waits else timeout
                deadline = time.monotonic() + limit
                while not self._unblocked():
                    if time.monotonic() > deadline:
                        raise FakeDaqError(
                            -200560, "Wait Until Done did not indicate done")
                    time.sleep(0.005)
            if self.aborted.is_set():
                raise FakeDaqError(
                    -88709, "The specified operation cannot be performed "
                    "because a task has been aborted")
        finally:
            self._note("wait returned")
            self._waiter = None
            self._wait_over.set()

    def _unblocked(self):
        return (
            self.daq.waits_released.is_set()
            or (self.daq.abort_unblocks and self.aborted.is_set()))

    def read(self, number_of_samples_per_channel, timeout):
        if self.daq.read_samples is not None:
            return self.daq.read_samples(self, number_of_samples_per_channel)
        values = [1.0] * number_of_samples_per_channel
        if len(self.channels) == 1:
            return values
        return [list(values) for _ in self.channels]

    def control(self, mode):
        if self.daq.before_control is not None:
            self.daq.before_control(self)
        self.daq.controlled.append((self.label, mode))
        if self.closed:
            # The fake's model of a call on a task already cleared.
            raise RuntimeError(f"{self.label} was closed before it was aborted")
        if mode == "commit":
            if self.daq.failing_commit and self.label.endswith(self.daq.failing_commit):
                raise RuntimeError(f"DAQmx refused to commit {self.label}")
            # Programmed on the board, and started later. A commit reserves
            # the task's channels first (NI's task state model: verified,
            # reserved, committed): another task's write to one is refused
            # from here on, not only from the start. A stop releases them
            # here; DAQmx returns a task committed before its start to
            # committed, still reserved, until it is aborted or cleared. The
            # pulse's cleanup stops and then closes, so the two end the same.
            self._reserve()
            self.daq.log.append(("commit", self.label))
            return
        if self.daq.failing_abort and self.label.endswith(self.daq.failing_abort):
            raise RuntimeError(f"DAQmx refused to abort {self.label}")
        # As measured on christielab10:
        # - running (H8a, H8c on the 6713's AO): the abort takes about 13 ms;
        #   the owner's wait is woken near its end, 11.8 ms (H8a) and 12.1 ms
        #   (H8c) from the abort's entry, and the owner stops and clears the
        #   task before the abort returns, cleanly. The fake returns once the
        #   owner has closed the task, bounded, and notes "abort gave up on
        #   owner" on the timeline when the bound runs out, which the cancel
        #   tests assert never happens; with abort_seconds 0, at once, the
        #   rest ordered by the test;
        # - never started, its buffer written (H8b): the abort takes about
        #   1 ms, and a stop made meanwhile raised -88710.
        was_started = self.started
        waited_on = self._waiter is not None
        self._note("abort")
        self._aborting_unstarted = not was_started
        try:
            self._hold_level()
            self.aborted.set()
            if self.daq.abort_releases:
                self.started = False
                self._release()
            if (was_started and waited_on and self.daq.abort_unblocks
                    and self.daq.abort_seconds):
                if not self._closed_event.wait(self.daq.abort_seconds + 0.5):
                    self._note("abort gave up on owner")
            elif self.daq.abort_seconds:
                time.sleep(self.daq.abort_seconds)
        finally:
            self._aborting_unstarted = False
        self._note("abort returned")
        if was_started:
            # Aborting a running task warns, through warnings.warn, with
            # nidaqmx's own text (H5b, H8a).
            warnings.warn(FakeDaqWarning(ABORT_WARNING_TEXT))

    def _refuse_while_aborting(self, what):
        # Only while a never-started task is being aborted (H8b). A stop or
        # close of a running task's owner, woken by its abort, is clean even
        # before the abort returns (H8a, H8c). A refusal is on the timeline,
        # as "stop refused" or "close refused".
        if self._aborting_unstarted:
            self._note(f"{what} refused")
            raise FakeDaqError(
                -88710, "The specified operation cannot be performed because a "
                "task is in the process of being aborted. Wait until the abort "
                "operation is complete and attempt to perform the operation again")

    def stop(self):
        # A stop from another thread does not wake a wait on the task; it
        # waits behind it, until the task ends by itself or the wait times
        # out (christielab10, H5a). Made while a never-started task is being
        # aborted, it raises -88710 (H8b); after an abort, and by a woken
        # owner during one, it is clean (H8a, H8b again, H8c).
        waiter = self._waiter
        if waiter is not None and waiter is not threading.current_thread():
            self._wait_over.wait(self.daq.held_wait_limit)
        self._refuse_while_aborting("stop")
        self._note("stop")
        self._hold_level()
        self.started = False
        self._release()

    def close(self):
        self.daq.sick("task_close")
        # By a woken owner during a running task's abort, clean (H8a, H8c);
        # after an abort, clean (H5b, H8b again). During a never-started
        # task's abort it is not measured: the fake takes it to fail as the
        # stop does.
        self._refuse_while_aborting("close")
        self._note("close")
        self.closed = True
        self._closed_event.set()
        self.started = False
        self._release()


class FakeDaqmx:
    """The parts of nidaqmx the laser controller uses."""

    def __init__(
        self,
        *,
        block_wait=False,
        failing_task=None,
        abort_releases=True,
        abort_unblocks=True,
        hold_waits=False,
        hang=(),
        do_takes_start_trigger=False,
    ):
        self.block_wait = block_wait
        self.failing_task = failing_task
        # Whether an aborted task gives up its lines, and whether the abort
        # returns a wait blocked on it. Measured on christielab10 (H5b,
        # 2026-09-29, a 6221 AI task): TASK_ABORT from another thread wakes a
        # blocked wait in about 36 ms with -88709. abort_unblocks=False is a
        # sick driver's, whose abort does not.
        self.abort_releases = abort_releases
        self.abort_unblocks = abort_unblocks
        self.hold_waits = hold_waits
        # A stop() from another thread never wakes a wait: it waits behind it
        # (FakeTask.stop, H5a). There is no option for the opposite, which
        # the hardware does not do.
        #: How long an abort of a task no one waits on takes; a running
        #: task's returns once its woken owner has closed it (FakeTask.control).
        #: 0 makes every abort return at once, whatever the owner does: a
        #: test that sets it orders what follows itself.
        self.abort_seconds = 0.01
        #: Sick-driver behaviour, not DAQmx's: each call named here -
        #: "connect_terms", "disconnect_terms" or "task_close" - blocks until
        #: hang_released is set, as a call does inside a driver that has hung.
        self.hang = set(hang)
        #: Called with the task at the start of each control(), before it
        #: acts: where a test holds an abort to interleave it.
        self.before_control = None
        #: Called with the task at the start of each start(), before it
        #: acts: where a test holds a start, as a driver slow to start one.
        self.before_start = None
        #: A task, by name suffix, whose abort fails while it is still open.
        self.failing_abort = None
        #: Refuse every write of a task whose name ends so (-50103).
        self.failing_write = None
        #: A task, by name suffix, whose commit (TASK_COMMIT) fails.
        self.failing_commit = None
        #: Routes, as (source, destination), the driver will not disconnect.
        self.failing_disconnects = set()
        #: Called as read_samples(task, count) for what a read returns, in
        #: place of a constant 1.0, such as a diode's step response.
        self.read_samples = None
        self.hang_released = threading.Event()
        #: Set as a call starts to hang; hung names each such call, in order.
        self.hanging = threading.Event()
        self.hung = []
        self.held_wait_limit = 20.0
        #: Set to let every blocked wait return.
        self.waits_released = threading.Event()
        #: The clock an output's `source` names (FakeSampleClock); None keeps
        #: the plain model, whose waits return at once or block (block_wait).
        self.external_clock = None
        #: Whether an output's total_samp_per_chan_generated can be read.
        self.position_supported = True
        self.position_reads = 0
        #: The level each output and line was left on, by channel (level()).
        self.levels = {}
        #: Tasks, by name suffix, whose channel add fails.
        self.failing_adds = set()
        self.tasks = []
        self.writes = []
        self.reserved = {}
        self.controlled = []
        self.connected = []
        self.disconnected = []
        #: Names of the tasks started, in the order they were.
        self.starts = []
        #: Routes connected and released and tasks started, in one order.
        self.log = []
        #: Starts, aborts, stops, closes, returned waits and writes of every
        #: task, with the time and the thread (FakeTask._note).
        self.timeline = []
        #: Whether a clocked digital output task takes a start trigger. The
        #: rig's M Series boards say no (do_trig_usage empty, -200452 at
        #: verify, 2026-09-25); an X Series board would say yes.
        self.do_takes_start_trigger = do_takes_start_trigger
        #: As nidaqmx.errors: the category DAQmx warnings are issued with.
        self.errors = SimpleNamespace(DaqWarning=FakeDaqWarning)
        self.constants = SimpleNamespace(
            AcquisitionType=SimpleNamespace(FINITE="finite"),
            TaskMode=SimpleNamespace(TASK_ABORT="abort", TASK_COMMIT="commit"),
            TerminalConfiguration=SimpleNamespace(
                DEFAULT="default", RSE="rse", NRSE="nrse", DIFF="diff",
                PSEUDO_DIFF="pseudo_diff"),
            Edge=SimpleNamespace(RISING="rising", FALLING="falling"),
        )
        daq = self

        class _System:
            @staticmethod
            def local():
                return daq

        self.system = SimpleNamespace(System=_System)

    def level(self, channel):
        """What `channel` is on now: a running output's sample, or the level left."""
        for task in self.tasks:
            if channel in task.channels and task.generated():
                task._hold_level()
        return self.levels.get(channel)

    def Task(self, name):  # noqa: N802 - nidaqmx's name
        if any(task.label == name and not task.closed for task in self.tasks):
            # As DAQmx refuses a second task of a name still in use.
            raise FakeDaqError(
                -200089, f"Task name conflicts with an existing task name ({name})")
        task = FakeTask(self, name)
        self.tasks.append(task)
        return task

    def fail_start(self, task):
        if self.failing_task and task.label.endswith(self.failing_task):
            raise RuntimeError(f"DAQmx refused to start {task.label}")

    def sick(self, call):
        """Block `call` until released, when it is one of the hung calls."""
        if call in self.hang and not self.hang_released.is_set():
            self.hung.append(call)
            self.hanging.set()
            self.hang_released.wait(self.held_wait_limit)

    def connect_terms(self, source, destination):
        self.sick("connect_terms")
        self.connected.append((source, destination))
        self.log.append(("connect", (source, destination)))

    def disconnect_terms(self, source, destination):
        self.sick("disconnect_terms")
        if (source, destination) in self.failing_disconnects:
            raise RuntimeError(f"DAQmx refused to disconnect {source} -> {destination}")
        self.disconnected.append((source, destination))
        self.log.append(("disconnect", (source, destination)))

    def task(self, suffix):
        return next(task for task in reversed(self.tasks) if task.label.endswith(suffix))

    def writes_to(self, channel, *, task_suffix=None, thread=None, since=0):
        """What was written to `channel`, in order.

        Narrowed to tasks whose name ends in `task_suffix`, to writes made by
        `thread`, and to writes after the first `since`, when given.
        """
        return [
            write.data
            for write in self.writes[since:]
            if write.channels == (channel,)
            and (task_suffix is None or write.task.endswith(task_suffix))
            and (thread is None or write.thread is thread)
        ]


def rig_lasers(**overrides):
    """christielab10's split: the command on the PXI-6713, inputs on the 6221."""
    values = dict(
        channel_id=LaserChannelId.LASER_1,
        analog_output="PXI1Slot4/ao0",
        diode_input="PXI1Slot5/ai8",
        shutter_output="PXI1Slot5/port0/line4",
        command_copy_input="PXI1Slot5/ai3",
    )
    values.update(overrides)
    return LaserSystemConfiguration.from_channels(
        (LaserChannelConfiguration(**values),),
        backend="nidaq",
        hardware_timed=True,
        sample_rate_hz=100_000.0,
        pmt_shutter_output="PXI1Slot5/port0/line6",
    )
