"""Live poses keep coming, and the operator is told, when a write or a live worker fails.

A failed write of the live pose files (a full disk) ended the data monitor's loop, and live
pose with it. A live worker that raised or died was replaced for ever or not at all, and no
result reached the app with nothing on the screen.

The monitor loop, the worker's loop and both models' handlers are the real ones, run on
threads. Worker processes are fakes; there is no camera, GPU or model.
"""

import logging
import queue
import signal
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy
import pytest

from reachaq.app.model.app_model import AppModel
from reachaq.app.model.inference_model import InferenceModel
from reachaq.app.model.operator_alerts import ERROR_RULES, AlertSeverity, operator_text
from reachaq.core.frame_index import FrameIndexCategory
from reachaq.inference import InferenceMode, InferenceMonitorDataMsg, InferenceStatus, PoseResponse
from reachaq.inference import pose_result_process
from reachaq.inference.pose_process import InferenceStatusMessageKind
from reachaq.inference.pose_result_live_process import LivePoseResultProcessWorker
from reachaq.inference.pose_result_process import InferenceMonitorDataProc

CAMERAS = ("camera1", "camera2")
DISK_FULL = OSError(28, "No space left on device")
Msg = InferenceMonitorDataMsg


def _until(condition, timeout=10.0):
    deadline = time.perf_counter() + timeout
    while not condition():
        assert time.perf_counter() < deadline, "timed out"
        time.sleep(0.002)


class _Project:
    camera_names = CAMERAS

    def __init__(self, root, session):
        self.session, self.short_id = session, f"s{session}"
        self.folder = root / self.short_id
        self.folder.mkdir()

    def to_local_value(self):
        return self

    def get_video_path(self, camera, allow_overwrite=True):
        return None, None, self.folder / f"{camera}_idx.txt"

    def get_intersession_pose_path(self, camera, suffix=""):
        return self.folder / f"{camera}{suffix}.h5"


class _Worker:
    """Stands in for a live worker process: started, ready or dead as the test says."""

    def __init__(self, pose_algo, generation, *, ready=True, alive=True):
        self.pose_algo, self.generation = pose_algo, generation
        self.ready, self.alive = ready, alive

    is_ready = lambda self: self.ready
    is_alive = lambda self: self.alive
    get_stop_request_age = lambda self: 0.0
    request_stop = terminate = lambda self: None
    join = lambda self, timeout=None: None


class _Files:
    """The live pose files: what was written, and whether the disk takes it."""

    def __init__(self):
        self.rows, self.fails = {}, lambda mode: False

    def write(self, path, data, indices, *, columns, mode="a"):
        if self.fails(mode):
            raise DISK_FULL
        rows = self.rows.setdefault(path, [])
        if mode == "w":
            rows.clear()
        rows.extend(indices)
        data.clear()
        indices.clear()
        return 0.0


class _Forwarded(queue.Queue):
    """The live workers' queue, emptied as fast as it is filled."""

    count = 0

    def put(self, item, block=True, timeout=None):
        self.count += 1


class _Monitor:
    """InferenceMonitorDataProc's loop on a thread, fed as the pose process feeds it."""

    def __init__(self, monkeypatch, tmp_path, make_worker=_Worker):
        self.tmp_path, self.files, self.workers = tmp_path, _Files(), []
        monkeypatch.setattr(pose_result_process, "write_h5_batch", self.files.write)
        monkeypatch.setattr(pose_result_process, "latency_recording_enabled", lambda: False)
        self.project = _Project(tmp_path, 1)
        self.data, self.messages = queue.Queue(), queue.Queue()
        self.proc = InferenceMonitorDataProc(
            project=self.project, camera_names=CAMERAS, pose_data_queue=self.data,
            cmd_queue=queue.Queue(), cmd_ack_event=threading.Event(), msg_queue=self.messages,
            frames_per_cam=1, monitored_parts_offsets=[], watchdog_perf_c=SimpleNamespace(value=0.0))
        self.proc._pose_algo = SimpleNamespace(pose_result_columns=None, part_count=1)
        self.proc._live_input_q = self.forwarded = _Forwarded()

        def new_worker(pose_algo, generation):
            worker = make_worker(pose_algo, generation)
            self.workers.append(worker)
            return worker

        self.proc._make_new_worker = new_worker
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.proc._monitor_data_queue(self.project)
        except BaseException as error:
            self.error = error

    def feed(self, frame_indices):
        for frame_idx in frame_indices:
            pose = [numpy.zeros((1, 3)) for _ in CAMERAS]
            self.data.put((pose, InferenceMode.Live, numpy.full((2, 1), frame_idx)))
            # One at a time, as a camera gives them: a backlog has poses skipped.
            _until(lambda: self.error is not None or self.data.empty())
        # One more pass, so the last item taken has been handled.
        stamp = self.proc._watchdog_perf_c.value
        _until(lambda: self.error is not None or self.proc._watchdog_perf_c.value != stamp)
        assert self.error is None, f"the monitor loop died: {self.error!r}"

    def preview(self, count=10):
        self.feed([FrameIndexCategory.ONLINE_NO_RECORDING] * count)

    def end_recording(self):
        self.feed([FrameIndexCategory.EOF_RECORDING])

    def sent(self, kind):
        return [args for message, (args, _kwargs) in list(self.messages.queue) if message is kind]

    def stop(self):
        self.proc._is_running = False
        self.thread.join(5)


@pytest.fixture
def make_monitor(monkeypatch, tmp_path):
    monitors = []

    def make(**options):
        monitors.append(_Monitor(monkeypatch, tmp_path, **options))
        return monitors[-1]

    yield make
    for monitor in monitors:
        monitor.stop()


def _fail_start(monitor):
    monitor.files.fails = lambda mode: mode == "w"
    monitor.feed(range(20))


def _fail_middle(monitor):
    monitor.proc._recording_live_batch = 5
    monitor.feed(range(3))
    monitor.files.fails = lambda mode: True
    monitor.feed(range(3, 20))


def _fail_end(monitor):
    monitor.feed(range(20))
    monitor.files.fails = lambda mode: True


@pytest.mark.parametrize("fail", [_fail_start, _fail_middle, _fail_end])
def test_a_failed_pose_write_is_reported_once_and_live_pose_continues(make_monitor, fail):
    monitor = make_monitor()
    monitor.preview()
    before = monitor.forwarded.count
    fail(monitor)
    monitor.end_recording()

    assert monitor.forwarded.count - before == 20, "poses stopped reaching the live workers"
    ((project, error),) = monitor.sent(Msg.LIVE_POSE_FILES_FAILED)
    assert project is monitor.project and "No space left on device" in error
    # Told first, then closed: the finalization waiting on the close already knows.
    kinds = [message for message, _ in list(monitor.messages.queue)]
    assert kinds.index(Msg.LIVE_POSE_FILES_FAILED) < kinds.index(Msg.LIVE_RECORDING_CLOSED)
    assert monitor.proc.stop_recorded.is_set()

    # The next recording writes its own files again.
    monitor.files.fails = lambda mode: False
    monitor.proc._project = second = _Project(monitor.tmp_path, 2)
    monitor.preview()
    monitor.feed(range(12))
    monitor.end_recording()
    assert monitor.sent(Msg.LIVE_RECORDING_CLOSED)[-1] == (second,)
    assert len(monitor.sent(Msg.LIVE_POSE_FILES_FAILED)) == 1
    for camera in CAMERAS:
        assert monitor.files.rows[second.get_intersession_pose_path(camera, "_live")] == list(range(12))


def test_a_frame_index_file_that_fails_is_a_failed_pose_write_too(make_monitor):
    monitor = make_monitor()
    monitor.preview()
    monitor.project.get_video_path = mock.Mock(side_effect=PermissionError("read-only folder"))
    monitor.feed(range(5))
    monitor.end_recording()

    ((_project, error),) = monitor.sent(Msg.LIVE_POSE_FILES_FAILED)
    assert "read-only folder" in error
    assert monitor.sent(Msg.LIVE_RECORDING_CLOSED) == [(monitor.project,)]


def test_a_pose_reaches_the_live_workers_before_it_is_written(make_monitor):
    monitor = make_monitor()
    monitor.preview()
    before = monitor.forwarded.count
    forwarded_at_write = []
    monitor.proc._recording_live_batch = 1
    monitor.files.fails = lambda mode: forwarded_at_write.append(
        monitor.forwarded.count - before)
    monitor.feed([0])

    # Two files created, then two one-pose batches, all after the pose went on.
    assert forwarded_at_write == [1, 1, 1, 1]


def test_the_replay_of_a_session_whose_pose_files_failed_is_refused(make_monitor):
    """Its frame index files name frames whose poses were never written, so merging them
    with the replay would put poses on the wrong frames."""
    monitor = make_monitor()
    monitor.preview()
    _fail_middle(monitor)
    monitor.end_recording()
    monitor.proc._feed_intersession_project = monitor.project
    with mock.patch.object(monitor.proc, "_intersession_offline_process2") as merge:
        monitor.proc._intersession_offline_process(
            monitor.project, 0.0, monitor.proc._pose_algo, [0, 1], [[], []], [], [0, 0], [(), ()], [])

    merge.assert_not_called()
    (finished,) = [item for item in list(monitor.messages.queue)
                   if item[0] is Msg.INTERSESSION_SEGMENTATION_FINISHED]
    (project, success), kwargs = finished[1]
    assert project is monitor.project and success is False
    assert "No space left on device" in kwargs["error"]


def _app(session_id="s1"):
    app = SimpleNamespace(
        errors=[], results=[],
        _recording_session=SimpleNamespace(session_id=session_id),
        _session_data_recorder=SimpleNamespace(
            set_source_result=lambda *args, **kwargs: app.results.append((args, kwargs))))
    app.on_error = lambda title, message: app.errors.append((title, message))
    return app


def _inference(app=None):
    model = InferenceModel.__new__(InferenceModel)
    model._status = InferenceStatus.live
    model._pair_offsets_2_handler, model._parts_offsets = {}, {}
    model._frames_per_camera = 1
    model._on_property_changed = lambda name, value, old: (
        app is not None and AppModel._on_inference_property_changed(app, name, value, old))
    model.pose_response_ready = lambda response: None
    return model


def test_failed_pose_files_fail_the_sessions_pose_source_and_alert_the_operator():
    app = _app()
    _inference(app)._handle_monitor_data_proc_msg(
        Msg.LIVE_POSE_FILES_FAILED, ((SimpleNamespace(short_id="s1"), "OSError: [Errno 28] disk full"), {}))

    ((title, message),) = app.errors
    # The alert shows the cause without Python's own words for it.
    assert "disk full" in operator_text(message)
    assert "OSError" in message and "OSError" not in operator_text(message)
    assert app.results == [(("pose",), {"failure": message})]
    assert ERROR_RULES[title].severity is AlertSeverity.CRITICAL


def test_failed_pose_files_of_another_session_are_not_charged_to_this_one():
    app = _app(session_id="s2")
    _inference(app)._handle_monitor_data_proc_msg(
        Msg.LIVE_POSE_FILES_FAILED, ((SimpleNamespace(short_id="s1"), "disk full"), {}))

    assert app.results == [] and len(app.errors) == 1


# ---- live result workers


class _LoggedErrors(logging.Handler):
    def __init__(self):
        super().__init__(logging.ERROR)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _run_worker(process, count):
    """The real worker loop over `count` poses. Returns its messages and error records."""
    inputs, outputs = queue.Queue(), queue.Queue()
    worker = LivePoseResultProcessWorker(
        pose_algo=SimpleNamespace(process=process), monitored_parts_offsets=[], input_q=inputs,
        output_q=outputs, camera_names=CAMERAS, generation=1,
        log_config={"version": 1, "disable_existing_loggers": False})
    for sequence in range(count):
        inputs.put(([], sequence, ((sequence,), (sequence,)), ()))
    handler = _LoggedErrors()
    logger = logging.getLogger("reachaq.inference.pose_result_live_process")
    logger.addHandler(handler)
    thread = threading.Thread(target=worker.run, daemon=True)
    try:
        with mock.patch.object(signal, "signal"):
            thread.start()
            _until(lambda: inputs.empty() or not thread.is_alive())
            alive = thread.is_alive()
            worker._stop_requested.set()
            thread.join(5)
    finally:
        logger.removeHandler(handler)
    assert alive, "the worker died"
    return list(outputs.queue), handler.records


def _result(sequence):
    return PoseResponse(sequence=sequence)


def test_a_pose_that_raises_costs_its_own_result_only():
    def process(_pose, *, sequence, **_):
        if sequence in (3, 4):
            raise KeyError("camera_pos")
        return _result(sequence)

    messages, _records = _run_worker(process, 10)

    assert [args[0].sequence for kind, (args, _) in messages
            if kind is Msg.POSE_RESULT_READY] == [0, 1, 2, 5, 6, 7, 8, 9]
    assert not [kind for kind, _ in messages if kind is Msg.LIVE_POSE_RESULTS_FAILED]


def test_poses_that_keep_raising_are_reported_without_flooding_the_log():
    messages, records = _run_worker(mock.Mock(side_effect=KeyError("camera_pos")), 200)

    ((kind, (args, _)),) = messages
    assert kind is Msg.LIVE_POSE_RESULTS_FAILED
    assert "KeyError" in args[0] and "camera_pos" in args[0]
    assert len(records) == 1 and records[0].exc_info


def test_a_worker_that_dies_while_starting_is_replaced(make_monitor):
    made = []

    def worker(pose_algo, generation):
        made.append(_Worker(pose_algo, generation, ready=len(made) >= 2, alive=len(made) >= 2))
        return made[-1]

    monitor = make_monitor(make_worker=worker)
    monitor.preview(30)

    assert len(made) == 6  # the four, and one for each that died
    assert len(monitor.proc._live_pose_workers) == 4
    assert monitor.sent(Msg.LIVE_POSE_RESULTS_FAILED) == []


@pytest.mark.parametrize("ready", [False, True], ids=["while starting", "once ready"])
def test_workers_that_always_die_are_given_up_on_and_reported(make_monitor, ready):
    monitor = make_monitor(make_worker=lambda algo, generation: _Worker(
        algo, generation, ready=ready, alive=False))
    monitor.preview(200)

    assert len(monitor.workers) <= 4 + 8, "workers are respawned for ever"
    ((error,),) = monitor.sent(Msg.LIVE_POSE_RESULTS_FAILED)
    assert "worker" in error

    # A new pose configuration starts again with workers of its own.
    made = len(monitor.workers)
    monitor.proc._pose_algo = SimpleNamespace(pose_result_columns=None, part_count=1)
    monitor.preview(5)
    assert len(monitor.workers) > made


def test_a_worker_that_cannot_be_started_does_not_end_the_monitor(make_monitor):
    monitor = make_monitor(make_worker=mock.Mock(side_effect=OSError(24, "Too many open files")))
    monitor.preview(50)

    assert len(monitor.sent(Msg.LIVE_POSE_RESULTS_FAILED)) == 1


def _performance(model, *, poses=True):
    """One 15 s report of the pose process, through the real message loop."""
    stats = (150.0, 2000, 5.0, 6.0, 7.0, 8.0) if poses else (0.0, 2000, *[float("nan")] * 4)
    model._notif_msg_queue = queue.Queue()
    model._notif_msg_queue.put((InferenceStatusMessageKind.Performance, stats))
    model._notif_msg_queue.put(None)
    model._msg_thread_exit = threading.Event()
    model._monitor_msg_queue()


def test_poses_without_results_are_reported_once_until_results_return():
    app = _app()
    app._session_telemetry = mock.Mock()
    model = _inference(app)

    def result(sequence):
        return Msg.POSE_RESULT_READY, ((mock.Mock(sequence=sequence),), {})

    model._handle_monitor_data_proc_msg(*result(0))
    _performance(model)
    _performance(model)
    assert app.errors == [], "one window without a result is a worker being replaced"
    for _ in range(3):
        _performance(model)
    ((title, message),) = app.errors
    assert ERROR_RULES[title].severity is AlertSeverity.ERROR
    # The workers' own report of the same failure adds no second alert.
    model._handle_monitor_data_proc_msg(Msg.LIVE_POSE_RESULTS_FAILED, (("KeyError",), {}))
    assert len(app.errors) == 1

    model._handle_monitor_data_proc_msg(*result(1))
    model._handle_monitor_data_proc_msg(Msg.LIVE_POSE_RESULTS_FAILED, (("KeyError: 'camera_pos'",), {}))
    assert len(app.errors) == 2
    text = operator_text(app.errors[1][1])
    assert "camera_pos" in text and "KeyError" not in text


@pytest.mark.parametrize("case", ["no poses", "replay"])
def test_no_result_is_expected_without_live_poses(case):
    app = _app()
    app._session_telemetry = mock.Mock()
    model = _inference(app)
    if case == "replay":
        model._status = InferenceStatus.intersession
    for _ in range(5):
        _performance(model, poses=case != "no poses")

    assert app.errors == []
