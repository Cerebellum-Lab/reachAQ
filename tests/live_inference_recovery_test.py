"""Refresh Hardware while System Mode runs, when live inference or a reach camera failed.

Two ways it used to bring them back wrong:

  * Live inference got the queue its own stop had closed for good. The cameras then never
    sent the end of a recording, so no live pose file was closed, and later sessions' poses
    went into the first session's files. The new reader also started at slot 0, whatever
    slot the cameras were on.
  * One failed secondary camera was restarted alone. Its frame ids start again at 0 while
    the primary's run on, and everything downstream pairs the cameras by that id.

The synchronized cameras and live inference now restart together, on a new queue. The
cameras here are fakes; the queue, its reader and the retry are the real ones.
"""

import copy
import threading
from types import SimpleNamespace
from unittest import mock

import numpy
import pytest

from reachaq.app.model.app_model import WatchdogItems
from reachaq.app.model.app_model_status import SessionRecordingStatus
from reachaq.app.model.subsystem_status import SubsystemId, SubsystemState
from reachaq.core import CameraId, FixedArrayMultiQueue, SystemStatusMessageKind
from reachaq.core.capture import CaptureProcessStatus
from reachaq.core.frame_index import FrameIndexCategory
from reachaq.inference.pose_process import take_newest_live_batch

SHAPE = (8, 8)
NAMES = ("camera1", "camera2", "camera4")


def _child_copy(queue):
    """What a spawned process holds: the shared arrays, and its own positions from the start."""
    child = copy.copy(queue)
    for name in ("_buffer_index", "_batch_index", "_read_index", "_read_sem_acquired"):
        setattr(child, name, list(getattr(queue, name)))
    return child


class _Camera:
    """A reach camera whose frame ids count from 0 at each of its own starts."""

    configured_is_primary = property(lambda self: self.is_primary)

    def __init__(self, name, index, events, camera_id=CameraId.Left, stim=None):
        self.name, self.camera_index, self.camera_id = name, index, camera_id
        self.is_primary = index == 0
        self.is_enabled = self.is_recording_enabled = True
        self.shape = SHAPE
        self.last_error = ""
        self.last_captured_frame_index = 0
        self.watchdog_capture_perf_c = float("nan")
        self._stim_detection_configuration = stim
        self._events = events
        self.video_status = CaptureProcessStatus.UNKNOWN
        self.queue = self.writer = self.slot = None
        self.frame_id = -1
        self.refuses_to_start = False

    def on_prepare_capture(self, queue, *, inference_index=None):
        self._events.append(f"prepare {self.name}")
        if self.refuses_to_start:
            self.last_error = "not on the bus"
            return False
        self.queue, self.slot = queue, inference_index
        self.writer = None if queue is None else _child_copy(queue)
        self.frame_id = -1
        self.video_status = CaptureProcessStatus.RUNNING
        return True

    def wait_for_capture_status(self, statuses, timeout):
        return self.video_status in statuses

    def on_capture_start(self):
        self._events.append(f"arm {self.name}")

    def wait_for_first_frame(self, *, timeout):
        return True

    def on_capture_stop(self):
        self._events.append(f"stop {self.name}")
        self.video_status = CaptureProcessStatus.TERMINATED

    def put_frame(self, frame_idx=FrameIndexCategory.ONLINE_NO_RECORDING):
        self.frame_id += 1
        if self.writer is not None:
            self.writer.put(numpy.full(SHAPE, self.frame_id % 250, "uint8"), self.slot, frame_idx,
                            block=False, frame_id=self.frame_id)

    def end_recording(self):
        empty = numpy.zeros(SHAPE, "uint8")
        self.writer.pad_to_batch_size(self.slot, empty, 0, timeout=5)
        self.writer.put_frame_index_category(
            empty, FrameIndexCategory.EOF_RECORDING, cam_idx=self.slot, timeout=5)


class _Inference:
    """InferenceModel's side of the queue: stop() closes it, start() reads it from a new process."""

    is_enabled = True
    watchdog_monitor_data_proc_perf_c = float("nan")

    def __init__(self, events):
        self._events = events
        self.queue = self.reader = None
        self.can_start = True

    def can_start_live_inference(self):
        return self.can_start

    def start(self, queue, *, camera_names):
        if not self.can_start:
            return False
        self._events.append("start inference")
        self.queue, self.reader = queue, _child_copy(queue)
        self.camera_names = camera_names
        return True

    def stop(self):
        if self.queue is not None:
            self._events.append("stop inference")
            self.queue.close_consumer()
            self.queue = self.reader = None

    def take(self):
        """The newest batch as (frame ids, frame indices), or None."""
        count = self.reader.camera_count
        indices = numpy.zeros((count, 1), "int64")
        ids = numpy.zeros((count, 1), "int64")
        if not take_newest_live_batch(
                self.reader, numpy.zeros((count, *SHAPE, 3)), indices, numpy.zeros((count, 1)),
                drain=True, cam_frame_ids=ids):
            return None
        return ids[:, 0].tolist(), indices[:, 0].tolist()


class _Rig:
    def __init__(self, app_model, cameras):
        self.app, self.cameras, self.events = app_model, cameras, []
        for camera in cameras:
            camera._events = self.events
        self.synchronized = [c for c in cameras if c._stim_detection_configuration is None]
        self.inference = _Inference(self.events)
        self.watchdogs = {}

    def status(self, subsystem_id):
        return self.app.subsystem_statuses[getattr(subsystem_id, "value", subsystem_id)]

    def set_status(self, subsystem_id, state):
        self.app._set_subsystem_status(
            subsystem_id, state, error="test" if state is SubsystemState.FAILED else "")

    def run(self):
        """System Mode as a good start leaves it."""
        queue = FixedArrayMultiQueue(2, len(self.synchronized), 1, SHAPE, name="inference_q")
        self.app._inference_queue = queue
        self.app._inference_cameras = tuple(self.synchronized)
        for camera in self.cameras:
            slot = self.synchronized.index(camera) if camera in self.synchronized else None
            camera.on_prepare_capture(None if slot is None else queue, inference_index=slot)
            self.set_status(SubsystemId.camera(camera.name), SubsystemState.READY)
        self.set_status(SubsystemId.REACH_SYNCHRONIZATION, SubsystemState.READY)
        self.inference.start(queue, camera_names=NAMES[:len(self.synchronized)])
        self.set_status(SubsystemId.LIVE_INFERENCE, SubsystemState.READY)
        self.app._register_ready_camera_watchdogs()
        self.events.clear()

    def frames(self, count, **kwargs):
        for _ in range(count):
            for camera in self.synchronized:
                camera.put_frame(**kwargs)

    def fail_inference(self):
        """As _on_inference_property_changed leaves it once the pose process has exited."""
        self.inference.stop()
        self.set_status(SubsystemId.LIVE_INFERENCE, SubsystemState.FAILED)
        self.events.clear()

    def fail_camera(self, camera):
        """A camera's watchdog, which also takes live inference down."""
        self.app._handle_watchdog_timeout(f"camera.{camera.name}")
        self.events.clear()

    def assert_everything_restarted_together(self):
        names = [c.name for c in self.synchronized]
        last_stop = max(self.events.index(f"stop {name}") for name in names)
        first_prepare = min(self.events.index(f"prepare {name}") for name in names)
        assert last_stop < first_prepare, self.events
        # Every secondary is armed before the primary starts giving triggers.
        armed = [e for e in self.events if e.startswith("arm ") and e[4:] in names]
        assert armed[-1] == f"arm {names[0]}" and len(armed) == len(names), armed
        assert self.events[-1] == "start inference", self.events


@pytest.fixture
def make_rig(app_model):
    saved = {name: getattr(app_model, name)
             for name in ("_cameras", "_reach_cameras", "_inference", "_analysis")}
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("reachaq.app.model.app_model.time.sleep", lambda _s: None)

    def make(*, stim=False):
        cameras = [_Camera(name, index, []) for index, name in enumerate(NAMES)]
        if stim:
            cameras.append(_Camera("camera3", 3, [], camera_id=CameraId.Camera3, stim=object()))
        rig = _Rig(app_model, cameras)
        app_model._cameras = app_model._reach_cameras = tuple(cameras)
        app_model._inference = rig.inference
        app_model._analysis = SimpleNamespace(watchdog_monitor=SimpleNamespace(
            register_watchdog=rig.watchdogs.__setitem__,
            unregister_watchdog=lambda key: rig.watchdogs.pop(key, None)))
        app_model._acquisition.started = True
        for subsystem_id in (SubsystemId.CAN_PELLET, SubsystemId.NIDAQ_STREAM, SubsystemId.LASER,
                             SubsystemId.SESSION_LOGS):
            rig.set_status(subsystem_id, SubsystemState.READY)
        for name in ("_start_can_domain", "_start_nidaq_domain", "_start_laser_domain"):
            monkeypatch.setattr(app_model, name, mock.Mock(name=name))
        rig.run()
        return rig

    try:
        yield make
    finally:
        app_model._acquisition.started = False
        for name, value in saved.items():
            setattr(app_model, name, value)
        monkeypatch.undo()


def _assert_poses_pair_and_recordings_end(rig):
    """What a recording needs of the queue after a recovery, twice over."""
    for _session in range(2):
        for frame_idx in range(7):
            rig.frames(1, frame_idx=frame_idx)
            newest = rig.synchronized[0].frame_id
            assert rig.inference.take() == ([newest] * 3, [frame_idx] * 3)
        writers = [threading.Thread(target=camera.end_recording) for camera in rig.synchronized]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(10)
        assert rig.inference.take()[1] == [FrameIndexCategory.EOF_RECORDING] * 3, (
            "the end of the recording never reached live inference")


# 101 leaves the cameras on slot 1, where a new reader of the old queue never caught up.
@pytest.mark.parametrize("frames_before", [100, 101])
def test_live_inference_comes_back_on_a_queue_both_sides_start(make_rig, frames_before):
    rig = make_rig()
    for _ in range(frames_before):
        rig.frames(1)
        rig.inference.take()
    first_queue = rig.app._inference_queue
    rig.fail_inference()
    rig.frames(5)  # nothing reads: the rings fill

    rig.app.retry_failed_subsystems()

    assert rig.status(SubsystemId.LIVE_INFERENCE).state is SubsystemState.READY
    assert rig.inference.queue is not first_queue
    assert not rig.inference.queue.consumer_closed
    assert all(camera.queue is rig.inference.queue for camera in rig.synchronized)
    rig.assert_everything_restarted_together()
    _assert_poses_pair_and_recordings_end(rig)


def test_one_failed_secondary_restarts_every_synchronized_camera(make_rig):
    rig = make_rig()
    rig.frames(300)
    rig.fail_camera(rig.cameras[1])
    assert rig.status(SubsystemId.LIVE_INFERENCE).state is SubsystemState.BLOCKED

    rig.app.retry_failed_subsystems()

    rig.assert_everything_restarted_together()
    assert {camera.frame_id for camera in rig.synchronized} == {-1}, (
        "a camera kept counting while another started again at 0")
    for camera in rig.synchronized:
        assert rig.status(SubsystemId.camera(camera.name)).state is SubsystemState.READY
    _assert_poses_pair_and_recordings_end(rig)


def test_healthy_live_inference_is_restarted_with_the_cameras_without_an_alert(make_rig):
    """A secondary can fail with live inference still running on the queue the cameras
    are about to leave. It is moved to the new one, and that is not a failure."""
    rig = make_rig()
    rig.frames(7)
    rig.set_status(SubsystemId.camera(rig.cameras[1].name), SubsystemState.FAILED)
    rig.set_status(SubsystemId.REACH_SYNCHRONIZATION, SubsystemState.FAILED)
    states = []
    rig.app.property_changed += lambda name, value, _old: (
        states.append(value[SubsystemId.LIVE_INFERENCE.value].state)
        if name == rig.app.Props.SUBSYSTEM_STATUSES else None)
    errors = []
    rig.app.on_error = lambda title, message: errors.append((title, message))

    rig.app.retry_failed_subsystems()

    assert rig.events.index("stop inference") < rig.events.index("stop camera1")
    rig.assert_everything_restarted_together()
    assert SubsystemState.FAILED not in states
    assert errors == []
    _assert_poses_pair_and_recordings_end(rig)


def test_cameras_that_do_not_come_back_leave_live_inference_blocked(make_rig):
    rig = make_rig()
    rig.set_status(SubsystemId.camera(rig.cameras[1].name), SubsystemState.FAILED)
    rig.set_status(SubsystemId.REACH_SYNCHRONIZATION, SubsystemState.FAILED)
    rig.cameras[1].refuses_to_start = True

    rig.app.retry_failed_subsystems()

    assert "start inference" not in rig.events
    assert rig.status(SubsystemId.LIVE_INFERENCE).state is SubsystemState.BLOCKED
    assert rig.status(SubsystemId.REACH_SYNCHRONIZATION).state is SubsystemState.FAILED

    rig.cameras[1].refuses_to_start = False
    rig.events.clear()
    rig.app.retry_failed_subsystems()
    rig.assert_everything_restarted_together()
    assert rig.status(SubsystemId.LIVE_INFERENCE).state is SubsystemState.READY


def test_inference_that_cannot_start_does_not_interrupt_healthy_cameras(make_rig):
    rig = make_rig()
    rig.fail_inference()
    rig.inference.can_start = False

    rig.app.retry_failed_subsystems()

    assert rig.events == []
    assert rig.status(SubsystemId.LIVE_INFERENCE).state is SubsystemState.FAILED
    assert rig.status(SubsystemId.REACH_SYNCHRONIZATION).state is SubsystemState.READY


def test_a_restart_leaves_the_other_domains_and_the_stim_camera_alone(make_rig):
    rig = make_rig(stim=True)
    rig.fail_camera(rig.cameras[1])

    rig.app.retry_failed_subsystems()

    assert not [event for event in rig.events if event.endswith("camera3")]
    for name in ("_start_can_domain", "_start_nidaq_domain", "_start_laser_domain"):
        getattr(rig.app, name).assert_not_called()


def test_only_a_failed_stim_camera_without_live_inference_restarts_only_itself(make_rig):
    rig = make_rig(stim=True)
    rig.inference.is_enabled = False
    rig.fail_inference()
    rig.set_status(SubsystemId.LIVE_INFERENCE, SubsystemState.DISABLED)
    rig.fail_camera(rig.cameras[3])
    rig.set_status(SubsystemId.LIVE_INFERENCE, SubsystemState.DISABLED)

    rig.app.retry_failed_subsystems()

    assert {event.split()[1] for event in rig.events} == {"camera3"}
    assert rig.status(SubsystemId.REACH_SYNCHRONIZATION).state is SubsystemState.READY


def test_the_watchdogs_are_off_while_the_cameras_restart_and_back_after(make_rig):
    """A restart outlasts the 5 s camera watchdog: a healthy camera being restarted must
    not time out half-way, and every one of them is supervised again afterwards."""
    rig = make_rig()
    keys = {f"camera.{camera.name}" for camera in rig.synchronized}
    assert keys <= set(rig.watchdogs)
    supervised_at_stop = []
    primary_stop = rig.cameras[0].on_capture_stop
    rig.cameras[0].on_capture_stop = lambda: (
        supervised_at_stop.append(keys & set(rig.watchdogs)), primary_stop())
    rig.fail_inference()

    rig.app.retry_failed_subsystems()

    assert supervised_at_stop == [set()]
    assert keys | {WatchdogItems.POSE_DATA_MONITOR_PROC} <= set(rig.watchdogs)


def _merge(app_model, tmp_path, *, scheme, offset):
    """Finalize two cameras' timestamp files, the second's exposures `offset` s from the first's."""
    project = mock.Mock(short_id="s1", session=1)
    project.get_frame_timing_path.return_value = tmp_path / "frame_timing.csv"
    project.get_session_path.return_value = SimpleNamespace(location=str(tmp_path))
    project.get_video_path.side_effect = lambda name, **_: (
        tmp_path / f"{name}.mp4", tmp_path / f"{name}.txt", None)
    cameras = []
    for index, name in enumerate(NAMES[:2]):
        camera = _Camera(name, index, [])
        camera.camera_source = SimpleNamespace(url=f"{scheme}://{index}")
        camera.active_config = SimpleNamespace(params={"fps": 150})
        cameras.append(camera)
        (tmp_path / f"{name}.txt").write_text("".join(
            f"{1000 + frame / 150}, 150, {frame + 1}, {3000 + frame / 150 + index * offset}, {frame}\n"
            for frame in range(300)))
    with mock.patch.object(app_model, "_recording_session", SimpleNamespace(
            boundary=SimpleNamespace(session_id="s1", primary_frame_id=0))):
        return app_model._merge_camera_timestamp_files(project, tuple(cameras))


@pytest.mark.parametrize("scheme, complete", [
    ("spinnaker", False), ("sim", False), ("playback", True), ("random", True)])
def test_finalization_holds_triggered_cameras_to_one_exposure(app_model, tmp_path, scheme, complete):
    diagnostics = _merge(app_model, tmp_path, scheme=scheme, offset=2.0)

    assert diagnostics["synchronizationComplete"] is complete


def test_a_camera_exposing_at_other_times_is_named_and_fails_the_session(app_model, tmp_path):
    for camera in app_model.reach_cameras:
        camera.is_enabled = camera.is_recording_enabled = True
    cameras = app_model._get_recording_cams()
    good = {"frameIdGapCount": 0, "missingPrimaryFrameIds": [], "extraFrameIds": [],
            "exposureMismatch": False, "exposureOffsetSeconds": 0.0}
    diagnostics = {camera.name: dict(good) for camera in cameras}
    late = [camera for camera in cameras if camera in app_model.reach_cameras][1].name
    diagnostics[late].update(exposureMismatch=True, exposureOffsetSeconds=2.0)
    session = app_model._recording_session
    _, token = session.begin_record(app_model.project.short_id, {})
    session.transition(SessionRecordingStatus.STOPPING,
                       expected=(SessionRecordingStatus.ARMING,), token=token)
    recorder, errors, closures = mock.Mock(), [], {}
    with mock.patch.object(app_model, "_merge_camera_timestamp_files", return_value={
            "synchronizationComplete": False, "cameras": diagnostics}), \
            mock.patch.object(app_model, "_complete_stopped_recording"), \
            mock.patch.object(app_model, "_session_data_recorder", recorder), \
            mock.patch.object(app_model, "_abort_had_recording_started", False), \
            mock.patch.object(app_model, "on_error", lambda *args: errors.append(args)):
        for camera in cameras:
            app_model._handle_proc_msg(
                (SystemStatusMessageKind.CAMERA_RECORDING_CLOSED_FINISHED,
                 (camera.camera_index, 10, app_model.project, token.generation)),
                cams_closed_finished=closures)

    (message,) = [text for title, text in errors if title == "Camera synchronization incomplete"]
    assert f"{late} by 2000.0 ms" in message
    failed = [call.args[0] for call in recorder.set_source_result.call_args_list
              if call.kwargs.get("failure") == message]
    assert failed == [f"camera.{late}"]
