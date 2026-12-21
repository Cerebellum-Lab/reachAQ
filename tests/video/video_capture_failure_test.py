import time
from multiprocessing import Queue, Value, Array

from reachaq.core.capture import CaptureProcessStatus
from reachaq.video import CaptureAttrs, CaptureCameraAttrs, VideoCapture


def wait_for_status(status: Value, expected: CaptureProcessStatus, timeout: int):
    start_ns = time.perf_counter_ns()
    elapsed = 0

    while status.value != expected and elapsed < timeout:
        time.sleep(0.05)
        elapsed = (time.perf_counter_ns() - start_ns) / 1e9

    return elapsed <= timeout


def test_video_capture_invalid_camera(video_capture):

    assert video_capture._status.value == CaptureProcessStatus.INITIALIZED

    assert len(video_capture._errors.value.decode()) == 0

    video_capture.start()

    assert wait_for_status(video_capture._status, CaptureProcessStatus.FAILED, timeout=4)

    assert len(video_capture._errors.value.decode()) > 0


def test_video_capture_model_requires_a_real_first_frame(video_capture_model):
    video_capture_model._video_status.value = CaptureProcessStatus.RUNNING
    video_capture_model._video_frame_index.value = -1
    video_capture_model._errors.value = b"serial=24152513 TriggerSource=Line3"

    assert video_capture_model.wait_for_first_frame(timeout=0.001) is False
    assert "did not deliver a frame" in video_capture_model.last_error
    assert "first capture error: serial=24152513 TriggerSource=Line3" in video_capture_model.last_error

    video_capture_model._video_frame_index.value = 0
    assert video_capture_model.wait_for_first_frame(timeout=0.001) is True


def test_a_capture_that_failed_hands_its_error_text_to_the_waiting_caller(video_capture_model):
    # The app model waits for (RUNNING, FAILED) and then raises last_error; a
    # refused camera setting must reach the operator, not a generic message.
    refusal = "<left> camera did not accept its settings: Width requested 512 applied 308 (max 308)"
    video_capture_model._video_status.value = CaptureProcessStatus.FAILED
    video_capture_model._errors.value = refusal.encode()

    assert video_capture_model.wait_for_capture_status(
        (CaptureProcessStatus.RUNNING, CaptureProcessStatus.FAILED), timeout=0.5) is True
    assert refusal in video_capture_model.last_error


def test_a_running_capture_leaves_last_error_alone(video_capture_model):
    video_capture_model._video_status.value = CaptureProcessStatus.RUNNING
    video_capture_model._errors.value = b"left over from an earlier run"

    assert video_capture_model.wait_for_capture_status(
        (CaptureProcessStatus.RUNNING, CaptureProcessStatus.FAILED), timeout=0.5) is True
    assert not video_capture_model.last_error


class _WriteRecorder:
    """Stands in for a shared Value or Array; notes each write in a log its partner shares."""

    def __init__(self, label: str, log: list, size: int = 512):
        self._label = label
        self._log = log
        self._size = size
        self._value = None

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, new):
        self._value = new
        self._log.append(self._label)

    def __len__(self):
        return self._size


def test_a_capture_error_text_is_written_before_the_status_turns_failed():
    # The parent polls the status every millisecond and reads the error text the
    # moment it sees FAILED. Text written after FAILED can be missed, which shows
    # the generic "did not become ready" message instead of the camera's refusal.
    # Both live in shared memory in another process, so the order is the contract.
    writes = []
    status = _WriteRecorder("status", writes)
    errors = _WriteRecorder("errors", writes)
    capture = VideoCapture(CaptureAttrs(
        command_queue=Queue(), status=status, image_queue=None, frame=Value("q", 0),
        camera=CaptureCameraAttrs(name="test", url="spinnaker://000000"), errors=errors))
    writes.clear()  # the constructor's own INITIALIZED write is not under test

    capture._set_error("camera did not accept its settings")

    assert writes == ["errors", "status"]
    assert status.value == CaptureProcessStatus.FAILED
    assert errors.value == b"camera did not accept its settings"


def _unstarted_capture(status):
    return VideoCapture(CaptureAttrs(
        command_queue=Queue(), status=status, image_queue=None, frame=Value("q", 0),
        camera=CaptureCameraAttrs(name="test", url="spinnaker://000000"),
        errors=Array("c", bytes(512))))


def test_a_failed_capture_is_not_marked_running_by_a_later_loop_start():
    # The command thread can find the recorder dead and set FAILED before the
    # capture loop starts; the loop's start then wrote RUNNING over it.
    status = Value("i", CaptureProcessStatus.UNKNOWN)
    capture = _unstarted_capture(status)

    capture._set_error("video_record thread dead")
    capture._set_status(CaptureProcessStatus.RUNNING)
    capture._set_status(CaptureProcessStatus.RECORDING)

    assert status.value == CaptureProcessStatus.FAILED


def test_a_capture_that_failed_before_its_loop_started_ends_failed_not_terminated():
    # The whole sequence: FAILED, then the loop start's RUNNING, then the
    # shutdown, which wrote TERMINATED because it no longer saw FAILED. The
    # parent then took a failed camera for a clean stop.
    status = Value("i", CaptureProcessStatus.UNKNOWN)
    capture = _unstarted_capture(status)

    capture._set_error("video_record thread dead")
    capture._set_status(CaptureProcessStatus.RUNNING)
    capture._terminate_capture_loop(None)

    assert status.value == CaptureProcessStatus.FAILED
    assert capture._errors.value == b"video_record thread dead"


def test_a_new_capture_process_starts_initialized_on_a_status_its_predecessor_failed():
    # The app model reuses one status Value across camera restarts; failure is
    # sticky within one process, not across them.
    status = Value("i", CaptureProcessStatus.FAILED)

    _unstarted_capture(status)

    assert status.value == CaptureProcessStatus.INITIALIZED
