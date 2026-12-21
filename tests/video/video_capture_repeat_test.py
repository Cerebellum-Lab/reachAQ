import argparse
import ctypes
import logging
import tempfile
import time
from multiprocessing import Array, Queue, Value

import pytest

from reachaq.video import (
    VideoCapture,
    CaptureCommandKind,
    CaptureCameraAttrs,
    CaptureAttrs,
    VideoRecordMode,
    VideoRecordProperties,
)
from reachaq.core.capture import CaptureProcessStatus
from reachaq.core import FixedArrayQueue, ProjectInfo, clear_queue
from reachaq.core.multiproc import get_mp_ctx

logging.basicConfig(level=logging.INFO)
logging.getLogger('reachaq').setLevel(logging.DEBUG)
logger = logging.getLogger(__name__)


@pytest.fixture
def camera_url():
    return "random://0"


@pytest.fixture
def iterations():
    return 1


@pytest.fixture
def capture_duration():
    return 2


def wait_for_status(status: Value, expected: CaptureProcessStatus, timeout: int):
    start_ns = time.perf_counter_ns()
    elapsed = 0

    while status.value != expected and elapsed < timeout:
        time.sleep(0.05)
        elapsed = (time.perf_counter_ns() - start_ns) / 1e9

    return elapsed <= timeout


@pytest.mark.functional
def test_video_capture_process(camera_url: str, iterations: int, capture_duration: int,
                               project_info: ProjectInfo):
    cmd_queue = Queue()
    # The capture loop writes frames with FixedArrayQueue.put(frame, frame_id), as the app's
    # shared-memory queue expects. A multiprocessing.Queue pickles every frame into a pipe, and
    # the child then cannot exit until the parent has read them all.
    image_queue = FixedArrayQueue(3, (200, 300), name="repeat_img_q", mp_ctx=get_mp_ctx())
    status = Value("i", CaptureProcessStatus.UNKNOWN)
    frame = Value("i", 0)
    errors = Array(ctypes.c_char, bytes(512))

    count = 0

    while count < iterations:
        logger.info(f"video capture process test iteration {count + 1} of {iterations}")

        camera = CaptureCameraAttrs(name="test", url=camera_url)

        attrs = CaptureAttrs(command_queue=cmd_queue, status=status, image_queue=image_queue, camera=camera,
                             frame=frame, errors=errors)

        # The record thread ends at once without a valid project, and the
        # capture process fails as soon as it sees that thread dead. The app
        # always passes the session's project; pass one here too.
        record = VideoRecordProperties(project_info=project_info, record_mode=VideoRecordMode.NONE)
        process = VideoCapture(attrs, record_properties=record, project_info=project_info)

        assert status.value == CaptureProcessStatus.INITIALIZED

        process.start()

        assert wait_for_status(status, CaptureProcessStatus.RUNNING, timeout=4), errors.value

        cmd_queue.put((CaptureCommandKind.ENABLE_CAPTURE, None))

        time.sleep(capture_duration)

        cmd_queue.put((CaptureCommandKind.DISABLE_CAPTURE, None))

        time.sleep(0.25)

        assert frame.value > 0, "no frames captured"

        cmd_queue.put((CaptureCommandKind.TERMINATE, None))

        assert wait_for_status(status, CaptureProcessStatus.TERMINATED, timeout=4), errors.value

        clear_queue(image_queue)

        time.sleep(0.25)

        while process.is_alive():
            logger.warning("still alive...")
            time.sleep(0.5)

        logger.info("process fully terminated")

        count += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("cameraurl", help="the camera to use")
    parser.add_argument("-i", "--iterations", help="the number of process iterations (default 10)", type=int,
                        default=2)
    parser.add_argument("-d", "--duration", help="the capture duration in seconds for each iteration (default 2)",
                        type=int, default=2)

    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as root:
        test_video_capture_process(args.cameraurl, args.iterations, args.duration, ProjectInfo(root=root))
