"""One late camera at a Stop must not end live inference's hand-off for good.

At each Stop every live-inference camera meets the others at the queue's
barrier, pads, and puts the end-of-recording marker. A camera that arrived
after the barrier's timeout left it broken, and nothing reset it: every later
Stop in that System Mode run raised BrokenBarrierError at once, no marker was
sent, and live inference never learned that a recording had ended (audit
B6-01). The writers here do what perform_stop_recording does, on threads, with
a short timeout; a reader drains the queue as the pose process does.
"""

import logging
import threading
import time

import numpy
import pytest

from reachaq.core.fixed_array_multiqueue import FixedArrayMultiQueue
from reachaq.core.frame_index import FrameIndexCategory

_TIMEOUT = 0.5
_FRAME = numpy.zeros((4, 4), numpy.uint8)


class _Rig:
    def __init__(self):
        self.queue = FixedArrayMultiQueue(2, 2, 1, (4, 4), name="hand-off-test")
        self.ends_seen = 0
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        out = numpy.zeros((2, 4, 4, 3), numpy.uint8)
        indices = numpy.zeros((2, 1), numpy.int64)
        ids = numpy.zeros((2, 1), numpy.int64)
        while not self._stop.is_set():
            if self.queue.get_output(out, indices, timeout=0.05, cam_frame_ids=ids):
                if (indices[:, 0] == FrameIndexCategory.EOF_RECORDING).any():
                    self.ends_seen += 1

    def close(self):
        self._stop.set()
        self._reader.join(2)

    def _write(self, camera, first_id, late_by, results):
        for n in range(5):
            self.queue.put(_FRAME, camera, n, block=False, frame_id=first_id + n)
            time.sleep(0.01)
        time.sleep(late_by)
        started = time.perf_counter()
        try:
            self.queue.pad_to_batch_size(camera, _FRAME, 5, timeout=_TIMEOUT)
        except Exception as err:  # noqa: BLE001 - what the capture loop would catch
            results[camera] = (type(err).__name__, time.perf_counter() - started)
            return
        # As perform_stop_recording does: the marker goes in whether or not the
        # cameras met at the barrier.
        self.queue.put_frame_index_category(
            _FRAME, FrameIndexCategory.EOF_RECORDING, cam_idx=camera, timeout=_TIMEOUT)
        results[camera] = ("sent", time.perf_counter() - started)

    def stop_recording(self, number, camera_1_late_by=0.0):
        results = {}
        before = self.ends_seen
        writers = [threading.Thread(target=self._write,
                                    args=(camera, number * 100,
                                          camera_1_late_by if camera == 1 else 0.0, results))
                   for camera in (0, 1)]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(10)
        deadline = time.perf_counter() + 1.0
        while self.ends_seen == before and time.perf_counter() < deadline:
            time.sleep(0.02)
        return results, self.ends_seen > before


@pytest.fixture
def rig():
    made = _Rig()
    yield made
    made.close()


def test_recordings_after_a_late_camera_still_reach_live_inference(rig):
    assert rig.stop_recording(1)[1]

    rig.stop_recording(2, camera_1_late_by=1.0)

    for number in (3, 4):
        results, ended = rig.stop_recording(number)
        assert results == {0: ("sent", pytest.approx(0, abs=0.3)),
                           1: ("sent", pytest.approx(0, abs=0.3))}, number
        assert ended, f"live inference never saw recording {number} end"
    assert not rig.queue._barrier.broken


def test_the_late_recording_itself_still_ends(rig):
    results, ended = rig.stop_recording(1, camera_1_late_by=1.0)

    assert ended
    assert results[0][0] == "sent"
    assert results[1][0] == "sent"


def test_the_late_camera_does_not_wait_for_a_hand_off_the_others_gave_up(rig):
    """The others have already handed off; a second timeout here would stall its capture loop."""
    results, _ = rig.stop_recording(1, camera_1_late_by=1.0)

    assert results[1][1] < 0.3


def test_the_late_camera_is_reported(rig, caplog):
    with caplog.at_level(logging.WARNING, logger="reachaq.core.fixed_array_multiqueue"):
        rig.stop_recording(1, camera_1_late_by=1.0)

    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert any("camera 1" in message and "late" in message for message in errors), errors
