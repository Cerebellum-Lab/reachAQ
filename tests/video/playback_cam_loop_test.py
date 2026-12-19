"""Playback loops at the end of the file whatever OpenCV estimated (B12-11)."""

import numpy

from reachaq.video.camera.camera_base import CameraBase
from reachaq.video.camera.playback_cam import PlaybackCam


class _Capture:
    """Two frames, then the end of the file; rewinding starts it again."""

    def __init__(self):
        self.position = 0
        self.rewinds = 0

    def read(self):
        if self.position >= 2:
            return False, None
        self.position += 1
        return True, numpy.full((2, 2, 3), self.position, numpy.uint8)

    def set(self, _prop, value):
        self.position = int(value)
        self.rewinds += 1


def test_playback_loops_when_the_estimated_frame_count_was_wrong():
    cam = PlaybackCam("clip.mp4")
    cam._video_capture = capture = _Capture()
    cam._video_frame_count = 5  # OpenCV's estimate; the file holds 2
    cam._fps = 1e6  # no pacing wait

    seen = [int(cam.capture()[0][0, 0]) for _ in range(3)]

    assert seen == [1, 2, 1] and capture.rewinds == 1


def test_the_fps_estimate_of_a_zero_span_is_zero_not_a_division_error():
    cam = CameraBase("cam")
    cam._frame_count = 2
    cam._capture_start = cam._last_when = 1_000

    assert cam._calculate_fps() == 0
