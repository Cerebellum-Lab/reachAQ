"""The pose overlay must belong to the frame it is drawn over.

Poses and images reach the camera panel independently: poses from inference at
up to the capture rate, images on a queue rate limited to the display rate.
Drawing whichever of each was newest meant the dots could sit on a frame up to
a display tick away - 66 ms, ten frames at 150 fps - with nothing correlating
them, in demo mode and in real acquisition alike.

Both now carry a camera frame id. These cover the matching rule, the fallback
when an id is missing, and the queue that carries the id across the process
boundary. The closed loop is untouched: it consumes pose_response_ready
directly and never goes through this widget.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy
import pytest
from PySide6.QtWidgets import QApplication

from reachaq.core.fixed_array_queue import BufferResult, FixedArrayQueue
from reachaq.pyside.capture.QtCaptureView import (
    POSE_FRAME_TOLERANCE,
    POSE_HISTORY,
    ImageData,
    QCaptureView,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    return app or QApplication([])


@pytest.fixture
def view(qapp):
    widget = QCaptureView()
    widget._display_dots_detection = True
    return _points_recorder(widget)


def _image(frame_id):
    return ImageData(numpy.zeros((4, 4), dtype=numpy.uint8), 4, 4, frame_id)


def _points_recorder(view):
    """Capture what the widget pushes to its image."""
    captured = {}

    def set_points(points):
        captured["points"] = points

    view._image.set_points = set_points
    view._image_points = lambda: captured.get("points")
    return view


# --- the matching rule -------------------------------------------------------


def test_an_overlay_for_the_displayed_frame_is_drawn(view):
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 100)
    view.update_pose()
    assert view._are_points_dirty is False, "the overlay was not drawn"


def test_the_default_tolerance_is_twenty_milliseconds_at_150_fps():
    """The bound the overlay is held to: below what the eye reads as lag.

    Acquisition runs ahead of inference by design, so the two are rarely on the
    same frame; what matters is that the gap stays small enough not to show.
    """
    assert POSE_FRAME_TOLERANCE / 150.0 <= 0.020 + 1e-9
    assert POSE_FRAME_TOLERANCE > 0, (
        "an exact match would drop most overlays; the display sees about one "
        "frame in ten")


def test_an_overlay_within_tolerance_is_drawn(view):
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 100 + POSE_FRAME_TOLERANCE)
    view.update_pose()
    assert view._are_points_dirty is False


def test_an_overlay_just_past_tolerance_is_held(view):
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 100 + POSE_FRAME_TOLERANCE + 1)
    view.update_pose()
    assert view._are_points_dirty is True


def test_an_overlay_from_a_distant_frame_is_held_back(view):
    """This is the misalignment the change exists to prevent."""
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 130)
    view.update_pose()
    assert view._are_points_dirty is True, (
        "a pose 30 frames from the displayed one was drawn over it")


def test_a_held_overlay_is_drawn_once_its_frame_arrives(view):
    """Held back, not discarded: the frame it belongs to may still be coming."""
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 130)
    view.update_pose()
    assert view._are_points_dirty is True

    view.refresh_image(_image(130), 15.0)
    view.update_pose()
    assert view._are_points_dirty is False


def test_tolerance_of_zero_demands_an_exact_frame(view):
    view.set_pose_frame_tolerance(0)
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 101)
    view.update_pose()
    assert view._are_points_dirty is True


# --- falling back ------------------------------------------------------------


def test_an_unstamped_frame_falls_back_to_drawing(view):
    """A source with no frame id must not lose its overlay entirely."""
    view.refresh_image(_image(-1), 15.0)
    view.refresh_pose({"a": object()}, 100)
    view.update_pose()
    assert view._are_points_dirty is False


def test_an_unstamped_pose_falls_back_to_drawing(view):
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, -1)
    view.update_pose()
    assert view._are_points_dirty is False


def test_dots_disabled_clears_rather_than_holds(view):
    view._display_dots_detection = False
    view.refresh_image(_image(100), 15.0)
    view.refresh_pose({"a": object()}, 999)
    view.update_pose()  # must not raise


# --- the id crossing the process boundary ------------------------------------


def test_the_display_queue_carries_the_frame_id():
    queue = FixedArrayQueue(2, (4, 4), name="test")
    frame = numpy.full((4, 4), 7, dtype=numpy.uint8)
    assert queue.put(frame, 1234) == BufferResult.Ok
    data, frame_id = queue.get(timeout=0.1, with_frame_id=True)
    assert frame_id == 1234
    assert int(data[0, 0]) == 7


def test_an_unstamped_put_reads_back_as_unknown():
    queue = FixedArrayQueue(2, (4, 4), name="test")
    queue.put(numpy.zeros((4, 4), dtype=numpy.uint8))
    _data, frame_id = queue.get(timeout=0.1, with_frame_id=True)
    assert frame_id == -1


def test_existing_callers_still_get_a_bare_frame():
    """The id is opt-in; nothing that ignores it needs to change."""
    queue = FixedArrayQueue(2, (4, 4), name="test")
    queue.put(numpy.full((4, 4), 3, dtype=numpy.uint8), 99)
    data = queue.get(timeout=0.1)
    assert isinstance(data, numpy.ndarray)
    assert int(data[0, 0]) == 3


def test_ids_stay_with_their_own_buffer_slot():
    """Depth > 1, so a stale id must not leak onto the next frame."""
    queue = FixedArrayQueue(3, (4, 4), name="test")
    for value, frame_id in ((1, 10), (2, 20), (3, 30)):
        queue.put(numpy.full((4, 4), value, dtype=numpy.uint8), frame_id)
    for value, frame_id in ((1, 10), (2, 20), (3, 30)):
        data, got = queue.get(timeout=0.1, with_frame_id=True)
        assert (int(data[0, 0]), got) == (value, frame_id)


# --- picking the right pose, not the newest --------------------------------


def test_the_pose_matching_the_frame_is_chosen_over_the_newest(view):
    """Inference produces a pose per frame; the display shows one in ten.

    Taking whichever arrived last left the overlay a median of four frames off
    and outside tolerance half the time, when the matching pose was already in
    hand.
    """
    match = {"which": "match"}
    for frame_id, points in ((100, match), (101, {"which": "newer"}),
                             (102, {"which": "newest"})):
        view.refresh_pose(points, frame_id)
    view.refresh_image(_image(100), 15.0)
    view.update_pose()
    assert view._image_points() is match


def test_the_nearest_pose_is_used_when_the_exact_frame_is_missing(view):
    """The display sees a subset, so an exact pose is not guaranteed."""
    near = {"which": "near"}
    view.refresh_pose({"which": "far"}, 90)
    view.refresh_pose(near, 101)
    view.refresh_image(_image(100), 15.0)
    view.update_pose()
    assert view._image_points() is near


def test_nothing_within_tolerance_holds_the_overlay(view):
    view.refresh_pose({"which": "stale"}, 50)
    view.refresh_image(_image(100), 15.0)
    view.update_pose()
    assert view._are_points_dirty is True


def test_the_history_is_bounded(view):
    for frame_id in range(POSE_HISTORY * 2):
        view.refresh_pose({"f": frame_id}, frame_id)
    assert len(view._recent_points) == POSE_HISTORY


def test_the_history_keeps_the_newest(view):
    for frame_id in range(POSE_HISTORY * 2):
        view.refresh_pose({"f": frame_id}, frame_id)
    newest = POSE_HISTORY * 2 - 1
    assert newest in view._recent_points
    assert 0 not in view._recent_points


def test_a_frame_whose_width_is_not_a_multiple_of_four_is_not_sheared(view):
    # B12-10: the QImage was built without bytesPerLine, so Qt read 4-byte
    # padded rows from a 5-byte-wide buffer and each row slid along.
    frame = numpy.arange(15, dtype=numpy.uint8).reshape(3, 5) * 10
    view._image_width, view._image_height = 5, 3
    shown = {}
    view._image.set_data = lambda image, **kwargs: shown.__setitem__("image", image.copy())

    view.refresh_image(ImageData(frame, 5, 3, 1), 15.0)
    view.update_image()

    image = shown["image"]
    rows = [[image.pixelColor(x, y).red() for x in range(5)] for y in range(3)]
    assert rows == frame.tolist()
