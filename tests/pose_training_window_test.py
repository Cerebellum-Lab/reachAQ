"""The pose training window, offscreen: labelling clicks land on the pixel the
operator clicked, Done stores the frame as labelled, and training cannot be
started while a session records."""

import multiprocessing.dummy
import os

import numpy
import pytest

pytest.importorskip("PySide6")
cv2 = pytest.importorskip("cv2")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from reachaq.inference.keypoint.dataset import FRAME_SIZE, LABELLED, PENDING, PoseDataset  # noqa: E402
from reachaq.app.model.pose_training_model import PoseTrainingModel  # noqa: E402
from reachaq.app.view.keypoint_label_view import KeypointLabelView  # noqa: E402
from reachaq.app.view.pose_training_window import PoseTrainingWindow  # noqa: E402

PARTS = ["Paw", "Pellet", "Nose"]


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


class _Inference:
    model_location = ""


class _FakeAppModel:
    """The parts of AppModel the window uses."""

    def __init__(self, tmp_path, ready=True):
        self.ready = ready
        self.inference = _Inference()
        self.output_location = str(tmp_path / "out")
        self.pose_training = PoseTrainingModel(
            str(tmp_path / "models"), is_ready=lambda: self.ready,
            context=multiprocessing.dummy, target=lambda *args: None)
        self.pose_training.datasets_root = str(tmp_path / "sets")
        self.deployed = []

        from reachaq.core import ObservableObject
        self._events = ObservableObject()
        self.property_changed = self._events.property_changed

    def deploy_pose_model(self, path):
        self.deployed.append(path)


def _dataset(tmp_path):
    data = PoseDataset.create(str(tmp_path / "sets"), "demo", PARTS)
    for i in range(2):
        data.add_image(numpy.full((FRAME_SIZE, FRAME_SIZE), 40 * (i + 1), "uint8"),
                       "s1", f"s1_left_{i:06d}")
    data.save()
    return data


def _click(view, x, y, button=Qt.MouseButton.LeftButton):
    point = view.mapFromScene(QPointF(x, y))
    QTest.mouseClick(view.viewport(), button, Qt.KeyboardModifier.NoModifier, point)


def test_a_click_places_the_selected_part_and_selects_the_next(qapp):
    view = KeypointLabelView()
    view.resize(600, 600)
    view.show()
    changed = []
    view.points_changed.connect(lambda points: changed.append(points.copy()))
    view.set_frame(numpy.zeros((FRAME_SIZE, FRAME_SIZE), "uint8"),
                   numpy.full((3, 2), numpy.nan, "float32"), PARTS, pending=False)
    view.selected_part = 1
    _click(view, 100.0, 60.0)
    assert changed, "no points_changed signal"
    numpy.testing.assert_allclose(changed[-1][1], [100.0, 60.0], atol=0.5)
    assert numpy.isnan(changed[-1][0]).all()
    assert view.selected_part == 2


def test_a_right_click_on_a_point_clears_it(qapp):
    view = KeypointLabelView()
    view.resize(600, 600)
    view.show()
    points = numpy.full((3, 2), numpy.nan, "float32")
    points[0] = [30, 40]
    view.set_frame(numpy.zeros((FRAME_SIZE, FRAME_SIZE), "uint8"), points, PARTS, pending=False)
    _click(view, 30.0, 40.0, Qt.MouseButton.RightButton)
    assert numpy.isnan(view.points()[0]).all()


def test_done_stores_the_frame_as_labelled(qapp, tmp_path):
    data = _dataset(tmp_path)
    window = PoseTrainingWindow(_FakeAppModel(tmp_path))
    window.open_dataset(data.path)
    window.show_frame(data.rows[0].frame)
    window.label_view.selected_part = 0
    window.label_view.place(0, 12.0, 34.0)
    window.mark_done()
    stored = PoseDataset.open(data.path)
    row = stored.row(data.rows[0].frame)
    assert row.status == LABELLED
    numpy.testing.assert_allclose(row.points[0], [12.0, 34.0])
    # Done moves on to the next pending frame.
    assert window.current_frame == data.rows[1].frame
    assert stored.row(data.rows[1].frame).status == PENDING


def test_training_cannot_start_while_a_session_records(qapp, tmp_path):
    data = _dataset(tmp_path)
    app_model = _FakeAppModel(tmp_path, ready=False)
    window = PoseTrainingWindow(app_model)
    window.open_dataset(data.path)
    window.refresh_training_controls()
    assert not window.start_button.isEnabled()
    assert "recording" in window.training_banner.text().lower()
    app_model.ready = True
    window.refresh_training_controls()
    # Still disabled: nothing is labelled yet, and the banner says so.
    assert not window.start_button.isEnabled()
    assert "label" in window.training_banner.text().lower()


def test_the_dataset_list_shows_datasets_under_the_root(qapp, tmp_path):
    _dataset(tmp_path)
    window = PoseTrainingWindow(_FakeAppModel(tmp_path))
    names = [window.dataset_combo.itemText(i) for i in range(window.dataset_combo.count())]
    assert names == ["demo"]


def test_session_videos_are_found_under_the_output_location(qapp, tmp_path):
    folder = tmp_path / "out" / "20261118" / "rig" / "session001"
    folder.mkdir(parents=True)
    for camera in ("left", "right"):
        (folder / f"20261118_rig_session001_{camera}.mp4").write_bytes(b"")
    window = PoseTrainingWindow(_FakeAppModel(tmp_path))
    videos = window.find_session_videos()
    assert [os.path.basename(v) for v in videos] == [
        "20261118_rig_session001_left.mp4", "20261118_rig_session001_right.mp4"]


def test_the_window_opens_on_the_real_app_model_and_follows_recording(qapp, app_model, tmp_path):
    from reachaq.app.model.app_model_status import SessionRecordingStatus
    # The fixture's VoidInference has no model location; the real model does.
    app_model.inference.__dict__["model_location"] = ""
    app_model.pose_training.datasets_root = str(tmp_path / "sets")
    app_model.pose_training.models_root = str(tmp_path / "models")
    data = _dataset(tmp_path)
    data.set_status(data.rows[0].frame, LABELLED)
    data.save()
    window = PoseTrainingWindow(app_model)
    window.open_dataset(data.path)
    assert window.start_button.isEnabled()
    app_model._recording_session.status = SessionRecordingStatus.RECORDING
    app_model._publish_session_recording_transition(
        SessionRecordingStatus.READY, SessionRecordingStatus.RECORDING)
    QApplication.processEvents()
    assert not window.start_button.isEnabled()
    assert "recording" in window.training_banner.text().lower()


def test_frames_already_taken_from_a_video_ignore_imported_names():
    from reachaq.app.view.pose_training_window import taken_indices
    from reachaq.inference.keypoint.dataset import FrameRow
    stem = "20260101_rig_session001_left"
    rows = [FrameRow(f"s/{stem}_img0123.png", "s", LABELLED, numpy.zeros((3, 2))),
            FrameRow(f"s/{stem}_000042.png", "s", PENDING, numpy.zeros((3, 2))),
            FrameRow("s/other_000007.png", "s", PENDING, numpy.zeros((3, 2)))]
    assert taken_indices(rows, stem) == [42]


def test_cancel_is_available_after_a_failed_run(qapp, tmp_path):
    from reachaq.app.model.pose_training_model import TrainingState
    data = _dataset(tmp_path)
    app_model = _FakeAppModel(tmp_path)
    window = PoseTrainingWindow(app_model)
    window.open_dataset(data.path)
    app_model.pose_training._set_state(TrainingState.FAILED)
    window.refresh_training_controls()
    assert window.cancel_button.isEnabled()


def test_a_frame_of_another_width_and_the_same_height_resizes_the_scene(qapp):
    # B7-15: the scene rect followed the row count only.
    view = KeypointLabelView()
    nan = numpy.full((3, 2), numpy.nan, "float32")
    view.set_frame(numpy.zeros((64, 64), "uint8"), nan, PARTS, pending=False)
    view.set_frame(numpy.zeros((64, 96), "uint8"), nan, PARTS, pending=False)
    rect = view.scene().sceneRect()
    assert (rect.width(), rect.height()) == (96, 64)
    assert view._inside(QPointF(90, 10)) and not view._inside(QPointF(10, 70))


def test_revert_asks_before_it_swaps_the_live_model(qapp, tmp_path, monkeypatch):
    # B11-07: one click on Revert swapped the live model with no confirmation.
    from PySide6.QtWidgets import QMessageBox

    app_model = _FakeAppModel(tmp_path)
    reverted = []
    app_model.revert_pose_model = lambda: reverted.append(True) or "previous"
    window = PoseTrainingWindow(app_model)
    answers = iter([QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: next(answers))

    window.revert_button.click()
    assert reverted == []
    window.revert_button.click()
    assert reverted == [True]
