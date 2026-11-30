"""Camera ids camera1..N, left to right from behind the mount, keyed by serial."""

import numpy as np
import pytest

from reachaq.core.configuration.camera_configuration import CameraConfiguration, CameraId
from reachaq.core.configuration.camera_order import (
    apply_camera_ids,
    assign_camera_ids,
    camera_key,
    camera_order_position,
    legacy_nickname,
    order_keys,
    suggest_left_to_right,
)

# christielab10 as configured on 2026-11-30: slot, label, serial.
LEFT, RIGHT, STIM, CAM4 = CameraId.Left, CameraId.Right, CameraId.Camera3, CameraId.Camera4


def _rig():
    return [
        CameraConfiguration(id=LEFT, name="left", scheme="spinnaker", host="24152533"),
        CameraConfiguration(id=RIGHT, name="right", scheme="spinnaker", host="24152513"),
        CameraConfiguration(id=STIM, name="stimCam", scheme="spinnaker", host="23000001"),
        CameraConfiguration(id=CAM4, name="camera4", scheme="spinnaker", host="26040425"),
    ]


def test_christielab10_order_stim_camera4_left_right():
    cameras = _rig()
    order = order_keys(cameras, [STIM, CAM4, LEFT, RIGHT])
    result = apply_camera_ids(cameras, order)
    assert result.confirmed and result.warning() is None
    assert {c.nickname: c.name for c in cameras} == {
        "stimCam": "camera1", "camera4": "camera2", "left": "camera3", "right": "camera4"}
    # Applied again (a later load of the saved file), nothing changes.
    again = apply_camera_ids(cameras, order)
    assert again.ids == result.ids and [c.nickname for c in cameras] == ["left", "right", "stimCam", "camera4"]


def test_without_an_order_ids_follow_the_slots_and_warn():
    cameras = _rig()
    result = apply_camera_ids(cameras, [])
    assert [c.name for c in cameras] == ["camera1", "camera2", "camera3", "camera4"]
    assert not result.confirmed and "not confirmed" in result.warning()


def test_an_added_camera_goes_right_and_unconfirms():
    cameras = _rig()
    order = order_keys(cameras[:3], [STIM, LEFT, RIGHT])
    result = assign_camera_ids(cameras, order)
    assert [result.ids[s] for s in (STIM, LEFT, RIGHT, CAM4)] == ["camera1", "camera2", "camera3", "camera4"]
    assert not result.confirmed and "26040425" in result.warning()


def test_a_removed_camera_renumbers_the_rest_contiguously():
    cameras = _rig()
    order = order_keys(cameras, [STIM, CAM4, LEFT, RIGHT])
    without_cam4 = [c for c in cameras if c.id != CAM4]
    result = assign_camera_ids(without_cam4, order)
    assert [result.ids[s] for s in (STIM, LEFT, RIGHT)] == ["camera1", "camera2", "camera3"]
    assert not result.confirmed and "26040425" in result.warning()


def test_a_camera_without_a_serial_is_keyed_by_its_slot():
    conf = CameraConfiguration(id=RIGHT, name="right", scheme="random")
    assert camera_key(conf) == "slot1"
    assert legacy_nickname(conf) == "right"
    assert legacy_nickname(CameraConfiguration(id=STIM, name="stimCam")) == "stimCam"
    assert legacy_nickname(CameraConfiguration(id=STIM, name="camera1")) == "camera3"


def test_a_nickname_is_kept_once_set():
    cameras = _rig()
    cameras[0].nickname = "behind the pellet"
    apply_camera_ids(cameras, [])
    assert cameras[0].nickname == "behind the pellet" and cameras[0].name == "camera1"


@pytest.mark.parametrize("name, position", [("camera1", 1), ("camera12", 12), ("left", 1_000_000)])
def test_camera_order_position(name, position):
    assert camera_order_position(name) == position


def test_the_suggestion_orders_cameras_left_to_right_from_behind():
    """Three upright cameras on an arc looking at the origin, seen from behind them."""
    import cv2

    poses = {}
    for name, x in (("middle", 0.0), ("right_one", 40.0), ("left_one", -40.0)):
        eye = np.array([x, -100.0, 0.0])
        forward = -eye / np.linalg.norm(eye)
        down = np.array([0.0, 0.0, -1.0])  # image down is world down
        right = np.cross(down, forward)
        R = np.stack([right / np.linalg.norm(right), down, forward])
        poses[name] = (cv2.Rodrigues(R)[0].ravel(), -R @ eye)
    assert suggest_left_to_right(poses) == ["left_one", "middle", "right_one"]
