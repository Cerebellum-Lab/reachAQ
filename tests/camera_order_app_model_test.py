"""The app's camera order: ids at load, confirmation, its refusals and the settings it re-keys."""

from unittest import mock

import pytest

from reachaq.core import CameraId
from reachaq.inference.multires_calibration import library


def _ids(app_model):
    return {camera.camera_id: camera.name for camera in app_model.reach_cameras}


def test_an_unconfirmed_order_names_cameras_by_slot_and_warns(app_model):
    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.load_configuration() is True
    assert not app_model.camera_order_confirmed
    assert [call.args[0] for call in on_error.call_args_list] == ["Camera order"]
    assert _ids(app_model)[CameraId.Left] == "camera1" and _ids(app_model)[CameraId.Right] == "camera2"


def test_confirming_an_order_renames_the_cameras_and_re_keys_their_settings(app_model):
    assert app_model.load_configuration() is True
    root = library.library_root(app_model._preferences.configuration_location)
    library.update_settings(root, liveSeen="camera:right", checks={
        "pose_consistency": {"per_camera": {"left": {"median_px": 3.0}}}})
    slots = [camera.camera_id for camera in app_model.reach_cameras]
    order = [CameraId.Right, *[s for s in slots if s not in (CameraId.Right, CameraId.Left)], CameraId.Left]
    with mock.patch.object(app_model, "on_error"):
        app_model.set_camera_order(order, {CameraId.Right: "the right one"})
    assert app_model.camera_order_confirmed
    ids = _ids(app_model)
    assert ids[CameraId.Right] == "camera1" and ids[CameraId.Left] == f"camera{len(order)}"
    right = next(c for c in app_model.reach_cameras if c.camera_id == CameraId.Right)
    assert right.nickname == "the right one" and right.display_name == "camera1 \u00b7 the right one"
    settings = library.read_settings(root)
    # Written under the old labels before the first confirmation; re-keyed to the new ids.
    assert settings["liveSeen"] == "camera:camera1"
    assert settings["checks"]["pose_consistency"]["per_camera"] == {f"camera{len(order)}": {"median_px": 3.0}}
    # The saved configuration holds the order, and loads as confirmed.
    assert app_model.load_configuration() is True
    assert app_model.camera_order_confirmed and _ids(app_model) == ids
    # Moving them back re-keys from the ids in force.
    with mock.patch.object(app_model, "on_error"):
        app_model.set_camera_order(list(reversed(order)), {})
    assert library.read_settings(root)["liveSeen"] == f"camera:camera{len(order)}"


def test_the_order_is_not_changed_while_the_acquisition_runs(app_model):
    assert app_model.load_configuration() is True
    app_model._acquisition.started = True
    try:
        with pytest.raises(RuntimeError, match="System Mode to Idle"):
            app_model.set_camera_order([c.camera_id for c in app_model.reach_cameras], {})
    finally:
        app_model._acquisition.started = False


def test_a_runtime_camera_override_never_saves_the_order(app_model):
    assert app_model.load_configuration() is True
    app_model._loaded_configuration_has_runtime_override = True
    with pytest.raises(RuntimeError, match="runtime camera source overrides"):
        app_model.set_camera_order([c.camera_id for c in app_model.reach_cameras], {})
