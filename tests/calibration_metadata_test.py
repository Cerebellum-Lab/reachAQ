"""Each session names the 3D calibration live 3D used, and the app's own analysis finds it again.

hardware.configured.calibration3d sits beside the per-camera entries, which stay as they were.
Its id finds a format-2 calibration offline wherever it then sits, active or backed up; created
and folder say which one it was at a glance. When live 3D was off, the entry still names the
calibration, has no preset, and says why live 3D did not run.

The app's intersession analysis is given the calibration root, not a folder, so each session
is processed with its own calibration, as live 3D was.
"""

import dataclasses
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from unittest import mock

import pytest
import yaml

import top_fixtures
from reachaq.behavior import BehaviorAlgorithm
from reachaq.core import ProjectInfo
from reachaq.core.configuration import DEFAULT_3D_CALIB_DIR_NAME
from reachaq.core.logging import unregister_fatal_exception_callback
from reachaq.inference.analysis.intersession_process import resolve_session_calibration
from reachaq.inference.multires_calibration import library, store
from reachaq.inference.multires_calibration.fit import BoardSpec
from reachaq.inference.multires_calibration.geometry import presets_from_base
from multires_calibration_fakes import FIT
from reload_calib_multires_test import (  # noqa: F401 (start_app is a fixture)
    BASE,
    BASE_PARAMS,
    SERIALS,
    _REPORT,
    _active_entry,
    _configure_live_pair,
    _configure_with_serials,
    _legacy_copy_without_offsets,
    _save_live_pair_params,
    _write_multires,
    start_app,
)
from reachaq.app.model import app_model as app_model_module
from reachaq.app.model.app_model import AppModel, _camera_configured_metadata
from reachaq.app.model.inference_model import InferenceModel


# The hardware.configured keys before calibration3d was added beside them.
_HARDWARE_KEYS = {
    "canEnabled", "pelletControllerEnabled", "nidaqEnabled", "laserBackend", "liveInferenceEnabled",
    "pelletFirmwareCompatibility", "cameras", "cameraOrder",
}
# What schema 3 adds to each camera's entry.
_CAMERA_KEYS = ("serial", "cameraId", "inCalibration", "uncalibratedReason", "nickname", "role")
# calibration3d's keys at schema 2; schema 3 adds the others beside them.
_SCHEMA_2_KEYS = ("id", "created", "preset", "folder", "override", "live3dDisabledReason")


def _schema_2_view(calibration3d: dict) -> dict:
    return {key: calibration3d[key] for key in _SCHEMA_2_KEYS if key in calibration3d}


def _write_session_metadata(project: ProjectInfo, data: dict) -> None:
    path = Path(project.get_metadata_file() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _saved_calibration3d(app_model, tmp_path, *, session_scope=True, with_document=False):
    """Save the metadata as a session (or the acquisition) would, and give calibration3d from both files."""
    project = app_model.project.to_local_value()
    output = tmp_path / "session003" / "metadata"
    output.parent.mkdir(parents=True, exist_ok=True)
    app_model._save_metadata(project, project.when, str(output), project.session if session_scope else None)
    saved = json.loads(output.with_suffix(".json").read_text())
    assert saved["metadataSchemaVersion"] == 4
    configured = saved["hardware"]["configured"]
    assert set(configured) == _HARDWARE_KEYS | {"calibration3d"}
    # The per-camera entries are what they were, plus the camera's identity and calibration.
    for camera in app_model._cameras:
        entry = configured["cameras"][camera.name]
        assert {k: v for k, v in entry.items() if k not in _CAMERA_KEYS} == _camera_configured_metadata(camera)
        assert set(_CAMERA_KEYS) <= set(entry)
    from_yaml = yaml.safe_load(output.with_suffix(".yaml").read_text())["hardware"]["configured"]["calibration3d"]
    assert from_yaml == configured["calibration3d"]
    if with_document:
        return configured["calibration3d"], saved
    return configured["calibration3d"]


def test_metadata_names_the_active_calibration(app_model, tmp_path):
    folder = _write_multires(tmp_path / "reachAQ-calib" / DEFAULT_3D_CALIB_DIR_NAME)
    _configure_live_pair(app_model, **BASE_PARAMS)
    app_model.reload_calib(folder)
    index = app_model.active_calibration_index
    assert index is not None and app_model._pose_algorithm.has_live_3d

    for session_scope in (True, False):
        calibration3d = _schema_2_view(_saved_calibration3d(app_model, tmp_path, session_scope=session_scope))
        assert calibration3d == {
            "id": index.id,
            "created": index.created.isoformat(timespec="seconds"),
            "preset": BASE.name,
            "folder": str(folder),
            "override": None,
        }


def test_metadata_names_an_overridden_calibration_with_its_override(app_model, tmp_path):
    override = {"by": "operator", "reason": "baseline warning expected after the remount"}
    folder = tmp_path / "reachAQ-calib" / DEFAULT_3D_CALIB_DIR_NAME
    folder.parent.mkdir(parents=True)
    store.write_calibration(folder, fit=FIT, presets=presets_from_base(BASE, (4, 2, 1)), board=BoardSpec(),
                            report=dataclasses.replace(_REPORT, override=override), capture={})
    _configure_live_pair(app_model, **BASE_PARAMS)
    app_model.reload_calib(folder)
    assert _saved_calibration3d(app_model, tmp_path)["override"] == override


def test_metadata_names_a_legacy_calibration(app_model, calib_dir, tmp_path):
    # The app_model fixture loaded the legacy fixture calibration when it was built.
    assert app_model._pose_algorithm.stereo_params is not None
    assert _schema_2_view(_saved_calibration3d(app_model, tmp_path)) == {
        "id": None,
        # A legacy folder records no date; its stereo pickle's time stands in, as offline reads it.
        "created": store.calibration_created(calib_dir).isoformat(timespec="seconds"),
        "preset": None,
        "folder": str(calib_dir),
        "override": None,
    }


def test_metadata_says_why_live_3d_was_off(app_model, tmp_path):
    folder = _write_multires(tmp_path / "reachAQ-calib" / DEFAULT_3D_CALIB_DIR_NAME)
    # Unequal horizontal and vertical binning: no geometry of the calibration has these pixels.
    _configure_live_pair(app_model, **{**BASE_PARAMS, "vbin": 2})
    with mock.patch.object(app_model, "on_error") as on_error:
        app_model.reload_calib(folder)
    (_, shown), = [call.args for call in on_error.call_args_list]
    index = app_model.active_calibration_index
    assert not app_model._pose_algorithm.has_live_3d and index is not None

    assert _schema_2_view(_saved_calibration3d(app_model, tmp_path)) == {
        "id": index.id,
        "created": index.created.isoformat(timespec="seconds"),
        "preset": None,
        "folder": str(folder),
        "override": None,
        # What the operator was shown.
        "live3dDisabledReason": shown,
    }


def test_metadata_says_when_there_was_no_calibration(app_model, tmp_path):
    missing = tmp_path / "missing" / DEFAULT_3D_CALIB_DIR_NAME
    app_model.reload_calib(missing)
    calibration3d = _schema_2_view(_saved_calibration3d(app_model, tmp_path))
    reason = calibration3d.pop("live3dDisabledReason")
    assert calibration3d == {"id": None, "created": None, "preset": None, "folder": None, "override": None}
    assert str(missing) in reason


def test_metadata_says_why_a_broken_calibration_was_not_used(
        app_model, tmp_path, system_config, trainer_config_dir):
    folder = _write_multires(tmp_path / "reachAQ-calib" / DEFAULT_3D_CALIB_DIR_NAME)
    _save_live_pair_params(system_config, trainer_config_dir, **BASE_PARAMS)
    app_model.reload_calib(folder)
    (folder / "presets" / BASE.name / "camera_matrix" / "stereo_params.pickle").unlink()
    # The configuration load's guard turns live 3D off instead of failing the load.
    with mock.patch.object(app_model, "on_error") as on_error:
        assert app_model.load_configuration() is True
    shown, = [call.args[1] for call in on_error.call_args_list if call.args[0] == "3D calibration"]

    calibration3d = _saved_calibration3d(app_model, tmp_path)
    assert calibration3d["preset"] is None and calibration3d["folder"] == str(folder)
    assert calibration3d["live3dDisabledReason"] == shown
    # A missing preset file leaves the index readable, so the calibration is still named.
    index = store.load_index(folder)
    assert calibration3d["id"] == index.id
    assert calibration3d["created"] == index.created.isoformat(timespec="seconds")


def test_the_app_resolves_each_session_s_own_calibration(
        mock_system, user_pref, system_config, monkeypatch, fake_system_msg_handler):
    made = []

    class _Recording(InferenceModel):
        # Records how the app builds its inference model and hands back the test double.
        def __new__(cls, *args, **kwargs):
            made.append(kwargs)
            return mock_system.inference

    monkeypatch.setattr(app_model_module, "InferenceModel", _Recording)
    monkeypatch.setattr(BehaviorAlgorithm, "_no_handler_thread", True)
    app = AppModel(
        user_pref,
        system_machine=mock_system.system_machine,
        analysis=mock_system.sensor_analysis,
        system_message_handler=fake_system_msg_handler,
    )
    try:
        kwargs, = made
        assert kwargs["calib_dir"] is None
        assert kwargs["calib_root"] == Path(user_pref.configuration_location)
    finally:
        unregister_fatal_exception_callback(app._on_fatal_exception)
        top_fixtures.release_multiprocessing_resources(app)


def test_intersession_analysis_is_given_the_root_not_a_folder(tmp_path):
    model = InferenceModel.__new__(InferenceModel)
    model._calib_dir = None
    model._calib_root = tmp_path / "reachAQ"
    model._event_manager = mock.Mock()
    model._intersession_detection = None
    pool = model._process_pool = mock.Mock()
    pool.apply_async.return_value.get.side_effect = RuntimeError("stop after the call is made")
    detection = mock.Mock()
    detection.configuration.project = ProjectInfo(root=str(tmp_path), device_id="rig", session=3,
                                                  when=datetime(2026, 5, 1))
    detection.configuration.frame_rate = 150

    model._intersession_process(detection)

    (args, kwds), (args_3d, kwds_3d) = [(c.kwargs["args"], c.kwargs["kwds"]) for c in pool.apply_async.call_args_list]
    assert args == args_3d == (detection.configuration.project,)
    assert kwds == {"calib_dir": None, "calib_root": tmp_path / "reachAQ", "frame_rate": 150,
                    "offline_3d": False}
    assert kwds_3d["calib_dir"] is None and kwds_3d["calib_root"] == tmp_path / "reachAQ"
    detection.configuration.complete.assert_called_once()


def test_the_detection_response_is_handed_on_before_offline_3d(tmp_path):
    order = []
    model = InferenceModel.__new__(InferenceModel)
    model._calib_dir = None
    model._calib_root = tmp_path / "reachAQ"
    model._event_manager = mock.Mock()
    model._intersession_detection = None
    model.detection_result_ready = lambda project, result: order.append(("response", result))
    pool = model._process_pool = mock.Mock()

    def apply_async(target, *, args, kwds):
        order.append(target.__name__)
        return mock.Mock(ready=lambda: True, get=lambda: "detected")

    pool.apply_async.side_effect = apply_async
    detection = mock.Mock()
    detection.configuration.project = ProjectInfo(root=str(tmp_path), device_id="rig", session=3,
                                                  when=datetime(2026, 5, 1))
    detection.configuration.frame_rate = 150
    detection.configuration.complete.side_effect = lambda ok, error: order.append(("complete", ok))

    model._intersession_process(detection)

    assert order == ["_intersession_process_execute", ("response", "detected"), ("complete", True),
                     "_intersession_offline_3d_execute"]


def test_offline_3d_after_the_detection_is_abandoned_when_inference_stops(tmp_path):
    model = InferenceModel.__new__(InferenceModel)
    model._calib_dir, model._calib_root = None, tmp_path
    pool = mock.Mock()
    pending = pool.apply_async.return_value
    pending.ready.return_value = False
    model._process_pool = None  # stop terminated the pool and dropped it
    project = ProjectInfo(root=str(tmp_path), device_id="rig", session=3, when=datetime(2026, 5, 1))

    model._offline_3d_after_detection(pool, project, None)

    pending.get.assert_not_called()


def test_the_pool_worker_yields_to_live_acquisition(monkeypatch):
    from reachaq.app.model import inference_model as inference_model_module

    niced, initialised = [], []
    for name in inference_model_module._SINGLE_THREAD_ENV:
        monkeypatch.setenv(name, "8")
    monkeypatch.setattr(inference_model_module.os, "nice", lambda increment: niced.append(increment), raising=False)
    monkeypatch.setattr(inference_model_module, "pool_init", lambda cfg: initialised.append(cfg))

    InferenceModel._pool_init("log-config")

    assert {name: os.environ[name] for name in inference_model_module._SINGLE_THREAD_ENV} == {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    assert niced == [10] and initialised == ["log-config"]


def test_metadata_schema_3_fields(app_model, tmp_path):
    """Schema 3: the calibration by id and library path, its cameras with serials, and how
    the recording's cameras compare; each camera's serial and place in the calibration."""
    entry = _active_entry(app_model, tmp_path, extra=[("camera4", "21000004", "too few board views: 4 of 12 needed")])
    root = library.library_root(Path(app_model._preferences.configuration_location))
    override = {"confirmed": True, "by": "ben", "at": "2026-11-20T10:00:00"}
    library.record_decision(root, entry.name, "override", override)
    # left is now another body; right records, left does not.
    _configure_with_serials(app_model, {"left": "21000099", "right": SERIALS["right"]})
    app_model.left_camera.is_recording_enabled = True
    app_model.right_camera.is_recording_enabled = True
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    app_model.acknowledge_setup_difference()
    index = app_model.active_calibration_index

    calibration3d, saved = _saved_calibration3d(app_model, tmp_path, with_document=True)
    assert saved["metadataSchemaVersion"] == 4
    assert calibration3d == {
        "id": entry.name,
        "created": index.created.isoformat(timespec="seconds"),
        "preset": None,
        "folder": str(entry),
        "override": override,
        "path": f"calibrations/{entry.name}",
        "format": 3,
        "cameras": [
            {"name": "left", "serial": "21000001", "cameraId": 0},
            {"name": "right", "serial": "21000002", "cameraId": 1},
            {"name": "camera4", "serial": "21000004", "cameraId": 3},
        ],
        "matchesRecording": False,
        "mismatch": {
            "added": [],
            "removed": [],
            "swapped": [{"name": "left", "calibratedSerial": "21000001", "recordedSerial": "21000099"}],
        },
        "mismatchAcknowledged": True,
        "offsetsFile": None,  # DCS has not run against it yet
        "live3dDisabledReason": app_model._live_3d_disabled_reason,
        "live3d": {"enabled": True, "disabledReason": app_model._live_3d_disabled_reason},
    }
    cameras = saved["hardware"]["configured"]["cameras"]
    assert {k: cameras["left"][k] for k in _CAMERA_KEYS} == {
        "serial": "21000099", "cameraId": 0, "inCalibration": False,
        "uncalibratedReason": "swapped: calibrated serial 21000001, now 21000099",
        "nickname": "left", "role": "reach",
    }
    assert {k: cameras["right"][k] for k in _CAMERA_KEYS} == {
        "serial": "21000002", "cameraId": 1, "inCalibration": True, "uncalibratedReason": None,
        "nickname": "right", "role": "reach",
    }

    # A calibrated camera turned off is only a passive note: the acknowledgement stands.
    app_model.right_camera.is_recording_enabled = False
    assert _saved_calibration3d(app_model, tmp_path)["mismatchAcknowledged"] is True
    # A different setup than the one acknowledged is not acknowledged.
    app_model.right_camera.is_recording_enabled = True
    _configure_with_serials(app_model, {"left": "21000099", "right": "21000098"})
    assert _saved_calibration3d(app_model, tmp_path)["mismatchAcknowledged"] is False


def test_an_acknowledgement_covers_one_recording_start(app_model, tmp_path):
    """The operator's "Record anyway" is for the start it was asked for. The next start that
    is not asked again records the mismatch unacknowledged, as a headless start does."""
    _active_entry(app_model, tmp_path)
    _configure_with_serials(app_model, {"left": "21000099", "right": SERIALS["right"]})
    app_model.left_camera.is_recording_enabled = True
    app_model.right_camera.is_recording_enabled = True
    with mock.patch.object(app_model, "on_error"):
        app_model.reload_calib(None)
    assert app_model.session_recording_status.value == "ready"
    with mock.patch.object(app_model, "_start_recording_locked", return_value=True):
        app_model.acknowledge_setup_difference()
        assert app_model.start_recording()
        # The start it was given for keeps it, for every save of that session's metadata.
        assert _saved_calibration3d(app_model, tmp_path)["mismatchAcknowledged"] is True
        assert app_model.start_recording()
    calibration3d = _saved_calibration3d(app_model, tmp_path)
    assert calibration3d["matchesRecording"] is False
    assert calibration3d["mismatchAcknowledged"] is False


def test_schema_2_session_still_resolves(app_model, user_pref, calib_dir, tmp_path):
    """Sessions recorded before the library: one naming a format-2 id resolves to its imported
    entry, and a legacy one by its time to the old folder, which the import leaves in place."""
    config = Path(user_pref.configuration_location)
    # The rig before the library: a legacy active folder made 2026-01-01, and a format-2
    # backup that stopped being active on 2026-01-15.
    legacy = _legacy_copy_without_offsets(calib_dir, tmp_path, config / DEFAULT_3D_CALIB_DIR_NAME)
    made = datetime(2026, 1, 1).timestamp()
    os.utime(legacy / "camera_matrix" / "stereo_params.pickle", (made, made))
    backup = _write_multires(config / f"{DEFAULT_3D_CALIB_DIR_NAME}_20260115_000000")
    index = store.load_index(backup)
    app_model.reload_calib(None)  # the first load imports both
    root = library.library_root(config)
    assert (root / index.id).is_dir() and app_model.active_calibration_dir.parent == root
    # The legacy entry, named by its id, still loads: its board comes from the name it had.
    assert app_model._pose_algorithm.stereo_params is not None and app_model._pose_algorithm.square_size == 4

    named = ProjectInfo(root=str(tmp_path / "Data"), device_id="rig", when=index.created, session=3)
    _write_session_metadata(named, {
        "metadataSchemaVersion": 2, "scope": "session",
        "boundary": {"startWallTime": index.created.timestamp() + 60},
        "hardware": {"configured": {"calibration3d": {
            "id": index.id, "created": index.created.isoformat(), "preset": BASE.name,
            "folder": str(backup), "override": None}}},
    })
    assert resolve_session_calibration(named, config) == root / index.id
    # Before the library existed (the import's set_active is today), by time: the old folder.
    start = datetime(2026, 2, 1, 10)
    unnamed = ProjectInfo(root=str(tmp_path / "Data2"), device_id="rig", when=start, session=4)
    _write_session_metadata(unnamed, {
        "metadataSchemaVersion": 2, "scope": "session", "boundary": {"startWallTime": start.timestamp()}})
    assert resolve_session_calibration(unnamed, config) == legacy


@pytest.mark.parametrize("damage", [
    "no library", "pointer missing its entry", "corrupt pointer", "truncated index", "truncated preset",
])
def test_missing_active_entry_records_2d_with_reason(start_app, user_pref, tmp_path, damage):
    """A missing, corrupt or half-written active entry never stops the app starting: it records
    2D, with the reason in calibration3d and on every camera."""
    config = Path(user_pref.configuration_location)
    root = library.library_root(config)
    entry_id = None
    if damage != "no library":
        built = _write_multires(tmp_path / "built" / DEFAULT_3D_CALIB_DIR_NAME)
        entry_id = library.add_entry(root, built)
        library.set_active(root, entry_id, by="test")
        entry = root / entry_id
        if damage == "pointer missing its entry":
            shutil.rmtree(entry)
        elif damage == "corrupt pointer":
            (root / library.ACTIVE_FILE).write_text("{{", encoding="utf-8")
        elif damage == "truncated index":
            (entry / store.INDEX_FILE).write_bytes(b"")
        else:
            (entry / "presets" / BASE.name / "camera_matrix" / "stereo_params.pickle").write_bytes(b"")
    app, _, _ = start_app()  # must not raise
    reason = app._live_3d_disabled_reason
    assert app._pose_algorithm.stereo_params is None and reason
    if damage in ("truncated index", "truncated preset"):
        assert entry_id in reason
    else:
        assert reason.startswith("no active 3D calibration")
    output = tmp_path / "out" / "metadata"
    output.parent.mkdir(parents=True)
    project = app.project.to_local_value()
    app._save_metadata(project, project.when, str(output), project.session)
    saved = json.loads(output.with_suffix(".json").read_text())
    calibration3d = saved["hardware"]["configured"]["calibration3d"]
    assert calibration3d["live3dDisabledReason"] == reason
    # No camera is in a calibration that did not load, not even with a readable index.
    for camera in saved["hardware"]["configured"]["cameras"].values():
        assert camera["inCalibration"] is False and camera["uncalibratedReason"]
    if damage == "truncated preset":
        assert calibration3d["matchesRecording"] is False
