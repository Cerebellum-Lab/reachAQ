"""The startup log and event file open in the output root of the configuration being loaded.

An app started on a scratch configuration wrote its startup log and its
hourly events file into the default ~/Documents/rawdatalocal before the
load moved them to the configuration's own output location.
"""

from pathlib import Path

from reachaq.behavior import BehaviorAlgorithm
from reachaq.core.configuration.persistence_configuration import PersistenceConfiguration
from reachaq.core.logging import unregister_fatal_exception_callback
from reachaq.app.model.app_model import AppModel

import top_fixtures


def _make_app(monkeypatch, user_pref, mock_system, calib_dir, fake_system_msg_handler, **kwargs):
    monkeypatch.setattr(BehaviorAlgorithm, "_no_handler_thread", True)
    return AppModel(
        user_pref,
        system_machine=mock_system.system_machine,
        analysis=mock_system.sensor_analysis,
        inference_model=mock_system.inference,
        system_message_handler=fake_system_msg_handler,
        calib_dir=calib_dir,
        **kwargs,
    )


def _release(app):
    unregister_fatal_exception_callback(app._on_fatal_exception)
    top_fixtures.release_multiprocessing_resources(app)


def test_the_first_project_and_log_use_the_configured_output_root(
        monkeypatch, user_pref, mock_system, calib_dir, fake_system_msg_handler,
        system_config, config_file_path):
    configured = Path(system_config.persistence.output_location)

    app = _make_app(monkeypatch, user_pref, mock_system, calib_dir, fake_system_msg_handler,
                    config_file=config_file_path)
    try:
        assert Path(app.project.root) == configured
        assert configured in app._log_file_path.parents
        assert Path(mock_system.system_machine.project.root) == configured
    finally:
        _release(app)


def test_an_unreadable_configuration_starts_on_the_default_root(
        monkeypatch, tmp_path, user_pref, mock_system, calib_dir, fake_system_msg_handler):
    broken = tmp_path / "broken.yaml"
    broken.write_text("persistence: [not, a, mapping\n")

    app = _make_app(monkeypatch, user_pref, mock_system, calib_dir, fake_system_msg_handler,
                    config_file=broken)
    try:
        assert Path(app.project.root) == PersistenceConfiguration.get_default_output_path()
    finally:
        _release(app)


def test_an_output_root_that_cannot_be_created_starts_on_the_default_root(
        monkeypatch, tmp_path, user_pref, mock_system, calib_dir, fake_system_msg_handler,
        system_config, trainer_config_dir, config_file_path):
    # An offline share or an unplugged drive: the first project would raise inside
    # AppModel's constructor, before the window exists. The load reports it instead.
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("")
    system_config.persistence.output_location = (blocker / "Data").as_posix()
    system_config.save_default(trainer_config_dir)

    app = _make_app(monkeypatch, user_pref, mock_system, calib_dir, fake_system_msg_handler,
                    config_file=config_file_path)
    try:
        assert Path(app.project.root) == PersistenceConfiguration.get_default_output_path()
    finally:
        _release(app)
