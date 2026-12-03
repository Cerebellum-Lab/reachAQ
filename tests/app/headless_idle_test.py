"""reachaq-headless as reachaq-ctl's host: --start-mode idle serves the local API without
starting acquisition, and SIGTERM / SIGHUP stop it as Ctrl-C does."""

import signal
import sys
from types import SimpleNamespace

import pytest

from reachaq.app import headless
from reachaq.app.model.app_model_status import AppModelStatus


class _FakeModel:
    instances = []

    def __init__(self, preferences, config_file=None, **kwargs):
        self.calls = []
        self.nidaq_plan_error = None
        self.rpc_service = None
        _FakeModel.instances.append(self)

    def load_configuration(self, config_file, random_cameras=False):
        self.calls.append("load")

    def capture_start(self, *, target_status):
        self.calls.append(("capture_start", target_status))
        return True

    def on_activated(self):
        self.calls.append("activated")

    def on_close(self):
        self.calls.append("close")


@pytest.fixture
def host(monkeypatch, tmp_path):
    _FakeModel.instances.clear()
    monkeypatch.setattr("reachaq.app.model.app_model.AppModel", _FakeModel)
    monkeypatch.setattr("reachaq.core.event.try_register_api_event_plugin",
                        lambda: SimpleNamespace(service=None))
    monkeypatch.setattr("reachaq.app.model.helpers.get_config_location", lambda prefs, cfg: tmp_path / "cfg.yaml")
    monkeypatch.setattr("reachaq.core.logging.get_console_handler", lambda: SimpleNamespace(setLevel=lambda level: None))
    monkeypatch.setattr("reachaq.app.model.user_preferences.UserPreferences",
                        lambda settings_file_path=None: SimpleNamespace(log_level="INFO"))

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(headless.time, "sleep", interrupt)

    def run(mode):
        args = SimpleNamespace(configuration=None, preferences_file=None, random_cameras=False,
                               live_inference=None, start_mode=mode)
        return headless._exec_main(args), _FakeModel.instances[-1].calls
    return run


def test_an_idle_host_serves_without_starting_acquisition(host):
    code, calls = host(AppModelStatus.IDLE)
    assert code == 0
    assert calls == ["load", "activated", "close"]


def test_a_running_host_starts_acquisition_as_before(host):
    code, calls = host(AppModelStatus.RUNNING)
    assert code == 0
    assert calls == ["load", ("capture_start", AppModelStatus.RUNNING), "activated", "close"]


@pytest.mark.skipif(sys.platform == "win32", reason="SIGHUP is POSIX")
def test_terminate_and_hang_up_stop_the_host_as_ctrl_c_does(monkeypatch):
    installed = {}
    current = {signal.SIGTERM: signal.SIG_DFL, signal.SIGHUP: signal.SIG_IGN}  # nohup ignores SIGHUP
    monkeypatch.setattr(signal, "getsignal", lambda number: current[number])
    monkeypatch.setattr(signal, "signal", lambda number, handler: installed.__setitem__(number, handler))
    stop = headless._stop_on_terminate()
    assert installed == {signal.SIGTERM: stop}, "an ignored SIGHUP stays ignored"
    # The first signal stops the host; the ones after it are ignored, so on_close runs to the end.
    with pytest.raises(KeyboardInterrupt):
        stop(signal.SIGTERM, None)
    assert installed == {signal.SIGTERM: signal.SIG_IGN}


@pytest.mark.parametrize("step", ["load_configuration", "capture_start"])
def test_a_signal_during_startup_still_closes_the_model(host, monkeypatch, step):
    # The spawn children would otherwise keep the cameras and /dev/nipalk.
    def interrupted(self, *args, **kwargs):
        self.calls.append(step)
        raise KeyboardInterrupt

    monkeypatch.setattr(_FakeModel, step, interrupted)
    code, calls = host(AppModelStatus.RUNNING)
    assert code == 0 and calls[-1] == "close" and calls.count("close") == 1
    assert "activated" not in calls


def test_a_refused_configuration_closes_the_model_once(host, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise ValueError("bad file")

    monkeypatch.setattr(_FakeModel, "load_configuration", refuse)
    code, calls = host(AppModelStatus.IDLE)
    assert code == 1 and calls == ["close"]
