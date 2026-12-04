import collections
import copy
import contextlib
import logging
import math
import multiprocessing
import multiprocessing.managers
import os
import queue
import shutil
import sys
import threading
import time
from multiprocessing import synchronize

from pathlib import Path
from functools import partial
from typing import List, Any, Optional, Union, ContextManager, Generator, Callable
from unittest import mock
# from collections.abc import Generator

import pytest
import verboselogs

import reachaq.core
from reachaq.behavior.behavior_algorithm import BehaviorAlgoStatus

from reachaq.core import EventManager, MessageHandler, NotificationCenter, SystemMessageHandler, \
    ProjectInfo, PersistenceConfiguration, TriggerNotification
from reachaq.core.analysis import ReachAnalysis
from reachaq.core.multiproc import make_daemon_timer, DaemonTimer
from reachaq.device import MotorConfigurationFile, CompoundMovements
from reachaq.inference.analysis import IntersessionResponse

from reachaq.core.capture import CaptureProcessStatus
from reachaq.core.interfaces import RecordingEndingReason
from reachaq.inference import PoseAlgorithm, PoseResponse, InferenceStatus

from reachaq.behavior import SystemMachine, PelletDeviceProtocol, BehaviorAlgorithm, \
    InferenceProtocol, SystemState
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.behavior.pellet import PelletState
from reachaq.app.model.app_model import AppModel
from reachaq.app.model.behavior_model import BehaviorModel
from reachaq.app.model.hardware_model import HardwareModel
from reachaq.app.model.user_preferences import UserPreferences

logger = logging.getLogger(__name__)


repo_root_dir = Path(__file__).parent  # supposed to be the repo root/top dir
repo_root_tests_subdir = repo_root_dir.joinpath("tests")


fake_perf_now = 0  # used to control time.perf_counter() in BehaviorAlgo/SystemMachine/PelletMachine/Intersession


@pytest.fixture(autouse=True)
def isolate_host_can(monkeypatch):
    """Never let an automated test control the workstation's SocketCAN link."""
    monkeypatch.setenv("REACHAQ_CAN_TRANSPORT", "emulation")


# ~/Documents/rawdatalocal, where christielab10 records its real sessions.
# Read at import, before any fixture replaces it.
PRODUCTION_DEFAULT_OUTPUT_PATH = PersistenceConfiguration.DEFAULT_OUTPUT_PATH


def _own_monkeypatch():
    # Not the test's monkeypatch, which a test can undo(): the undo() that
    # test_saving_resumes_once_a_load_completes used to call lifted the
    # isolation below with its own patches, and its app's teardown then tried
    # to unlink the operator's real ~/.config/reachAQ/
    # running_status.env (refused by the guard on christielab10 on
    # 2026-10-01).
    return pytest.MonkeyPatch.context()


@pytest.fixture(autouse=True)
def isolated_default_data_root(tmp_path_factory) -> Generator[Path, None, None]:
    """Give each test a default data folder of its own, under pytest's tmp.

    AppModel opens its log, its hourly event file and its first project under
    the default data folder while it is constructed, before a configuration's
    outputLocation is loaded, and a test that never loads one records its
    sessions there too. The fixtures isolated the configuration and the
    preferences file, but not this: the full runs on christielab10 on
    2026-10-01 left 1,533 logs, two event files and two empty session folders
    in the operator's ~/Documents/rawdatalocal/20261001/christielab10.
    """
    root = tmp_path_factory.mktemp("default-data")
    # reachaq.core.logging.get_log_file_location builds this folder from
    # Path.home() itself, out of this patch's reach; only src/reachaq/pellet_delivery
    # calls it, no test does, and the guard refuses it.
    with _own_monkeypatch() as patch:
        patch.setattr(PersistenceConfiguration, "DEFAULT_OUTPUT_PATH", root)
        yield root


# ~/.config/reachAQ/running_status.env, beside the operator's
# preferences file. Read at import, before any fixture replaces it.
PRODUCTION_STATUS_FILE_PATH = AppModel.status_file_path


@pytest.fixture(autouse=True)
def isolated_running_status_file(tmp_path_factory) -> Generator[Path, None, None]:
    """Give each test a running-status file of its own, under pytest's tmp.

    AppModel writes this file when acquisition leaves IDLE and removes it when
    acquisition returns, and nothing patched it, so every test that started
    and stopped acquisition created and deleted the operator's real one: the
    folder's mtime moved during each full run on christielab10 on 2026-10-01.
    During a real session that would overwrite, then delete, the running
    app's file.
    """
    path = tmp_path_factory.mktemp("running-status").joinpath(AppModel.status_file_path.name)
    with _own_monkeypatch() as patch:
        patch.setattr(AppModel, "status_file_path", path)
        yield path


@pytest.fixture
def app_launch_env(tmp_path) -> dict:
    """The environment for a test that starts reachAQ in a child process.

    The child resolves its default data folder from its own HOME, out of the
    fixture above's reach, so it gets a HOME under tmp_path. What else the
    child finds under HOME (~/reachAQ, ~/.config) moves with it, so its
    ~/reachAQ is given the motor and move files the motor_config fixture
    gives in-process tests.
    """
    home = tmp_path.joinpath("home")
    autotrainer = home.joinpath("reachAQ")
    autotrainer.mkdir(parents=True)
    for default in (MotorConfigurationFile.DEFAULT_LOCATION, CompoundMovements.DEFAULT_LOCATION):
        shutil.copy(repo_root_tests_subdir.joinpath(default.name), autotrainer)
    env = os.environ.copy()
    env["HOME"] = home.as_posix()
    return env


class DataRootWriteRefused(RuntimeError):
    """A test tried to write under the operator's data or preferences folder.

    Not an OSError, so Path.mkdir(exist_ok=True) cannot mistake it for an
    existing folder and carry on.
    """


class DataRootGuard:
    """Refuse, and record, every write a test makes under the operator's folders.

    They are the data folder and ~/.config/reachAQ, which holds the
    preferences file and the running-status file.

    It is an audit hook (PEP 578), so it sees each file and folder this process
    creates, changes or removes through Python, whatever route reached the
    folder: a ProjectInfo rooted there, a configuration left at the
    PersistenceConfiguration default (fixed at import, out of the fixture's
    reach), a path built from Path.home(), or a test that builds the app
    without the fixtures. Raising stops the write, including the shutil.rmtree
    that removes an aborted session, which tests ran on the operator's
    20261001/christielab10/session001 several times on 2026-10-01 (the day's
    logs there record nine). The refusal is recorded as well, because some
    callers swallow it (the event file plugin logs and carries on), and
    fail_on_refusals() fails the test.

    A child process is beyond the hook, so starting reachAQ with a HOME that
    puts its default data folder here is refused too.

    Writes made in C (cv2, HDF5) are not audited; the application reaches
    them through folders it first ensures with Path.mkdir, which is. Qt's
    QSettings writes the preferences file in C++ with no such step, so that
    file, with its lock and temporary siblings, is also compared before and
    after each test: that catches the write afterwards, though it cannot stop
    it, and cannot tell this test from another process. Only that file: the
    operator's running reachAQ rewrites its status file beside it at every
    mode change, which in this process the hook already refuses.
    """

    # Audit events that create, change or remove what a path names, with the
    # positions of those paths among the event's arguments.
    _WRITE_EVENTS = {
        "os.mkdir": (0,),
        "os.rename": (0, 1),  # os.replace too
        "os.remove": (0,),  # os.unlink too
        "os.rmdir": (0,),
        "os.link": (1,),
        "os.symlink": (1,),
        "os.truncate": (0,),
        "os.chmod": (0,),
        "os.chown": (0,),
        "os.utime": (0,),
        "shutil.rmtree": (0,),
    }
    _EVENTS = frozenset((*_WRITE_EVENTS, "open", "subprocess.Popen"))
    _OPEN_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    # What starts reachAQ: its entry modules, by -m or by path, and its
    # console scripts (pyproject.toml).
    _APP_MODULES = (
        "reachaq.app.headless",
        "reachaq.app.gui",
        "reachaq.app.run_acquisition",
        "reachaq.app",
    )
    _APP_SCRIPTS = ("reachaq", "reachaq-headless")
    # QSettings' file for organisation "reachAQ", application "reachAQ"
    # (user_preferences.py).
    PREFERENCES_FILE_NAME = "reachAQ.conf"

    def __init__(self, default_output_path: Path, preferences_folder: Path):
        # The default is under HOME, which each process resolves for itself.
        self._under_home = default_output_path.relative_to("~")
        self.home = Path("~").expanduser()
        preferences_folder = preferences_folder.expanduser()
        self.roots = (self.home.joinpath(self._under_home), preferences_folder)
        self.watched = (preferences_folder.joinpath(self.PREFERENCES_FILE_NAME),)
        self._refused: List[str] = []

    @property
    def roots(self) -> tuple:
        return self._roots

    @roots.setter
    def roots(self, value) -> None:
        self._roots = tuple(Path(root) for root in value)
        self._prefixes = {
            resolve(root) for root in self._roots for resolve in (os.path.abspath, os.path.realpath)
        }

    def __call__(self, event: str, args: tuple) -> None:
        if event not in self._EVENTS:
            return
        try:
            refusal = self._refusal(event, args)
        except Exception:
            return  # the guard must never break a call it has no business with
        if refusal is not None:
            self._refused.append(refusal)
            raise DataRootWriteRefused(f"refused by the test suite's data folder guard: {refusal}")

    def take_refused(self) -> List[str]:
        refused, self._refused = self._refused, []
        return refused

    def snapshot(self) -> dict:
        """Each watched file's stat, with its siblings', for changes_since()."""
        return {path: self._stat_with_siblings(path) for path in self.watched}

    def changes_since(self, snapshot: dict) -> List[str]:
        changes = []
        for path, before in snapshot.items():
            after = self._stat_with_siblings(path)
            for name in sorted(before.keys() | after.keys()):
                if before.get(name) != after.get(name):
                    state = ("created" if name not in before
                             else "removed" if name not in after else "changed")
                    changes.append(f"{path.parent / name} {state}")
        return changes

    def fail_on_refusals(self, snapshot: Optional[dict] = None) -> None:
        refused = self.take_refused()
        changed = [] if snapshot is None else self.changes_since(snapshot)
        report = []
        if refused:
            report.append("tried to write under the operator's folders, and was refused"
                          " (a background thread's attempt may belong to an earlier test):")
            report.extend(f"  {what}" for what in refused)
        if changed:
            report.append("changed during this test (by this test, or by another process"
                          " such as a running reachAQ):")
            report.extend(f"  {what}" for what in changed)
        if report:
            pytest.fail("\n".join(report), pytrace=False)

    @staticmethod
    def _stat_with_siblings(path: Path) -> dict:
        # QSettings saves through QSaveFile, a temporary file renamed over this
        # one, under a QLockFile "<name>.lock". A save changes the file's inode,
        # so it shows here without the folder's own stat, which the operator's
        # status file moves too.
        def key(stat):
            return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino
        try:
            with os.scandir(path.parent) as entries:
                return {
                    entry.name: key(entry.stat(follow_symlinks=False))
                    for entry in entries
                    if entry.name == path.name or entry.name.startswith(path.name + ".")
                }
        except FileNotFoundError:
            return {}

    def _refusal(self, event: str, args: tuple) -> Optional[str]:
        if event == "subprocess.Popen":
            executable, command, _cwd, env = args
            return self._launch_refusal(executable, command, env)
        if event == "open":
            path, mode, flags = args  # mode is None from os.open
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")
                      or isinstance(flags, int) and bool(flags & self._OPEN_WRITE_FLAGS))
            paths = (path,) if writes else ()
        else:
            paths = tuple(args[i] for i in self._WRITE_EVENTS[event])
        for path in paths:
            if not isinstance(path, int):  # a descriptor was audited when it was opened
                path = os.path.abspath(os.fsdecode(path))
                if self._is_protected(path):
                    return f"{event} {path}"
        return None

    def _launch_refusal(self, executable, command, env) -> Optional[str]:
        if isinstance(command, (str, bytes, os.PathLike)):
            command = [command]
        words = [os.fsdecode(word) for word in command]

        def is_app_module(word: str) -> bool:
            module = word[:-3] if word.endswith(".py") else word
            return module.replace("\\", "/").replace("/", ".").endswith(self._APP_MODULES)

        programs = {os.path.basename(os.fsdecode(executable or words[0])), os.path.basename(words[0])}
        if not (programs & set(self._APP_SCRIPTS) or any(is_app_module(word) for word in words)):
            return None
        home = (os.environ if env is None else env).get("HOME") or self.home
        root = os.path.abspath(os.path.join(os.fsdecode(home), self._under_home))
        if not self._is_protected(root):
            return None
        return f"subprocess.Popen {' '.join(words)} (its HOME puts its data folder at {root})"

    def _is_protected(self, path: str) -> bool:
        return any(path == prefix or path.startswith(prefix + os.sep) for prefix in self._prefixes)


# Installed at import, so collection is covered too; an audit hook cannot be removed.
data_root_guard = DataRootGuard(PRODUCTION_DEFAULT_OUTPUT_PATH, PRODUCTION_STATUS_FILE_PATH.parent)
sys.addaudithook(data_root_guard)


@pytest.fixture(autouse=True)
def guard_the_operator_data_root():
    """Fail any test that tried to write under the operator's folders."""
    before = data_root_guard.snapshot()
    yield
    data_root_guard.fail_on_refusals(before)


def pytest_sessionfinish(session, exitstatus):
    """Fail the run on a refusal that no test's check saw.

    A session fixture's teardown, or a thread still running, can try after the
    last test's teardown.
    """
    refused = data_root_guard.take_refused()
    if not refused:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("")  # past the progress line
        reporter.write_line(
            "tried to write under the operator's folders after the last test's check,"
            " and was refused:", red=True)
        for what in refused:
            reporter.write_line(f"  {what}", red=True)
    if session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def simulate_get_perf_now():
    global fake_perf_now
    fake_perf_now += 1e-9  # convenience, so that any call to it will get a different value than the previous
    return fake_perf_now


def get_current_simulate_perf_now():
    return fake_perf_now


def increase_simulate_perf_now(delay: float = 60, refresh_func: Optional[Callable] = None):
    global fake_perf_now
    if delay > 1:
        # eventually try to help mitigate possible issue with background thread(s) doing sleep and
        # checking get_perf_now() vs some previous saved perf_now.
        while delay > 1:
            fake_perf_now += 0.5
            delay -= 0.5
            # but this does not really solve the issue, this is more for emphase it
    fake_perf_now += delay


# for small diff of timers delay:
class AlmostEqualFloat(float):
    def __eq__(self, other):
        return abs(self - other) < 0.01


def release_multiprocessing_resources(app):
    """Close the multiprocessing resources an AppModel opens in __init__.

    AppModel.__init__ starts a multiprocessing Manager and two mp Queues, and
    every VideoCaptureModel it builds adds one more. Nothing closes them:
    on_close() leaves the message queue open on purpose ("do not close to allow
    multiple on_close() calls") and its manager shutdown is commented out, and
    the mocked fixture cannot call on_close() at all.

    Each test therefore leaked about 13 descriptors. Measured on the rig, a full
    run grew from 12 open descriptors to 1106, past the default 1024 soft limit,
    and about 37 unrelated tests near the end failed with OSError: [Errno 24]
    Too many open files. Each of them passes on its own, which is what made
    exhaustion look like flakiness.

    The releases have to be explicit. Measured on this interpreter:

      Queue.close()                      frees 1 of the pipe's 2 descriptors
      Queue._reader/_writer.close()      frees both
      Manager.shutdown()                 frees 0
      Manager.shutdown() + _process.close()  frees both

    The remainder is left to garbage collection, which never runs here because
    the AppModel graph stays reachable through process-global observers.

    Cleanup failures are swallowed: this runs in fixture teardown, where raising
    would replace the real test result with a teardown error.
    """
    # The intertrial worker thread holds the coordinator, whose result callback is
    # a bound method of the AppModel. While it runs, the whole AppModel graph stays
    # reachable and nothing it owns is ever collected.
    coordinator = getattr(app, "_intertrial_analysis", None)
    if coordinator is not None:
        try:
            coordinator.close()
        except Exception:
            pass
    # The session recorder's log handler sits on the root logger, which pins the
    # recorder, and through its observers the AppModel, for the rest of the run.
    recorder = getattr(app, "_session_data_recorder", None)
    log_handler = getattr(recorder, "_log_handler", None)
    if log_handler is not None:
        logging.getLogger().removeHandler(log_handler)

    message_queue = getattr(app, "_multiproc_msg_queue", None)
    thread = getattr(app, "_handle_proc_msg_thread", None)
    if message_queue is not None and thread is not None and thread.is_alive():
        # The thread blocks in queue.get(). Closing the read end underneath it
        # raises EOFError, which pytest reports as an unhandled thread
        # exception, so send the same sentinel on_close() uses and let it
        # finish first.
        try:
            message_queue.put(None)
            thread.join(5)
        except Exception:
            pass
        if thread.is_alive():
            # Still blocked. Leave this one open rather than trade two
            # descriptors for a spurious warning on every test.
            message_queue = None

    queues = [
        message_queue,
        getattr(app, "_stim_direct_trigger_queue", None),
    ]
    for camera in getattr(app, "_cameras", None) or ():
        queues.append(getattr(camera, "_video_command_queue", None))
        # The process-wide NotificationCenter holds each camera's trigger observer,
        # and the camera holds the AppModel's preferences; on_close() removes it.
        try:
            NotificationCenter.default_center().remove_observer(
                TriggerNotification.CAPTURE_ID, camera._on_trigger,
            )
        except Exception:
            pass

    for mp_queue in queues:
        if mp_queue is None:
            continue
        try:
            # A feeder thread can hold a queue open indefinitely when a test
            # left an unflushed item in it, so do not wait for it.
            mp_queue.cancel_join_thread()
        except Exception:
            pass
        for attribute in ("_reader", "_writer"):
            connection = getattr(mp_queue, attribute, None)
            if connection is None:
                continue
            try:
                connection.close()
            except Exception:
                pass
        try:
            mp_queue.close()
        except Exception:
            pass

    manager = getattr(app, "_mp_manager", None)
    if manager is None:
        return
    try:
        manager.shutdown()
    except Exception:
        pass
    process = getattr(manager, "_process", None)
    if process is not None:
        try:
            process.join(5)
            process.close()
        except Exception:
            pass
    # Every proxy of this manager shares one client socket per thread, cached in a
    # thread-local that outlives the shutdown. The fixture's own thread made it.
    local_and_ids = multiprocessing.managers.BaseProxy._address_to_local.pop(
        getattr(manager, "address", None), None,
    )
    connection = getattr(local_and_ids[0], "connection", None) if local_and_ids else None
    if connection is not None:
        del local_and_ids[0].connection
        try:
            connection.close()
        except Exception:
            pass


@pytest.fixture
def mock_get_perf_now(monkeypatch):
    global fake_perf_now
    fake_perf_now = 0
    monkeypatch.setattr(reachaq.core, "_get_perf_now", simulate_get_perf_now)


@pytest.fixture(autouse=True)
def auto_close_plot_processes(monkeypatch):
    """Close every analysis and laser plot worker a test started.

    The panels start one per view and only their on_close() stops it; a test that
    drops a panel without it left the worker spinning on its 1 ms poll for the rest
    of the run. A full run collected dozens, enough CPU load to starve the CAN
    command thread in timing-sensitive tests.
    """
    from reachaq.app.model.analysis_plot_process import AnalysisPlotProcess
    from reachaq.app.model.laser_plot_process import LaserPlotProcess

    started = []
    for facade_class in (AnalysisPlotProcess, LaserPlotProcess):
        def tracking_init(self, *args, _original=facade_class.__init__, **kwargs):
            _original(self, *args, **kwargs)
            started.append(self)

        monkeypatch.setattr(facade_class, "__init__", tracking_init)
    yield
    for facade in started:
        try:
            facade.close()  # idempotent: a closed facade returns at once
        except Exception:
            logger.exception("closing a plot process left by the test failed")


@pytest.fixture(autouse=True)
def auto_close_event_manager():
    # allow to close the EventManager and have its worker thread exits gracefully (on each end of test case)
    yield
    EventManager.try_close_default()


@pytest.fixture(autouse=True, scope="session")
def auto_set_misc_log_level():
    # some logger we don't want too verbose in any case
    logging.getLogger('transitions').setLevel(logging.INFO)


@pytest.fixture(autouse=True)
def motor_config(monkeypatch):
    monkeypatch.setattr(MotorConfigurationFile, "DEFAULT_LOCATION",
                        repo_root_tests_subdir.joinpath(MotorConfigurationFile.DEFAULT_LOCATION.name))
    monkeypatch.setattr(CompoundMovements, "DEFAULT_LOCATION",
                        repo_root_tests_subdir.joinpath(CompoundMovements.DEFAULT_LOCATION.name))


@pytest.fixture
def project_info(tmp_path) -> ProjectInfo:
    root = tmp_path.joinpath("root")
    root.mkdir()
    prj = ProjectInfo(root=root.as_posix())
    return prj


@pytest.fixture(autouse=True)
def diamond_config_path(monkeypatch):
    path = repo_root_tests_subdir.joinpath("diamond_triangle_offset.yaml")
    monkeypatch.setattr(DiamondTriangleOffsetConfig, "DEFAULT_CONFIG_PATH", path)
    assert DiamondTriangleOffsetConfig.DEFAULT_CONFIG_PATH is path
    return path


@pytest.fixture
def diamond_triangle_config(diamond_config_path) -> DiamondTriangleOffsetConfig:
    return DiamondTriangleOffsetConfig.load_config(diamond_config_path)



@pytest.fixture
def trainer_config_dir(tmp_path):
    cfg_dir = tmp_path.joinpath("reachAQ")
    cfg_dir.mkdir()
    return cfg_dir


@pytest.fixture
def animals_dir(tmp_path):
    path = tmp_path.joinpath("animals")
    path.mkdir()
    return path


@pytest.fixture
def settings_ini_path(tmp_path):
    return tmp_path.joinpath("settings.ini")


@pytest.fixture
def user_pref(
    tmp_path,
    trainer_config_dir,
    animals_dir,
    settings_ini_path,
) -> UserPreferences:  # noqa
    pref = UserPreferences(settings_file_path=settings_ini_path)
    pref.configuration_location = trainer_config_dir
    pref.animal_location = animals_dir
    p = tmp_path.joinpath("logs")
    p.mkdir()
    pref.log_location = p
    pref.log_level = int(verboselogs.VERBOSE)
    return pref


def collect_log_queue_to_caplog(log_queue):
    # Drain the queue after the process completes and inject into caplog
    while not log_queue.empty():
        record = log_queue.get()
        logging.getLogger(record.name).handle(record)


@pytest.fixture
def capture_multiprocess_logs(caplog) -> multiprocessing.Queue:  # noqa
    """Listens to a multiprocessing queue and forwards entries to caplog."""
    log_queue = multiprocessing.Queue()
    try:
        yield log_queue  # noqa
    finally:
        collect_log_queue_to_caplog(log_queue)
        log_queue.close()


@pytest.fixture
def make_log_dict_multiproc(capture_multiprocess_logs, monkeypatch):
    def wrapped_make_log_dict():
        return {
            'version': 1,
            'disable_existing_loggers': False,
            'handlers': {
                'queue': {
                    'class': 'reachaq.core.logging.WithThreadIdQueueHandler',
                    'queue': capture_multiprocess_logs,
                    'level': logging.NOTSET,  # pass everything to the listener
                }
            },
            # root logger is here:
            'root': {
                'handlers': ['queue'],
                # with its own level here:
                'level': logging.NOTSET,  # root_log_level,
                # FORCE NOTSET to relay everything so that file handler can properly get DEBUG as well
            },
            # but eventual level of other loggers have to be defined here:
            'loggers': copy.deepcopy(reachaq.core.logging._limit_loggers_level),  # noqa
        }
    return wrapped_make_log_dict


##


def property_value_save_transitions(old_value, new_value, *, transitions: List[Any]):
    """Helper to record the transitions of value of a property
    Also ensure/assert that the transitions are consistent.
    """
    if len(transitions) > 0:
        assert transitions[-1] == old_value
        assert new_value != old_value
    transitions.append(new_value)


@pytest.fixture(scope='session', autouse=True)
def _disable_timers():
    def disabled_daemon_timer(delay, func):
        # raise RuntimeError(f"Disabled daemon timer {delay} -> {func}")
        logging.warning("DaemonTimer disabled for delay=%s @ %s", delay, func)
        timer = mock.create_autospec(DaemonTimer)
        # for some reason the finished event isn't present on the mocks, despite the autospec. so set it:
        mock_finished = timer.finished = mock.create_autospec(threading.Event)
        mock_finished.is_set.return_value = True
        return timer
    with mock.patch(f"{DaemonTimer.__module__}.{DaemonTimer.__name__}", new=disabled_daemon_timer):
        yield


@pytest.fixture
def pellet_device() -> PelletDeviceProtocol:
    device = mock.create_autospec(PelletDeviceProtocol)
    device.refuse_shift_outside_travel.return_value = False  # no travel configured
    return device


@pytest.fixture
def pose_algo():
    return PoseAlgorithm()


class VoidInference(InferenceProtocol):

    def __init__(self):
        super().__init__()
        self._stop_recorded_event = threading.Event()  # noqa
        # AppModel.reload_calib reads these off the inference model, as InferenceModel
        # has them, and every configuration load reloads the 3D calibration.
        self.model_location = None
        self.pose_parts = []

    @property
    def stop_recorded_event(self) -> synchronize.Event:
        # still required,
        # could maye be added to InferenceProtocol, which is more actually InferenceBase class...
        return self._stop_recorded_event


@pytest.fixture
def inference() -> VoidInference:
    inference = VoidInference()
    inference.status = InferenceStatus.live
    yield inference
    # inference.terminate()


@pytest.fixture
def system_msg_queue():
    # Unused
    q = queue.Queue()
    try:
        yield q
    finally:
        logging.info("system msg qsize after use: %s", q.qsize())
        while True:
            try:
                q.get_nowait()
                q.task_done()
            except queue.Empty:
                break
        q.join()


@pytest.fixture
def sensor_analysis(mock_get_perf_now) -> ReachAnalysis:
    s = ReachAnalysis()
    try:
        yield s
    finally:
        s.stop()


@pytest.fixture
def system_msg_handler(system_msg_queue, sensor_analysis):
    # Unused
    handler = SystemMessageHandler(system_msg_queue)
    handler.start()
    try:
        yield handler
    finally:
        handler.request_terminate()
        handler.wait_terminated()


class FakeMsgQueue:

    def put_nowait(self, item):
        pass
    def put(self, *args, **kwargs):
        pass
    def get(self, *args, **kwargs):
        raise RuntimeError("not supposed to happen")
    def get_nowait(self):
        raise RuntimeError("not supposed to happen")


class FakeSystemMsgHandler(SystemMessageHandler):

    def __init__(self, input_queue):
        super().__init__(input_queue)

    def start(self):
        pass

    def request_terminate(self):
        pass

    def wait_terminated(self):
        pass


@pytest.fixture
def fake_msg_queue():
    return FakeMsgQueue()


@pytest.fixture
def fake_system_msg_handler(fake_msg_queue, sensor_analysis):
    return FakeSystemMsgHandler(fake_msg_queue)


@pytest.fixture
def machine(project_info, pellet_device, inference, sensor_analysis, monkeypatch, mock_get_perf_now, fake_system_msg_handler) -> SystemMachine:
    # Disable algo handler thread
    assert BehaviorAlgorithm._no_handler_thread is False
    monkeypatch.setattr(BehaviorAlgorithm, "_no_handler_thread", True)
    assert BehaviorAlgorithm._no_handler_thread is True

    del mock_get_perf_now  # not needed here, only used for side effect
    #
    inference.project = project_info
    #
    machine = SystemMachine(
        pellet_device=pellet_device,
        analysis=sensor_analysis,
        inference=inference,
        project_info=project_info,
        msg_handler=fake_system_msg_handler,
    )
    algo = machine.algorithm
    # most tests rely on:
    cfg = algo.pellet_delivery_config
    cfg.is_enabled = True
    cfg.is_pellet_cover_enabled = True
    cfg.pellet_send_wait_delay = 0
    algo.record_prebuffer_duration = 0
    algo.pellet_uncover_delay = 0
    algo.pellet_uncover_y_dcs = -math.inf
    algo.session_minimum_duration = 0  # needed for most current tests
    # might be needed to reset:
    algo.capture_status = CaptureProcessStatus.RUNNING
    algo.status = BehaviorAlgoStatus.RUNNING
    # State-machine unit tests exercise individual transitions without building
    # a complete recording session. Session-bound automation gating is covered
    # separately by behavior_algo_test.
    monkeypatch.setattr(algo, "_pellet_automation_enabled_for_session", lambda: True)
    machine.pellet.state = PelletState.monitoring  # force monitoring for current tests
    return machine


class FifoExitStack(contextlib.ExitStack):
    _exit_callbacks: collections.deque

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._exit_callbacks = collections.deque(reversed(list(self._exit_callbacks)))
        super().__exit__(exc_type, exc_val, exc_tb)


class MockSystemMachine:
    """Allow make test case on a fully prepared 'SystemMachine' instance, with many helper methods included"""

    def _init(self, machine: SystemMachine):
        self._machine: SystemMachine = machine
        self.project = machine.project
        # register state_changed (and system_state_changed for algo at end) transition recorder,
        # so that can be used to ensure/assert that the given states have passed through all the desired values,
        # and in any desired specific order - or not.
        self.machine_state_trans = []
        machine.events.state_changed += partial(
            property_value_save_transitions, transitions=self.machine_state_trans)
        self.pellet_state_trans = []
        self.pellet.events.state_changed += partial(
            property_value_save_transitions, transitions=self.pellet_state_trans)
        self.intersession_state_trans = []
        machine.intersession.events.state_changed += partial(
            property_value_save_transitions, transitions=self.intersession_state_trans)
        self._pose_response_idx = 0

    increment_perf_now = staticmethod(increase_simulate_perf_now)

    get_current_perf_now = staticmethod(get_current_simulate_perf_now)

    @pytest.fixture(autouse=True)
    def machine(self, machine: SystemMachine) -> SystemMachine:  # noqa
        self._init(machine)
        yield machine  # noqa

    @property
    def system_machine(self) -> SystemMachine:
        return self._machine

    @property
    def algo(self):
        return self._machine.algorithm

    @property
    def sensor_analysis(self):
        return self._machine.analysis

    @property
    def inference(self) -> InferenceProtocol:
        return self._machine._inference

    @property
    def pellet(self):
        return self._machine.pellet

    @property
    def msg_handler(self) -> MessageHandler:
        return self._machine._msg_handler

    @property
    def pellet_dev(self) -> Union[mock.MagicMock, PelletDeviceProtocol]:
        return self._machine._pellet_device

    #

    def start_recording_session(self, set_recording_status: bool = False):
        algo = self.algo
        assert not algo.is_in_session
        assert self._machine.state == SystemState.ready
        algo.start_session(reason="manual")
        if set_recording_status:
            algo.set_capture_status(CaptureProcessStatus.RECORDING)
        # assert algo.is_in_session
        assert self._machine.state == SystemState.ready

    def stop_recording_session(self):
        if self.algo.is_in_session:
            self.algo.end_capture_session(reason=RecordingEndingReason.MANUAL_STOP)

    @contextlib.contextmanager
    def patch_timer(self, place, new=None) -> ContextManager[Union[mock.MagicMock, DaemonTimer]]:  # noqa
        kw = {"autospec": DaemonTimer} if new is None else {"new": new}
        with mock.patch(place, **kw) as mock_t:
            # for some reason the finished event isn't present on the mocks, despite the autospec. so set it:
            mock_finished = mock_t.return_value.finished = mock.create_autospec(threading.Event)
            mock_finished.is_set.return_value = False
            yield mock_t  # noqa

    @contextlib.contextmanager
    def mock_intersession_analysis(
        self,
        results: Optional[IntersessionResponse] = None,
        *,
        segmentation_ok: bool = True,
        detection_ok: bool = True,
        concurrent_func: Optional[Callable] = None,
        project: Optional[ProjectInfo] = None,
        stack: Optional["FifoExitStack"] = None,
    ):
        """Allow fake fully 1 intersession/trial analysis (segmentation+detection)"""
        if results is None:
            results = IntersessionResponse()
        results: IntersessionResponse
        if project is None:
            project = self._machine.project.to_local_value()
        if stack is None:
            r_stack = FifoExitStack()
        else:
            r_stack = stack

        @contextlib.contextmanager
        def doit(stack):
            stack.enter_context(self.mock_perform_segmentation())
            logger.info("prepared stack for mock_perform_segmentation")
            yield
            if segmentation_ok:
                stack.enter_context(self.mock_perform_detection())
                logger.info("prepared stack for mock_perform_detection")
            if concurrent_func is not None:
                concurrent_func()
            self.mock_complete_segmentation(segmentation_ok)
            if detection_ok:
                logger.info("sending detection_result_ready")
                self.inference.detection_result_ready(project, results)
            self.mock_complete_detection(detection_ok)
        if r_stack is stack:
            r_stack.enter_context(doit(r_stack))
            yield
        else:
            with r_stack:
                r_stack.enter_context(doit(r_stack))
                yield

    @contextlib.contextmanager
    def mock_perform_segmentation(self):
        """Mock the inference.perform_segmentation() method"""
        with mock.patch.object(self.inference, 'perform_segmentation') as m_seg:
            yield m_seg

    def mock_complete_segmentation(self, success: bool):
        seg_cfg = self._machine.intersession._segmentation_configuration
        logger.info("calling segmentation complete")
        assert seg_cfg is not None
        seg_cfg.complete(success)

    @contextlib.contextmanager
    def mock_perform_detection(self):
        """Mock the inference.perform_detection() method"""
        with mock.patch.object(self.inference, 'perform_detection') as m_det:
            yield m_det

    def mock_complete_detection(self, success: bool):
        det_cfg = self._machine.intersession._detection_configuration
        assert det_cfg is not None
        det_cfg.complete(success)

    def mock_pose_response(
        self,
        *,
        pellet_seen: bool,
        mouse_seen: bool=False,
        triangle_seen: bool=True,
        diamond_seen: bool=True,
        ack_pellet: bool=False,
    ):
        """Send/trigger a PoseResponse via pose_algorithm.pose_changed event"""
        parts_flag = {
            "Pellet": pellet_seen,
            "Tongue": mouse_seen,
            "Nose": mouse_seen,
            "Triangle": triangle_seen,
            "Diamond": diamond_seen,
        }
        parts_flags = (parts_flag, parts_flag, parts_flag)
        self._pose_response_idx += 1
        response = PoseResponse(sequence=self._pose_response_idx, parts_flags=parts_flags, locations=[])
        self.inference.pose_response_ready(response)
        if self.pellet._api_status_token is not None and ack_pellet:
            self.pellet._pellet_device_ack_received(self.pellet._api_status_token)

    def expect_cover_command(self):
        # An explicit cover command should have been set.  Should be in covering state and have an ack from the command.
        assert self.pellet.state == PelletState.covering
        self.mock_pellet_ack()

    def mock_pellet_ack(self, until_none: bool=False, max_limit: int=45):
        """Ack the previous sent pellet command"""
        cur_ack = 0
        while True:
            token = self.pellet._api_status_token
            if token is None:
                break
            cur_ack += 1
            self.increment_perf_now(1e-9)
            self.pellet._pellet_device_ack_received(token)
            if not until_none:
                break
            if cur_ack > max_limit:
                raise RuntimeError("Too many consecutive pellet ack")

    def mock_pellet_missing(self, mouse_seen: bool = False):
        self.mock_pose_response(pellet_seen=False, mouse_seen=mouse_seen)
        # make sure we are beyond the required pellet missing time:
        self.increment_perf_now(self._machine.algorithm.pellet_missing_time + 1e-9)
        self.mock_pose_response(pellet_seen=False, mouse_seen=mouse_seen)

    def make_recording_aged_enough(self):
        algo = self._machine.algorithm
        algo.capture_status = CaptureProcessStatus.RECORDING
        p_now = get_current_simulate_perf_now()
        algo.project.start_record_timestamp = p_now


@pytest.fixture
def mock_system(machine) -> MockSystemMachine:
    """Allow use BaseSystemMachineTest instance helper methods in a simple function test, without having to subclass,
    just use the 'mock_system' fixture"""
    instance = MockSystemMachine()
    # instance.machine_(machine)  # pytest fixture refuse direct call, so:
    instance._init(machine)
    return instance


@pytest.fixture
def hardware_model(fake_system_msg_handler, sensor_analysis) -> HardwareModel:
    return HardwareModel(fake_system_msg_handler)


@pytest.fixture
def behavior_model(sensor_analysis, fake_system_msg_handler, hardware_model, inference) -> BehaviorModel:
    return BehaviorModel(fake_system_msg_handler, sensor_analysis, hardware_model, inference)
