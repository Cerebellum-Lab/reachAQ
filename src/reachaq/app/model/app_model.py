import contextlib
import copy
import csv
import ctypes
import dataclasses
import enum
import functools
import getpass
import hashlib
import json
import logging
import math
import os
import pickle
import queue
import re
import shlex
import shutil
import subprocess
import threading
import sys
import time
import urllib.parse
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone, date, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Callable, Any, Union, ClassVar, Protocol, Tuple, Mapping, Sequence

import numpy as np
import yaml

from reachaq.core.api import ApiDetectorKind, ApiTrainingMode, \
    ApiSystemConfiguration, ApiApplicationMode, ApiCommand, ApiCommandRequestErrorKind

from reachaq.core import (
    ObservableObject,
    EventManager,
    SystemMessageHandler,
    SystemConfiguration,
    CameraId,
    CameraConfiguration,
    PersistenceConfiguration,
    HardwareConfiguration,
    LaserSystemConfiguration,
    NidaqPortConfiguration,
    NidaqSignalStreamConfiguration,
    Notification,
    NotificationCenter,
    TriggerNotification,
    SystemCommandKind,
    SystemStatusMessageKind,
    Offset3DTuple,
    get_perf_now,
)
from reachaq.core import (
    AnimalSubject,
    ExternalAnimalRecord,
    ExternalIdentity,
    FixedArrayMultiQueue,
    normalize_rfid,
)
from reachaq.core.configuration.json_compat import SystemConfigurationJSONEncoder
from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.core.interfaces import RecordingEndingReason, CaptureAnalysisResult
from reachaq.core.project import ProjectInfo, ProjectDependentProtocol
from reachaq.core.config_directory import DEFAULT_CONFIG_DIR
from reachaq.core.configuration import SystemConfigurationDumper, DEFAULT_3D_CALIB_DIR_NAME
from reachaq.core.multiproc import no_op_timer
from reachaq.core.simulation import is_simulation
from reachaq.core.logging import (
    ALWAYS_CONSOLE_LOG_ATTRIBUTE,
    get_verbose_logger,
    log_hardware_initialization,
    register_fatal_exception_callback,
    set_log_location,
    unregister_fatal_exception_callback,
)
from reachaq.core.analysis import ReachAnalysis
from reachaq.device.device_interface import tone_confirmation_frequency
from reachaq.core.multiproc import (
    get_mp_ctx, get_nidaq_mp_ctx, make_daemon_timer, DaemonTimer,
)
from reachaq.core.pose_elements import SceneElement
from reachaq.core.project.project_info import DATE_TIME_FORMAT
from reachaq.video import VideoRecordMode
from reachaq.video.video_manager import CameraKind

from reachaq.inference import (
    PoseAlgorithm,
    InferenceStatus,
    PoseResponse,
    calibration_FLIR,
)
from reachaq.inference.backend_selection import (
    available_backends,
    confidence_threshold,
    pre_validate_model,
    selected_backend,
)
from reachaq.inference.analysis import IntersessionResponse
from reachaq.inference.config import load_calib_stereo_params
from reachaq.inference.analysis.prepare_jetson_data import DEFAULT_CAM_OFFSET_FILE_NAME
from reachaq.inference.multires_calibration.geometry import PresetGeometry
from reachaq.inference.multires_calibration.library import (
    ACTIVE_FILE,
    DECISIONS_FILE,
    active_folder_id,
    active_id,
    current_offsets_path,
    derived_root,
    entry_path,
    fit_lineage,
    has_entries,
    import_existing,
    is_legacy_entry,
    latest_decision,
    legacy_folder_name,
    library_root,
    pointer_id,
    read_settings,
    set_active,
    settings_path,
    update_settings,
    write_offsets,
)
from reachaq.inference.multires_calibration.store import (
    INDEX_FILE,
    CalibrationGeometryError,
    CalibrationResolutionError,
    CalibrationIndex,
    LoadedPreset,
    calibration_created,
    is_multires_calibration,
    load_index,
    load_preset,
    load_preset_set,
    load_sensor_fit,
)
from reachaq.core.configuration.camera_order import (
    CameraOrder,
    apply_camera_ids,
    assign_camera_ids,
    slot_label,
    camera_key,
    camera_order_position,
    legacy_nickname,
    order_keys,
    suggest_left_to_right,
)
from reachaq.inference.multires_calibration.products import motor_to_inference_signs
from reachaq.inference.analysis.offline_3d import load_anipose_toml
from reachaq.inference.pose_algorithm import parse_seen_policy
from reachaq.inference.triangulation import (
    MIN_VIEWS_SETTING, LiveCamera, is_motor_frame, oriented_transform, parse_min_views)

from reachaq.core.capture import CaptureProcessStatus

from reachaq.behavior.behavior_algorithm import BehaviorAlgoProps, BehaviorAlgoStatus
from reachaq.behavior import (
    AttemptAssignmentPolicy,
    BehaviorAlgorithm,
    InferenceProtocol,
    IntersessionMachine,
    IntersessionState,
    PelletTrialLedger,
    RetrySettingsPolicy,
    SystemMachine,
    TrialAccountingConfiguration,
    TrialCountBasis,
    TrialOutcome,
)

from reachaq.behavior.training import TrainingPlan, TrainingPhase, PlanRepository, PlanInfo, LoadProgressResult
from reachaq.behavior.training.schema import JitterPelletTarget, MovePelletTarget

from reachaq.core.api import (
    RpcService,
    ApiCommandRequest,
    ApiCommandRequestResponse,
    ApiCommandRequestResult,
    ApiEventKind,
)

from reachaq.app.model.app_model_status import AppModelStatus, SessionRecordingStatus
from reachaq.app.model.api_status import ReachAQSystemStatus
from reachaq.app.model.session_api_publisher import SessionApiPublisher
from reachaq.app.model.pellet_cycle_controller import (
    PelletCycleController,
    offset_record,
)
from reachaq.app.model.recording_session_controller import (
    RecordingSessionController,
    SessionGeneration,
)
from reachaq.app.model.camera_recording_validation import (
    ClosedVideoValidation,
    closed_video_timeout_seconds,
    validate_closed_video,
)
from reachaq.app.model.capture_binning import (
    apply_capture_binning,
    capture_binning_available,
    common_capture_binning,
)
from reachaq.app.model.calibration_geometry import (
    NOT_IN_CALIBRATION,
    CameraMatch,
    camera_serial,
    live_inference_geometry,
    match_cameras,
)
from reachaq.app.model import reference_image_check
from reachaq.app.model.camera_timing_alignment import (
    CameraTimestampInput,
    align_camera_timestamp_files,
)
from reachaq.app.model.acquisition_controller import AcquisitionController
from reachaq.app.model.intertrial_send_gate import InterTrialSendGate
from reachaq.app.model.send_block_reasons import SendBlockReasons


# The name intertrial analysis holds the pellet send under. Inter-trial timing
# holds under its own name, so neither releases the other.
INTERTRIAL_ANALYSIS_BLOCK_NAME = "intertrial_analysis"
# The name a training plan's between-trials pause holds the pellet send under.
TRAINING_PAUSE_BLOCK_NAME = "training_plan_pause"
from reachaq.app.model.coordinate_model import CoordinateModel
from reachaq.app.model.dcs_state import (
    DCS_FILE_UNUSABLE, ORDERED_PROTOCOL_DCS_BLOCKER, SETTINGS_UNREADABLE, STAGE_SCALE_SETTING,
    STALE_RECORDING_BLOCKER, DcsState, dcs_usability, same_fit_ids, unreadable_settings,
)
from reachaq.version import __version__ as app_version
from reachaq.app.model.helpers import first_line, get_config_location
from reachaq.app.model.hardware_model import HardwareModel, operator_action
from reachaq.app.model.inference_model import InferenceModel
from reachaq.app.model.laser_model import (
    PROTOCOL_LASER_ARM_WINDOW_S,
    LaserModel,
    wait_until_cancelled_ends,
)
from reachaq.device import (
    CanFailure,
    CanTransportConfiguration,
    LaserCalibrationRamp,
    LaserControllerStillClosing,
)
from reachaq.device.laser import LaserStreamClockLost
from reachaq.app.model.hardware_scan import HardwareScanEntry, scan_can_adapters, scan_gpus
from reachaq.app.model.hardware_tracking import HardwareEvent, HardwareEventLog, HardwareTracker
from reachaq.app.model.nidaq_discovery import device_name_from_channel, discover_nidaq_devices
from reachaq.app.model.nidaq_channel_plan import build_nidaq_acquisition_configuration
from reachaq.app.model.nidaq_validation import (
    chassis_identification_note,
    require_valid_nidaq_configuration,
    refused_plan_clock_source,
)
from reachaq.app.model.nidaq_wiring_verification import (
    WiringVerification,
    summarize as summarize_nidaq_wiring,
)
from reachaq.app.model.nidaq_signal_monitor_model import NidaqSignalMonitorModel
from reachaq.app.model.nidaq_stream_autostart import NidaqStreamAutoStart
from reachaq.app.model.pose_training_model import (
    PoseTrainingModel,
    last_deploy,
    record_deploy,
)
from reachaq.app.model.nidaq_timing import (
    remap_nidaq_physical_channel,
    resolve_nidaq_device_aliases,
)
from reachaq.app.model.rfid_resolution import (
    RfidResolution,
    RfidResolutionKind,
)
from reachaq.app.model.animal_metadata_sync import AnimalMetadataSyncService
from reachaq.app.model.animal_reconciliation import (
    AnimalReconciliationChoices,
    reconcile_animals,
)
from reachaq.app.model.animal_registry import AnimalRegistry
from reachaq.app.model.rfid_metadata_controller import (
    RfidMetadataController,
    lookup_rfid,
)
from reachaq.app.model.animal_sources.config import (
    build_source,
    load_source_configuration,
    publish_target,
)
from reachaq.app.model.session_data_recorder import SessionDataRecorder
from reachaq.app.model.session_telemetry import (
    SessionTelemetry,
    describe_latency_status,
    exact_session_capture,
)
from reachaq.app.model.stim_latency_budget import StimLatencyBudget
from reachaq.app.model.atomic_session_io import (
    atomic_publish_file,
    atomic_write_json,
    file_manifest_entry,
)
from reachaq.app.model.session_boundary import SessionBoundary
from reachaq.app.model.protocol_readiness import (
    STIM_CAMERA_REQUIRED,
    ProtocolRigConfiguration,
    ReadinessFinding,
    ReadinessLiveState,
    check_protocol_readiness,
    protocol_blocker_lines,
)
from reachaq.app.model.trial_protocol_repository import (
    TrialProtocolRepository,
)
from reachaq.app.model.trial_protocol_set_repository import (
    ExperimentCompositionRepository,
    TrialProtocolSetRepository,
)
from reachaq.app.model.experiment_compiler import compile_experiment, describe_compilation
from reachaq.app.model.trial_protocol_set import (
    ExperimentComposition,
    document_from_set,
    set_from_document,
)
from reachaq.app.model.stim_bench_test import (
    BenchRecipe,
    StimTestResult,
    bench_wait_seconds,
    refuse_reason,
)
from reachaq.app.model.stimulus_profile_repository import (
    StimulusProfileRepository,
    StimulusProfileLibrary,
)
from reachaq.app.model.session_validation_controller import (
    SessionValidationController,
)
from reachaq.app.model.trial_protocol_schedule import (
    StimulusAssignment,
    StimulusTrigger,
    TrialOverride,
    TrialProtocolDocument,
    ProtocolPatch,
    ProtocolScope,
    LaserTriggerRoute,
    TrialProtocolSchedule,
)
from reachaq.app.model.trial_action import (
    LaserPulseProfile,
    PreparedState,
    ToneProfile,
    TrialActionCompiler,
    TrialActionExecutor,
    TrialCompileContext,
)
from reachaq.app.model.laser_firing import amplitude_refusal, resolve_laser_firing
from reachaq.app.model.automatic_pellet_shift import (
    AutomaticPelletShiftController,
    AutomaticShiftPolicy,
    ReachPositionObservation,
)
from reachaq.app.model.session_stop_policy import (
    SessionStopConfiguration,
    SessionStopDecision,
    SessionStopEvaluation,
    SessionStopPolicy,
    SessionStopReason,
)
from reachaq.app.model.output_storage_monitor import (
    RecordingStorageMonitor,
    StorageSnapshot,
    preflight_storage,
)
from reachaq.app.model.intertrial_analysis import (
    AnalysisProgressionMode,
    IntertrialAnalysisCoordinator,
    IntertrialAnalysisRequest,
    IntertrialAnalysisResult,
    PelletPresence,
    analyze_tracking_window,
    classify_pellet_state,
)
from reachaq.app.model.reach_state_source import (
    LiveTrackingReachProvider,
    make_pellet_presence_provider,
    pellet_presence_source_from_environment,
    ReachStateConfiguration,
    ReachStateResolver,
)
from reachaq.app.model.live_tracking_buffer import (
    FrameTimelineAnchor,
    LiveTrackingBuffer,
    LiveTrackingSample,
)
from reachaq.app.model.subsystem_status import (
    SubsystemId,
    SubsystemState,
    SubsystemStatus,
)
from reachaq.app.model.trial_protocol_runner import TrialProtocolRunner
from reachaq.app.model.behavior_model import BehaviorModel
from reachaq.app.model.user_preferences import UserPreferences, get_default_animals_location
from reachaq.app.model.video_capture_model import (
    VideoCaptureModel,
    camera_source_binding_key,
    create_camera_list,
)

logger = get_verbose_logger(__name__)


#: Holders of the NI-DAQ input stream while the plan it acquires is replaced.
_CONFIGURATION_LOAD = "configuration load"
_DAQ_PORTS_UPDATE = "DAQ ports update"
#: Holder of the NI-DAQ input stream while a laser calibration ramp runs.
_LASER_CALIBRATION = "laser calibration"
_LASER_CALIBRATION_REASON = "a laser calibration ramp is running"
#: How long Record waits for a protocol check another thread is running. A
#: check of 5000 rows took 0.45 s on the reference rig's E-cores; the default
#: protocol has 15.
_PROTOCOL_CHECK_RECORD_WAIT_S = 2.0
#: How much longer than the ramp's own timeout closing waits for it.
_LASER_CALIBRATION_CLOSE_MARGIN_S = 5.0
#: How long closing then waits, after a forced close that failed, hung or
#: found the ramp's own thread closing, for the ramp to end: a ramp its
#: driver lets go tries to write the command back to its minimum itself.
_LASER_CALIBRATION_RAMP_END_WAIT_S = 2.0
#: How long any laser controller close is waited for: Stop's, a failed Run
#: start's and closing's of System Mode's controller, and the ramp's own and
#: closing's forced close of the ramp's. The ramp's close aborts its tasks,
#: waits up to 5 s for the ramp to let go of them, then tries to reset the
#: laser; the reset is refused, and the close raises, while the ramp still
#: holds the output.
_LASER_CONTROLLER_CLOSE_S = 15.0
#: What LASER says once an operator STOP closed it (AppModel.stop_laser_for_operator_stop).
_LASER_OPERATOR_STOP_REASON = "laser closed by STOP; Refresh Hardware reopens it"
#: How long stopping acquisition, or closing, waits for a session to be
#: stopped and saved before going on without it (Ben, 2026-11-23). Saving a
#: 45-minute session took 15.5 s on christielab10.
SESSION_SAVE_BEFORE_STOP_TIMEOUT_S = 120.0
#: Why laser work is refused while a controller close given up on is still
#: inside the driver.
_LASER_CLOSE_PENDING_REFUSAL = (
    "the laser controller is still closing after a driver hang; make the "
    "laser safe by hand, and restart reachAQ if this does not clear"
)
#: The same, for the calibration ramp's own controller.
_LASER_CALIBRATION_CLOSE_PENDING_REFUSAL = (
    "the laser calibration controller is still closing after a driver hang; "
    "make the laser safe by hand, and restart reachAQ if this does not clear"
)
#: Why laser work is refused while a controller close is still within its
#: bound.
_LASER_CLOSING_REFUSAL = "the laser controller is closing; wait for it to finish"
#: Why laser work is refused while what a finished close gave up on still
#: runs: `what` is "a laser operation", "the calibration ramp" or both.
_LASER_WORK_LEFT_REFUSAL = (
    "{what} the close gave up on is still running in the driver; make the "
    "laser safe by hand, and restart reachAQ if this does not clear"
)
#: Where the GUI's operator fixes a refused NI-DAQ plan.
_GUI_NIDAQ_PLAN_REMEDY = "fix it in Edit → Edit DAQ Ports"


class _BoundedClose:
    """A laser controller close, on a thread of its own, waited for with a bound.

    A close that hangs inside DAQmx does not make the laser safer, since its
    output stays driven either way, and waited for without a bound it held
    Stop, or reachAQ's exit, for as long as the driver did (controller ruling,
    2026-09-25). Daemon, so that a close that never returns does not hold
    the process open. One given up on keeps running, and says so when it
    ends (`on_late_finish`).
    """

    def __init__(self, close: Callable[[], object], name: str, *,
                 on_late_finish: Optional[Callable[["_BoundedClose"], None]] = None,
                 refusal: str = _LASER_CLOSE_PENDING_REFUSAL,
                 is_watch: bool = False):
        self.name = name
        #: Why laser work is refused while this one, given up on, has not ended.
        self.refusal = refusal
        #: Watching work a close left in the driver, not a close: it refuses
        #: laser work from the moment it is listed, and nothing waits for it
        #: as a close under way (_close_laser_within_bound).
        self.is_watch = is_watch
        self.result = None
        self.error: Optional[BaseException] = None
        self.done = threading.Event()
        self._close = close
        self._on_late_finish = on_late_finish
        self._lock = threading.Lock()
        self._given_up = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    @property
    def given_up(self) -> bool:
        """Whether run() stopped waiting for it before it ended."""
        with self._lock:
            return self._given_up

    def run(self, timeout: float) -> bool:
        """Start the close and wait up to `timeout`; whether it finished."""
        self._thread.start()
        if self.done.wait(timeout):
            return True
        with self._lock:
            if self.done.is_set():
                return True
            self._given_up = True
        return False

    def _run(self) -> None:
        try:
            self.result = self._close()
        except BaseException as error:
            # A BaseException too, as the pulse path stores one (N2): this is
            # the close's own daemon thread, nothing above it can act on one,
            # and the close's outcome must still be reported as a failure.
            self.error = error
            logger.exception("Failed to close the %s", self.name)
        finally:
            with self._lock:
                self.done.set()
                late = self._given_up
            if late and self._on_late_finish is not None:
                self._on_late_finish(self)

    def failure(self, timeout: float, finished: bool) -> str:
        """What went wrong, completing "The <name> ...", or empty if nothing.

        `finished` is what run() returned. Read from `done` afterwards, a
        close that ended just past the bound read as a clean one: nothing was
        reported, while its late finish said it had been given up on.
        """
        if not finished:
            return f"did not close within {timeout:.1f} s"
        if self.error is not None:
            return "failed to close ({})".format(
                first_line(self.error) or self.error.__class__.__name__)
        return ""


# A Preferences edit arrives per keystroke or spin-box step; its save waits
# this long after the last one, so a run of edits writes the file once.
_PREFERENCES_SAVE_DELAY_SECONDS = 0.5


# The app states in which the active calibration must not change, as set active names them.
_SET_ACTIVE_REFUSED_STATUSES = {
    AppModelStatus.CALIBRATION_3D: "a 3D calibration runs",
    AppModelStatus.CALIBRATION_DCS: "the coordinate system is calibrated",
}


def _serialized_session_configuration(method):
    """Serialize configuration changes against Record/Stop/Abort commands."""
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._session_lifecycle_command_lock:
            return method(self, *args, **kwargs)

    return wrapped


#: How a connected laser's status begins while that stream does not run.
_BOARD_LASER_OFF = "laser controller connected; board-triggered pulses are off"
#: How a laser that needs the NI-DAQ input stream's clock gets it back.
_BOARD_LASER_RECOVERY = (
    "Recording goes on without it. Board-triggered laser pulses are available "
    "again once the stream runs: stop the recording, then press Refresh Hardware.")


def _preparation_was_cancelled(executor, token) -> bool:
    """Whether Stop or Abort cancelled this generation's trial preparation.

    Never raises: it decides only how a failed preparation is reported.
    """
    try:
        current = executor.operation
        return (
            current is not None
            and current.state is PreparedState.CANCELLED
            and current.recipe.session_generation == token.generation
        )
    except Exception:
        return False


def _metadata_without_nonfinite_numbers(value):
    """Replace NaN/Infinity recursively so JSON and YAML stay portable."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {
            key: _metadata_without_nonfinite_numbers(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _metadata_without_nonfinite_numbers(item)
            for item in value
        ]
    return value


#: Schema 3 (2026-11-20) adds the calibration's cameras and identity by serial; readers keep 2.
# 4: cameras are camera1..N left to right (camera_order), each with its nickname, slot and role,
# and hardware.configured.cameraOrder records the order and whether the operator confirmed it.
METADATA_SCHEMA_VERSION = 4


def _local_naive(when: datetime) -> datetime:
    """`when` as a local time without a zone, as calibration times are kept."""
    return when.astimezone().replace(tzinfo=None) if when.tzinfo is not None else when


def _describe_geometry(g: PresetGeometry) -> str:
    return f"{g.name} at ROI offset ({g.offset_x}, {g.offset_y})"


def _camera_configured_metadata(camera) -> Dict[str, Any]:
    """What a session records about one camera's capture.

    Pose files are in the pixels of the frames inference receives
    (``inferenceShape``); the video is in the captured frame's pixels
    (``captureShape``). With a capture-binning preset the two differ by a
    whole factor, and these fields are how a reader maps one onto the other.
    """
    return {
        "previewEnabled": camera.is_enabled,
        "recordEnabled": camera.is_recording_enabled,
        "captureShape": list(camera.capture_shape),
        "inferenceShape": list(camera.shape),
        "captureBinning": camera.effective_capture_binning,
        "videoEncoder": camera.video_encoder if camera.is_recording_enabled else None,
    }


#: Why a camera is 2D only when there is no active 3D calibration at all.
NO_ACTIVE_CALIBRATION = "no active 3D calibration"
#: Why Calibrate Coordinate System is refused without an active 3D calibration.
DCS_NEEDS_CALIBRATION = ("Calibrate Coordinate System needs an active 3D calibration, and there is none:"
                         " make or activate a 3D calibration first")
#: The two cameras today's live 3D triangulates, by their calibration names.
_LIVE_PAIR = ("left", "right")
#: The key in <library>/settings.yaml, and the reason live 3D gives while it is switched off.
_LIVE_3D_SETTING = "live3d"
# How many live cameras live 3D uses (a format-3 calibration), and how pellet/mouse seen combine them.
_LIVE_3D_CAMERAS_SETTING = "live3dCameras"
_LIVE_3D_CAMERAS_DEFAULT = 6  # every calibrated live camera, as far as the maximum
_LIVE_3D_CAMERAS_MAX = 6
_LIVE_3D_CAMERAS_WARN_ABOVE = 3
_LIVE_SEEN_SETTING = "liveSeen"
LIVE_3D_OFF = "live 3D is off"
#: The cameras of a legacy calibration, which records no list: left and right, no serials.
_LEGACY_CAMERAS = (
    {"name": "left", "serial": None, "camera_id": 0, "calibrated": True, "reason": ""},
    {"name": "right", "serial": None, "camera_id": 1, "calibrated": True, "reason": ""},
)


@dataclasses.dataclass(frozen=True)
class SetupDifference:
    """The cameras selected for a recording against the active calibration's.

    `added`: selected cameras the calibration does not have. `removed`: calibrated cameras of
    the calibration that no configured camera is any more (by serial). `swapped`: selected
    cameras whose name the calibration has with another serial. These three need the
    operator's confirmation. `uncalibrated_off`: calibrated cameras present but not
    selected, which is only a passive note.
    """

    added: List[str]
    removed: List[str]
    swapped: List[str]
    uncalibrated_off: List[str]

    @property
    def differs(self) -> bool:
        return bool(self.added or self.removed or self.swapped)

    @property
    def confirmable(self) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
        """(added, removed, swapped): what the operator confirms, without the passive note."""
        return tuple(self.added), tuple(self.removed), tuple(self.swapped)


def _load_camera_offsets(
    calib_dir: Path, offsets_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, str]]]:
    """(the live 3D camera offsets for the calibration in `calib_dir`, or zero offsets when it
    has none; {name, sha256} of the file they came from, None for zero offsets).

    `offsets_path` is the file DCS keeps in force for that calibration
    (AppModel.camera_offsets_path), read first; a library entry imported from an older folder
    may hold its own copy, read next.

    DCS calibration (Calibrate Coordinate System) writes camera_offsets.pkl later, from
    the raw diamond position it measures with this calibration, so a freshly made
    calibration has none yet. Zero offsets keep live 3D running meanwhile. For a format-2
    calibration, the DCS configuration was then measured against another calibration
    (its calibration_id is not this one's), so refresh_dcs_state finds it STALE: the DCS
    consumers get no configuration, and Record is blocked, until DCS is redone, which
    writes this file. A legacy calibration has no id to compare, so a legacy folder
    without the file only gives zero offsets, and a valid DCS without an id stays VALID
    (one with an id is STALE under any legacy folder, dcs_state.py).
    """
    candidates = [calib_dir.joinpath(DEFAULT_CAM_OFFSET_FILE_NAME)]
    if offsets_path is not None and offsets_path not in candidates:
        candidates.insert(0, offsets_path)
    path_offsets = next((path for path in candidates if path.is_file()), None)
    if path_offsets is None:
        logger.warning("%s has no %s; live 3D uses zero camera offsets until DCS writes one",
                       calib_dir, DEFAULT_CAM_OFFSET_FILE_NAME)
        return {"x_off": 0.0, "y_off": 0.0, "z_off": 0.0}, None
    data = path_offsets.read_bytes()
    logger.info("live 3D camera offsets from %s", path_offsets)
    return pickle.loads(data), {"name": path_offsets.name, "sha256": hashlib.sha256(data).hexdigest()}


def _unreadable_settings(path: Path) -> Optional[str]:
    """dcs_state.unreadable_settings, looked up at call time (tests replace it here)."""
    return unreadable_settings(path)


def _readable_index(folder: Path) -> Optional[CalibrationIndex]:
    """The index of a format-2 calibration in `folder` that failed to load, if it still reads.

    A missing preset file does not make the index unreadable, and the index is what names
    the calibration in the session metadata. None for a legacy folder or a corrupt index.
    """
    try:
        return load_index(folder) if is_multires_calibration(folder) else None
    except (OSError, ValueError):
        return None


def _index_error(folder: Path) -> str:
    """Why the index of `folder` does not load, as load_index says it."""
    try:
        load_index(folder)
    except Exception as err:
        return str(err)
    return "it loads now"


def _unreadable_reason(folder: Optional[Path], error: str) -> Optional[str]:
    """Each camera's 2D-only reason while the active calibration in `folder` cannot be read:
    "the active calibration <id> could not be read: <error>", the id being the index's when
    it still reads, else the folder's name (a library entry is named by its id)."""
    if folder is None:
        return None
    index = _readable_index(folder)
    name = index.id if index is not None else Path(folder).name
    return f"the active calibration {name} could not be read: {error}"


def _camera_exposure_seconds(cameras) -> Dict[str, Optional[float]]:
    """Each camera's exposure in seconds, for the session recorder's frame anchor.

    The capture URL's ``exposure`` query value is the Spinnaker ExposureTime in
    microseconds (system_configuration.yaml cameras[].params.exposure, or a
    profile's ordinary_exposure). A camera without it, or one whose
    configuration cannot be read, is None; the anchor then assumes zero.
    """
    result = {}
    for camera in cameras:
        name = getattr(camera, "name", "")
        value = None
        try:
            exposure = camera.save_configuration(runtime_mode=True).params.get("exposure")
            # alignment.json is written with allow_nan=False, so a NaN here would
            # cost the session its finalization; it counts as unknown instead. So
            # does a negative one: no exposure is, and the anchor would move its
            # expected edge and lag gate together by it.
            if exposure is not None and math.isfinite(float(exposure)) and float(exposure) >= 0:
                value = float(exposure) * 1e-6
        except Exception:
            logger.warning("camera %s exposure is unknown to the session recorder", name,
                           exc_info=True)
        result[name] = value
    return result


def _compact_subsystem_snapshot(snapshot):
    """Remove fields repeated by the subsystem key and empty defaults."""
    compact = {}
    for subsystem_id, status in (snapshot or {}).items():
        values = {}
        for key, value in status.items():
            if key == "subsystem_id":
                continue
            if key != "state" and value in (None, "", False, 0):
                continue
            values[key] = value
        compact[subsystem_id] = values
    return compact


def _subsystem_snapshot_changes(at_record, at_finalize):
    baseline = _compact_subsystem_snapshot(at_record)
    final = _compact_subsystem_snapshot(at_finalize)
    return {
        subsystem_id: status
        for subsystem_id, status in final.items()
        if baseline.get(subsystem_id) != status
    }


def _metadata_reference(path: Path, *, relative_to: Path):
    if not path.is_file():
        return None
    relative_path = Path(os.path.relpath(path, start=relative_to)).as_posix()
    return {
        "$ref": relative_path,
        "targetSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }

# allow be patched from tests
_daily_timer = make_daemon_timer

_RANDOM_CAMERA_DEFAULT_PARAMS = {
    "width": 300,
    "height": 200,
    "fps": 30,
}


def _failed_camera_template(name: str, error: str):
    return f"Failed to start capture process for camera {name}:\n\t{error}\nPlease check all connections and settings."


class InvalidTargetAppModelStatus(Exception):
    """When trying to switch to invalid, or disabled, target app model status"""


def app_status_is_target_status_valid(self: AppModelStatus, target: AppModelStatus):
    return target in _app_model_status_valid_targets.get(self, ())


def app_status_to_api_app_mode(self: AppModelStatus) -> ApiApplicationMode:
    return _app_model_status_2_api_app_mode[self]


def app_status_to_behavior_algo_status(self: AppModelStatus) -> Optional[BehaviorAlgoStatus]:
    return _to_behavior_algo_status.get(self, None)


_app_model_status_2_api_app_mode = {
    AppModelStatus.IDLE: ApiApplicationMode.IDLE,
    AppModelStatus.RUNNING: ApiApplicationMode.RUNNING,
    AppModelStatus.CALIBRATION_3D: ApiApplicationMode.CALIBRATION_3D,
    AppModelStatus.CALIBRATION_DCS: ApiApplicationMode.CALIBRATION_DCS,
}

_app_model_status_valid_targets = {
    AppModelStatus.IDLE: {
        AppModelStatus.RUNNING,
        AppModelStatus.CALIBRATION_3D,
    },
    AppModelStatus.RUNNING: {
        AppModelStatus.IDLE,
        AppModelStatus.CALIBRATION_DCS,
    },
    AppModelStatus.CALIBRATION_3D: {AppModelStatus.IDLE},
    AppModelStatus.CALIBRATION_DCS: {AppModelStatus.RUNNING, AppModelStatus.IDLE},
}

_to_behavior_algo_status = {
    AppModelStatus.IDLE: BehaviorAlgoStatus.IDLE,
    AppModelStatus.RUNNING: BehaviorAlgoStatus.RUNNING,
}


def protocol_state_to_api_training_mode(
    plan: Optional[TrainingPlan],
    *,
    automatic_advance: bool,
) -> ApiTrainingMode:
    """Translate the simplified protocol state for the legacy status API."""
    name = (
        "MANUAL"
        if plan is None
        else "AUTOMATIC" if automatic_advance else "MANUAL_WITH_PROTOCOL"
    )
    return getattr(ApiTrainingMode, name, ApiTrainingMode.UNDEFINED)


class TrainingPlanDeserializedEvent(Protocol):
    def __call__(self, plan: TrainingPlan, result: LoadProgressResult, *, force_update: bool):
        """Emitted when we deserialize a plan"""


class AppModelEvents:
    # NB: events "definition/typehint" are forwarded *into* AppModel below,
    # so we *assign* them here (=), but we'll typehint (:) in AppModel.

    configuration_loaded_event = Callable[[SystemConfiguration], None]
    on_error = Callable[[str, str], None]
    training_plan_deserialized = TrainingPlanDeserializedEvent

    current_day_changed = Callable[[date], None]


class WatchdogItems(str, enum.Enum):

    DEVICE_READER = "device_reader"
    DEVICE_WRITER = "device_writer"
    POSE_PROCESS = "pose_process"
    POSE_DATA_MONITOR_PROC = "pose_data_monitor_proc"


def _configured_output_location(config_file: Path, default: str) -> str:
    """The output root of the configuration the app is about to load, else ``default``.

    Read before the first project exists, so the startup log and the event file
    open where that configuration keeps its data. Reading never writes the file;
    a file that cannot be read starts on ``default``, and its load reports why.
    """
    path = Path(config_file).expanduser()
    if not path.is_file():
        return default
    try:
        configuration = SystemConfiguration.load_yaml_file(path)
    except Exception as err:
        logger.warning("could not read the output location from %s; using %s until it loads: %s",
                       path, default, err)
        return default
    root = configuration.persistence.output_location or default
    try:
        # The first project creates it; one that cannot be created (an offline share, a
        # drive not mounted) would raise in the constructor, before any window exists.
        Path(root).expanduser().mkdir(parents=True, exist_ok=True)
    except OSError as err:
        logger.warning("the output location %s of %s cannot be used; using %s until it loads: %s",
                       root, path, default, err)
        return default
    return root


def _no_dcs_part(row, animal) -> Optional[str]:
    """The part of protocol `row` (with `animal`'s base) given in the coordinate system, which
    cannot be sent with no DCS file; None when the row sends motor positions only."""
    if animal is not None and animal.is_pellet_dcs:
        return f"{animal.name}'s pellet position"
    if row.position_lane.value != "center":
        return f"the {row.position_lane.value} lane offset"
    if row.position_mode.value == "reach_derived_automatic":
        return "automatic positioning"
    if row.position_mode.value == "fixed_manual" and any((row.shift_x_mm, row.shift_y_mm, row.shift_z_mm)):
        return "a manual pellet shift"
    return None


def _no_dcs_refusal(trial_id: int, part: str) -> str:
    return (f"Trial {trial_id} uses {part}, which is given in the coordinate system, and there is no "
            "coordinate system file")


def _phase_moves_pellet_target(document) -> bool:
    """Whether a training-plan phase offsets the pellet target (a DCS value)."""
    offset = document.device.send_offset
    return bool(offset is not None and any(offset)) or any(
        isinstance(action, (MovePelletTarget, JitterPelletTarget)) for action in document.trial_actions)


class AppModel(ObservableObject):
    status_file_path: ClassVar[Path] = Path("~/.config/reachAQ/running_status.env")
    #: Set while an operator STOP closes the laser (stop_laser_for_operator_stop), so that the
    #: disconnect it causes is told as the STOP's, not as unexpected.
    _laser_closed_by_stop: ClassVar[bool] = False

    configuration_loaded_event: AppModelEvents.configuration_loaded_event
    on_error: AppModelEvents.on_error

    training_plan_deserialized: AppModelEvents.training_plan_deserialized

    current_day_changed: AppModelEvents.current_day_changed

    class Props(str, enum.Enum):

        STATUS = "status"
        ACQUISITION_RUNNING = "acquisition_running"  # False / True

        ANIMALS = "animals"
        SELECTED_ANIMAL = "selected_animal"
        OUTPUT_LOCATION = "output_location"
        ANIMAL_NAME = "animal_name"
        NOTES = "notes"
        TRAINING_PLAN = "training_plan"
        TRAINING_PLANS = 'training_plans'
        TRAINING_PHASE = "training_plan.current_phase"
        TRAINING_PLAN_PROP = 'training_plan_prop'
        TRAINING_PHASE_PROP = 'training_phase_prop'
        HARDWARE_SCAN_RESULTS = "hardware_scan_results"
        SESSION_RECORDING_STATUS = "session_recording_status"
        SUBSYSTEM_STATUSES = "subsystem_statuses"
        LASER_CALIBRATION_ACTIVE = "laser_calibration_active"
        RECORDING_BLOCKERS = "recording_blockers"
        ANIMAL_METADATA_STATUS = "animal_metadata_status"
        RFID_READER_STATUS = "rfid_reader_status"
        RFID_SCAN_RESULT = "rfid_scan_result"
        ANIMAL_METADATA_PREVIEW = "animal_metadata_preview"
        ANIMAL_METADATA_REFRESH_BUSY = "animal_metadata_refresh_busy"
        INTERNAL_ERROR_DIAGNOSTIC = "internal_error_diagnostic"
        TRIAL_PROTOCOL_STATE = "trial_protocol_state"
        SESSION_VALIDATION_STATE = "session_validation_state"
        # Which configured cameras are 2D only (uncalibrated_reasons), after every calibration
        # or configuration load.
        CAMERA_CALIBRATION = "camera_calibration"
        # Each new HardwareEvent (connection history, hardware_tracking); the value is the event.
        HARDWARE_EVENTS = "hardware_events"

    def __init__(
            self,
            preferences: UserPreferences,
            *,
            config_file: Optional[Path] = None,
            calib_dir: Optional[Path] = None,
            analysis: Optional[ReachAnalysis] = None,
            inference_model: Optional[InferenceProtocol] = None,
            system_message_handler: Optional[SystemMessageHandler] = None,
            system_machine: Optional[SystemMachine] = None,
    ):
        event_names = tuple(filter(lambda n: not n.startswith('_'), dir(AppModelEvents)))
        super().__init__(event_names)

        self._app_version = app_version

        # self._app_lock = threading.RLock()  using BehaviorAlgo lock

        def log_on_error(title, msg):
            logger.error("%s: %s", title, msg)

        self.on_error += log_on_error

        # using a shared process manager,
        # this allows to put shared values, created via the manager, to any multiprocess shared queue, notably.
        mp_ctx = get_mp_ctx()
        self._mp_manager = mp_ctx.Manager()

        # otherwise (new) shared values can only be inherited from newly spawned sub-process(es) and not from already
        # existing sub-process(es).

        self._status = AppModelStatus.IDLE
        self._start_count = 0

        self._preferences = preferences
        self._loaded_configuration: Optional[SystemConfiguration] = None
        self._loaded_config_dir_path = Path()
        self._loaded_configuration_path: Optional[Path] = None
        self._loaded_configuration_has_runtime_override = False
        # True from the start of load_configuration until it completes. A load
        # that raises part-way leaves this set, and save_configuration refuses.
        self._configuration_load_incomplete = False
        self._runtime_live_inference_override: Optional[bool] = None
        self._nidaq_ports = NidaqPortConfiguration()
        self._hardware_scan_results: Dict[str, HardwareScanEntry] = {}
        self._acquisition = AcquisitionController()

        self._output_location = PersistenceConfiguration.get_default_output_path().as_posix()
        # Opened below by the first project: the startup log and the event file.
        # Without this they went to the default root before the load moved them.
        if config_file is not None:
            self._output_location = _configured_output_location(config_file, self._output_location)
        self._project_info: Optional[ProjectInfo] = None
        self._animal_name = ""
        self._notes = ""
        self._editable_notes_project: Optional[ProjectInfo] = None
        # The last session document published for a session; a notes save
        # republishes it with only its notes changed. See _save_metadata.
        self._session_metadata_document: Optional[Dict[str, Any]] = None
        # A stop gave up waiting for a session to be saved; see capture_stop.
        self._session_left_unsaved = False
        self._last_stopped_session_path: Optional[Path] = None
        # One gate for every write to a stopped session's published files
        # (metadata json/yaml, manifest.json) and for the start of a
        # validation that reads them. Order: this lock, then the validation
        # controller's lock; never the reverse.
        self._session_publication_lock = threading.RLock()
        # Set when a notes save waited for a running validation; the
        # validation's end state replays the save once.
        self._notes_save_pending = False
        # Edits to a stopped session's notes, and the edit the last session
        # metadata save wrote; they differ while typed notes are unsaved.
        self._notes_revision = 0
        self._notes_saved_revision = 0
        self._session_validation = SessionValidationController(
            self._on_session_validation_state
        )
        self._pending_metadata_project: Optional[ProjectInfo] = None
        self._trial_protocol_lock = threading.RLock()
        self._trial_protocol_repository = TrialProtocolRepository(
            Path(preferences.configuration_location).expanduser()
            / "trial_protocols"
        )
        self._trial_protocol_repository.reload()
        self._trial_protocol_set_repository = TrialProtocolSetRepository(
            Path(preferences.configuration_location).expanduser()
            / "trial_protocol_sets"
        )
        self._trial_protocol_set_repository.reload()
        self._experiment_repository = ExperimentCompositionRepository(
            Path(preferences.configuration_location).expanduser()
            / "trial_experiments"
        )
        self._experiment_repository.reload()
        self._stimulus_profile_repository = StimulusProfileRepository(
            Path(preferences.configuration_location).expanduser()
            / "stimulus_profiles.json"
        )
        self._stimulus_profile_repository.load()
        self._selected_ordered_protocol: Optional[TrialProtocolDocument] = None
        self._trial_protocol_schedule = TrialProtocolSchedule.with_placeholder_rows()
        # The selected protocol's check for the next recording
        # (protocol_readiness.py), rerun when what it reads changes, and the
        # snapshot it was computed from. Off until __init__ has made all that
        # it reads (_refresh_protocol_readiness).
        self._protocol_readiness_lock = threading.Lock()
        #: Notified as the computing caller finishes; Record waits on it.
        self._protocol_readiness_idle = threading.Condition(self._protocol_readiness_lock)
        self._protocol_readiness_requests = 0
        self._protocol_readiness_busy = False
        #: Each fault in the check already logged: logged once, not on every
        #: refresh that runs into it again.
        self._protocol_check_faults = set()
        #: The timing plan _start_laser_domain last opened the laser with,
        #: which its pulses run on until it closes. The check reads it rather
        #: than the stream's plan: Refresh Hardware can restart the stream
        #: alone, with a plan the open laser does not have.
        self._laser_timing_plan = None
        self._protocol_readiness_enabled = False
        self._protocol_readiness_inputs = None
        self._protocol_readiness: Tuple[ReadinessFinding, ...] = ()
        self._protocol_blocker_lines: Tuple[str, ...] = ()
        #: The profile picked on each laser's Laser Control tab, which the
        #: check reads (note_laser_tab_profile).
        self._laser_tab_profiles: Dict[int, Optional[str]] = {}
        self._left_camera = self._right_camera = self._stim_camera = None
        self._reach_cameras: Tuple[VideoCaptureModel, ...] = ()

        self._timer_daily: DaemonTimer = _daily_timer(0, self._on_daily_timer)
        self._current_day: Optional[date] = None
        self._log_file_path: Optional[Path] = None

        self.set_log_location()

        self._plan_repo = PlanRepository(
            Path(preferences.configuration_location).expanduser() / "training_plans"
        )
        self._training_pause_timer: Optional[threading.Timer] = None
        self._training_pause_lock = threading.RLock()
        self._training_offset_warned = False
        self._training_plan: Optional[TrainingPlan] = None
        self._training_plan_animal: Optional[AnimalSubject] = None
        self._recording_session = RecordingSessionController()
        self._session_lifecycle_command_lock = threading.RLock()
        self._pending_configuration_save: Optional[threading.Timer] = None
        self._session_stop_policy: Optional[SessionStopPolicy] = None
        self._session_stop_evaluation: Optional[SessionStopEvaluation] = None
        self._recording_ending_reason = RecordingEndingReason.NA
        self._automatic_stop_timer = no_op_timer
        self._stop_drain_timer = no_op_timer
        self._aborting_project: Optional[ProjectInfo] = None
        self._aborted_session_ids = set()
        self._abort_had_recording_started = False
        # Why live inference stopped during the current recording, if it did:
        # its live pose files then end there, closed by the inference stop.
        self._live_inference_failed_reason: Optional[str] = None
        self._abort_cleanup_timer = no_op_timer
        self._record_start_timer = no_op_timer
        self._writer_close_timer = no_op_timer
        self._storage_monitor = RecordingStorageMonitor()
        self._storage_preflight = None
        self._internal_error_diagnostic = None
        self._session_invariant_unknown = False
        self._intertrial_resolution_request = None
        self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations = set()
        self._closing_event = threading.Event()
        self._reload_plans_needed = False
        self._coordinates = CoordinateModel()
        self._p_start_capture = -math.inf
        self._p_inference_live_begin = -math.inf

        self._event_manager = EventManager.default()
        self._session_api = SessionApiPublisher(self._event_manager)

        # not sure this should better be in SystemMachine or BehaviorAlgo or BehaviorModel or eventually HardwareModel ?
        # although here it's also working, so keeping for now.
        proc_msg_queue = self._multiproc_msg_queue = mp_ctx.Queue()
        self._stim_direct_trigger_queue = mp_ctx.Queue(maxsize=16)
        self._stim_latency_budget = StimLatencyBudget()
        # The panel's and the metadata's stim p99 is per session; the budget
        # above rolls over triggers from every session since launch.
        self._session_stim_latency_budget = StimLatencyBudget()
        self._handle_proc_msg_thread = threading.Thread(
            target=self._handle_proc_msg_queue, name="handle_proc_msg_queue", daemon=True)
        self._handle_proc_msg_thread.start()
        # end not sure

        # this is used to sync the start record frame of all reach cameras:
        self._cams_record_enabled = mp_ctx.Value(ctypes.c_bool, False)
        self._cams_synced_frame_index = mp_ctx.Value(ctypes.c_int64, -1)
        self._cams_record_start_perf = mp_ctx.Value(ctypes.c_double, math.nan)
        self._record_generation_value = mp_ctx.Value(ctypes.c_uint64, 0)

        self._record_stop_sema = mp_ctx.Semaphore(0)
        # and this is used to notify the end of recording from the reach-camera video_record threads to the offline one,
        # so that the later doesn't try to open the video files, before they are finished written to and closed.

        self._reach_cameras = tuple(
            self._make_reach_camera_model(camera_id, camera_index)
            for camera_index, camera_id in enumerate((CameraId.Left, CameraId.Right))
        )
        self._left_camera = self._reach_cameras[0]
        self._right_camera = self._reach_cameras[1]

        self._cameras = list(self._reach_cameras)
        self._camera_by_id = {
            camera.camera_id: camera
            for camera in self._cameras
        }
        for camera in self._cameras:
            self._acquisition.subsystems.ensure(
                SubsystemId.camera(camera.name),
                state=SubsystemState.DISABLED,
                reason="camera disabled",
            )
        for subsystem_id in SubsystemId:
            self._acquisition.subsystems.ensure(
                subsystem_id,
                state=SubsystemState.DISABLED,
            )

        self._system_message_queue = queue.Queue()  # only dedicated to CAN bus messages reading/handling

        if analysis is None:
            analysis = ReachAnalysis()
        self._analysis = analysis
        #
        if system_message_handler is None:
            system_message_handler = SystemMessageHandler(self._system_message_queue)
        self._system_message_handler = system_message_handler
        self._system_message_handler.start()

        # Before anything loads NI-DAQmx. The NI-DAQ worker context is a
        # forkserver, and bringing that server up is itself an exec - the
        # operation that fails once the NI-DAQmx runtime is resident in this
        # process, which it is as soon as the laser loads. Started here it
        # serves for the life of the process; started later it dies with a
        # broken pipe and the signal stream never runs.
        #
        # Constructing the monitor below already warmed it as a side effect,
        # so this line changes nothing today. It is here because that was
        # luck: it held only while the monitor happened to be built before
        # the laser, and the fault it avoids reports itself three layers
        # away as "preflight exited with code 255 without a result".
        get_nidaq_mp_ctx()

        self._hardware = HardwareModel(self._system_message_handler)
        self._laser = LaserModel()
        # A display change restarts the stream only while idle: in System
        # Mode a restart is a gap and a new timing anchor in the recording.
        self._nidaq_signal_monitor = NidaqSignalMonitorModel(
            restart_allowed=self._nidaq_stream_idle,
        )
        #: Starts the input stream by itself while idle; see _request_nidaq_stream.
        self._nidaq_stream_autostart = NidaqStreamAutoStart(
            self._nidaq_signal_monitor,
            may_start=self._nidaq_stream_may_start,
            # A released hold says "stopped"; with a refused plan held, the
            # laser tabs and Analysis then lost the reason (A8), and so with
            # a laser close given up on.
            on_released=self._on_nidaq_stream_released,
        )
        #: Whether _start_nidaq_domain is running, and whether the stream's
        #: latest start came while it was; see _on_nidaq_monitor_property_changed.
        self._nidaq_domain_start_active = False
        self._nidaq_stream_started_by_domain = False
        # What the stream's status was before it hung, for when it delivers again.
        self._nidaq_status_before_hang = None
        #: Why the loaded configuration's NI-DAQ plan was refused, or empty.
        #: While set, the stream has no channels and reads BLOCKED with it,
        #: until Edit DAQ Ports saves a plan that builds.
        self._nidaq_plan_error = ""
        #: What the operator is told to do about a refused plan; see
        #: nidaq_plan_remedy.
        self._nidaq_plan_remedy = _GUI_NIDAQ_PLAN_REMEDY
        #: Set while run_laser_calibration_ramp holds the NI-DAQ lines and a
        #: laser controller of its own; Run, the DAQ Monitor, a configuration
        #: load and a DAQ ports save refuse while it is.
        self._laser_calibration_active = False
        self._laser_calibration_lock = threading.Lock()
        #: Clear while a ramp runs; on_close waits on it, for up to
        #: _laser_calibration_close_wait_s, before closing the ramp's
        #: controller itself.
        self._laser_calibration_done = threading.Event()
        self._laser_calibration_done.set()
        self._laser_calibration_close_wait_s = 0.0
        self._laser_calibration_controller = None
        #: The ramp running, for what closing says when it cannot close it.
        self._laser_calibration_ramp: Optional[LaserCalibrationRamp] = None
        #: Whether the running ramp has opened its controller, and whether it
        #: has been given it to run: from then on its output may hold a ramp
        #: command. Before either, closing must not say it may.
        self._laser_calibration_opened = False
        self._laser_calibration_commanded = False
        #: System Mode laser controller closes given up on at their bound and
        #: still inside the driver; laser work is refused while there is one.
        self._pending_laser_closes: List[_BoundedClose] = []
        self._pending_laser_closes_lock = threading.Lock()
        #: Held while LASER's status is decided and set from whether a close
        #: is pending, so that no writer lands over another out of order; not
        #: while it is announced (_set_laser_status_after_close).
        self._laser_close_status_lock = threading.RLock()
        #: Written by src/reachaq/hardware/verify_nidaq_wiring.py, read here.
        #: It sits beside the configuration it describes rather than in
        #: it, so it can be regenerated without touching a hand-edited
        #: file, and so a missing one plainly means "never checked".
        self._wiring_record_path = (
            self.get_config_location().parent
            / "nidaq_wiring_verification.json")
        self._session_data_recorder = SessionDataRecorder(
            self._nidaq_signal_monitor,
            self._laser,
            system_message_handler=self._system_message_handler,
            hardware_model=self._hardware,
            event_manager=self._event_manager,
            nidaq_tone_edge_callback=self._on_intertrial_nidaq_tone_edge,
        )
        # The last finalized session's latency status, for its metadata.
        self._latency_status: dict = {}
        # The hardware's connection history (docs/design/hardware-section.md): built from the
        # models' own state changes, never by polling a device.
        self._hardware_event_log = HardwareEventLog()
        self._hardware_tracker = HardwareTracker(self._hardware_event_log)
        self._hardware_refreshed_wall_time: Optional[float] = None
        self._hardware_event_log.subscribe(self._on_hardware_event)

        self._inference_queue = None
        self._inference_cameras: Tuple[VideoCaptureModel, ...] = ()

        self._pose_algorithm: PoseAlgorithm = None
        self._inference: InferenceModel = None  # noqa. needed before reload_calib
        self._active_calibration_dir: Optional[Path] = None
        self._active_calibration_index: Optional[CalibrationIndex] = None
        # For the session metadata: the preset live 3D loaded (format 2 only), and
        # why live 3D is off when it is, as the operator was told.
        self._active_calibration_preset: Optional[PresetGeometry] = None
        # The camera order the last configuration load applied (camera_order.apply_camera_ids).
        self._camera_order: Optional[CameraOrder] = None
        self._camera_order_keys: List[str] = []
        # The library's settings.yaml as the last calibration load read it (live3dCameras, liveSeen).
        self._live_settings: dict = {}
        self._live_3d_disabled_reason: Optional[str] = None
        # The active calibration's format (2, 3, "legacy"), None when none loaded; each camera's
        # reason when the active calibration could not be read (no camera is in it then); the
        # live 3D setting as last read (live_3d_enabled); the setup difference the operator
        # said to record anyway.
        self._active_calibration_format: Optional[Union[int, str]] = None
        self._calibration_unreadable: Optional[str] = None
        self._live_3d_setting: Optional[bool] = None
        # The library settings' measured stage scale, read with the live 3D setting (once per
        # calibration load and by the live 3D setter): {STAGE_SCALE_SETTING: value} when set.
        self._stage_scale_settings: Dict[str, Any] = {}
        # {name, sha256} of the camera offsets file the active calibration loaded, None for zero offsets.
        self._active_offsets_file: Optional[Dict[str, str]] = None
        # What the operator confirmed (SetupDifference.confirmable), for one recording start:
        # the start after acknowledge_setup_difference keeps it, any later start clears it.
        self._acknowledged_difference: Optional[Tuple[Tuple[str, ...], ...]] = None
        self._acknowledgement_pending = False
        # The reference-image check of the next recording start (check_reference_images), as
        # the session metadata records it; it covers that one start, as the acknowledgement does.
        self._reference_check: Optional[Dict[str, Any]] = None
        self._reference_check_pending = False
        # No DCS configuration is loaded before the first configuration load, which
        # recomputes this (refresh_dcs_state), as every later calibration or DCS load does.
        self._dcs_state = DcsState.MISSING
        # Why it is STALE, as the operator is told (dcs_state.stale_reason); None otherwise.
        self._dcs_stale_reason: Optional[str] = None
        # Why the selected animal's DCS position was not sent and presentation was blocked
        # (_set_animal_base_positions); a Record blocker while the hardware's block lasts.
        self._dcs_presentation_block: Optional[str] = None
        self._dcs_state_lock = threading.RLock()
        # A note about the 3D calibration for the operator, from a load that could not report it
        # (the constructor's): the next load that reports gives it (_load_calibration).
        self._calibration_note: Optional[str] = None
        # The camera configuration is not loaded yet, so a format-2 calibration's
        # preset is picked from SpinCam's default geometry here, and again from
        # the configured geometry at the end of every configuration load. That
        # load is what reports a problem to the operator; here a problem is only
        # logged, as it may be the defaults', and never stops the app starting.
        self._reload_calib_guarded(calib_dir, report=False)
        #
        if inference_model is None:
            inference_model = InferenceModel(
                self._pose_algorithm,
                # Offline analysis finds each session's own calibration under the root,
                # unless this app was given a calibration folder explicitly.
                calib_dir=calib_dir,
                calib_root=Path(self._preferences.configuration_location),
                mp_manager=self._mp_manager,
                record_stop_sema=self._record_stop_sema,
            )
        inference = self._inference =  inference_model
        # Live counters for the operator panel and the session metadata. Owned
        # here because it is the only place that sees both the capture messages
        # and the inference model.
        self._session_telemetry = SessionTelemetry()
        #

        self._training_plans: List[PlanInfo] = []
        self._training_plan_by_plan_id: Dict[str, PlanInfo] = {}
        self._plans_by_path: Dict[Path, Dict[str, Any]] = {}

        behavior_model = self._behavior = BehaviorModel(
            self._system_message_handler, self._analysis, self._hardware, self._inference,
            system_machine=system_machine,
        )
        system_machine = behavior_model.system_machine  # ensure same
        system_machine.use_live_intertrial_analysis = True
        # Every DCS reload is followed by refresh_dcs_state, which lifts the hold for a usable one.
        system_machine.algorithm.hold_dcs_on_reload = True

        self._models: List[ProjectDependentProtocol] = [
            *self._reach_cameras,
            self._inference,
            self._behavior,
            self._nidaq_signal_monitor,
        ]

        self._animals: List[AnimalSubject] = []
        self._animal_by_id: Dict[str, AnimalSubject] = {}
        self._animal_by_external_key: Dict[Tuple[str, str, str], AnimalSubject] = {}
        self._external_link_conflicts = set()
        self._animal_registry = None
        self._animal_metadata_sync = None
        self._rfid_metadata_controller = None
        self._animal_metadata_status = "Not configured"
        self._animal_metadata_preview = None
        self._rfid_reader_status = None
        self._rfid_scan_result = None
        self._animal_metadata_refresh_thread = None
        self._animal_metadata_refresh_lock = threading.Lock()
        self._animal_metadata_refresh_busy = False
        self._animal_metadata_refresh_deferred = False
        self._animal_metadata_refresh_reason = ""

        self._selected_animal: Optional[AnimalSubject] = None
        self._attached_plan: Optional[TrainingPlan] = None
        self._attached_phase: Optional[TrainingPhase] = None
        self._attached_animal: Optional[AnimalSubject] = None
        self._protocol_runner = TrialProtocolRunner(
            on_protocol_complete=self._on_trial_protocol_complete,
            on_trial_recorded=self._on_training_trial_recorded,
        )
        self._pellet_cycles = PelletCycleController(
            self._session_api,
            self._protocol_runner,
            self._session_data_recorder,
        )
        self._protocol_action_lock = threading.RLock()
        self._protocol_action_thread = None
        #: The (session generation, row) automation waits on for the NI-DAQ
        #: stream to run again; see _compile_protocol_trial.
        self._protocol_laser_hold = None
        self._protocol_positioning_active = False
        self._protocol_session_seed = 0
        self._automatic_protocol_shifts = {}
        profile_library = self._stimulus_profile_repository.library
        self._tone_profiles = {
            profile.profile_id: profile for profile in profile_library.tone_profiles
        }
        self._cue_interval_profiles = {
            profile.profile_id: profile
            for profile in profile_library.cue_interval_profiles
        }
        self._stimulus_trigger_profiles = {
            profile.profile_id: profile
            for profile in profile_library.stimulus_trigger_profiles
        }
        self._laser_profiles = {
            profile.profile_id: profile for profile in profile_library.laser_profiles
        }
        self._automatic_shift_policies = {
            profile.policy_id: profile
            for profile in profile_library.automatic_shift_profiles
        }
        self._live_tracking = LiveTrackingBuffer()
        # Tone 2's reach gate, answered from live pose. The resolver has always
        # taken this provider and nothing supplied one, so selecting
        # live_tracking as the source reported "unknown" forever. The buffer is
        # built first because the executor reads reach state through it.
        self._reach_state_resolver = ReachStateResolver(
            ReachStateConfiguration.from_environment(),
            live_tracking_provider=LiveTrackingReachProvider(
                self._live_tracking,
                on_observe=self._session_data_recorder.latency_events.record_gate_observation,
            ),
        )
        # Tone 2's pellet gate: live pose, a camera's pellet ROI, or none.
        self._pellet_presence_source = pellet_presence_source_from_environment()
        self._trial_action_executor = TrialActionExecutor(
            move_absolute=self._move_protocol_motor_target,
            configure_cover=self._configure_protocol_cover,
            play_tone=self._play_protocol_tone,
            prepare_laser=self._prepare_protocol_laser,
            cancel_laser=self._cancel_protocol_laser,
            release_laser=self._laser.release_prepared_profile,
            release_cover=lambda: self._behavior.system_machine.pellet.cancel_prepared_cover_policy(),
            prepare_detector=self._prepare_protocol_stim_detector,
            activate_detector=self._arm_protocol_stim_detector,
            cancel_detector=self._cancel_protocol_stim_detector,
            trigger_hardware_stimulus=self._trigger_protocol_stim3,
            withdraw_laser_trigger=self._withdraw_protocol_laser_trigger,
            reach_state_resolver=self._reach_state_resolver,
            # Without it presence is unknown on every evaluation, which the cue
            # policy reads as stale, so no cued Tone 2 could ever fire.
            pellet_presence_provider=make_pellet_presence_provider(
                self._pellet_presence_source,
                live_tracking=self._live_tracking,
                roi_states=self._pellet_roi_states,
            ),
        )
        # One holder, several holders-of-holds. intertrial analysis and
        # inter-trial timing both block the send, and BehaviorAlgorithm reads
        # a single string, so releasing one must not release the other.
        self._send_block_reasons = SendBlockReasons(
            publish=self._publish_pellet_send_block_reason,
        )
        self._intertrial_send_gate = InterTrialSendGate(
            block_reasons=self._send_block_reasons,
            observe=self._on_intertrial_timing_evaluated,
        )
        self._intertrial_analysis = IntertrialAnalysisCoordinator(
            self._on_intertrial_analysis_result,
            failure_callback=self._on_intertrial_callback_failed,
        )
        self._intertrial_finalize_thread = None
        self._trial_window_start = None
        self._tone2_active = False
        self._tone2_status_active = False
        self._intertrial_lock = threading.RLock()

        self._rpc_service: Optional[RpcService] = None

        # Which IO module faults the operator has been told of, as (address, kind). Each is told once
        # as it begins, under _acquisition.lock.
        self._io_module_faults_told = frozenset()
        self._hardware.property_changed += self._on_hardware_property_changed
        self.property_changed += self._track_own_property_changed
        self._hardware.command_failed += self._on_hardware_command_failed
        self._nidaq_signal_monitor.property_changed += (
            self._on_nidaq_monitor_property_changed
        )
        self._laser.property_changed += self._on_laser_runtime_property_changed
        # After the handlers above, which write the subsystems' statuses.
        self._nidaq_signal_monitor.property_changed += (
            self._on_protocol_readiness_input_changed
        )
        self._laser.property_changed += self._on_protocol_readiness_input_changed
        self._system_message_handler.decoded_message_received += (
            self._on_intertrial_device_message
        )
        inference.property_changed += self._on_inference_property_changed
        inference.pose_response_ready += self._on_pose_response_ready

        preferences.property_changed += self._on_preferences_property_changed

        algo = behavior_model.algorithm
        algo.property_changed += self._on_behavior_algo_property_changed
        algo.session_starting_before_record_start += self._on_session_starting_before_record_start
        algo.session_capture_ending += self._on_session_capture_ended
        algo.session_ending += self._on_session_ending

        intersession = system_machine.intersession
        intersession.events.property_changed += self._on_intersession_property_changed

        pellet_m = system_machine.pellet
        pellet_m.events.pellet_loading += self._on_pellet_loading_for_trial
        pellet_m.events.pellet_cycle_completed += self._on_pellet_cycle_completed
        pellet_m.events.pellet_sending += self._on_pellet_sending
        pellet_m.events.pellet_sent += self._on_pellet_sent
        pellet_m.set_send_preparation_callbacks(
            readiness=self._pellet_send_readiness,
            guard=self._guard_protocol_send,
        )
        pellet_m.set_motion_readiness_callback(self._pellet_motion_readiness)

        analysis.watchdog_monitor.property_changed += self._on_watchdog_property_changed

        # Establish the default project before publishing startup status. This
        # gives the event-file plugin a valid destination and also prevents a
        # configuration using the default output root from reopening the log.
        self.project = self.make_project_info()

        self._timer_one_minute_repeat = no_op_timer

        def one_minute_timer_handle_and_reschedule():
            if self._closing_event.is_set():
                return
            self._update_led_color()
            self._send_api_system_status()
            if self._closing_event.is_set():
                return
            delay = 60
            timer = self._timer_one_minute_repeat = make_daemon_timer(delay, one_minute_timer_handle_and_reschedule)
            timer.start()
            logger.verbose("Scheduled send_system_status in %.1f seconds", delay)

        one_minute_timer_handle_and_reschedule()
        register_fatal_exception_callback(self._on_fatal_exception)
        self._protocol_readiness_enabled = True
        self._refresh_protocol_readiness()

    def _make_reach_camera_model(self, camera_id: CameraId, camera_index: int) -> VideoCaptureModel:
        return VideoCaptureModel(
            str(camera_id),
            self._preferences,
            camera_index,
            msg_queue=self._multiproc_msg_queue,
            cam_id=camera_id,
            synced_cam_frame_index=self._cams_synced_frame_index,
            synced_cam_recording=self._cams_record_enabled,
            record_start_perf=self._cams_record_start_perf,
            record_generation=self._record_generation_value,
            record_stop_sema=self._record_stop_sema,
            stim_trigger_queue=self._stim_direct_trigger_queue,
        )

    @staticmethod
    def _configured_reach_camera_ids(configuration: SystemConfiguration) -> Tuple[CameraId, ...]:
        reach_camera_ids = set(CameraId.reach_camera_ids())
        configured_ids: List[CameraId] = []
        for camera_config in configuration.cameras:
            camera_id = camera_config.id
            if camera_id in reach_camera_ids and camera_id not in configured_ids:
                configured_ids.append(camera_id)
        return tuple(configured_ids)

    def _refresh_camera_collections(self) -> None:
        self._left_camera = next(
            (camera for camera in self._reach_cameras if camera.camera_id == CameraId.Left),
            None,
        )
        self._right_camera = next(
            (camera for camera in self._reach_cameras if camera.camera_id == CameraId.Right),
            None,
        )
        self._stim_camera = next(
            (camera for camera in self._reach_cameras if camera.camera_id == CameraId.Camera3),
            None,
        )
        self._cameras = list(self._reach_cameras)
        self._camera_by_id = {
            camera.camera_id: camera
            for camera in self._cameras
        }
        self._models = [
            *self._reach_cameras,
            self._inference,
            self._behavior,
            self._nidaq_signal_monitor,
        ]
        if self._project_info is not None:
            for camera in self._reach_cameras:
                camera.project = self._project_info

    def _sync_reach_cameras_to_configuration(self, configuration: SystemConfiguration) -> None:
        configured_camera_ids = self._configured_reach_camera_ids(configuration)
        current_by_id = {
            camera.camera_id: camera
            for camera in self._reach_cameras
        }
        next_cameras: List[VideoCaptureModel] = []
        for camera_index, camera_id in enumerate(configured_camera_ids):
            camera = current_by_id.pop(camera_id, None)
            if camera is None or camera.camera_index != camera_index:
                if camera is not None:
                    camera.on_close()
                camera = self._make_reach_camera_model(camera_id, camera_index)
            next_cameras.append(camera)

        for removed_camera in current_by_id.values():
            removed_camera.on_close()

        self._reach_cameras = tuple(next_cameras)
        self._refresh_camera_collections()

    @staticmethod
    def _ensure_optional_stim_camera(configuration: SystemConfiguration) -> None:
        """Add the standard third camera without enabling or probing it."""
        configured_stim_camera = configuration.get_camera(CameraId.Camera3)
        if configured_stim_camera is not None:
            # Its id comes from the camera order; "stimCam" is only its default nickname.
            configured_stim_camera.nickname = configured_stim_camera.nickname or "stimCam"
            return
        configuration.cameras.append(
            CameraConfiguration(
                id=CameraId.Camera3,
                name="stimCam",
                nickname="stimCam",
                is_enabled=False,
                is_record_enabled=False,
                record_prebuffer_duration=0,
                scheme="random",
                params={**_RANDOM_CAMERA_DEFAULT_PARAMS, "primary": "no"},
            )
        )
        configuration._camera_map = {}

    @staticmethod
    def _make_random_camera_config(camera_id: CameraId) -> CameraConfiguration:
        camera_config = CameraConfiguration(
            id=camera_id,
            name=str(camera_id),
            is_enabled=True,
            is_record_enabled=False,
            record_prebuffer_duration=0,
            scheme="random",
            params=dict(_RANDOM_CAMERA_DEFAULT_PARAMS),
        )
        camera_config.params["primary"] = "yes" if camera_id == CameraId.Left else "no"
        return camera_config

    @classmethod
    def _configure_camera_as_random(cls, camera_config: CameraConfiguration) -> None:
        camera_config.scheme = "random"
        camera_config.host = ""
        camera_config.port = 0
        camera_config.path = ""

        params = dict(camera_config.params)
        for key, value in _RANDOM_CAMERA_DEFAULT_PARAMS.items():
            params.setdefault(key, value)
        if camera_config.id == CameraId.Left:
            params["primary"] = "yes"
        elif camera_config.id in CameraId.reach_camera_ids():
            params.setdefault("primary", "no")
        camera_config.params = params

    @classmethod
    def _apply_random_camera_override(cls, configuration: SystemConfiguration) -> None:
        reach_ids = set(CameraId.reach_camera_ids())
        reach_configs_by_id = {
            camera_config.id: camera_config
            for camera_config in configuration.cameras
            if camera_config.id in reach_ids
        }

        if len(reach_configs_by_id) == 0:
            for camera_id in (CameraId.Left, CameraId.Right):
                camera_config = cls._make_random_camera_config(camera_id)
                configuration.cameras.append(camera_config)
                reach_configs_by_id[camera_id] = camera_config

        should_enable_default_reach_cameras = not any(
            config.is_enabled for config in reach_configs_by_id.values()
        )
        for camera_id in (CameraId.Left, CameraId.Right):
            camera_config = reach_configs_by_id.get(camera_id)
            if camera_config is None:
                continue
            if should_enable_default_reach_cameras:
                camera_config.is_enabled = True

        for camera_config in configuration.cameras:
            if camera_config.id in reach_ids:
                cls._configure_camera_as_random(camera_config)

        configuration._camera_map = {}

    @BehaviorAlgorithm.relay_func(wait=False)
    def _on_daily_timer(self):
        logger.notice("Daily timer triggered")
        self._timer_daily.cancel()  # in case of
        prev_day = self._current_day
        assert prev_day is not None
        prj = self._project_info
        assert prj is not None  # should never be None
        # if prj is None:
        #     prj = self.make_project_info()
        new_day = prev_day + timedelta(days=1)
        now = datetime.now()
        today = now.date()
        if new_day != today:
            logger.warning("detected time change: %s vs %s", new_day, today)
            new_day = today
        today_midnight = datetime.combine(new_day, datetime.min.time())
        #
        new_log_path = prj.get_log_file_path(today_midnight)
        self.set_log_location(new_log_path)
        #
        self._current_day = new_day
        #
        delay = (today_midnight + timedelta(days=1) - now).total_seconds()
        # delay = 30  # uncomment for manual testing purpose
        timer = self._timer_daily = _daily_timer(delay, self._on_daily_timer)
        timer.start()
        logger.verbose("Created new daily timer in %.1f seconds ; today=%s", delay, new_day)
        self.current_day_changed(new_day)
        if (
            getattr(self._preferences, "softmouse_nightly_refresh", False)
            and self._animal_metadata_sync is not None
        ):
            self._request_animal_metadata_catchup()

    @property
    def app_lock(self) -> threading.RLock:
        return self._behavior.algorithm.thread_lock

    @property
    def _trial_ledger(self) -> Optional[PelletTrialLedger]:
        """Compatibility view; PelletCycleController owns the ledger."""
        return self._pellet_cycles.ledger

    @_trial_ledger.setter
    def _trial_ledger(self, value: Optional[PelletTrialLedger]) -> None:
        self._pellet_cycles.ledger = value

    @property
    def acquisition_started(self):
        return self._acquisition.started

    @property
    def recording_ending_reason(self) -> RecordingEndingReason:
        """Why the current or last recording ended; NA until it does."""
        return self._recording_ending_reason

    @property
    def session_recording_status(self) -> SessionRecordingStatus:
        return self._recording_session.status

    def _publish_session_recording_transition(
        self,
        previous: SessionRecordingStatus,
        status: SessionRecordingStatus,
    ) -> None:
        if status == previous:
            return
        logger.info("session recording status: %s -> %s", previous.value, status.value)
        self.property_changed(self.Props.SESSION_RECORDING_STATUS, status, previous)
        self.property_changed(
            self.Props.RECORDING_BLOCKERS,
            self.recording_blockers,
            None,
        )
        if status is SessionRecordingStatus.READY:
            with self._animal_metadata_refresh_lock:
                deferred = self._animal_metadata_refresh_deferred
            if deferred:
                self.request_animal_metadata_refresh("deferred after session")

    def _set_session_recording_status(
        self,
        status: SessionRecordingStatus,
        *,
        expected: Optional[Tuple[SessionRecordingStatus, ...]] = None,
        token: Optional[SessionGeneration] = None,
    ) -> bool:
        previous = self._recording_session.transition(
            status,
            expected=expected,
            token=token,
        )
        if previous is None:
            logger.warning(
                "ignored stale/invalid session transition to %s: expected=%s token=%s",
                status.value,
                expected,
                token,
            )
            return False
        self._publish_session_recording_transition(previous, status)
        return True

    def start_recording(self) -> bool:
        with self._session_lifecycle_command_lock:
            # An acknowledgement and a reference-image check cover the one start call they were
            # given for, whether or not it starts: a start not asked again (the next one, or any
            # headless or API start) records neither. A start refused here (not Ready) uses
            # them up too, so a later start never records a stale answer.
            if not self._acknowledgement_pending:
                self._acknowledged_difference = None
            self._acknowledgement_pending = False
            if not self._reference_check_pending:
                self._reference_check = None
            self._reference_check_pending = False
            if self._session_left_unsaved:
                # The recorder still holds that session; a new arm would be
                # refused and its cleanup would clear the old session's data.
                self.on_error(
                    "Recording unavailable",
                    "A stop gave up waiting for the previous session to be "
                    "saved; its files are kept unfinalized. Restart reachAQ "
                    "before recording again.",
                )
                return False
            return self._start_recording_locked()

    def _start_recording_locked(self) -> bool:
        if not self._acquisition.started or self._status == AppModelStatus.IDLE:
            self.on_error("Recording unavailable", "Set System Mode to Running before recording.")
            return False
        if self._selected_animal is None:
            logger.warning("start_recording refused because no subject is selected")
            self.on_error(
                "Recording unavailable",
                "Scan an RFID tag or select a subject before recording.",
            )
            return False
        recording_reach_cams = tuple(
            camera
            for camera in self._get_monitored_cams()
            if camera.is_recording_enabled
        )
        if not recording_reach_cams:
            self.on_error(
                "Recording unavailable",
                "Enable recording for at least one reach camera.",
            )
            return False
        if self._recording_session.status != SessionRecordingStatus.READY:
            logger.warning("start_recording refused while %s", self._recording_session.status.value)
            return False
        if (
            self._session_data_recorder.has_pending_finalization
            or self._pending_metadata_project is not None
        ):
            pending_session = (
                self._session_data_recorder.pending_finalization_session_id
                or (
                    None
                    if self._pending_metadata_project is None
                    else self._pending_metadata_project.short_id
                )
                or "previous session"
            )
            pending_project = (
                self._session_data_recorder.pending_finalization_project
                or self._pending_metadata_project
            )
            try:
                retained_result = None
                if self._session_data_recorder.has_pending_finalization:
                    retained_result = (
                        self._session_data_recorder.retry_pending_finalization()
                    )
                if retained_result is not None:
                    self._recording_session.set_stream_result(retained_result)
                    self._latency_status = dict(retained_result.get("latency") or {})
                if pending_project is not None:
                    self._pending_metadata_project = pending_project
                    self._save_project_metadata(
                        pending_project,
                        caller="retained_finalization_retry",
                    )
                    self._pending_metadata_project = None
            except Exception as error:
                logger.exception(
                    "Retained finalization retry failed for %s",
                    pending_session,
                )
                self.on_error(
                    "Recording unavailable",
                    f"Finish saving {pending_session} before recording: {error}",
                )
                return False
        # Checked again as Record is taken, against the state as it is now:
        # the button follows the check as it last ran. A check already
        # running elsewhere is waited for, as it runs this request too.
        self._refresh_protocol_readiness(wait_s=_PROTOCOL_CHECK_RECORD_WAIT_S)
        blockers = tuple(
            blocker
            for blocker in self.recording_blockers
            if blocker != "System Mode is not running"
        )
        if blockers:
            self.on_error(
                "Recording unavailable",
                "Required session streams are not ready:\n"
                + "\n".join(f"- {blocker}" for blocker in blockers),
            )
            return False
        project = self._project_info
        if project is None:
            return False
        session_config = self._behavior.algorithm.active_config.session_control
        estimated_rate = self._estimate_session_bytes_per_second()
        # Prove the output filesystem before allocating a session directory.
        # Using the day directory avoids mutating the previous session while
        # retaining an equivalent durability and free-space check.
        preflight_path = Path(project.get_day_path(skip_ensure=True)[0])
        try:
            storage_preflight = preflight_storage(
                preflight_path,
                estimated_bytes_per_second=estimated_rate,
                configured_duration_seconds=session_config.duration_limit_seconds,
            )
        except Exception as error:
            logger.exception("Session output write/fsync preflight failed")
            self.on_error("Recording unavailable", f"Storage preflight failed: {error}")
            return False
        try:
            # Reserve the filesystem session before creating the lifecycle
            # token. Writers and callbacks must observe this immutable ID for
            # the entire generation.
            project.calculate_next_session_index()
        except Exception as error:
            logger.exception("Session directory allocation failed")
            self.on_error("Recording unavailable", f"Session allocation failed: {error}")
            return False
        session_path = Path(project.get_session_path(skip_ensure=True).location)
        storage_preflight = dataclasses.replace(
            storage_preflight,
            target_directory=str(session_path.resolve()),
        )
        self._storage_preflight = storage_preflight
        logger.info(
            "Session storage preflight: target=%s free_bytes=%d "
            "estimated_bytes_per_second=%.1f projected_maximum_minutes=%s",
            storage_preflight.target_directory,
            storage_preflight.free_bytes,
            storage_preflight.estimated_bytes_per_second,
            storage_preflight.projected_maximum_minutes,
        )
        if not storage_preflight.duration_fits_projection:
            message = (
                f"Configured duration {storage_preflight.configured_duration_seconds / 60:.1f} "
                "minutes exceeds the projected storage capacity of "
                f"{storage_preflight.projected_maximum_minutes:.1f} minutes."
            )
            logger.warning(message)
            self.on_error("Storage capacity warning", message)
        self._flush_stopped_session_notes_now()
        # Cleared under the publication lock, so a notes save replaying from a
        # validation's end state finishes with the project it already read.
        with self._session_publication_lock:
            self._editable_notes_project = None
            self.notes = ""
        reservation = self._recording_session.begin_record(
            project.short_id,
            self._acquisition.subsystems.snapshot(),
            animal_snapshot=(
                None
                if self._selected_animal is None
                else self._selected_animal.session_snapshot()
            ),
        )
        if reservation is None:
            logger.warning(
                "start_recording lost session reservation while %s",
                self._recording_session.status.value,
            )
            return False
        previous_status, session_token = reservation
        self._protocol_session_seed = int.from_bytes(
            hashlib.sha256(
                f"{session_token.session_id}:{session_token.generation}".encode("utf-8")
            ).digest()[:8],
            "big",
        )
        self._automatic_protocol_shifts.clear()
        self._publish_session_recording_transition(
            previous_status,
            SessionRecordingStatus.ARMING,
        )
        self._record_generation_value.value = session_token.generation
        project.session_generation = session_token.generation
        self._recording_session.set_storage_telemetry({
            "preflight": {
                "targetDirectory": storage_preflight.target_directory,
                "freeBytes": storage_preflight.free_bytes,
                "estimatedBytesPerSecond": (
                    storage_preflight.estimated_bytes_per_second
                ),
                "projectedMaximumMinutes": (
                    storage_preflight.projected_maximum_minutes
                ),
                "configuredDurationSeconds": (
                    storage_preflight.configured_duration_seconds
                ),
                "durationFitsProjection": storage_preflight.duration_fits_projection,
            }
        })
        self._set_subsystem_status(
            SubsystemId.INTERTRIAL_ANALYSIS,
            SubsystemState.DISABLED,
            reason="no completed pellet trial pending",
        )
        self._abort_had_recording_started = False
        self._live_inference_failed_reason = None
        try:
            self._session_data_recorder.arm(
                project,
                source_manifest=self._build_session_source_manifest(),
                metadata_generation_id=(
                    self._recording_session.metadata_generation_id
                ),
                camera_exposure_seconds=_camera_exposure_seconds(self._cameras),
            )
            started = self._behavior.algorithm.start_session(
                reason="manual_record",
                allocate_project_session=False,
            )
        except Exception as err:
            logger.exception("manual recording start failed: %s", err)
            self.abort_recording(token=session_token)
            self.on_error("Recording failed", str(err))
            return False
        if not started:
            self.abort_recording(token=session_token)
            return False
        self._aborted_session_ids.discard(project.short_id)
        if self._recording_session.status == SessionRecordingStatus.ARMING:
            self._record_start_timer.cancel()
            self._record_start_timer = make_daemon_timer(
                10.0,
                lambda token=session_token: self._record_start_timed_out(token),
            )
            self._record_start_timer.start()
        notice = self.protocol_check_notice
        if notice:
            # Warnings do not hold Record back; this, and Behavior's status
            # bar line, are where they are said as the session starts.
            logger.warning(notice)
        return True

    def _estimate_session_bytes_per_second(self) -> float:
        """Conservative configuration-only estimate used until writes are observed."""

        total = 16 * 1024.0  # decoded events, timestamps, pose, laser, and logs
        for camera in self._get_recording_cams():
            params = camera.active_config.params
            # The captured size: with a capture-binning preset the recorded
            # frames are larger than the saved width/height.
            rows, cols = camera.capture_shape
            width = float(cols) if cols > 0 else float(params.get("width", 2048))
            height = float(rows) if rows > 0 else float(params.get("height", 1536))
            fps = float(params.get("fps", 150))
            explicit_mbps = params.get("estimated_recording_mbps")
            if explicit_mbps is not None:
                total += max(0.0, float(explicit_mbps)) * 1_000_000 / 8.0
            else:
                # MP4V is content dependent. One quarter byte per source pixel is
                # deliberately conservative and observed throughput supersedes it.
                total += max(0.0, width * height * fps * 0.25)
            total += max(0.0, fps * 64.0)  # frame timestamp rows
        monitor = self._nidaq_signal_monitor
        if monitor.hardware_enabled and monitor.configuration.is_enabled:
            configuration = monitor.configuration
            bytes_per_sample = 24 + 4 * len(configuration.channels)
            total += configuration.sample_rate_hz * bytes_per_sample
        return total

    def _start_storage_monitor(self, token: SessionGeneration) -> None:
        project = self._project_info
        if project is None or not self._recording_session.is_current(
            token, statuses=(SessionRecordingStatus.RECORDING,)
        ):
            return
        target = Path(project.get_session_path(skip_ensure=True).location)
        self._storage_monitor.start(
            target,
            estimated_bytes_per_second=self._estimate_session_bytes_per_second(),
            callback=lambda snapshot, threshold, token=token: (
                self._on_storage_sample(token, snapshot, threshold)
            ),
        )

    def _on_storage_sample(
        self,
        token: SessionGeneration,
        snapshot: StorageSnapshot,
        threshold: Optional[int],
    ) -> None:
        if not self._recording_session.is_current(
            token, statuses=(SessionRecordingStatus.RECORDING,)
        ):
            return
        if threshold is None:
            return
        remaining = snapshot.projected_remaining_minutes
        message = (
            f"Projected recording capacity is {remaining:.2f} minutes "
            f"({snapshot.free_bytes} bytes free)."
        )
        if threshold == 1:
            logger.error("Storage critical; requesting normal Stop: %s", message)
            self.on_error("Storage critical — recording will stop", message)
            self._stop_recording(RecordingEndingReason.STORAGE_LIMIT, token=token)
        else:
            logger.warning("Storage capacity crossed %d minutes: %s", threshold, message)
            self.on_error(f"Storage below {threshold} minutes", message)

    def _build_session_source_manifest(self) -> Tuple[dict, ...]:
        def runtime_state(subsystem_id) -> str:
            status = self._acquisition.subsystems.get(subsystem_id)
            return "unknown" if status is None else status.state.value

        sources = [
            {
                "id": f"camera.{camera.name}",
                "kind": "camera",
                "binding": (
                    ""
                    if camera.camera_source is None
                    else camera.camera_source.url
                ),
                "path": f"video/{camera.name}",
                "runtimeState": runtime_state(SubsystemId.camera(camera.name)),
            }
            for camera in self._get_recording_cams()
        ]
        if self._inference.is_enabled:
            sources.append({
                "id": "pose",
                "kind": "pose",
                "path": "pose",
                "runtimeState": runtime_state(SubsystemId.LIVE_INFERENCE),
            })
        if (
            self._nidaq_signal_monitor.hardware_enabled
            and self._nidaq_signal_monitor.configuration.is_enabled
        ):
            sources.extend(
                {
                    "id": f"nidaq.{channel.name}",
                    "kind": f"nidaq_{channel.kind}",
                    "binding": channel.physical_channel,
                    "path": "streams/nidaq.h5",
                    "runtimeState": runtime_state(SubsystemId.NIDAQ_STREAM),
                }
                for channel in self._nidaq_signal_monitor.configuration.channels
            )
        if self._hardware.requires_connection:
            sources.append({
                "id": "device",
                "kind": "decoded_can_and_device_events",
                "path": "streams/device.csv",
                "runtimeState": runtime_state(SubsystemId.CAN_PELLET),
            })
        if self._hardware.io_module_enabled:
            sources.extend((
                {
                    "id": "io_module.digital",
                    "kind": "io_digital_events",
                    "path": "streams/io_digital.csv",
                    "runtimeState": runtime_state(SubsystemId.CAN_IO_MODULE),
                },
                {
                    "id": "io_module.analog",
                    "kind": "io_analog",
                    "path": "streams/io_analog.h5",
                    "runtimeState": runtime_state(SubsystemId.CAN_IO_MODULE),
                },
            ))
        if (
            self._stim_camera is not None
            and self._stim_camera._stim_detection_configuration is not None
        ):
            sources.append({
                "id": "stim_camera_evidence",
                "kind": "stim_camera_detection_evidence",
                "path": "streams/stim_camera_evidence.h5",
                "runtimeState": runtime_state(
                    SubsystemId.camera(self._stim_camera.name)
                ),
            })
        if self._laser.configuration.backend != "disabled":
            sources.append({
                "id": "laser_outputs",
                "kind": "laser_commands_and_states",
                "path": "streams/laser.csv",
                "runtimeState": runtime_state(SubsystemId.LASER),
            })
        sources.append({
            "id": "session_logs",
            "kind": "logs",
            "path": "logs/session.log",
            "runtimeState": runtime_state(SubsystemId.SESSION_LOGS),
        })
        sources.append({
            "id": "trials",
            "kind": "pellet_trial_ledger",
            "path": "streams/trials.jsonl",
            "runtimeState": "ready",
        })
        return tuple(sources)

    def _record_start_timed_out(
        self,
        token: Optional[SessionGeneration] = None,
    ) -> None:
        if token is not None and not self._recording_session.is_current(
            token,
            statuses=(SessionRecordingStatus.ARMING,),
        ):
            logger.info("ignoring stale record-start timeout: %s", token)
            return
        if self._recording_session.status != SessionRecordingStatus.ARMING:
            return
        logger.error("Timed out waiting for the primary camera to begin recording")
        self.on_error(
            "Recording failed",
            "The primary camera did not begin recording within 10 seconds. "
            "The partial session will be aborted.",
        )
        if token is None:
            self.abort_recording()
        else:
            self.abort_recording(token=token)

    def _start_automatic_stop_policy(
        self,
        start_perf_time: float,
        token: Optional[SessionGeneration] = None,
    ) -> None:
        policy = self._session_stop_policy
        if policy is None:
            return
        policy.start(start_perf_time)
        duration = policy.configuration.duration_seconds
        if duration is not None:
            self._automatic_stop_timer.cancel()
            self._automatic_stop_timer = make_daemon_timer(
                duration,
                lambda token=token: self._evaluate_automatic_stop_policy(
                    token=token
                ),
            )
            self._automatic_stop_timer.start()

    def _cancel_automatic_stop_timers(self) -> None:
        for timer in (self._automatic_stop_timer, self._stop_drain_timer):
            if not timer.finished.is_set():
                timer.cancel()
        self._automatic_stop_timer = no_op_timer
        self._stop_drain_timer = no_op_timer

    def _evaluate_automatic_stop_policy(
        self,
        *,
        protocol_complete: bool = False,
        token: Optional[SessionGeneration] = None,
    ) -> Optional[SessionStopEvaluation]:
        if token is not None and not self._recording_session.is_current(
            token,
            statuses=(SessionRecordingStatus.RECORDING,),
        ):
            logger.info("ignoring stale automatic-stop callback: %s", token)
            return None
        policy = self._session_stop_policy
        if (
            policy is None
            or not policy.is_started
            or self._recording_session.status is not SessionRecordingStatus.RECORDING
        ):
            return None
        evaluation = policy.evaluate(
            get_perf_now(),
            trial_count=self._pellet_cycles.count(),
            protocol_complete=protocol_complete,
            trial_active=self._pellet_cycles.active_attempt is not None,
        )
        self._session_stop_evaluation = evaluation
        if evaluation.decision is SessionStopDecision.NONE:
            return evaluation
        if evaluation.decision is SessionStopDecision.FINISH_ACTIVE_TRIAL:
            self._behavior.algorithm.pellet_automation_stop_requested = True
            if self._stop_drain_timer is no_op_timer:
                self._stop_drain_timer = make_daemon_timer(
                    policy.configuration.drain_timeout_seconds,
                    lambda token=token: self._evaluate_automatic_stop_policy(
                        token=token
                    ),
                )
                self._stop_drain_timer.start()
            logger.info(
                "automatic session stop requested; finishing active trial: %s",
                evaluation.reason,
            )
            return evaluation
        if evaluation.decision is SessionStopDecision.TIMEOUT_ERROR:
            now_perf = get_perf_now()
            if self._pellet_cycles.active_attempt is not None:
                self._pellet_cycles.finalize_active_incomplete(
                    now_perf,
                    time.time(),
                    error=(
                        "active trial did not finish within the configured "
                        "stop drain timeout"
                    ),
                )
            message = (
                "Active pellet trial did not finish within "
                f"{policy.configuration.drain_timeout_seconds:g} seconds"
            )
            logger.error(message)
            self.on_error("Automatic recording stop timeout", message)
        if token is None:
            self._stop_recording_with_reason(
                evaluation.reason,
                evaluation.decision,
            )
        else:
            self._stop_recording_with_reason(
                evaluation.reason,
                evaluation.decision,
                token=token,
            )
        return evaluation

    def _stop_recording_with_reason(
        self,
        reason: Optional[SessionStopReason],
        decision: SessionStopDecision = SessionStopDecision.STOP,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> bool:
        ending_reason = {
            SessionStopReason.DURATION_LIMIT: RecordingEndingReason.DURATION_LIMIT,
            SessionStopReason.TRIAL_LIMIT: RecordingEndingReason.TRIAL_LIMIT,
            SessionStopReason.PROTOCOL_COMPLETE: RecordingEndingReason.PROTOCOL_COMPLETE,
        }.get(reason, RecordingEndingReason.STOP_DRAIN_TIMEOUT)
        if decision is SessionStopDecision.TIMEOUT_ERROR:
            ending_reason = RecordingEndingReason.STOP_DRAIN_TIMEOUT
        return self._stop_recording(ending_reason, token=token)

    def _stop_recording(
        self,
        reason: RecordingEndingReason,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> bool:
        with self._session_lifecycle_command_lock:
            return self._stop_recording_locked(reason, token=token)

    def _stop_recording_locked(
        self,
        reason: RecordingEndingReason,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> bool:
        token = token or self._recording_session.token()
        if token is not None and not self._recording_session.is_current(
            token, statuses=(SessionRecordingStatus.RECORDING,)
        ):
            logger.warning(
                "stop_recording refused while %s",
                self._recording_session.status.value,
            )
            return False
        self._cancel_automatic_stop_timers()
        self._recording_session.mark_analysis_pending()
        if not self._set_session_recording_status(
            SessionRecordingStatus.STOPPING,
            expected=(SessionRecordingStatus.RECORDING,),
            token=token,
        ):
            return False
        self._cancel_protocol_operation(token, "recording stopped")
        stopped = self._behavior.algorithm.end_capture_session(reason=reason)
        if not stopped:
            self._set_session_recording_status(
                SessionRecordingStatus.RECORDING,
                expected=(SessionRecordingStatus.STOPPING,),
                token=token,
            )
        elif token is not None and self._recording_session.is_current(
            token,
            statuses=(SessionRecordingStatus.STOPPING,),
        ):
            self._writer_close_timer.cancel()
            self._writer_close_timer = make_daemon_timer(
                30.0,
                lambda token=token: self._writer_close_timed_out(token),
            )
            self._writer_close_timer.start()
        return bool(stopped)

    def _writer_close_timed_out(self, token: SessionGeneration) -> None:
        if not self._recording_session.is_current(
            token,
            statuses=(SessionRecordingStatus.STOPPING,),
        ):
            return
        message = (
            "Camera writers did not all report closure within 30 seconds. "
            "The session remains preserved and will finish if the late writer "
            "acknowledgement arrives; Abort remains available."
        )
        logger.error(message)
        self._recording_session.add_data_error(message)
        self._mark_session_invariant_unknown(message)
        self.on_error("Camera writer close timeout", message)

    def stop_recording(self) -> bool:
        return self._stop_recording(RecordingEndingReason.MANUAL_STOP)

    def _turn_io_module_outputs_off(self, reason: str) -> None:
        """Every IO module power output off as a session or System Mode ends. Its TTL outputs keep
        their state. Nothing here may get in the way of what is ending it."""
        try:
            self._hardware.io_all_power_off(reason)
        except Exception:
            logger.exception("Could not turn the IO modules' outputs off (%s)", reason)

    def abort_recording(
        self,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> bool:
        with self._session_lifecycle_command_lock:
            return self._abort_recording_locked(token=token)

    def _abort_recording_locked(
        self,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> bool:
        token = token or self._recording_session.token()
        previous_status = self._recording_session.status
        if previous_status not in {
            SessionRecordingStatus.ARMING,
            SessionRecordingStatus.RECORDING,
            SessionRecordingStatus.STOPPING,
            SessionRecordingStatus.ANALYZING,
        }:
            logger.warning("abort_recording refused while %s", self._recording_session.status.value)
            return False
        if token is not None and not self._recording_session.is_current(
            token,
            statuses=(
                SessionRecordingStatus.ARMING,
                SessionRecordingStatus.RECORDING,
                SessionRecordingStatus.STOPPING,
                SessionRecordingStatus.ANALYZING,
            ),
        ):
            logger.warning("abort_recording refused for stale session: %s", token)
            return False
        project = self._project_info
        if project is None:
            return False
        self._aborting_project = project.to_local_value()
        if not self._set_session_recording_status(
            SessionRecordingStatus.ABORTING,
            expected=(previous_status,),
            token=token,
        ):
            self._aborting_project = None
            return False
        self._aborted_session_ids.add(self._aborting_project.short_id)
        self._cancel_protocol_operation(token, "recording aborted")
        self._turn_io_module_outputs_off("session aborted")
        self._intertrial_analysis.cancel_session()
        self._live_tracking.clear()
        self._trial_window_start = None
        self._tone2_active = False
        self._tone2_status_active = False
        self._intertrial_resolution_request = None
        self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations.clear()
        self._send_block_reasons.clear_all()
        self._session_data_recorder.request_abort()
        self._cancel_automatic_stop_timers()
        if token is not None:
            self._recording_session.take_pending_end(token)
        self._record_start_timer.cancel()
        self._record_start_timer = no_op_timer
        self._writer_close_timer.cancel()
        self._writer_close_timer = no_op_timer
        if previous_status is SessionRecordingStatus.ANALYZING:
            logger.notice(
                "Cancelling pending pellet-trial analysis before deleting %s",
                self._aborting_project.short_id,
            )
            self._finish_abort_recording(token=token)
            return True
        if previous_status is SessionRecordingStatus.STOPPING:
            logger.notice(
                "Abort requested while camera writers are closing for %s",
                self._aborting_project.short_id,
            )
            return True
        stopped = self._behavior.algorithm.end_capture_session(
            reason=RecordingEndingReason.MANUAL_ABORT,
        )
        if not stopped:
            if previous_status is SessionRecordingStatus.ARMING:
                # A failed/declined start has no active behavior session to
                # stop. Keep Abort ownership and verify that no camera writer
                # appeared before deleting the reserved session.
                self._abort_cleanup_timer.cancel()
                self._abort_cleanup_timer = make_daemon_timer(
                    1.0,
                    lambda token=token: self._finish_abort_if_never_started(token),
                )
                self._abort_cleanup_timer.start()
                return True
            self._set_session_recording_status(
                previous_status,
                expected=(SessionRecordingStatus.ABORTING,),
                token=token,
            )
            self._aborting_project = None
            return False
        if previous_status == SessionRecordingStatus.ARMING:
            self._abort_cleanup_timer.cancel()
            self._abort_cleanup_timer = make_daemon_timer(
                1.0,
                lambda token=token: self._finish_abort_if_never_started(token),
            )
            self._abort_cleanup_timer.start()
        return True

    def _finish_abort_if_never_started(
        self,
        token: Optional[SessionGeneration] = None,
    ) -> None:
        if token is not None and not self._recording_session.is_current(
            token,
            statuses=(SessionRecordingStatus.ABORTING,),
        ):
            logger.info("ignoring stale abort-cleanup callback: %s", token)
            return
        if (
            self._recording_session.status == SessionRecordingStatus.ABORTING
            and not self._abort_had_recording_started
            and all(
                camera.video_status != CaptureProcessStatus.RECORDING
                for camera in self._get_recording_cams()
            )
        ):
            self._finish_abort_recording(token=token)

    def check_target_status_valid(self, target: AppModelStatus):
        current_status = self._status
        if (
            target != current_status
            and self._recording_session.status != SessionRecordingStatus.READY
        ):
            raise InvalidTargetAppModelStatus(
                "System Mode cannot change while a recording is being captured or analyzed"
            )
        if target != current_status:
            valid = app_status_is_target_status_valid(current_status, target)
            if not valid:
                raise InvalidTargetAppModelStatus(f"New status {target} not valid for current status {current_status}")

    def is_target_status_valid(self, target: AppModelStatus) -> bool:
        try:
            self.check_target_status_valid(target)
        except InvalidTargetAppModelStatus:
            return False
        return True

    @property
    def status(self) -> AppModelStatus:
        return self._status

    @status.setter
    def status(self, status: AppModelStatus):
        prev = self._status
        if status == prev:
            return
        self.check_target_status_valid(status)
        self._status = status
        algo_status = app_status_to_behavior_algo_status(status)
        if algo_status is not None:
            self._behavior.algorithm.status = algo_status
        self.property_changed(self.Props.STATUS, status, prev)
        is_from_start = status in {AppModelStatus.RUNNING, AppModelStatus.IDLE}
        for cam in self._cameras:
            # NB: using is_triggered=None to ensure same state is kept in process side,
            # see: VideoRecord._disable_record()
            cam.on_trigger_recording(False, is_triggered=None, is_from_start=is_from_start)
            # kind of strangely, this can actually start the recording on the camera,
            # if it's continous mode and is_from_start is not True, or else it was already recording.
        if status in {AppModelStatus.IDLE, AppModelStatus.CALIBRATION_3D, AppModelStatus.CALIBRATION_DCS}:
            self._analysis.stop()
        else:
            self._analysis.restart()
        # reload training plans:
        self.reload_training_plans()
        status_file_path = self.status_file_path.expanduser()
        status_file_path.parent.mkdir(parents=True, exist_ok=True)
        if status == AppModelStatus.IDLE:
            status_file_path.unlink(missing_ok=True)
        else:
            with status_file_path.open("w") as fh:
                print(f"status={status.value!r}", file=fh)

    @property
    def calibration_library_root(self) -> Path:
        """<configuration location>/calibrations, where the calibrations are kept."""
        return library_root(Path(self._preferences.configuration_location).expanduser())

    def _read_live_3d_setting(self) -> bool:
        settings = read_settings(self.calibration_library_root)
        self._live_settings = settings
        # Read here, so the stage scale follows the same once-per-load rule (stage_scale_settings).
        root = self.calibration_library_root
        stage_scale_settings = (
            {STAGE_SCALE_SETTING: settings[STAGE_SCALE_SETTING]} if STAGE_SCALE_SETTING in settings else {})
        if not settings:
            # As dcs_state.stage_scale_settings, through _unreadable_settings.
            unreadable = _unreadable_settings(settings_path(root))
            if unreadable:
                stage_scale_settings = {SETTINGS_UNREADABLE: unreadable}
        # Assigned once, under the lock refresh_dcs_state reads it with: never an empty
        # intermediate that would hide an unreadable file's marker.
        with self._dcs_state_lock:
            self._stage_scale_settings = stage_scale_settings
        value = settings.get(_LIVE_3D_SETTING, True)
        return value if isinstance(value, bool) else True

    @property
    def stage_scale_settings(self) -> Dict[str, Any]:
        """The library settings' measured stage scale as the last calibration load read it
        (dcs_state.stage_scale_of): what DCS records when measured and is checked against."""
        return dict(self._stage_scale_settings)

    @property
    def live_3d_enabled(self) -> bool:
        """Whether live 3D runs: <library>/settings.yaml `live3d`, True when it is missing or unreadable.

        Read once per calibration load and by the setter, then cached: it is asked on every
        DCS hold and hand-over, which must not read a file each time.
        """
        if self._live_3d_setting is None:
            self._live_3d_setting = self._read_live_3d_setting()
        return self._live_3d_setting

    @live_3d_enabled.setter
    @_serialized_session_configuration
    def live_3d_enabled(self, enabled: bool) -> None:
        """Switch live 3D on or off, store it, and reinstall the pose algorithm.

        Off, 2D pose keeps running; the drift monitor and the DCS are unavailable with the
        reason "live 3D is off" (_install_pose_algorithm, refresh_dcs_state). Nothing switches
        it on again by itself. Refused with a RuntimeError while a session is not Ready, and
        with "live 3D cannot be switched while <state>" while a 3D or coordinate-system
        calibration runs (the states set active refuses in); Preferences shows the reason.
        """
        state = _SET_ACTIVE_REFUSED_STATUSES.get(self._status)
        if state is not None:
            raise RuntimeError(f"live 3D cannot be switched while {state}")
        self._require_session_ready_for_configuration("Changing live 3D")
        enabled = bool(enabled)
        self._live_3d_setting = self._read_live_3d_setting()
        if enabled == self._live_3d_setting:
            return
        self._write_library_settings(RuntimeError, **{_LIVE_3D_SETTING: enabled})
        self._live_3d_setting = enabled
        logger.notice("live 3D is now %s", "on" if enabled else "off")
        self._reload_calib_guarded(self._active_calibration_dir, report=True)
        self.refresh_dcs_state()
        # A stale DCS blocks Record only with live 3D on (recording_blockers), and stays stale
        # through this switch, which refresh_dcs_state announces only when the state changes.
        self.property_changed(self.Props.RECORDING_BLOCKERS, self.recording_blockers, None)

    @_serialized_session_configuration
    def set_active_calibration(self, calibration_id: str, *, by: Optional[str] = None) -> Optional[str]:
        """Make library entry `calibration_id` the active calibration and load it.

        Under the session lock, as every configuration change is: refused while a session
        is not Ready (it arms, records or finalizes; _require_session_ready_for_configuration's
        rule, in its own words) and while a 3D or coordinate-system calibration runs, with "set active is not possible while <state>"; live 3D must not
        change under any of them. The pointer is written through library.set_active (who
        did it, `by`, defaults to the login name), then the calibration reloads. Returns
        None, or why it was not set (an unknown or unreadable entry, a write that failed)
        or not loaded. Never raises for those.
        """
        state = _SET_ACTIVE_REFUSED_STATUSES.get(self._status)
        if state is None and self._recording_session.status is not SessionRecordingStatus.READY:
            state = self._recording_session.status.value
        if state is not None:
            return f"set active is not possible while {state}"
        root = self.calibration_library_root
        try:
            set_active(root, calibration_id, by=by if by is not None else getpass.getuser())
        except Exception as err:
            logger.exception("3D calibration %s: not set active", calibration_id)
            return f"{calibration_id[:8]} was not set active: {err or type(err).__name__}"
        try:
            self.reload_calib(None)
        except Exception as err:
            logger.exception("3D calibration %s: set active, but could not be loaded", calibration_id)
            return f"Set active, but it could not be loaded: {err or type(err).__name__}. Restart the app."
        logger.success("3D calibration %s: set active", calibration_id)
        return None

    @property
    def _dcs_held_off(self) -> bool:
        """The loaded DCS configuration is kept but not used: stale, or live 3D is off."""
        return self._dcs_state is DcsState.STALE or not self.live_3d_enabled

    @property
    def _dcs_unusable(self) -> bool:
        """A DCS configuration exists but is held off, so DCS values cannot be converted. With
        none at all (MISSING) DCS-valued offsets are used as motor values, as they always were."""
        return self._dcs_state is not DcsState.MISSING and self._dcs_held_off

    def _resolve_calibration(self, calib_dir: Optional[Path]) -> Tuple[Optional[Path], Optional[str]]:
        """(the folder reload_calib loads, None), or (None, why there is none).

        `calib_dir` as given; else the library's active entry (active.yaml). A library that
        has never been used (no entry and no decisions.jsonl) first imports the folders that
        predate it (import_existing), so a rig keeps its calibration on its first start with
        the library. The import is idempotent; one that fails is logged, and the app starts
        without a calibration. A library that has entries but no active.yaml is not imported
        into again, which could make an old folder's calibration active behind the operator's
        back: there is no active calibration, 2D only, with the reason
        "no active calibration in <library>: active.yaml is missing".

        A library already in use imports, on every start, the older version's folders it does
        not hold yet (a rollback and roll-forward: an older version installs into
        4mm_6r_8c_4x), never moving the pointer for them (_import_older_calibrations).
        """
        if calib_dir is not None:
            return Path(calib_dir).expanduser(), None
        config = Path(self._preferences.configuration_location).expanduser()
        root = library_root(config)
        pointer = root / ACTIVE_FILE
        in_use = pointer.exists() or has_entries(root) or root.joinpath(DECISIONS_FILE).exists()
        if in_use:
            self._import_older_calibrations(config, root)
        if not pointer.exists():
            if in_use:
                logger.warning("no active 3D calibration: the library %s has calibrations but no %s",
                               root, ACTIVE_FILE)
                return None, f"no active calibration in {root}: {ACTIVE_FILE} is missing"
            try:
                added = import_existing(config)
                if added:
                    logger.notice("imported %d existing 3D calibration(s) into the library %s", len(added), root)
            except Exception:
                logger.exception("could not import the existing 3D calibrations under %s into the library", config)
        try:
            calibration_id = active_id(root)
        except Exception:
            logger.exception("could not read the active 3D calibration in %s", root)
            calibration_id = None
        if calibration_id is None:
            named = pointer_id(root) if pointer.exists() else None
            if named is not None:
                try:
                    entry_path(root, named)
                except CalibrationResolutionError as err:
                    # An entry that is gone or half-written (an empty calibration.yaml).
                    return None, f"{NO_ACTIVE_CALIBRATION}: {pointer} names {named}, which is not usable: {err}"
            if pointer.exists():
                return None, (f"{NO_ACTIVE_CALIBRATION}: {pointer} is unreadable or names a calibration"
                              " that is not in the library")
            return None, f"{NO_ACTIVE_CALIBRATION}: {pointer} does not exist"
        return root / calibration_id, None

    def _import_older_calibrations(self, config: Path, root: Path) -> None:
        """Import the 4mm_6r_8c_4x folder and its dated backups that the library does not hold
        yet, as entries with an "import" decision, never active (import_existing(activate=False)).

        When the 4mm_6r_8c_4x folder's calibration is not the active one and was made after it
        (or there is no active one), the operator is told, once per start, that it was
        imported and must be set active to be used. Never raises: a failure is logged.
        """
        self._calibration_note = None
        try:
            added = import_existing(config, activate=False)
            if added:
                logger.notice("imported %d 3D calibration(s) made by an older version into the library %s,"
                              " not active: %s", len(added), root, ", ".join(added))
            folder_id = active_folder_id(config)
            current = pointer_id(root)
            if (current is None or folder_id is None or folder_id == current
                    or not root.joinpath(folder_id).is_dir()):
                return
            made = _local_naive(calibration_created(root / folder_id))
            if (current is not None and root.joinpath(current).is_dir()
                    and made <= _local_naive(calibration_created(root / current))):
                return
        except Exception:
            logger.exception("could not import the 3D calibrations made by an older version under %s", config)
            return
        self._calibration_note = (f"A calibration made by an older version ({made:%Y-%m-%d %H:%M}) is in the"
                                  " calibration library; set it active there to use it.")
        logger.warning("3D calibration %s: %s", folder_id, self._calibration_note)

    def _is_library_entry(self, folder: Optional[Path]) -> bool:
        if folder is None:
            return False
        try:
            return Path(folder).parent.resolve() == self.calibration_library_root.resolve()
        except OSError:
            return False

    def camera_offsets_path(self, folder: Optional[Path] = None) -> Optional[Path]:
        """The camera offsets file in force for the calibration in `folder` (the active one by default).

        For a library entry, the one library.current_offsets_path picks in
        <library>/.offsets/<offsets_key>/ (the newest DCS run's), as offline does; None when DCS has
        written none there yet. In any other folder (a legacy folder or one given explicitly),
        <folder>/camera_offsets.pkl, as before. None when there is no calibration.
        """
        folder = self._active_calibration_dir if folder is None else Path(folder)
        if folder is None:
            return None
        if self._is_library_entry(folder):
            return current_offsets_path(self.calibration_library_root, folder.name)
        return folder / DEFAULT_CAM_OFFSET_FILE_NAME

    def write_camera_offsets(self, folder: Path, cam_offsets: Mapping[str, Any]) -> Path:
        """Keep DCS's `cam_offsets` for the calibration in `folder`, and return the file.

        For a library entry, a new <library>/.offsets/<offsets_key>/camera_offsets-<UTC time>.pkl, never
        overwriting an earlier run's (library.write_offsets). In any other folder,
        <folder>/camera_offsets.pkl, the previous one first copied to a dated backup, as before.
        """
        folder = Path(folder)
        data = pickle.dumps(dict(cam_offsets))
        if self._is_library_entry(folder):
            return write_offsets(self.calibration_library_root, folder.name, data)
        path = folder / DEFAULT_CAM_OFFSET_FILE_NAME
        if path.exists():
            backup = path.with_name(f"{path.name}_{datetime.now().strftime(DATE_TIME_FORMAT)}")
            shutil.copy(path, backup)
        path.write_bytes(data)
        return path

    def reload_calib(self, calib_dir: Optional[Path]):
        """Load the 3D calibration in `calib_dir`, else the library's active one.

        A geometry with no preset and an unreadable index turn live 3D off and are
        reported through on_error. Any other failure turns live 3D off for that folder as
        a guarded load does (_live_3d_off_after_failed_load) and raises to the caller,
        which reports it. Either way dcs_state then follows the calibration now active.
        """
        # This load's own folder, not instance state another load could change meanwhile.
        folder = Path(calib_dir).expanduser() if calib_dir is not None else None
        try:
            folder, no_calibration = self._resolve_calibration(calib_dir)
            self._load_calibration(folder, no_calibration, report=True)
        except BaseException as err:
            # Live 3D must not carry on with the parameters loaded before: after an install the
            # folder holds another calibration, and sessions recorded meanwhile would name it
            # while their 3D used the old one (ruling R56). A fallback or a recompute that
            # fails too is only logged: the caller gets the load's error.
            if isinstance(err, Exception):
                try:
                    self._live_3d_off_after_failed_load(folder, err, report=False)
                except Exception:
                    logger.exception("could not turn live 3D off after the failed load of %s", calib_dir)
            try:
                self.refresh_dcs_state()
            except Exception:
                logger.exception("could not recompute the DCS state after the failed load of %s", calib_dir)
            raise
        self.refresh_dcs_state()

    def _calibration_problem(self, message: str, *, report: bool) -> None:
        """Why live 3D is off: to the operator, or only to the log when not reporting."""
        if report:
            self.on_error("3D calibration", message)
        else:
            logger.warning("3D calibration, before the camera configuration is loaded: %s", message)

    def _load_calibration(self, calib_src_dir: Optional[Path], no_calibration: Optional[str], *, report: bool):
        """Load the calibration in `calib_src_dir`, as _resolve_calibration gave it with
        `no_calibration`, the reason there is none when it is None."""
        logger.info("loading calib from %s", calib_src_dir)
        if report and self._calibration_note is not None:
            note, self._calibration_note = self._calibration_note, None
            self.on_error("3D calibration", note)
        # The live 3D setting is read once per load, then cached (live_3d_enabled).
        self._live_3d_setting = self._read_live_3d_setting()
        self._calibration_unreadable = None
        # The folder is committed before anything in it is read, so the next configuration
        # load retries it even when this load raises: after an install, the folder active
        # before may be a dated backup by now. The index, preset and disabled reason are
        # committed below, just before the pose algorithm is installed. A load that raises
        # anywhere is turned into live 3D off for this folder by its caller (reload_calib,
        # _reload_calib_guarded: _live_3d_off_after_failed_load).
        self._active_calibration_dir = calib_src_dir if calib_src_dir is not None and calib_src_dir.exists() else None
        frame_transform = None
        calibration_index = None
        calibration_format = None
        live_preset = None
        live_geometry = None
        live_cameras = ()
        disabled_reason = None
        offsets_file = None
        if calib_src_dir is None:
            # No active entry in the library: 2D only, and the reason recorded.
            stereo_params = None
            calib_metadata = None
            square_size = None
            cam_names = None
            cam_offsets = None
            disabled_reason = no_calibration
            logger.warning("live 3D is off: %s", disabled_reason)
        elif (calib_src_dir.joinpath(INDEX_FILE).exists()
                and not is_multires_calibration(calib_src_dir)
                and not is_legacy_entry(calib_src_dir)):
            # A legacy folder has no index at all, so this one is a format-2
            # calibration that cannot be read. Loading it the legacy way would
            # put another calibration's files in its place, or fail obscurely.
            stereo_params = None
            calib_metadata = None
            square_size = None
            cam_names = None
            cam_offsets = None
            disabled_reason = f"{INDEX_FILE} unreadable: {calib_src_dir}"
            self._calibration_unreadable = _unreadable_reason(calib_src_dir, _index_error(calib_src_dir))
            self._calibration_problem(disabled_reason, report=report)
        elif calib_src_dir.exists() and is_multires_calibration(calib_src_dir):
            calibration_index = load_index(calib_src_dir)
            calibration_format = calibration_index.format
            # The measured frame replaces the camera angles and the square size.
            calib_metadata = None
            square_size = None
            cam_offsets, offsets_file = _load_camera_offsets(calib_src_dir, self.camera_offsets_path(calib_src_dir))
            if calibration_format >= 3 and offsets_file is not None and not is_motor_frame(cam_offsets):
                # Measured in another frame (a pair frame, before format-3 3D moved to the motor
                # frame): never applied to motor-frame points. The DCS is STALE until redone.
                logger.warning("%s is not marked as motor-frame offsets; live 3D uses zero offsets until"
                               " Calibrate Coordinate System is redone", offsets_file["name"])
                cam_offsets, offsets_file = {"x_off": 0.0, "y_off": 0.0, "z_off": 0.0}, None
            if calibration_format >= 3:
                # Every calibrated live camera; no camera is special.
                live_set, disabled_reason = self._load_live_cameras(calib_src_dir, calibration_index, report=report)
                stereo_params = cam_names = None
                if live_set is not None:
                    live_cameras, frame_transform, live_geometry = live_set
                    live_preset = None
            else:
                live_preset, disabled_reason = self._load_live_preset(calib_src_dir, calibration_index, report=report)
                if live_preset is None:
                    stereo_params = cam_names = None
                else:
                    stereo_params, frame_transform = live_preset.stereo_params, live_preset.frame_transform
                    live_geometry = live_preset.geometry
                    # The pair the left-right stereo parameters are keyed by (STEREO_KEY).
                    cam_names = list(_LIVE_PAIR)
        elif calib_src_dir.exists():
            # A legacy folder, or its copy in the library (an imported entry).
            calibration_format = "legacy"
            stereo_params = load_calib_stereo_params(
                calib_src_dir.joinpath('camera_matrix', 'stereo_params.pickle')
            )
            metadata_path = calib_src_dir.joinpath('calibration_userset.yaml')
            with metadata_path.open() as fh:
                calib_metadata = yaml.safe_load(fh)
            # A library entry is named by its id; the board is in the name it was imported from.
            square_size, _, _, _ = calibration_FLIR.get_calibration_info(legacy_folder_name(calib_src_dir))
            cam_names = calibration_FLIR.get_video_list(calib_src_dir.as_posix())
            cam_offsets, offsets_file = _load_camera_offsets(calib_src_dir, self.camera_offsets_path(calib_src_dir))
        else:
            stereo_params = None
            calib_metadata = None
            square_size = None
            cam_names = None
            cam_offsets = None
            disabled_reason = f"no 3D calibration at {calib_src_dir}"
            logger.warning("calib_src_dir=%r does not exist", calib_src_dir.as_posix())
        self._active_calibration_index = calibration_index
        self._active_calibration_format = calibration_format
        self._active_calibration_preset = live_geometry
        self._active_offsets_file = offsets_file
        self._live_3d_disabled_reason = disabled_reason
        self._install_pose_algorithm(
            stereo_params=stereo_params,
            calib_metadata=calib_metadata,
            cam_names=cam_names,
            square_size=square_size,
            cam_offsets=cam_offsets,
            frame_transform=frame_transform,
            live_cameras=live_cameras,
        )

    def _reload_calib_guarded(self, calib_dir: Optional[Path], *, report: bool) -> None:
        """reload_calib that never raises, for AppModel's construction and configuration loads.

        A geometry with no preset and an unreadable index turn live 3D off as in
        reload_calib. Anything else it would raise on, such as a truncated pickle or a
        missing preset file, also turns live 3D off, with its traceback logged, and the
        app starts or the configuration load completes: the calibration is part of
        neither. With `report`, the reason reaches the operator through on_error;
        without it, the log only. Explicit reloads (DCS, the 3D calibration) turn live 3D
        off the same way, then raise.
        """
        folder = Path(calib_dir).expanduser() if calib_dir is not None else None
        try:
            folder, no_calibration = self._resolve_calibration(calib_dir)
            self._load_calibration(folder, no_calibration, report=report)
        except Exception as err:
            self._live_3d_off_after_failed_load(folder, err, report=report)

    def _live_3d_off_after_failed_load(self, folder: Optional[Path], err: Exception, *, report: bool) -> None:
        """After a load of `folder` raised: live 3D off, and `folder` the active calibration.

        The folder is kept, so the next configuration load tries it again, and so is its
        index when it still reads, so the DCS state follows that calibration's id (a DCS
        measured against another one is STALE and blocks Record) and the session metadata
        names it with a live3dDisabledReason, which offline 3D refuses. With `report`, the
        reason reaches the operator through on_error.
        """
        logger.exception("live 3D is off: the 3D calibration in %s could not be loaded", folder)
        exists = folder is not None and folder.exists()
        self._active_calibration_dir = folder if exists else None
        self._active_calibration_index = _readable_index(folder) if exists else None
        self._active_calibration_format = (
            self._active_calibration_index.format if self._active_calibration_index is not None
            else "legacy" if exists and (is_legacy_entry(folder) or not folder.joinpath(INDEX_FILE).exists())
            else None
        )
        self._active_calibration_preset = None
        self._active_offsets_file = None
        self._live_3d_disabled_reason = f"could not load {folder}: {type(err).__name__}: {err}"
        # No camera is in a calibration that did not load, whatever its index says.
        self._calibration_unreadable = _unreadable_reason(folder, f"{type(err).__name__}: {err}")
        self._install_pose_algorithm()
        if report:
            self.on_error("3D calibration", self._live_3d_disabled_reason)

    def _install_pose_algorithm(
        self,
        *,
        stereo_params=None,
        calib_metadata=None,
        cam_names=None,
        square_size=None,
        cam_offsets=None,
        frame_transform=None,
        live_cameras=(),
    ) -> None:
        """Build the PoseAlgorithm for these calibration inputs and hand it to inference.

        With no stereo parameters, live 3D is off and 2D pose runs as usual. So it is with
        the live 3D setting off, whatever the calibration holds.
        """
        if not self.live_3d_enabled:
            stereo_params = calib_metadata = cam_names = square_size = cam_offsets = frame_transform = None
            live_cameras = ()
            self._live_3d_disabled_reason = LIVE_3D_OFF
        inference = self._inference
        model_location = inference.model_location if inference is not None else None
        pose_algo = PoseAlgorithm(
            stereo_params=stereo_params,
            calib_metadata=calib_metadata,
            cam_names=cam_names,
            square_size=square_size,
            cam_offsets=cam_offsets,
            frame_transform=frame_transform,
            live_cameras=live_cameras,
            seen_policy=self._read_seen_policy(),
            min_views=self._read_min_3d_cameras(),
            # The legacy or format-2 pair: the cameras in configuration slots Left and Right.
            pair_queue_names=(() if self._left_camera is None or self._right_camera is None
                              else (self._left_camera.name, self._right_camera.name)),
            # Per backend, then per model. The TensorFlow engine saturates
            # its likelihood at 1.0 while the PyTorch engine reports a real
            # distribution, so a single constant cannot gate both - and the
            # PyTorch scale differs by backbone too: a cspnext_s never
            # scores above 0.33, so the backend default of 0.6 would hold
            # rh_grab_seen permanently False. An unmeasured backbone, or a
            # project this cannot read, falls back to the backend default.
            # The model location has to reach both calls. Without it
            # selected_backend() answers from what is installed, which on a box
            # with both engines is TensorFlow, and a YOLO model was then gated
            # at TensorFlow's 0.9 - above the confidence it ever reaches, so
            # the pellet never once appeared on the overlay.
            confidence_threshold=confidence_threshold(
                selected_backend(model_path=model_location),
                model_path=model_location,
            ),
        )
        if self._pose_algorithm is not None:
            # The frame rate is the cameras', set by the configuration load, not
            # the calibration's; a reload must not drop it.
            pose_algo.frame_rate = self._pose_algorithm.frame_rate
        if inference is not None:
            pose_algo.initialize(inference.pose_parts)
            inference.pose_algorithm = pose_algo
        self._pose_algorithm = pose_algo

    def _load_live_preset(
        self, calib_dir: Path, index: CalibrationIndex, *, report: bool,
    ) -> Tuple[Optional[LoadedPreset], Optional[str]]:
        """(the left-right preset the live frames are in, None), or (None, why live 3D is off).

        Live 3D is still the left-right pair. Live frames reach inference pooled to the base
        capture, so each camera's configured base geometry is its pixel space. The configured
        left and right must be the calibration's left and right, matched by serial
        (calibrated_cameras), both calibrated and at the same geometry, and the calibration
        must hold the pair at it; the preset comes through load_preset_set's stereo. Otherwise
        live 3D stays off and the operator is told why; another preset is never substituted,
        since its pixels are not the frames' pixels. 2D pose keeps running either way.
        """
        try:
            match = match_cameras(index.cameras, self._configured_serials(), self._configured_slots())
            problems = []
            # The pair is the cameras in configuration slots Left and Right, whatever their ids.
            for role, camera in zip(_LIVE_PAIR, (self._left_camera, self._right_camera)):
                name = role if camera is None else camera.name
                calibrated_as = match.calibrated.get(name)
                if calibrated_as == role:
                    continue
                problems.append(
                    f"{name}: {match.reasons.get(name, NOT_IN_CALIBRATION)}" if calibrated_as is None
                    else f"{name}: it is the calibration's {calibrated_as}"
                )
            if problems:
                raise CalibrationGeometryError(
                    "live 3D needs left and right calibrated as left and right: " + "; ".join(problems))
            cameras = {"left": self._left_camera, "right": self._right_camera}
            geometries = {
                name: live_inference_geometry(camera.active_config.params if camera is not None else {})
                for name, camera in cameras.items()
            }
            if geometries["left"] != geometries["right"]:
                raise CalibrationGeometryError(
                    "live 3D needs left and right at the same geometry; left is "
                    f"{_describe_geometry(geometries['left'])}, right is {_describe_geometry(geometries['right'])}")
            if geometries["left"] not in index.presets:
                # Raises with the presets the calibration has.
                return load_preset(calib_dir, geometries["left"]), None
            loaded = load_preset_set(calib_dir, geometries, derived_root=derived_root(self.calibration_library_root))
            if loaded.stereo is None:
                raise CalibrationGeometryError(
                    f"the calibration in {calib_dir} has no left-right preset at {_describe_geometry(geometries['left'])}")
            return loaded.stereo, None
        except (CalibrationGeometryError, ValueError) as err:
            self._calibration_problem(str(err), report=report)
            return None, str(err)

    def _read_live_3d_camera_cap(self) -> int:
        """<library>/settings.yaml `live3dCameras`, as the calibration load read it: at most how many
        live cameras live 3D uses, 2 to 6; default every calibrated live camera (6)."""
        value = self._live_settings.get(_LIVE_3D_CAMERAS_SETTING, _LIVE_3D_CAMERAS_DEFAULT)
        if isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= _LIVE_3D_CAMERAS_MAX:
            logger.warning("%s %r is not a whole number from 2 to %d; using %d", _LIVE_3D_CAMERAS_SETTING, value,
                           _LIVE_3D_CAMERAS_MAX, _LIVE_3D_CAMERAS_DEFAULT)
            return _LIVE_3D_CAMERAS_DEFAULT
        return value

    def _read_min_3d_cameras(self) -> int:
        """<library>/settings.yaml `min3dCameras`, as the calibration load read it: the cameras a
        live 3D point needs, 2 to 6, default 2."""
        value, problem = parse_min_views(self._live_settings.get(MIN_VIEWS_SETTING))
        if problem is not None:
            logger.warning(problem)
        return value

    def _read_seen_policy(self) -> str:
        """<library>/settings.yaml `liveSeen`, as the calibration load read it: how pellet and mouse seen combine the live cameras (default all)."""
        policy, problem = parse_seen_policy(self._live_settings.get(_LIVE_SEEN_SETTING))
        if problem is not None:
            logger.warning(problem)
        return policy

    def _load_live_cameras(
        self, calib_dir: Path, index: CalibrationIndex, *, report: bool,
    ):
        """((live cameras, frame transform, their shared geometry or None), None),
        or (None, why live 3D is off), for a format-3 calibration.

        The live cameras are the reach cameras, in live-queue order (enabled, primary first), that the
        calibration calibrated, matched by serial (match_cameras), at each one's configured live
        geometry, up to live3dCameras of them. Each is bound to its calibration data by its
        queue name, so the queue's order does not matter. 2 or more are needed. A geometry the
        calibration has no file for is derived into the library's .derived cache.
        """
        try:
            match = match_cameras(index.cameras, self._configured_serials(), self._configured_slots())
            cap = self._read_live_3d_camera_cap()
            chosen, left_out = [], []
            ordered = [camera for camera in self._ordered_reach_cameras()
                       if not self._is_independent_stim_camera(camera)]
            # The live queue's order (enabled, primary first), then the disabled cameras, so a
            # camera enabled later is live without a reload when the cap leaves room for it.
            for camera in [c for c in ordered if c.is_enabled] + [c for c in ordered if not c.is_enabled]:
                calibrated_as = match.calibrated.get(camera.name)
                if calibrated_as is None:
                    left_out.append(f"{camera.name}: {match.reasons.get(camera.name, NOT_IN_CALIBRATION)}")
                elif calibrated_as in (c for _, c, _ in chosen):
                    left_out.append(f"{camera.name}: the calibration's {calibrated_as} is already live")
                elif len(chosen) >= cap:
                    left_out.append(f"{camera.name}: beyond {_LIVE_3D_CAMERAS_SETTING} = {cap}")
                else:
                    chosen.append((camera.name, calibrated_as,
                                   live_inference_geometry(camera.active_config.params)))
            if len(chosen) < 2:
                raise CalibrationGeometryError(
                    "live 3D needs 2 calibrated live cameras"
                    + (f"; {'; '.join(left_out)}" if left_out else "; there are fewer than 2 live cameras"))
            loaded = load_preset_set(calib_dir, {cal: g for _, cal, g in chosen},
                                     derived_root=derived_root(self.calibration_library_root))
            _, toml_cameras = load_anipose_toml(loaded.toml_path)
            by_name = {c.name: c for c in toml_cameras}
            live = tuple(
                LiveCamera(name, by_name[cal].matrix, by_name[cal].distortions, by_name[cal].projection)
                for name, cal, _ in chosen)
            transform = oriented_transform(motor_to_inference_signs())
            if len(chosen) > _LIVE_3D_CAMERAS_WARN_ABOVE:
                logger.warning("live 3D on %d cameras: live pose latency is measured with at most %d posed cameras"
                               " on the T1000; set %s to limit it", len(chosen), _LIVE_3D_CAMERAS_WARN_ABOVE,
                               _LIVE_3D_CAMERAS_SETTING)
            geometries = {g for _, _, g in chosen}
            logger.info("live 3D on %s, motor frame%s", ", ".join(f"{n} (calibration {c})" for n, c, _ in chosen),
                        f"; not live: {'; '.join(left_out)}" if left_out else "")
            return (live, transform, geometries.pop() if len(geometries) == 1 else None), None
        except (CalibrationGeometryError, ValueError) as err:
            self._calibration_problem(str(err), report=report)
            return None, str(err)

    # --- the camera order: ids camera1..N, left to right from behind the mount -----------------

    def _apply_camera_order(self, configuration: SystemConfiguration) -> None:
        """Name the configuration's cameras by their ids, and warn (never block) when the
        operator has not confirmed the order or the cameras changed since."""
        self._camera_order_keys = list(configuration.camera_order)
        self._camera_order = apply_camera_ids(configuration.cameras, configuration.camera_order)
        configuration._camera_map = {}
        warning = self._camera_order.warning()
        if self._acquisition.started:
            # The capture and inference processes hold the names they started with: a camera keeps
            # its name until System Mode is Idle, so live 3D never binds a camera to another's slot.
            kept = []
            for conf in configuration.cameras:
                current = self._camera_by_id.get(conf.id)
                if current is not None and current.name != conf.name:
                    kept.append(f"{current.name} (would be {conf.name})")
                    conf.name = current.name
            if kept:
                warning = (f"{warning}; " if warning else "") + (
                    "the new camera ids apply when System Mode is Idle: " + ", ".join(kept))
        if warning is not None:
            message = (f"{warning}. Cameras are numbered camera1..N left to right as seen from behind the"
                       " mount: check and confirm the order in Preferences → Cameras.")
            logger.warning("camera order: %s", message)
            self.on_error("Camera order", message)

    @property
    def camera_order_confirmed(self) -> bool:
        return self._camera_order is not None and self._camera_order.confirmed

    @property
    def camera_order_warning(self) -> Optional[str]:
        return None if self._camera_order is None else self._camera_order.warning()

    def ordered_cameras(self) -> Tuple[VideoCaptureModel, ...]:
        """Every configured camera, camera1 first."""
        return tuple(sorted(self._cameras, key=lambda c: camera_order_position(c.name)))

    def _camera_order_metadata(self) -> Dict[str, Any]:
        cameras = self.ordered_cameras()
        return {
            "confirmed": self.camera_order_confirmed,
            "leftToRight": [camera.name for camera in cameras],
            "keys": [camera_key(camera.active_config) for camera in cameras],
        }

    def suggest_camera_order(self) -> Tuple[List[VideoCaptureModel], List[VideoCaptureModel]]:
        """(the calibrated cameras left to right as the active calibration's fit places them,
        the cameras it cannot place, in their current order).

        A suggestion for the operator to confirm: it assumes the cameras are mounted image-upright.
        """
        folder, index = self._active_calibration_dir, self._active_calibration_index
        cameras = list(self.ordered_cameras())
        if folder is None or index is None:
            return [], cameras
        try:
            fit = load_sensor_fit(folder)
        except Exception as err:
            logger.warning("no camera order suggestion from %s: %s", folder, err)
            return [], cameras
        match = self._camera_match()
        by_calibration = {cal: camera for camera in cameras for name, cal in match.calibrated.items()
                          if name == camera.name}
        poses = {cal: (m.rvec, m.tvec) for cal, m in fit.cameras.items() if cal in by_calibration}
        placed = [by_calibration[cal] for cal in suggest_left_to_right(poses)]
        return placed, [camera for camera in cameras if camera not in placed]

    @_serialized_session_configuration
    def set_camera_order(self, left_to_right: Sequence[CameraId], nicknames: Mapping[CameraId, str]) -> None:
        """Confirm the cameras' order (configuration slots, leftmost first, every configured camera
        once) and their nicknames into the configuration file it was loaded from, then load it again
        so every camera takes its new id. Refused while a session is not Ready, while the
        acquisition runs, with runtime camera overrides, and after an incomplete load."""
        self._require_session_ready_for_configuration("Changing the camera order")
        if self._acquisition.started:
            # The running capture and inference processes know the cameras by their current ids.
            raise RuntimeError("Set System Mode to Idle before changing the camera order")
        if self._loaded_configuration is None or self._loaded_configuration_path is None:
            raise RuntimeError("Cannot change the camera order before a system configuration is loaded")
        if self._loaded_configuration_has_runtime_override:
            raise RuntimeError("Cannot save the camera order: this run uses runtime camera source overrides")
        if self._configuration_load_incomplete:
            raise RuntimeError("Cannot save the camera order: the last configuration load did not complete")
        configured = {camera.camera_id for camera in self._cameras}
        if len(left_to_right) != len(set(left_to_right)) or set(left_to_right) != configured:
            raise ValueError("the camera order must list every configured camera once")
        # Only the order and the nicknames change: the operator's file is read back as it is, so
        # no runtime state (a training plan's device settings, say) is written into it.
        configuration = self.get_config_from_location(self._loaded_configuration_path)
        self._ensure_optional_stim_camera(configuration)
        previous_ids = {camera.camera_id: camera.name for camera in self._cameras}
        was_confirmed = self.camera_order_confirmed
        for conf in configuration.cameras:
            nickname = str(nicknames.get(conf.id, conf.nickname) or "").strip()
            conf.nickname = nickname or legacy_nickname(conf)
        configuration.camera_order = order_keys(configuration.cameras, list(left_to_right))
        new_ids = assign_camera_ids(configuration.cameras, configuration.camera_order).ids
        configuration.save_file(self._loaded_configuration_path, as_yaml=True)
        self._remap_camera_settings({
            # Settings written under the ids in force, or before ids under the slots' old labels.
            (previous_ids[slot] if was_confirmed else slot_label(slot)): new_id
            for slot, new_id in new_ids.items()})
        logger.notice("camera order confirmed, left to right: %s", ", ".join(
            f"{conf.nickname} ({key})" for key, conf in zip(
                configuration.camera_order,
                sorted(configuration.cameras, key=lambda c: list(left_to_right).index(c.id)))))
        self.load_configuration(self._loaded_configuration_path)

    def _remap_camera_settings(self, renamed: Mapping[str, str]) -> None:
        """Re-key the library settings that name cameras (liveSeen camera:<name>, and the
        per_camera entries of checks.reference_image and checks.pose_consistency) from the names
        they were written under to the cameras' new ids, so no setting follows the wrong camera."""
        renamed = {old: new for old, new in renamed.items() if old != new}
        if not renamed:
            return
        settings = read_settings(self.calibration_library_root)
        changes = {}
        seen = settings.get(_LIVE_SEEN_SETTING)
        if isinstance(seen, str) and seen.startswith("camera:") and seen[len("camera:"):].strip() in renamed:
            changes[_LIVE_SEEN_SETTING] = "camera:" + renamed[seen[len("camera:"):].strip()]
        checks = settings.get("checks")
        if isinstance(checks, dict):
            checks = copy.deepcopy(checks)
            touched = False
            for check in ("reference_image", "pose_consistency"):
                per_camera = (checks.get(check) or {}).get("per_camera") if isinstance(checks.get(check), dict) else None
                if isinstance(per_camera, dict) and any(key in renamed for key in per_camera):
                    checks[check]["per_camera"] = {renamed.get(key, key): value for key, value in per_camera.items()}
                    touched = True
            if touched:
                changes["checks"] = checks
        if changes:
            update_settings(self.calibration_library_root, **changes)
            logger.notice("camera settings re-keyed to the new camera ids: %s", ", ".join(
                f"{old} -> {new}" for old, new in renamed.items()))

    def _configured_slots(self) -> Dict[str, int]:
        """Each configured camera's id -> its configuration slot: how a calibration without serials
        is matched (match_cameras)."""
        return {camera.name: int(camera.camera_id) for camera in self._cameras}

    def _configured_serials(self) -> Dict[str, Optional[str]]:
        """Each configured camera's name -> its serial (camera_serial), in camera order."""
        return {camera.name: camera_serial(camera.active_config) for camera in self._cameras}

    def _calibration_cameras(self) -> Optional[List[dict]]:
        """The active calibration's cameras ({name, serial, camera_id, calibrated, reason}),
        left and right for a legacy one, None when there is none."""
        if self._active_calibration_index is not None:
            return list(self._active_calibration_index.cameras)
        if self._active_calibration_format == "legacy":
            return [dict(c) for c in _LEGACY_CAMERAS]
        return None

    def _camera_match(self) -> CameraMatch:
        configured = self._configured_serials()
        if self._calibration_unreadable is not None:
            # A calibration that did not load calibrates no camera, whatever its index lists.
            return CameraMatch(reasons={name: self._calibration_unreadable for name in configured})
        cameras = self._calibration_cameras()
        if cameras is None:
            return CameraMatch(reasons={name: NO_ACTIVE_CALIBRATION for name in configured})
        return match_cameras(cameras, configured, self._configured_slots())

    @property
    def calibrated_cameras(self) -> Dict[str, str]:
        """Configured camera name -> its name in the active calibration, for each configured
        camera the calibration calibrated, matched by serial (by name without one)."""
        return dict(self._camera_match().calibrated)

    @property
    def uncalibrated_reasons(self) -> Dict[str, str]:
        """Configured camera name -> why it is 2D only, for every other configured camera:
        "not in the active calibration", "swapped: calibrated serial X, now Y", the
        calibration's own reason, "no active 3D calibration", or, when the active calibration
        did not load, "the active calibration <id> could not be read: <error>"."""
        return dict(self._camera_match().reasons)

    def camera_setup_difference(self, selected: Sequence[str]) -> SetupDifference:
        """The cameras `selected` for a recording against the active calibration's (SetupDifference).

        Empty when there is no active calibration: there is nothing to differ from, and the
        recording is 2D, as uncalibrated_reasons says.
        """
        selected = list(selected)
        cameras = self._calibration_cameras()
        if cameras is None:
            return SetupDifference([], [], [], [])
        match = match_cameras(cameras, self._configured_serials(), self._configured_slots())
        # The independent stimCam is never 3D-posed, so a calibration without it is no difference.
        never_posed = {camera.name for camera in self._cameras if self._is_independent_stim_camera(camera)}
        swapped = [name for name in selected if name in match.swapped]
        removed = [
            c["name"] for c in cameras
            if c.get("calibrated", True) and c["name"] not in match.matched and c["name"] not in swapped
        ]
        return SetupDifference(
            added=[
                name for name in selected
                if match.reasons.get(name) == NOT_IN_CALIBRATION and name not in never_posed
            ],
            removed=removed,
            swapped=swapped,
            uncalibrated_off=[name for name in match.calibrated if name not in selected],
        )

    def _recording_camera_names(self) -> List[str]:
        return [camera.name for camera in self._cameras if camera.is_recording_enabled]

    @property
    def recording_camera_names(self) -> List[str]:
        """The cameras a recording started now would record, in camera order."""
        return self._recording_camera_names()

    def acknowledge_setup_difference(self) -> None:
        """The operator chose to record with the selected cameras although they differ from the
        active calibration's. The session metadata records mismatchAcknowledged while the added,
        removed and swapped cameras stay the ones acknowledged; calibrated cameras turned off
        are only a passive note and do not matter. It covers the next recording start only."""
        self._acknowledged_difference = self.camera_setup_difference(self._recording_camera_names()).confirmable
        self._acknowledgement_pending = True
        if self._reference_check is not None:
            # The moved cameras were in the same confirmation, so its Yes covers them too.
            self._reference_check["acknowledged"] = bool(self._reference_check["moved"])

    def discard_reference_check(self) -> None:
        """The operator answered No to the "Record anyway?" confirmation: the reference-image
        check run for it, and any acknowledgement, cover no start, so none is recorded later."""
        self._reference_check, self._reference_check_pending = None, False
        self._acknowledged_difference, self._acknowledgement_pending = None, False

    @property
    def reference_image_check_enabled(self) -> bool:
        """Whether Record checks each camera against its reference image: <library>/settings.yaml
        checks.reference_image.enabled, False when it is missing or unreadable."""
        return reference_image_check.reference_check_settings(read_settings(self.calibration_library_root)).enabled

    @reference_image_check_enabled.setter
    def reference_image_check_enabled(self, enabled: bool) -> None:
        """Switch the reference-image check on or off, keeping its limits and every other setting."""
        root = self.calibration_library_root
        self._write_library_settings(OSError, **{reference_image_check.CHECKS_KEY: reference_image_check.with_enabled(
            read_settings(root), enabled)})
        logger.notice("the reference-image check is now %s", "on" if enabled else "off")

    def _write_library_settings(self, error: type, **changes) -> None:
        """update_settings, refused with `error` (the type the caller's UI shows) when
        settings.yaml exists but cannot be read: update_settings would replace it with the
        changes alone, losing every other key, stage_axis_scale included."""
        path = settings_path(self.calibration_library_root)
        unreadable = _unreadable_settings(path)
        if unreadable:
            raise error(f"{path} cannot be read ({unreadable}); fix it first, so no other setting in it is lost")
        update_settings(self.calibration_library_root, **changes)

    def library_settings(self) -> Dict[str, Any]:
        """<library>/settings.yaml as it is now ({} when missing or unreadable), read afresh."""
        return read_settings(self.calibration_library_root)

    def update_moved_camera_check(self, check: str, **values) -> None:
        """Store `values` under checks.<check> in settings.yaml (`check` is "reference_image" or
        "pose_consistency"), keeping every other key there and elsewhere, per_camera included."""
        root = self.calibration_library_root
        checks = read_settings(root).get(reference_image_check.CHECKS_KEY)
        checks = dict(checks) if isinstance(checks, Mapping) else {}
        section = checks.get(check)
        section = dict(section) if isinstance(section, Mapping) else {}
        section.update(values)
        checks[check] = section
        self._write_library_settings(OSError, **{reference_image_check.CHECKS_KEY: checks})
        logger.notice("checks.%s: %s", check, ", ".join(f"{key} = {value!r}" for key, value in values.items()))

    def check_reference_images(
        self, frames: Mapping[str, Optional[np.ndarray]]
    ) -> Dict[str, "reference_image_check.ReferenceVerdict"]:
        """Each recording camera that the active calibration calibrated, against its reference image.

        `frames` are the cameras' current frames by configured name (None or absent when the
        GUI has none). {} when the check is off or there is no active calibration. The result
        is kept for the next recording start's metadata (movedCameraChecks.referenceImage),
        unacknowledged until acknowledge_setup_difference. Never raises: a check that fails
        is logged and leaves every camera "can't tell".
        """
        self._reference_check, self._reference_check_pending = None, False
        settings = reference_image_check.reference_check_settings(read_settings(self.calibration_library_root))
        folder = self._active_calibration_dir
        if not settings.enabled or folder is None:
            return {}
        calibrated = self.calibrated_cameras
        cameras = [name for name in self._recording_camera_names() if name in calibrated]
        current = {name: frames.get(name) for name in cameras}
        try:
            verdicts = reference_image_check.check_cameras(folder, current, settings, names=calibrated)
        except Exception as err:
            logger.exception("the reference-image check failed: %s", err)
            verdicts = {
                name: reference_image_check.ReferenceVerdict(
                    name, reference_image_check.CANT_TELL, None, settings.limits_for(name), f"the check failed: {err}")
                for name in cameras
            }
        moved = [name for name, verdict in verdicts.items() if verdict.status == reference_image_check.MOVED]
        self._reference_check = {
            "enabled": True,
            "ran": True,
            "moved": moved,
            "acknowledged": False,
            "cameras": {name: reference_image_check.verdict_metadata(v) for name, v in verdicts.items()},
        }
        self._reference_check_pending = True
        for name in moved:
            logger.warning("possibly moved: %s", reference_image_check.moved_detail(verdicts[name]))
        return verdicts

    def dcs_refusal(self) -> Optional[str]:
        """Why Calibrate Coordinate System (DCS) cannot run now, or None when it can.

        DCS is measured in the active 3D calibration's frame and its offsets are kept with
        that calibration, so without one it is refused rather than writing offsets into a
        stand-in folder. It measures with live 3D, so while live 3D is switched off it is
        refused with "live 3D is off"."""
        if self._active_calibration_dir is None:
            return DCS_NEEDS_CALIBRATION
        if not self.live_3d_enabled:
            return LIVE_3D_OFF
        return None

    @property
    def active_calibration_dir(self) -> Optional[Path]:
        """The 3D calibration folder reload_calib loaded, or None when there was none."""
        return self._active_calibration_dir

    @property
    def active_calibration_index(self) -> Optional[CalibrationIndex]:
        """The index of that folder; None for a legacy calibration or when there is none."""
        return self._active_calibration_index

    @property
    def dcs_state(self) -> DcsState:
        """Whether the loaded DCS configuration fits the active 3D calibration (refresh_dcs_state)."""
        return self._dcs_state

    @property
    def dcs_stale_reason(self) -> Optional[str]:
        """Why dcs_state is STALE, as the operator is told; None when it is not."""
        return self._dcs_stale_reason

    def refresh_dcs_state(self) -> DcsState:
        """Recompute dcs_state from the loaded DCS configuration and the active 3D calibration.

        Runs after every calibration load and every DCS (re)load, the only things that
        change it. A STALE configuration is held off every DCS consumer (they see None,
        as with no DCS) and blocks Record, until DCS is redone; the 3D-calibration
        capture still reads it as loaded. The operator is told once, as it becomes
        STALE, and the Record button whenever the state changes.
        """
        with self._dcs_state_lock:
            algo = self._behavior.algorithm
            loaded = algo.loaded_diamond_triangle_config
            same_fit = self._same_fit_ids(loaded)
            settings = self._stage_scale_settings  # read with the calibration, not here
            prev_reason = self._dcs_stale_reason
            # The decision the pellet-delivery tool takes too: a file that exists but cannot be
            # used is held off like a stale one, not taken as no DCS, so DCS positions are kept
            # and DCS-valued moves and ordered-protocol trials refuse.
            state, self._dcs_stale_reason = dcs_usability(
                loaded, algo.dcs_load_error, self._active_calibration_index, same_fit, settings)
            prev, self._dcs_state = self._dcs_state, state
            # Held off while stale, and with live 3D off: there are no 3D offsets to measure against.
            algo.set_dcs_suppressed(state is DcsState.STALE or not self.live_3d_enabled)
            # The hold announces only a changed configuration, so a None that stays None
            # (stale, then missing) would leave the hardware the old reason to refuse with.
            self._hand_dcs_to_hardware(algo.diamond_triangle_config)
            # Every calibration and configuration load ends here, so the cameras' "2D only"
            # tags follow them.
            self.property_changed(self.Props.CAMERA_CALIBRATION, self.uncalibrated_reasons, None)
            index, folder = self._active_calibration_index, self._active_calibration_dir
            self._hardware_tracker.observe_calibration(
                index.id if index is not None else (folder.name if folder is not None else None),
                state.value,
                self._dcs_stale_reason)
            if state is prev and self._dcs_stale_reason == prev_reason:
                return state
            logger.info("coordinate system (DCS) %s -> %s", prev.value, state.value)
            if state is DcsState.STALE:
                logger.warning("coordinate system out of date: %s", self._dcs_stale_reason)
                self.on_error("Coordinate system", f"{self._dcs_stale_reason or STALE_RECORDING_BLOCKER} before running sessions.")
            self.property_changed(self.Props.RECORDING_BLOCKERS, self.recording_blockers, None)
            return state

    def _same_fit_ids(self, cfg: Optional[DiamondTriangleOffsetConfig]) -> Tuple[str, ...]:
        """The ids with the active calibration's fit (library.fit_lineage): its own ancestors
        with the same sensor/fit.yaml, and the DCS's calibration when the active one is among
        that one's ancestors (a DCS redone on a reference copy, its parent made active again).
        Empty outside the library."""
        index, folder = self._active_calibration_index, self._active_calibration_dir
        if index is None or folder is None or not self._is_library_entry(folder):
            return ()
        return same_fit_ids(self.calibration_library_root, index, cfg)

    def _hand_dcs_to_hardware(self, cfg: Optional[DiamondTriangleOffsetConfig]) -> None:
        """Give the hardware the DCS configuration its consumers use: None while a stale one is
        held off (refresh_dcs_state), so moves given in DCS refuse meanwhile, and say why."""
        reason = None
        if cfg is None and not self.live_3d_enabled:
            reason = LIVE_3D_OFF
        elif cfg is None and self._dcs_state is DcsState.STALE:
            reason = self._dcs_stale_reason or STALE_RECORDING_BLOCKER
        self._hardware.set_diamond_triangle_config(cfg, unavailable_reason=reason)

    def _calibration3d_metadata(self) -> Dict[str, Any]:
        """hardware.configured.calibration3d: the active 3D calibration, and why live 3D used none.

        The id finds a format-2 or 3 calibration again offline wherever it then sits (the
        library first); a legacy one has none and is found by the session's time. created is
        the index's, or for a legacy folder its stereo pickle's time, as offline dates it.
        path is the folder relative to the configuration location (calibrations/<id> for a
        library entry), None outside it; folder is its absolute path at record time. preset
        is the name of the preset live 3D loaded, None for legacy. override is the latest
        override decision for the id in the library's decisions.jsonl, else the index's own.
        offsetsFile is {name, sha256} of the DCS camera offsets file loaded with it, None while
        it has none (zero offsets). cameras are the calibration's; matchesRecording and
        mismatch compare them with the cameras recording (camera_setup_difference), None without a calibration, and
        mismatchAcknowledged says the operator chose to record anyway. With live 3D off (no
        stereo parameters loaded) the calibration is still named, preset is None, and
        live3dDisabledReason says why, as the operator was told.
        """
        folder = self._active_calibration_dir
        index = self._active_calibration_index
        created = None
        if index is not None:
            created = index.created
        elif folder is not None:
            try:
                created = calibration_created(folder)
            except (OSError, ValueError) as err:
                logger.warning("cannot date the 3D calibration in %s: %s", folder, err)
        preset = self._active_calibration_preset
        override = None if index is None else index.override
        if index is not None and self._is_library_entry(folder):
            override = latest_decision(self.calibration_library_root, index.id, "override") or override
        relative = None
        if folder is not None:
            try:
                relative = Path(folder).resolve().relative_to(
                    Path(self._preferences.configuration_location).expanduser().resolve()).as_posix()
            except (OSError, ValueError):
                relative = None
        cameras = self._calibration_cameras()
        difference = None if cameras is None else self.camera_setup_difference(self._recording_camera_names())
        match = None if cameras is None else match_cameras(cameras, self._configured_serials(), self._configured_slots())
        # A calibration that did not load matches no recording, though its index names cameras.
        unreadable = self._calibration_unreadable is not None
        record = {
            "id": None if index is None else index.id,
            "created": None if created is None else created.isoformat(timespec="seconds"),
            "preset": None if preset is None else preset.name,
            "folder": None if folder is None else str(folder),
            "override": override,
            "path": relative,
            "format": self._active_calibration_format,
            "cameras": None if cameras is None else [
                {"name": c["name"], "serial": c.get("serial"), "cameraId": c.get("camera_id")} for c in cameras
            ],
            "matchesRecording": False if unreadable else None if difference is None else not difference.differs,
            "mismatch": None if difference is None else {
                "added": list(difference.added),
                "removed": list(difference.removed),
                "swapped": [
                    {"name": name, "calibratedSerial": match.swapped[name][0], "recordedSerial": match.swapped[name][1]}
                    for name in difference.swapped
                ],
            },
            "mismatchAcknowledged": bool(
                difference is not None and difference.differs
                and difference.confirmable == self._acknowledged_difference),
            "offsetsFile": None if self._active_offsets_file is None else dict(self._active_offsets_file),
        }
        if self._pose_algorithm is not None and self._pose_algorithm.live_cameras:
            record["live3dCameras"] = [camera.name for camera in self._pose_algorithm.live_cameras]
            record["live3dFrame"] = "motor"
        if self._pose_algorithm is None or not self._pose_algorithm.has_live_3d:
            record["preset"] = None
            record["live3dDisabledReason"] = self._live_3d_disabled_reason or "no stereo params"
        record["live3d"] = {"enabled": self.live_3d_enabled, "disabledReason": record.get("live3dDisabledReason")}
        if self._reference_check is not None:
            record["movedCameraChecks"] = {"referenceImage": dict(self._reference_check)}
        elif self.reference_image_check_enabled:
            # On, but this start did not run it: a headless or API start has no GUI frames.
            record["movedCameraChecks"] = {"referenceImage": {
                "enabled": True, "ran": False, "moved": [], "acknowledged": False, "cameras": {}}}
        return record

    def _identify_primary_main_cam_idx(self):
        ordered_cameras = self._ordered_reach_cameras(enabled_only=True) or self._ordered_reach_cameras()
        if len(ordered_cameras) > 0:
            primary = ordered_cameras[0]
            logger.debug("using primary cam_idx=%s", primary.camera_index)
            return primary.camera_index
        logger.verbose(
            "No primary camera defined, using camera-0 as main one: %s",
            self._cameras[0],
        )
        return 0

    def _identify_session_reference_cam_idx(self):
        for camera in self._ordered_reach_cameras(enabled_only=True):
            if camera.is_recording_enabled:
                return camera.camera_index
        return self._identify_primary_main_cam_idx()

    def _ordered_reach_cameras(self, *, enabled_only: bool = False) -> Tuple[VideoCaptureModel, ...]:
        cameras = [
            camera for camera in self._reach_cameras
            if not enabled_only or camera.is_enabled
        ]
        if len(cameras) == 0:
            return ()
        primary = next((camera for camera in cameras if camera.is_primary), cameras[0])
        return (primary, *(camera for camera in cameras if camera is not primary))

    def _select_inference_cameras(self) -> Tuple[VideoCaptureModel, ...]:
        """The live inference queue's cameras, in queue order: enabled reach cameras, primary first.

        Not the stimulation-mode stimCam, which runs at its own frame size and is
        never posed: counting it refused Record as a size mismatch, and at the
        reach size it would have been fed to pose. Live pose names its cameras by
        this order, not by project.camera_names.
        """
        return tuple(
            camera for camera in self._ordered_reach_cameras(enabled_only=True)
            if not self._is_independent_stim_camera(camera)
        )

    @staticmethod
    def _is_independent_stim_camera(camera) -> bool:
        """stimCam in stimulation mode: its own free-running 900 Hz domain, never posed."""
        return (
            camera.camera_id == CameraId.Camera3
            and camera._stim_detection_configuration is not None
        )

    def _ensure_reach_primary_camera(self) -> None:
        enabled_cameras = [
            camera for camera in self._reach_cameras
            if camera.is_enabled
        ]
        if len(enabled_cameras) == 1:
            enabled_cameras[0].set_runtime_primary(True)
            return
        for camera in enabled_cameras:
            camera.set_runtime_primary(camera.configured_is_primary)

    @staticmethod
    def _camera_timing_field_name(camera: VideoCaptureModel) -> str:
        name = re.sub(r"[^0-9A-Za-z]+", "_", camera.name).strip("_").lower()
        return name or f"camera_{camera.camera_index}"

    def _merge_camera_timestamp_files(self, project: ProjectInfo, cams: Tuple[VideoCaptureModel]):
        if len(cams) == 0:
            logger.warning("_merge_camera_timestamp_files called without cameras")
            return None
        timing_path = project.get_frame_timing_path()
        prim_cam = cams[0]  # primary
        main_fps = prim_cam.active_config.params.get('fps', math.nan)
        logger.info("Merging camera timestamp files for session%03d into %s (fps=%s)",
                    project.session, timing_path, main_fps)
        if not isinstance(main_fps, (int, float)) or main_fps == 0 or not math.isfinite(main_fps):
            raise ValueError(
                f"invalid camera config fps={main_fps}; camera={prim_cam.name}"
            )
        boundary = self._recording_session.boundary
        if boundary is None or boundary.session_id != project.short_id:
            raise RuntimeError(
                f"Missing canonical recording boundary for {project.short_id}"
            )
        sources = []
        used_camera_field_names = set()
        for cam in cams:
            base_name = self._camera_timing_field_name(cam)
            name = base_name
            suffix = 1
            while name in used_camera_field_names:
                suffix += 1
                name = f"{base_name}_{suffix}"
            used_camera_field_names.add(name)
            _, timestamp_path, _ = project.get_video_path(
                cam.name,
                allow_overwrite=True,
            )
            sources.append(
                CameraTimestampInput(
                    name=cam.name,
                    field_name=name,
                    path=Path(timestamp_path),
                    # As is_trigger_synchronized on the camera, which lives in the
                    # capture process: a random or playback source free-runs.
                    shares_trigger=(
                        urllib.parse.urlsplit(cam.camera_source.url).scheme.lower()
                        in {CameraKind.Spinnaker.value, CameraKind.Simulated.value}
                        and not self._is_independent_stim_camera(cam)
                    ),
                )
            )
        session_dir = Path(project.get_session_path().location)
        diagnostics = align_camera_timestamp_files(
            tuple(sources),
            output_path=timing_path,
            diagnostics_path=session_dir / "streams" / "camera_alignment.json",
            primary_frame_id=boundary.primary_frame_id,
            primary_fps=float(main_fps),
        )
        logger.info(
            "Written %s entries into %s; synchronization_complete=%s",
            diagnostics["primaryFrameCount"],
            timing_path,
            diagnostics["synchronizationComplete"],
        )
        self._remove_timestamps_txt_files(project, cams)
        return diagnostics

    def _exact_session_capture(self, project: ProjectInfo) -> Optional[dict]:
        """The session's exact frame counts, or None when its files cannot say.

        Read at finalize, after the timeline merge and the pose files' close.
        A statistic never fails a finalization, so any error is logged here.
        """
        try:
            session_dir = Path(project.get_session_path(skip_ensure=True).location)
            alignment_path = session_dir / "streams" / "camera_alignment.json"
            if not alignment_path.is_file():
                return None
            alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
            posed_frame_paths = {
                name: Path(project.get_video_path(name, allow_overwrite=True)[2])
                for name in alignment.get("cameras", {})
            }
            return exact_session_capture(alignment, posed_frame_paths)
        except Exception:
            logger.exception("Exact session capture counts were not computed")
            return None

    def _get_monitored_cams(self):
        return self._ordered_reach_cameras(enabled_only=True)

    def _get_recording_cams(self) -> Tuple[VideoCaptureModel, ...]:
        """Return every enabled camera expected to acknowledge this session."""
        return tuple(
            camera for camera in self._get_monitored_cams()
            if camera.is_recording_enabled
        )

    def _handle_proc_msg_queue(self):
        proc_msg_q = self._multiproc_msg_queue
        logger.info("handle_proc_msg_queue now running")
        cams_closed_finished = {}
        while True:
            raw = proc_msg_q.get()
            if raw is None:
                break
            try:
                self._handle_proc_msg(raw, cams_closed_finished=cams_closed_finished)
            except Exception as err:
                logger.exception("Error handling message %s: %s ; continuing", raw, err)
                if self._recording_session.status is not SessionRecordingStatus.READY:
                    self._mark_session_invariant_unknown(
                        "process message "
                        f"{raw[0] if isinstance(raw, tuple) and raw else raw}: {err}"
                    )
        # end while True
        logger.info("handle_proc_msg_queue exiting")

    def _handle_proc_msg(self, raw, *, cams_closed_finished):
        args = ()
        kwargs = None
        # unpack args/kwargs from raw:
        if isinstance(raw, tuple):
            if len(raw) < 1:
                logger.warning("Invalid status msg: %r", raw)
                return
            cmd = raw[0]
            if len(raw) > 1:
                args = raw[1]
                if len(raw) > 2:
                    kwargs = raw[2]
                    if len(raw) > 3:
                        logger.warning("Unhandled extra args to status msg: %r", raw[3:])
        else:
            cmd = raw
            args = raw
            kwargs = None
        extra_info = (args, kwargs) if logger.isEnabledFor(logging.DEBUG) else "NA"
        logger.verbose("Handling %s ; data=%s", cmd, extra_info)
        algo = self._behavior.algorithm
        if cmd == SystemStatusMessageKind.CAMERA_FRAME_STATS:
            cam_idx, frames_received, frames_missed = args
            camera = next(
                (item for item in self._cameras if item.camera_index == cam_idx),
                None,
            )
            self._session_telemetry.record_capture(
                cam_idx, acquired=frames_received, dropped=frames_missed,
                # The 900 Hz stimCam is never posed (B5-09).
                posed=camera is None or not self._is_independent_stim_camera(camera),
            )
            return
        if cmd == SystemStatusMessageKind.CAMERA_STATUS_CHANGE:
            cam_idx, new_status, *r_args = args
            reference_cam_idx = (
                self._identify_session_reference_cam_idx()
                if self._recording_session.status
                is not SessionRecordingStatus.READY
                else self._identify_primary_main_cam_idx()
            )
            if cam_idx == reference_cam_idx:
                if new_status == CaptureProcessStatus.RECORDING:
                    first_frame_perf, first_frame_when, first_frame_time, *r_args = r_args
                    first_frame_id = (
                        int(r_args[0])
                        if r_args
                        else int(self._cams_synced_frame_index.value)
                    )
                    message_generation = int(r_args[1]) if len(r_args) > 1 else None
                    session_token = self._recording_session.token()
                    if (
                        session_token is not None
                        and message_generation != session_token.generation
                    ):
                        logger.warning(
                            "ignoring stale camera RECORDING callback: camera=%s "
                            "message_generation=%s active=%s",
                            cam_idx,
                            message_generation,
                            session_token,
                        )
                        return
                    p_now = first_frame_perf
                    project = self._project_info
                    if (
                        session_token is not None
                        and (
                            project is None
                            or project.short_id != session_token.session_id
                        )
                    ):
                        logger.warning(
                            "ignoring camera RECORDING callback for wrong project: "
                            "project=%s active=%s",
                            None if project is None else project.short_id,
                            session_token,
                        )
                        return
                    if project is not None:
                        project.start_record_timestamp = first_frame_time
                        primary = next(
                            camera
                            for camera in self._cameras
                            if camera.camera_index == cam_idx
                        )
                        boundary = SessionBoundary(
                            session_id=project.short_id,
                            primary_camera=primary.name,
                            primary_frame_id=first_frame_id,
                            start_perf_time=float(first_frame_perf),
                            start_wall_time=float(first_frame_time),
                            camera_when=float(first_frame_when),
                        )
                        if session_token is None:
                            logger.warning(
                                "camera recording boundary arrived without an active token"
                            )
                            return
                        elif not self._recording_session.set_boundary(
                            boundary,
                            session_token,
                        ):
                            logger.warning(
                                "ignoring stale camera recording boundary: %s",
                                session_token,
                            )
                            return
                    self._session_data_recorder.commit_start(
                        first_frame_perf,
                        first_frame_time,
                        boundary=self._recording_session.boundary,
                    )
                    # Counters are per session, and the session starts at the
                    # first recorded frame rather than at arm time, so elapsed
                    # matches the recording rather than the operator's clicking.
                    self._begin_session_telemetry(first_frame_perf)
                    self._latency_status = {}
                    self._record_start_timer.cancel()
                    self._record_start_timer = no_op_timer
                    self._abort_had_recording_started = True
                    if project is not None:
                        self._session_api.session_started(project.short_id)
                    logger.info(
                        "received RECORDING: frame-0 time=%.3f perf_c=%.3f now=%.3f",
                        first_frame_time,
                        first_frame_perf,
                        get_perf_now(),
                    )
                    if self._recording_session.status == SessionRecordingStatus.ARMING:
                        if self._set_session_recording_status(
                            SessionRecordingStatus.RECORDING,
                            expected=(SessionRecordingStatus.ARMING,),
                            token=session_token,
                        ):
                            if session_token is not None:
                                self._start_storage_monitor(session_token)
                            self._start_automatic_stop_policy(
                                first_frame_perf,
                                session_token,
                            )
                else:
                    p_now = get_perf_now()
                algo.set_capture_status(new_status, perf_now=p_now)
                if new_status == CaptureProcessStatus.RUNNING:
                    message_generation = (
                        int(r_args[2]) if len(r_args) > 2 else None
                    )
                    session_token = self._recording_session.token()
                    if (
                        session_token is not None
                        and message_generation != session_token.generation
                    ):
                        logger.warning(
                            "ignoring stale camera RUNNING callback: camera=%s "
                            "message_generation=%s active=%s",
                            cam_idx,
                            message_generation,
                            session_token,
                        )
                        return
                    if self._recording_session.status == SessionRecordingStatus.STOPPING:
                        end_perf = r_args[0] if r_args else get_perf_now()
                        if session_token is None:
                            logger.warning(
                                "camera recording end arrived without an active token"
                            )
                        elif self._recording_session.set_pending_end(
                            end_perf,
                            session_token,
                        ):
                            self._session_data_recorder.end_nidaq_capture_after(end_perf)
                    elif (
                        self._recording_session.status == SessionRecordingStatus.ABORTING
                        and not self._abort_had_recording_started
                    ):
                        self._finish_abort_recording(token=session_token)
            else:
                logger.verbose("not handling non-primary camera status, cam_idx=%s status=%s",
                               cam_idx, new_status)
        elif cmd == SystemStatusMessageKind.CAMERA_RECORDING_CLOSED_FINISHED:
            cam_idx, frames_written, project, *r_args = args
            if project is None:
                return
            message_generation = int(r_args[0]) if r_args else None
            writer_diagnostics = (
                dict(r_args[1]) if len(r_args) > 1 and r_args[1] else {}
            )
            session_token = self._recording_session.token()
            closing_statuses = {
                SessionRecordingStatus.STOPPING,
                SessionRecordingStatus.ABORTING,
            }
            if (
                session_token is None
                or self._recording_session.status not in closing_statuses
                or project.short_id != session_token.session_id
                or message_generation != session_token.generation
            ):
                logger.warning(
                    "ignoring stale camera-close callback: camera=%s project=%s "
                    "message_generation=%s active=%s",
                    cam_idx,
                    project.short_id,
                    message_generation,
                    session_token,
                )
                return
            recording_cams = self._get_recording_cams()
            recording_cam_indices = tuple(cam.camera_index for cam in recording_cams)
            if cam_idx in recording_cam_indices:
                callback_key = (
                    session_token.generation,
                    session_token.session_id,
                    cam_idx,
                )
                cams_closed_finished[callback_key] = (
                    project,
                    frames_written,
                    message_generation,
                    writer_diagnostics,
                )
                session_keys = tuple(
                    (
                        session_token.generation,
                        session_token.session_id,
                        camera.camera_index,
                    )
                    for camera in recording_cams
                )
                if all(key in cams_closed_finished for key in session_keys):
                    self._writer_close_timer.cancel()
                    self._writer_close_timer = no_op_timer
                    project = cams_closed_finished[session_keys[0]][0]
                    session_dir = Path(project.get_session_path().location)
                    validation_inputs = []
                    for camera, camera_key in zip(recording_cams, session_keys):
                        (
                            camera_project,
                            camera_frames,
                            _camera_generation,
                            camera_writer_diagnostics,
                        ) = (
                            cams_closed_finished[camera_key]
                        )
                        video_path, timestamp_path, _ = camera_project.get_video_path(
                            camera.name,
                            allow_overwrite=True,
                        )
                        validation_inputs.append((
                            camera,
                            Path(video_path),
                            Path(timestamp_path),
                            camera_frames,
                            camera_writer_diagnostics,
                        ))
                    with ThreadPoolExecutor(
                        max_workers=max(1, len(validation_inputs)),
                        thread_name_prefix="ValidateClosedVideo",
                    ) as executor:
                        validations = {
                            camera.name: executor.submit(
                                validate_closed_video,
                                video_path,
                                timestamp_path,
                                writer_frame_count=camera_frames,
                                writer_diagnostics=writer_diagnostics,
                                ffprobe_timeout_seconds=closed_video_timeout_seconds(camera_frames),
                            )
                            for (
                                camera,
                                video_path,
                                timestamp_path,
                                camera_frames,
                                writer_diagnostics,
                            ) in validation_inputs
                        }
                    for (
                        camera,
                        video_path,
                        timestamp_path,
                        camera_frames,
                        camera_writer_diagnostics,
                    ) in validation_inputs:
                        try:
                            validation = validations[camera.name].result()
                        except Exception as error:
                            logger.exception(
                                "Closed-video validation crashed: camera=%s",
                                camera.name,
                            )
                            validation = ClosedVideoValidation(
                                video_path=video_path.as_posix(),
                                timestamp_path=timestamp_path.as_posix(),
                                decoded_frame_count=0,
                                writer_frame_count=int(camera_frames),
                                timestamp_row_count=0,
                                writer_error_count=int(
                                    camera_writer_diagnostics.get("errorCount", 0)
                                    or 0
                                ),
                                writer_first_error=(
                                    camera_writer_diagnostics.get("firstError")
                                    or None
                                ),
                                counter_backend="validation_error",
                                warnings=(),
                                failure=(
                                    "closed-video validation failed: "
                                    f"{error.__class__.__name__}: {error}"
                                ),
                            )
                        if validation.warnings:
                            logger.warning(
                                "Camera recording validation warning: camera=%s %s",
                                camera.name,
                                "; ".join(validation.warnings),
                            )
                        if validation.failure:
                            logger.error(
                                "Camera recording validation failed: camera=%s %s",
                                camera.name,
                                validation.failure,
                            )
                            self.on_error(
                                "Camera recording incomplete",
                                f"{camera.name}: {validation.failure}",
                            )
                        self._session_data_recorder.set_source_result(
                            f"camera.{camera.name}",
                            sample_count=validation.decoded_frame_count,
                            path=Path(video_path).relative_to(
                                session_dir
                            ).as_posix(),
                            failure=validation.failure,
                            warnings=validation.warnings,
                            diagnostics=validation.diagnostics(),
                        )
                    monitored_cams = tuple(
                        camera for camera in recording_cams
                        if camera in self._reach_cameras
                    )
                    try:
                        alignment_diagnostics = self._merge_camera_timestamp_files(
                            project,
                            monitored_cams,
                        )
                    except Exception as err:
                        logger.exception("Failed to merge camera timestamps: %s", err)
                        self.on_error("Camera timestamp merge failed", str(err))
                        for camera in monitored_cams:
                            self._session_data_recorder.set_source_result(
                                f"camera.{camera.name}",
                                failure=f"camera timestamp alignment failed: {err}",
                            )
                    else:
                        if (
                            alignment_diagnostics is not None
                            and not alignment_diagnostics["synchronizationComplete"]
                        ):
                            message = (
                                "Camera frame synchronization is incomplete; "
                                "see streams/camera_alignment.json"
                            )
                            mismatched = [
                                f"{name} by {camera['exposureOffsetSeconds'] * 1e3:.1f} ms"
                                for name, camera in alignment_diagnostics["cameras"].items()
                                if camera["exposureMismatch"]
                            ]
                            if mismatched:
                                message += (
                                    ". Frames with the same ID were exposed at different "
                                    f"times: {', '.join(mismatched)} from the primary camera"
                                )
                            logger.warning(message)
                            self.on_error("Camera synchronization incomplete", message)
                            for camera in monitored_cams:
                                camera_diagnostics = alignment_diagnostics[
                                    "cameras"
                                ][camera.name]
                                camera_incomplete = bool(
                                    camera_diagnostics["frameIdGapCount"]
                                    or camera_diagnostics["missingPrimaryFrameIds"]
                                    or camera_diagnostics["extraFrameIds"]
                                    or camera_diagnostics["exposureMismatch"]
                                )
                                self._session_data_recorder.set_source_result(
                                    f"camera.{camera.name}",
                                    failure=message if camera_incomplete else "",
                                    warnings=(message,),
                                    diagnostics={
                                        "frameAlignment": camera_diagnostics,
                                    },
                                )
                    for camera_key in session_keys:
                        cams_closed_finished.pop(camera_key, None)
                    wait_pose_closed = getattr(
                        type(self._inference),
                        "wait_session_pose_closed",
                        None,
                    )
                    if (
                        self._abort_had_recording_started
                        and self._live_inference_failed_reason
                    ):
                        # The pose files were closed when inference stopped,
                        # and end there; no end-of-recording marker reached
                        # them, so waiting for one could only time out.
                        message = (
                            "Live pose ends early: live inference stopped during "
                            f"the recording ({self._live_inference_failed_reason})."
                        )
                        logger.error(message)
                        self._session_data_recorder.set_source_result(
                            "pose",
                            failure=message,
                        )
                    elif (
                        wait_pose_closed is not None
                        and self._abort_had_recording_started
                        and not wait_pose_closed(
                            self._inference,
                            project,
                            timeout=10.0,
                        )
                    ):
                        message = (
                            "Timed out waiting for live pose files to close for "
                            f"{project.short_id}; continuing writer finalization."
                        )
                        logger.error(message)
                        self.on_error("Pose writer close timeout", message)
                        self._session_data_recorder.set_source_result(
                            "pose",
                            failure=message,
                        )
                    if self._recording_session.status == SessionRecordingStatus.ABORTING:
                        if session_token is None:
                            self._finish_abort_recording()
                        else:
                            self._finish_abort_recording(token=session_token)
                    elif self._recording_session.status == SessionRecordingStatus.STOPPING:
                        if session_token is None:
                            self._complete_stopped_recording(project)
                        else:
                            self._complete_stopped_recording(
                                project,
                                token=session_token,
                            )
        elif cmd == SystemStatusMessageKind.STIM_CAMERA_TRIGGER:
            cam_idx, decision = args
            self._on_stim_camera_trigger(cam_idx, decision)
        elif cmd == SystemStatusMessageKind.STIM_CAMERA_EVIDENCE_STATUS:
            cam_idx, path, diagnostics, error, message_generation = args
            self._on_stim_camera_evidence_status(
                cam_idx, path, diagnostics, error, message_generation,
            )
        else:
            logger.warning("unhandled command: %s raw=%s", cmd, raw)

    @property
    def preferences(self) -> UserPreferences:
        return self._preferences

    @property
    def loaded_configuration(self) -> Optional[SystemConfiguration]:
        return self._loaded_configuration

    @property
    def project(self) -> Optional[ProjectInfo]:
        return self._project_info

    @project.setter
    def project(self, project: Optional[ProjectInfo]):
        self._project_info = project
        for model in self._models:
            model.project = project
        self._analysis.project_info = project
        self._event_manager.post_event_content(
            ApiEventKind.projectChanged,
            data=None if project is None else dict(
                root=project.root,
                device_id=project.device_id,
                day=project.get_day_path()[1],
                session=project.session,
            ))

    @property
    def left_camera(self):
        return self._left_camera

    @property
    def right_camera(self):
        return self._right_camera

    @property
    def stim_camera(self):
        return self._stim_camera

    @property
    def cameras(self) -> Tuple[VideoCaptureModel, ...]:
        return tuple(self._cameras)

    @property
    def hardware_events(self) -> Tuple[HardwareEvent, ...]:
        """The hardware's connection history, oldest first (the last 500 events)."""
        return self._hardware_event_log.events()

    @property
    def hardware_can_state(self) -> Optional[dict]:
        """The last CAN connection state ({state, error}), or None before the first."""
        return self._hardware_tracker.can_state

    @property
    def hardware_refreshed_wall_time(self) -> Optional[float]:
        """When the last hardware refresh finished (time.time()), or None before one."""
        return self._hardware_refreshed_wall_time

    def _on_hardware_event(self, event: HardwareEvent) -> None:
        # Kept with the session it happened in, as ESTOPs are; Record resets them.
        session = self.__dict__.get("_recording_session")
        if session is not None:
            session.add_hardware_event(event.to_record())
        self.property_changed(self.Props.HARDWARE_EVENTS, event, None)

    def _track_own_property_changed(self, name: str, value, _previous) -> None:
        if name == self.Props.SUBSYSTEM_STATUSES:
            # Guarded: a raising handler would stop the later property_changed handlers.
            try:
                self._hardware_tracker.observe_subsystems(value or {})
            except Exception:
                logger.exception("hardware event tracking of the subsystem statuses failed")

    def _track_hardware_property(self, name: str, value) -> None:
        hard, tracker = self._hardware, self._hardware_tracker
        if name == hard.CAN_CONNECTION_STATE_PROPERTY:
            tracker.observe_can_state(value)
        elif name == hard.PELLET_VERSION_PROPERTY:
            tracker.observe_pellet_version(value)
        elif name == hard.DEVICE_PELLET_STATUS_TIMEOUT_ENGAGED:
            tracker.observe_status_timeout(bool(value))
        elif name == hard.PELLET_READY_PROPERTY:
            tracker.observe_pellet_ready(bool(value))
        elif name == hard.PELLET_ESTOP_PROPERTY:
            tracker.observe_estop(value)
        elif name == hard.PELLET_DRIVER_FAULT_PROPERTY:
            tracker.observe_driver_faults(value or ())
        elif name == getattr(hard, "PELLET_STEPPER_FAULT_PROPERTY", None):
            tracker.observe_stepper_fault(value)

    @property
    def reach_cameras(self) -> Tuple[VideoCaptureModel, ...]:
        return self._reach_cameras

    def _stereo_cameras(self) -> Tuple[VideoCaptureModel, ...]:
        # Left and right only: the calibration and live inference are theirs.
        # stimCam keeps its own capture settings.
        return tuple(
            camera for camera in (self._left_camera, self._right_camera)
            if camera is not None
        )

    @property
    def reach_capture_binning(self) -> Optional[int]:
        """The binning left and right capture at, or None when they differ."""
        return common_capture_binning(self._stereo_cameras())

    def reach_capture_binning_available(self, binning: int) -> bool:
        return capture_binning_available(self._stereo_cameras(), binning)

    def _warn_if_stereo_capture_binning_differs(self) -> None:
        """Say so when left and right will record at different resolutions.

        Start does not refuse it: live inference gets base-size frames from
        both cameras either way, and only the saved videos differ.
        """
        cameras = self._stereo_cameras()
        if len(cameras) < 2 or not all(camera.is_enabled for camera in cameras):
            return
        try:
            binnings = {camera.effective_capture_binning for camera in cameras}
            described = ", ".join(
                f"{camera.name} bin {camera.effective_capture_binning}" for camera in cameras)
        except ValueError as exc:
            # A malformed value: the camera's own start refuses it with its message.
            logger.warning("Left and right capture binning could not be compared: %s", exc)
            return
        if len(binnings) > 1:
            logger.warning(
                "Left and right cameras capture at different binning (%s); "
                "their recordings will differ in resolution", described)

    @_serialized_session_configuration
    def set_reach_capture_binning(self, binning: int) -> None:
        """Capture left and right at this binning over the same field of view, and save it.

        Applies from the next Start. Live inference, the display and the
        calibration keep the base frame size.
        """
        self._require_session_ready_for_configuration("Changing the camera resolution")
        # Not only once started: capture_start prepares the cameras on a worker thread
        # before it marks the acquisition started, and a preset changed in that window
        # reaches left but not right. Stopping is refused for the same reason.
        acquisition = self._acquisition
        if acquisition.started or acquisition.starting or acquisition.stopping:
            raise RuntimeError("Changing the camera resolution is unavailable while acquisition is running")
        apply_capture_binning(self._stereo_cameras(), binning)
        logger.info("Left/right capture binning set to %s", binning)
        self.save_configuration()

    @property
    def inference_cameras(self) -> Tuple[VideoCaptureModel, ...]:
        return self._inference_cameras

    def get_camera_model(self, camera_id: CameraId) -> Optional[VideoCaptureModel]:
        return self._camera_by_id.get(camera_id)

    @property
    def behavior(self) -> BehaviorModel:
        return self._behavior

    @property
    def analysis(self):
        return self._analysis

    @property
    def inference(self) -> InferenceModel:
        return self._inference

    @property
    def hardware(self) -> HardwareModel:
        return self._hardware

    @property
    def laser(self) -> LaserModel:
        return self._laser

    @property
    def nidaq_signal_monitor(self) -> NidaqSignalMonitorModel:
        return self._nidaq_signal_monitor

    @property
    def nidaq_ports(self) -> NidaqPortConfiguration:
        return self._nidaq_ports

    @property
    def hardware_scan_results(self) -> Dict[str, HardwareScanEntry]:
        return dict(self._hardware_scan_results)

    @property
    def subsystem_statuses(self) -> Dict[str, SubsystemStatus]:
        return dict(self._acquisition.subsystems.statuses)

    @property
    def recording_blockers(self) -> Tuple[str, ...]:
        blockers = list(self._acquisition.subsystems.recording_blockers())
        session_control = self._behavior.algorithm.active_config.session_control
        if session_control.intertrial_analysis_enabled and not self._inference.is_enabled:
            blockers.append(
                "Live intertrial analysis requires live inference; enable live "
                "inference or disable live intertrial analysis"
            )
        if self._dcs_state is DcsState.STALE and self.live_3d_enabled:
            # Its consumers are held off, and some (protocol positions) would use
            # DCS values as motor values instead; no session runs until DCS is redone.
            # With live 3D switched off the DCS is held off anyway, stale or not, and
            # moves given in DCS refuse with "live 3D is off" (_hand_dcs_to_hardware), as
            # with a valid DCS and live 3D off, which records: a stale one need not block.
            blockers.append(self._dcs_stale_reason or STALE_RECORDING_BLOCKER)
        if (self._selected_ordered_protocol is not None
                and self._dcs_held_for_protocol(self._behavior.algorithm.diamond_triangle_config)):
            # Its trial targets are DCS values; _compile_protocol_trial refuses them too.
            blockers.append(ORDERED_PROTOCOL_DCS_BLOCKER)
        elif self._selected_ordered_protocol is not None:
            no_dcs = self._no_dcs_protocol_blocker()
            if no_dcs is not None:
                blockers.append(no_dcs)
        if self._protocol_runner.protocol_complete:
            blockers.append("Selected protocol is complete")
        if self._selected_protocol_requires_stim_camera():
            camera = self._stim_camera
            if camera is None or not camera.is_enabled:
                blockers.append(STIM_CAMERA_REQUIRED)
            elif camera._stim_detection_configuration is None:
                blockers.append(
                    "Selected protocol requires stimCam stimulation mode; "
                    "restart System Mode to apply the frozen 900 Hz camera mode"
                )
        # The protocol check's errors, as it last ran: this property is read
        # on every Behavior refresh, so the check runs only on a change
        # (_refresh_protocol_readiness).
        blockers.extend(self._protocol_blocker_lines)
        can_status = self._acquisition.subsystems.get(SubsystemId.CAN_PELLET)
        pellet_source_required = bool(
            self._hardware.requires_connection
            and can_status is not None
            and can_status.required_for_recording
        )
        if pellet_source_required and not self._hardware.pellet_commands_allowed:
            compatibility = self._hardware.firmware_compatibility
            blockers.append(
                "Pellet firmware is not compatible: "
                + str(compatibility.get("reason") or "unknown compatibility state")
            )
        if pellet_source_required and self._dcs_presentation_block and self._hardware.presentation_blocked:
            # Raised for a DCS position that could not be sent: without this the session would
            # record with every pellet refused. It lasts until X, Y and Z are SET.
            blockers.append(
                f"Pellet presentation is blocked: {self._dcs_presentation_block}. Set X, Y and Z, or "
                "select the animal again once the coordinate system is usable"
            )
        axes = self._pellet_axes_needing_home()
        if pellet_source_required and axes:
            blockers.append(
                f"Pellet axis {', '.join(axes)} needs homing (after a refusal, a stop or a board fault, "
                "or not homed since the board booted): "
                "home the pellet axes"
            )
        faults = self._pellet_axes_with_driver_fault()
        if pellet_source_required and faults:
            blockers.append(
                f"Pellet stepper driver fault on axis {', '.join(faults)}: "
                "home the pellet axes to clear it"
            )
        if self.animal_metadata_refresh_busy:
            blockers.append("Animal metadata refresh is still running")
        if self._recording_session.status is not SessionRecordingStatus.READY:
            blockers.append(
                f"recording state: {self._recording_session.status.value}"
            )
        if not self._acquisition.started:
            blockers.append("System Mode is not running")
        if self._session_invariant_unknown:
            blockers.append(
                "An internal error left recording lifecycle ownership uncertain; "
                "restart acquisition before recording again"
            )
        return tuple(blockers)

    @property
    def internal_error_diagnostic(self) -> Optional[dict]:
        return (
            None
            if self._internal_error_diagnostic is None
            else dict(self._internal_error_diagnostic)
        )

    def _mark_session_invariant_unknown(self, reason: str) -> None:
        """Explicit lifecycle-owner hook; generic exception reporting never calls it."""

        self._session_invariant_unknown = True
        logger.error("Recording lifecycle invariant is unknown: %s", reason)
        self.property_changed(
            self.Props.RECORDING_BLOCKERS,
            self.recording_blockers,
            None,
        )

    def _set_subsystem_status(
        self,
        subsystem_id,
        state: SubsystemState,
        *,
        reason: str = "",
        error: str = "",
        required_for_recording: Optional[bool] = None,
        generation: Optional[int] = None,
    ) -> SubsystemStatus:
        with self._acquisition.lock:
            previous_statuses = self._acquisition.subsystems.statuses
            status, _ = self._acquisition.subsystems.transition(
                subsystem_id,
                state,
                reason=reason,
                error=error,
                required_for_recording=required_for_recording,
                generation=generation,
            )
            current_statuses = self._acquisition.subsystems.statuses
        self.property_changed(
            self.Props.SUBSYSTEM_STATUSES,
            current_statuses,
            previous_statuses,
        )
        # Published just below, with the check's lines as they are now.
        self._refresh_protocol_readiness(publish=False)
        self.property_changed(
            self.Props.RECORDING_BLOCKERS,
            self.recording_blockers,
            None,
        )
        return status

    def _begin_subsystem_start(
        self,
        subsystem_id,
        *,
        required_for_recording: Optional[bool] = None,
        reason: str = "",
    ) -> int:
        with self._acquisition.lock:
            previous_statuses = self._acquisition.subsystems.statuses
            status, _ = self._acquisition.subsystems.begin_retry(
                subsystem_id,
                required_for_recording=required_for_recording,
                reason=reason,
            )
            current_statuses = self._acquisition.subsystems.statuses
        self.property_changed(
            self.Props.SUBSYSTEM_STATUSES,
            current_statuses,
            previous_statuses,
        )
        return status.generation

    def _configure_subsystem_intent(
        self,
        configuration: SystemConfiguration,
    ) -> None:
        stim_required = self._selected_protocol_requires_stim_camera()
        synchronized_reach = tuple(
            camera for camera in self._reach_cameras
            if camera.is_enabled
            and not (
                camera.camera_id == CameraId.Camera3
                and camera._stim_detection_configuration is not None
            )
        )
        multi_reach = len(synchronized_reach) > 1
        for camera in self._cameras:
            required = bool(
                (
                    camera.is_recording_enabled
                    or (camera in synchronized_reach and multi_reach)
                    or (camera.camera_id == CameraId.Camera3 and stim_required)
                )
            )
            self._set_subsystem_status(
                SubsystemId.camera(camera.name),
                (
                    SubsystemState.STOPPED
                    if camera.is_enabled
                    else SubsystemState.DISABLED
                ),
                reason=(
                    "configured; not started"
                    if camera.is_enabled
                    else "camera disabled"
                ),
                required_for_recording=required,
            )
        self._set_subsystem_status(
            SubsystemId.REACH_SYNCHRONIZATION,
            (
                SubsystemState.STOPPED
                if synchronized_reach
                else SubsystemState.DISABLED
            ),
            reason="configured; not validated" if synchronized_reach else "no synchronized cameras",
            required_for_recording=bool(
                multi_reach
                or any(camera.is_recording_enabled for camera in synchronized_reach)
            ),
        )
        io_module_enabled = configuration.hardware.io_module_enabled
        intent = (
            (
                SubsystemId.LIVE_INFERENCE,
                configuration.inference.is_enabled,
                configuration.inference.is_enabled,
            ),
            (
                SubsystemId.CAN_PELLET,
                self._hardware.requires_connection,
                self._hardware.requires_connection,
            ),
            (SubsystemId.CAN_IO_MODULE, io_module_enabled, io_module_enabled),
            (
                SubsystemId.NIDAQ_STREAM,
                configuration.hardware.nidaq_enabled
                and (configuration.nidaq_stream.is_enabled or bool(self._nidaq_plan_error)),
                configuration.hardware.nidaq_enabled
                and (configuration.nidaq_stream.is_enabled or bool(self._nidaq_plan_error)),
            ),
            (
                SubsystemId.LASER,
                configuration.laser.backend != "disabled",
                configuration.laser.backend != "disabled",
            ),
        )
        for subsystem_id, enabled, required in intent:
            state = SubsystemState.STOPPED if enabled else SubsystemState.DISABLED
            reason = "configured; not started" if enabled else "disabled"
            if (
                subsystem_id is SubsystemId.NIDAQ_STREAM
                and enabled
                and self._hold_nidaq_plan_blocked(required_for_recording=required)
            ):
                # Required as configured, and held back with the reason.
                continue
            if subsystem_id is SubsystemId.LASER:
                # A settings save rewrites every intent; a close still pending
                # keeps saying so (_on_laser_close_finished_late ends it).
                self._set_laser_status_after_close(
                    lambda refusal, state=state, reason=reason, required=required: (
                        (SubsystemState.FAILED,
                         dict(error=refusal, required_for_recording=required))
                        if refusal
                        else (state, dict(reason=reason, required_for_recording=required))))
                continue
            self._set_subsystem_status(
                subsystem_id,
                state,
                reason=reason,
                required_for_recording=required,
            )
        self._set_subsystem_status(
            SubsystemId.SESSION_LOGS,
            SubsystemState.STOPPED,
            reason="not validated",
            required_for_recording=True,
        )
        self._set_subsystem_status(
            SubsystemId.INTERTRIAL_ANALYSIS,
            SubsystemState.DISABLED,
            reason="no completed pellet trial pending",
            required_for_recording=False,
        )
        if io_module_enabled:
            # The status has just been rewritten, and the modules already reporting may not say
            # anything for a long time: the supervisor posts a state only when it changes. What it
            # read before is read as new, so a fault still standing is told again.
            with self._acquisition.lock:
                self._io_module_faults_told = frozenset()
            self._refresh_io_module_status()

    @property
    def configured_nidaq_device_names(self) -> Tuple[str, ...]:
        names: List[str] = []

        def add_channel(channel_name: Optional[str]) -> None:
            device_name = device_name_from_channel(channel_name)
            if device_name and device_name not in names:
                names.append(device_name)

        if self._nidaq_ports.device_name:
            names.append(self._nidaq_ports.device_name)
        for field in dataclasses.fields(self._nidaq_ports):
            if field.name != "device_name":
                value = getattr(self._nidaq_ports, field.name)
                if isinstance(value, str):
                    add_channel(value)
        for channel in self._nidaq_signal_monitor.configuration.channels:
            add_channel(channel.physical_channel)
        for channel in self._laser.configuration.channels:
            for physical_channel in (
                channel.analog_output,
                channel.diode_input,
                channel.shutter_output,
                channel.command_copy_input,
            ):
                add_channel(physical_channel)
        return tuple(names)

    @operator_action
    def refresh_hardware_bindings(self) -> str:
        if self._acquisition.started or self._status != AppModelStatus.IDLE:
            raise RuntimeError("Hardware refresh is only available while acquisition is idle")
        close_refusal = self.laser_controller_close_refusal()
        if close_refusal:
            raise RuntimeError(f"Hardware refresh is unavailable: {close_refusal}")
        # A ramp holds the NI-DAQ lines and a laser controller of its own: a
        # refresh's request for the stream was declined by the ramp's hold,
        # which made it harmless, but it is refused by name, as Run, a load, a
        # DAQ ports save and the DAQ Monitor are.
        if self._laser_calibration_active:
            raise RuntimeError(
                "Hardware refresh is unavailable while a laser calibration ramp "
                "runs; wait for it to finish")

        scan_started = time.perf_counter()
        details: List[str] = []
        warnings_list: List[str] = []
        scan_results: Dict[str, HardwareScanEntry] = {}
        # Configured devices the refresh found or not, for the connection history.
        presence: Dict[str, bool] = {}
        try:
            can_transport = CanTransportConfiguration.from_environment()
            selected_can_interface = can_transport.channel
            selected_can_backend = can_transport.kind.value
        except Exception:
            logger.exception("CAN transport selection is invalid")
            selected_can_interface = None
            selected_can_backend = None
        executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hardware-scan")
        camera_future = executor.submit(create_camera_list, include_hardware=True)
        nidaq_future = executor.submit(discover_nidaq_devices)
        can_adapter_future = executor.submit(
            scan_can_adapters,
            selected_interface=selected_can_interface,
            selected_backend=selected_can_backend,
        )
        gpu_future = executor.submit(scan_gpus)

        try:
            camera_sources = camera_future.result()
            source_bindings = {
                camera_source_binding_key(source.url)
                for source in camera_sources
            }
            for camera in self._cameras:
                camera.refresh_camera_list(camera_sources)
            missing_enabled_cameras = [
                camera.name
                for camera in self._cameras
                if (
                    camera.is_enabled
                    and camera.camera_source is not None
                    and camera_source_binding_key(camera.camera_source.url) not in source_bindings
                )
            ]
            for camera in self._cameras:
                if camera.is_enabled and camera.camera_source is not None:
                    presence[camera.name] = (
                        camera_source_binding_key(camera.camera_source.url) in source_bindings)
            details.append(f"cameras {len(camera_sources)} source(s)")
            source_names = tuple(
                source.name or source.url
                for source in camera_sources
                if source.name or source.url
            )
            physical_camera_count = sum(
                source.url.startswith("spinnaker://")
                for source in camera_sources
            )
            camera_info = (
                f"✓ {len(camera_sources)} selectable source(s) · "
                f"{physical_camera_count} Spinnaker camera(s)"
            )
            if source_names:
                camera_info += "\n" + "\n".join(f"→ {name}" for name in source_names)
            if missing_enabled_cameras:
                missing_text = ", ".join(missing_enabled_cameras)
                warnings_list.append(f"configured camera(s) not currently discovered: {missing_text}")
                camera_info += f"\n! missing: {missing_text}"
            elif physical_camera_count == 0:
                camera_info += "\n! zero Spinnaker cameras found"
            scan_results["cameras"] = HardwareScanEntry(
                camera_info,
                (
                    "warning"
                    if missing_enabled_cameras or physical_camera_count == 0
                    else "ok"
                ),
            )
        except Exception as exc:
            logger.exception("Hardware refresh camera scan failed")
            error_text = str(exc) or exc.__class__.__name__
            warnings_list.append(f"camera scan failed: {error_text}")
            scan_results["cameras"] = HardwareScanEntry(f"scan failed: {error_text}", "error")

        try:
            nidaq_devices, nidaq_error = nidaq_future.result()
            details.append(f"NI-DAQ {len(nidaq_devices)} device(s)")
            discovered_nidaq_names = {device.name for device in nidaq_devices}
            nidaq_info = f"✓ {len(nidaq_devices)} NI-DAQ card(s)"
            if nidaq_devices:
                nidaq_info += "\n" + "\n".join(
                    self._nidaq_device_summary(device)
                    for device in nidaq_devices
                )
            nidaq_state = "ok" if nidaq_devices else "warning"
            if nidaq_error:
                warnings_list.append(nidaq_error)
                nidaq_info += f"\n! {nidaq_error}"
                nidaq_state = "error"
            missing_nidaq_names = tuple(
                name
                for name in self.configured_nidaq_device_names
                if name not in discovered_nidaq_names
            )
            if self._hardware.nidaq_enabled and not nidaq_error:
                for name in self.configured_nidaq_device_names:
                    presence[name] = name in discovered_nidaq_names
            if self._hardware.nidaq_enabled and missing_nidaq_names:
                missing_text = ", ".join(missing_nidaq_names)
                warnings_list.append(f"configured NI-DAQ device(s) not discovered: {missing_text}")
                nidaq_info += f"\n! missing: {missing_text}"
                if nidaq_state != "error":
                    nidaq_state = "warning"
            elif self._hardware.nidaq_enabled and not nidaq_devices:
                warnings_list.append("no NI-DAQ devices discovered while NI-DAQ is enabled")
            scan_results["nidaq"] = HardwareScanEntry(nidaq_info, nidaq_state)
        except Exception as exc:
            logger.exception("Hardware refresh NI-DAQ scan failed")
            error_text = str(exc) or exc.__class__.__name__
            warnings_list.append(f"NI-DAQ scan failed: {error_text}")
            scan_results["nidaq"] = HardwareScanEntry(f"scan failed: {error_text}", "error")

        try:
            can_adapter_entry = can_adapter_future.result()
        except Exception as exc:
            logger.exception("Hardware refresh CAN adapter scan failed")
            error_text = str(exc) or exc.__class__.__name__
            can_adapter_entry = HardwareScanEntry(f"adapter scan failed: {error_text}", "error")
            warnings_list.append(f"CAN adapter scan failed: {error_text}")
        finally:
            executor.shutdown(wait=True)
        scan_results["can"] = can_adapter_entry
        details.append(can_adapter_entry.info.splitlines()[0])

        try:
            gpu_entry = gpu_future.result()
        except Exception as exc:
            logger.exception("Hardware refresh GPU scan failed")
            gpu_entry = HardwareScanEntry(f"! GPU scan failed\n→ {str(exc) or exc.__class__.__name__}", "error")
            warnings_list.append(f"GPU scan failed: {str(exc) or exc.__class__.__name__}")
        scan_results["gpu"] = gpu_entry
        details.append(gpu_entry.info.splitlines()[0])

        pellet_entry = self._initialize_pellet_controller_for_refresh()
        scan_results["pellet"] = pellet_entry
        details.append(pellet_entry.info.splitlines()[0])
        if pellet_entry.state == "error":
            warnings_list.append(
                f"pellet controller initialization failed: "
                f"{pellet_entry.info.splitlines()[-1].lstrip('→ ').strip()}"
            )

        laser_configuration = self._laser.configuration
        if laser_configuration.backend == "disabled":
            details.append("laser not in use")
            scan_results["laser"] = HardwareScanEntry("not probed; backend disabled", "disabled")
        elif self._laser.is_connected:
            details.append(f"laser {laser_configuration.backend} connected")
            scan_results["laser"] = HardwareScanEntry(
                f"not probed; {laser_configuration.backend} connected",
                "ok",
            )
        else:
            details.append(f"laser {laser_configuration.backend} configured")
            warnings_list.append(f"laser backend {laser_configuration.backend} is configured but not connected")
            scan_results["laser"] = HardwareScanEntry(
                f"not probed; {laser_configuration.backend} configured but not connected",
                "warning",
            )

        # What the channel map claims, against what anyone has checked. A
        # configuration is a set of assertions about cables and nothing here
        # used to test them, so a wrong one recorded plausible data instead of
        # failing. This does not probe hardware - it reports what the last
        # verification run found, and says so when there has not been one.
        # An unidentified chassis is not an error - explicit routing works
        # without one - but it removes automatic cross-board routing, and
        # meeting that as -89125 inside a task is worse than reading it here.
        try:
            note = chassis_identification_note(nidaq_devices)
            if note:
                warnings_list.append(note)
        except Exception:
            logger.exception("NI-DAQ chassis identification could not be read")

        # This named a `configuration` that does not exist in this method, so
        # from 2026-09-22 every refresh raised here, the except below logged it,
        # and the wiring summary was never shown.
        configuration = self._loaded_configuration
        try:
            if configuration is not None:
                wiring = summarize_nidaq_wiring(
                    configuration, WiringVerification.load(self._wiring_record_path))
                details.append(wiring.detail())
                warning = wiring.warning()
                if warning:
                    warnings_list.append(warning)
                scan_results["nidaq_wiring"] = HardwareScanEntry(
                    wiring.detail(), "ok" if wiring.is_clean else "warning")
        except Exception:
            logger.exception("NI-DAQ wiring verification could not be read")

        self._hardware_refreshed_wall_time = time.time()
        try:
            self._hardware_tracker.observe_presence(presence)
        except Exception:
            logger.exception("hardware event tracking of the refresh failed")
        previous_scan_results = self._hardware_scan_results
        self._hardware_scan_results = scan_results
        self._on_property_changed(
            self.Props.HARDWARE_SCAN_RESULTS,
            dict(scan_results),
            previous_scan_results,
        )
        # A refresh is how the operator retries a stream that failed to
        # start: nothing retries a failed start by itself. It also runs once
        # at startup, just after the configuration loads.
        self._request_nidaq_stream("hardware refresh")

        message = (
            f"Hardware refresh completed in {time.perf_counter() - scan_started:.2f}s: "
            + ", ".join(details)
        )
        if warnings_list:
            warning_text = "; ".join(warnings_list)
            log_hardware_initialization(
                logger,
                "WARNING | hardware refresh | %s; warnings: %s",
                message,
                warning_text,
                level=logging.WARNING,
            )
            return f"{message}; warnings: {warning_text}"
        log_hardware_initialization(logger, "READY | hardware refresh | %s", message)
        return message

    def _ensure_pellet_controller_connected(self) -> None:
        if self._hardware.connected:
            return
        self._hardware.connect(self._system_message_handler.input_queue)

    def _initialize_pellet_controller_for_refresh(self) -> HardwareScanEntry:
        hardware = self._hardware
        if not hardware.can_enabled or not hardware.pellet_controller_enabled:
            return HardwareScanEntry("– not in use", "disabled")
        if hardware.connected and hardware.pending_tokens:
            # A manual command is still running: a reconnect would stop it mid-move.
            return HardwareScanEntry(
                "! controller not refreshed\n→ a pellet command is still running; "
                "Refresh Hardware again when it finishes",
                "error",
            )
        try:
            if hardware.connected:
                # The board stays connected in Idle, so a refresh reconnects it: that reads
                # motor_config.yaml and move_config.yaml again and homes, as a Stop then a
                # refresh did when Stop disconnected. Refresh runs only in Idle.
                hardware.disconnect()
            self._ensure_pellet_controller_connected()
            if not hardware.connected:
                raise RuntimeError("controller did not report a connected session")
        except Exception as exc:
            error_text = str(exc) or exc.__class__.__name__
            logger.exception("Pellet controller initialization during hardware refresh failed")
            try:
                hardware.safety_shutdown(
                    f"startup hardware refresh failure: {error_text}",
                    wait=True,
                )
            except Exception:
                logger.exception("Pellet controller cleanup after refresh failure failed")
            return HardwareScanEntry(
                f"! controller connection failed\n→ {error_text}",
                "error",
            )

        version = hardware.pellet_version
        version_text = f" · firmware {version}" if version else ""
        return HardwareScanEntry(
            f"✓ controller session connected{version_text}",
            "ok",
        )

    @staticmethod
    def _nidaq_device_summary(device) -> str:
        identity = f"→ {device.name}"
        if device.product_type:
            identity += f" · {device.product_type}"
        if device.product_number is not None:
            identity += f" · #{device.product_number}"
        return identity

    @property
    def message_handler(self) -> SystemMessageHandler:
        return self._system_message_handler

    @property
    def animals(self) -> List[AnimalSubject]:
        return self._animals

    @animals.setter
    def animals(self, value: List[AnimalSubject]):
        prev, self._animals = self._animals, value
        self._rebuild_animal_indexes()
        self._on_property_changed(self.Props.ANIMALS, value, prev)

    def get_animal_by_id(self, animal_id) -> Optional[AnimalSubject]:
        return self._animal_by_id.get(animal_id)

    def get_animal_by_external_identity(
        self, identity: ExternalIdentity
    ) -> Optional[AnimalSubject]:
        if identity.key in self._external_link_conflicts:
            return None
        return self._animal_by_external_key.get(identity.key)

    @property
    def external_link_conflicts(self):
        return frozenset(self._external_link_conflicts)

    @property
    def animal_metadata_status(self) -> str:
        return self._animal_metadata_status

    @property
    def animal_metadata_preview(self):
        return self._animal_metadata_preview

    @property
    def animal_metadata_refresh_busy(self) -> bool:
        with self._animal_metadata_refresh_lock:
            return self._animal_metadata_refresh_busy

    def _set_animal_metadata_status(self, value: str) -> None:
        previous, self._animal_metadata_status = self._animal_metadata_status, value
        if value != previous:
            self._on_property_changed(
                self.Props.ANIMAL_METADATA_STATUS, value, previous
            )

    def _configure_animal_metadata_services(self) -> None:
        controller = self._rfid_metadata_controller
        if controller is not None:
            controller.stop()
        self._animal_registry = None
        self._animal_metadata_sync = None
        self._rfid_metadata_controller = None
        try:
            source_configuration = load_source_configuration(self._preferences)
            source_error = None
        except Exception as exc:
            logger.exception("Animal metadata source configuration is unreadable")
            source_configuration, source_error = None, exc
        hardware_configuration = (
            None if self._loaded_configuration is None
            else self._loaded_configuration.hardware
        )
        reader_enabled = bool(
            hardware_configuration is not None
            and hardware_configuration.rfid_reader_enabled
        )
        logger.info(
            "Configuring animal metadata/RFID services: source=%s "
            "rfid_enabled=%s rfid_device=%s",
            "none" if source_configuration is None else source_configuration.kind,
            reader_enabled,
            (
                "not configured"
                if hardware_configuration is None or not hardware_configuration.rfid_device
                else hardware_configuration.rfid_device
            ),
        )
        if source_configuration is None and source_error is None and not reader_enabled:
            self._set_animal_metadata_status("Not configured")
            self._set_subsystem_status(
                SubsystemId.ANIMAL_REGISTRY,
                SubsystemState.DISABLED,
                reason="animal metadata source/RFID not configured",
                required_for_recording=False,
            )
            self._set_subsystem_status(
                SubsystemId.RFID_READER,
                SubsystemState.DISABLED,
                reason="RFID reader disabled",
                required_for_recording=False,
            )
            return
        # The directory keeps its first name so existing caches carry over.
        cache_directory = Path(self._preferences.configuration_location) / "softmouse"
        try:
            registry = self._animal_registry = AnimalRegistry(
                cache_directory / "animal-registry.sqlite3"
            )
        except Exception as exc:
            logger.exception("Animal registry initialization failed")
            self._set_animal_metadata_status(f"Registry unavailable: {exc}")
            self._set_subsystem_status(
                SubsystemId.ANIMAL_REGISTRY,
                SubsystemState.FAILED,
                error=str(exc),
                required_for_recording=False,
            )
            self._set_subsystem_status(
                SubsystemId.RFID_READER,
                SubsystemState.DISABLED,
                reason="local registry unavailable",
                required_for_recording=False,
            )
            return
        registry_reason = "local cache ready"
        if registry.recovered_corrupt_path is not None:
            registry_reason = (
                "rebuilt corrupt cache; backup: "
                f"{registry.recovered_corrupt_path.name}"
            )
            logger.warning(
                "Recovered corrupt animal registry: backup=%s",
                registry.recovered_corrupt_path,
            )
        self._set_subsystem_status(
            SubsystemId.ANIMAL_REGISTRY,
            SubsystemState.READY,
            reason=registry_reason,
            required_for_recording=False,
        )
        source_status = None
        if source_error is not None:
            source_status = f"Source setup unreadable: {source_error}"
        elif source_configuration is not None:
            try:
                configured = build_source(source_configuration)
            except Exception as exc:
                logger.exception(
                    "Animal metadata source unavailable: kind=%s", source_configuration.kind
                )
                source_status = f"Source unavailable: {exc}"
            else:
                publish_directory, publish_mount = publish_target(source_configuration)
                self._animal_metadata_sync = AnimalMetadataSyncService(
                    configured=configured,
                    local_staging_directory=cache_directory / "source",
                    registry=registry,
                    can_refresh=lambda: (
                        self.session_recording_status is SessionRecordingStatus.READY
                    ),
                    publish_directory=publish_directory,
                    publish_mount=publish_mount,
                )
        if reader_enabled:
            self._rfid_metadata_controller = RfidMetadataController(
                app_model=self,
                registry=registry,
                device=hardware_configuration.rfid_device,
            )
            self._set_subsystem_status(
                SubsystemId.RFID_READER,
                SubsystemState.STOPPED,
                reason="configured; not started",
                required_for_recording=False,
            )
            logger.info(
                "RFID metadata controller configured: device=%s",
                hardware_configuration.rfid_device,
            )
        else:
            self._set_subsystem_status(
                SubsystemId.RFID_READER,
                SubsystemState.DISABLED,
                reason="RFID reader disabled",
                required_for_recording=False,
            )
        previous = registry.last_complete_import()
        if source_status is not None:
            self._set_animal_metadata_status(source_status)
            self._set_subsystem_status(
                SubsystemId.ANIMAL_REGISTRY,
                SubsystemState.FAILED,
                error=source_status,
                required_for_recording=False,
            )
        elif previous is None:
            self._set_animal_metadata_status("Ready; nothing imported yet")
        else:
            self._set_animal_metadata_status(
                f"Cache has {previous['accepted_rows']} animals; "
                f"last refresh {previous['imported_utc']}; "
                f"source {previous['source_file_sha256'][:12]}"
            )

    def refresh_animal_metadata(self):
        """Compatibility entry point; refresh work is always asynchronous."""
        return self.request_animal_metadata_refresh("manual refresh")

    def request_animal_metadata_refresh(
        self,
        reason: str,
        *,
        only_if_due: bool = False,
    ) -> bool:
        service = self._animal_metadata_sync
        if service is None:
            raise RuntimeError("Set up an animal metadata source first")
        if self.session_recording_status is not SessionRecordingStatus.READY:
            with self._animal_metadata_refresh_lock:
                self._animal_metadata_refresh_deferred = True
                self._animal_metadata_refresh_reason = str(reason)
            self._set_animal_metadata_status("Refresh deferred until the session is Ready")
            return False
        with self._animal_metadata_refresh_lock:
            if self._animal_metadata_refresh_busy:
                self._animal_metadata_refresh_deferred = True
                self._animal_metadata_refresh_reason = str(reason)
                logger.info("Animal metadata refresh coalesced while another refresh is active")
                return False
            self._animal_metadata_refresh_busy = True
            self._animal_metadata_refresh_deferred = False
            self._animal_metadata_refresh_reason = str(reason)
        self._on_property_changed(
            self.Props.ANIMAL_METADATA_REFRESH_BUSY, True, False,
        )
        logger.info(
            "Animal metadata refresh requested: source=%s reason=%s",
            service.describe(),
            reason,
        )
        self._set_animal_metadata_status("Refreshing…")
        self._set_subsystem_status(
            SubsystemId.ANIMAL_REGISTRY,
            SubsystemState.STARTING,
            reason="refreshing animal metadata cache",
            required_for_recording=False,
        )
        thread = threading.Thread(
            target=self._run_animal_metadata_refresh,
            args=(service, bool(only_if_due)),
            name="animal-metadata-refresh",
            daemon=True,
        )
        self._animal_metadata_refresh_thread = thread
        thread.start()
        return True

    def _run_animal_metadata_refresh(self, service, only_if_due: bool) -> None:
        try:
            if only_if_due and not service.refresh_due():
                self._finish_animal_metadata_refresh(None, None, skipped=True)
                return
            result = service.refresh_now()
        except Exception as exc:
            self._finish_animal_metadata_refresh(None, exc)
            return
        self._finish_animal_metadata_refresh(result, None)

    def _finish_animal_metadata_refresh(
        self, result, error: Optional[BaseException], *, skipped: bool = False,
    ) -> None:
        if error is not None:
            logger.error(
                "Animal metadata refresh failed: %s",
                error,
                exc_info=(type(error), error, error.__traceback__),
            )
            self._set_animal_metadata_status(f"Refresh failed: {error}")
            self._set_subsystem_status(
                SubsystemId.ANIMAL_REGISTRY,
                SubsystemState.FAILED,
                error=str(error),
                required_for_recording=False,
            )
        elif skipped:
            self._set_animal_metadata_status("Already current; refresh not due")
            self._set_subsystem_status(
                SubsystemId.ANIMAL_REGISTRY,
                SubsystemState.READY,
                reason="local cache refresh not due",
                required_for_recording=False,
            )
        else:
            self._publish_animal_metadata_refresh_result(result)
        with self._animal_metadata_refresh_lock:
            self._animal_metadata_refresh_busy = False
            rerun = self._animal_metadata_refresh_deferred
            reason = self._animal_metadata_refresh_reason
            self._animal_metadata_refresh_deferred = False
        self._on_property_changed(
            self.Props.ANIMAL_METADATA_REFRESH_BUSY, False, True,
        )
        if (
            rerun
            and not self._closing_event.is_set()
            and self.session_recording_status is SessionRecordingStatus.READY
        ):
            self.request_animal_metadata_refresh(reason or "coalesced refresh")

    def _publish_animal_metadata_refresh_result(self, result) -> None:
        batch = result.preview.batch
        with_rfid = sum(record.physical_rfid is not None for record in batch.records)
        status = (
            f"Imported {batch.accepted_rows} animals ({with_rfid} with RFID); "
            f"ignored {batch.ignored_missing_rfid_rows} without RFID and "
            f"{batch.ignored_ended_rows} ended"
        )
        if batch.duplicate_rfids:
            status += "; " + "; ".join(batch.warnings)
        if result.registry_result.unchanged:
            status = "Already current; " + status
        status += (
            f"; source {batch.source_file_sha256[:12]}; "
            f"refreshed {batch.imported_utc}"
        )
        publication = getattr(result, "publication", None)
        if publication is not None:
            status += f"; published {publication.manifest_path}"
        self._set_animal_metadata_status(status)
        previous_preview, self._animal_metadata_preview = (
            self._animal_metadata_preview,
            result.preview,
        )
        self._on_property_changed(
            self.Props.ANIMAL_METADATA_PREVIEW,
            result.preview,
            previous_preview,
        )
        self._set_subsystem_status(
            SubsystemId.ANIMAL_REGISTRY,
            SubsystemState.READY,
            reason=status,
            required_for_recording=False,
        )
        logger.info(
            "Animal metadata refresh complete: import_id=%s total_rows=%d "
            "tagged_rows=%d ignored_missing_rfid=%d ignored_ended=%d unchanged=%s "
            "source_sha256=%s",
            batch.import_id,
            batch.total_source_rows,
            batch.accepted_rows,
            batch.ignored_missing_rfid_rows,
            batch.ignored_ended_rows,
            result.registry_result.unchanged,
            batch.source_file_sha256,
        )

    def _run_animal_metadata_catchup(self) -> None:
        try:
            self.request_animal_metadata_refresh(
                "scheduled catch-up", only_if_due=True,
            )
        except Exception as exc:
            logger.warning("Scheduled animal metadata catch-up refresh failed: %s", exc)

    def _request_animal_metadata_catchup(self) -> None:
        self._run_animal_metadata_catchup()

    def apply_animal_metadata_preferences(self) -> None:
        if self.animal_metadata_refresh_busy:
            raise RuntimeError("Animal metadata settings cannot change during a refresh")
        self._configure_animal_metadata_services()
        if self._rfid_metadata_controller is not None:
            self._rfid_metadata_controller.start()

    def current_external_animal_records(self):
        if self._animal_registry is None:
            return ()
        return tuple(self._animal_registry.list_current_records())

    def _current_registry_provenance(self):
        ledger = (
            None
            if self._animal_registry is None
            else self._animal_registry.last_complete_import()
        )
        return {
            "registry_import_id": None if ledger is None else ledger["import_id"],
            "source_file_sha256": (
                None if ledger is None else ledger["source_file_sha256"]
            ),
            "imported_utc": None if ledger is None else ledger["imported_utc"],
        }

    def manually_link_animal(
        self, animal_id: str, record: ExternalAnimalRecord
    ) -> AnimalSubject:
        logger.info(
            "Manual SoftMouse link requested: animal_id=%s subject_id=%s rfid=%s",
            animal_id,
            record.identity.subject_id,
            record.physical_rfid,
        )
        animal = self.get_animal_by_id(animal_id)
        if animal is None:
            raise ValueError(f"Unknown reachAQ animal UUID {animal_id!r}")
        if animal.external_identity is not None:
            raise ValueError("Manual linking requires an unlinked animal JSON")
        self.link_animal_to_external_record(
            animal,
            record,
            **self._current_registry_provenance(),
        )
        self.animals = list(self._animals)
        self.selected_animal = animal
        return animal

    def update_animal_details(
        self,
        animal_id: str,
        *,
        name: str,
        notes: str,
    ) -> AnimalSubject:
        if self.session_recording_status is not SessionRecordingStatus.READY:
            raise RuntimeError("Animal details cannot change while a session is active")
        animal = self.get_animal_by_id(animal_id)
        if animal is None:
            raise ValueError(f"Unknown reachAQ animal UUID {animal_id!r}")
        name = str(name).strip()
        if not name:
            raise ValueError("Animal display name cannot be empty")
        previous_name, previous_notes = animal.name, animal.notes
        animal.name = name
        animal.notes = str(notes or "").strip()
        try:
            self._save_animal_metadata(animal, sender="animal-details")
        except Exception:
            animal.name = previous_name
            animal.notes = previous_notes
            raise
        self.animals = list(self._animals)
        logger.info(
            "Animal details saved: animal_id=%s animal_name=%s notes_present=%s",
            animal.id,
            animal.name,
            bool(animal.notes),
        )
        return animal

    def _rebuild_animal_indexes(self) -> None:
        self._animal_by_id = {animal.id: animal for animal in self._animals}
        self._animal_by_external_key = {}
        self._external_link_conflicts = set()
        for animal in self._animals:
            identity = animal.external_identity
            if identity is None:
                continue
            previous = self._animal_by_external_key.get(identity.key)
            if previous is not None and previous.id != animal.id:
                self._external_link_conflicts.add(identity.key)
                self._animal_by_external_key.pop(identity.key, None)
            elif identity.key not in self._external_link_conflicts:
                self._animal_by_external_key[identity.key] = animal

    def link_animal_to_external_record(
        self,
        animal: AnimalSubject,
        record: ExternalAnimalRecord,
        *,
        registry_import_id: Optional[str] = None,
        source_file_sha256: Optional[str] = None,
        imported_utc: Optional[str] = None,
    ) -> None:
        logger.info(
            "SoftMouse link requested: animal_id=%s animal_name=%s subject_id=%s "
            "rfid=%s import_id=%s",
            animal.id,
            animal.name,
            record.identity.subject_id,
            record.physical_rfid,
            registry_import_id,
        )
        if self.session_recording_status is not SessionRecordingStatus.READY:
            raise RuntimeError("Animal links cannot change while a session is active")
        linked = self.get_animal_by_external_identity(record.identity)
        if linked is not None and linked.id != animal.id:
            raise ValueError(
                f"{record.identity.subject_id!r} is already linked to {linked.name!r}"
            )
        old_identity = animal.external_identity
        old_metadata = animal.external_metadata
        animal.external_identity = record.identity
        animal.external_metadata = record.metadata_snapshot(
            registry_import_id=registry_import_id,
            source_file_sha256=source_file_sha256,
            imported_utc=imported_utc,
        )
        try:
            self._save_animal_metadata(animal, sender="external-link")
        except Exception:
            animal.external_identity = old_identity
            animal.external_metadata = old_metadata
            self._rebuild_animal_indexes()
            logger.exception(
                "SoftMouse link save failed and was rolled back: animal_id=%s "
                "subject_id=%s rfid=%s",
                animal.id,
                record.identity.subject_id,
                record.physical_rfid,
            )
            raise
        self._rebuild_animal_indexes()
        logger.info(
            "SoftMouse link saved: animal_id=%s animal_name=%s subject_id=%s rfid=%s",
            animal.id,
            animal.name,
            record.identity.subject_id,
            record.physical_rfid,
        )

    def resolve_external_record(
        self,
        record: Optional[ExternalAnimalRecord],
        *,
        scanned_rfid: str,
        registry_import_id: Optional[str] = None,
        source_file_sha256: Optional[str] = None,
        imported_utc: Optional[str] = None,
        cache_stale: bool = False,
    ) -> RfidResolution:
        if self.session_recording_status is not SessionRecordingStatus.READY:
            return RfidResolution(
                RfidResolutionKind.BUSY,
                scanned_rfid,
                record=record,
                message="RFID selection is disabled while a session is active",
            )
        if record is None:
            return RfidResolution(
                RfidResolutionKind.UNKNOWN_RFID,
                scanned_rfid,
                message=(
                    "RFID is unknown and the local cache is stale; refresh before linking"
                    if cache_stale
                    else "RFID is not present in the current local cache"
                ),
            )
        if record.identity.key in self._external_link_conflicts:
            return RfidResolution(
                RfidResolutionKind.LINK_CONFLICT,
                scanned_rfid,
                record=record,
                message="Multiple local animals have this external identity",
            )
        animal = self.get_animal_by_external_identity(record.identity)
        if animal is None:
            return RfidResolution(
                RfidResolutionKind.SETUP_REQUIRED,
                scanned_rfid,
                record=record,
                message=(
                    "Create a new animal JSON or link this RFID to an existing "
                    "unlinked animal"
                ),
            )
        self.link_animal_to_external_record(
            animal,
            record,
            registry_import_id=registry_import_id,
            source_file_sha256=source_file_sha256,
            imported_utc=imported_utc,
        )
        self.selected_animal = animal
        return RfidResolution(
            RfidResolutionKind.SELECTED,
            scanned_rfid,
            record=record,
            animal=animal,
            message=("Selected using a stale local cache" if cache_stale else ""),
        )

    def complete_rfid_animal_setup(
        self,
        record: ExternalAnimalRecord,
        *,
        scanned_rfid: str,
        name: str,
        notes: str,
        existing_animal_id: Optional[str] = None,
    ) -> RfidResolution:
        if self.session_recording_status is not SessionRecordingStatus.READY:
            raise RuntimeError("RFID setup is disabled while a session is active")
        if record.physical_rfid != normalize_rfid(scanned_rfid):
            raise ValueError("Scanned RFID does not match the selected SoftMouse record")
        name = str(name).strip()
        if not name:
            raise ValueError("Animal display name cannot be empty")
        notes = str(notes or "").strip()
        created = existing_animal_id is None
        if created:
            animal = AnimalSubject(name=name, notes=notes)
            self._animals.append(animal)
            self._rebuild_animal_indexes()
            previous_name = previous_notes = None
        else:
            animal = self.get_animal_by_id(existing_animal_id)
            if animal is None:
                raise ValueError(
                    f"Unknown reachAQ animal UUID {existing_animal_id!r}"
                )
            if animal.external_identity is not None:
                raise ValueError("RFID setup can only link an unlinked animal JSON")
            previous_name, previous_notes = animal.name, animal.notes
            animal.name = name
            animal.notes = notes
        try:
            self.link_animal_to_external_record(
                animal,
                record,
                **self._current_registry_provenance(),
            )
        except Exception:
            if created:
                self._animals.remove(animal)
                self._rebuild_animal_indexes()
            else:
                animal.name = previous_name
                animal.notes = previous_notes
            raise
        if created:
            self.animals = list(self._animals)
            self._event_manager.post_event_content(
                ApiEventKind.animalCreated, animal.to_api_status()
            )
        else:
            self.animals = list(self._animals)
        self.selected_animal = animal
        result = RfidResolution(
            (
                RfidResolutionKind.CREATED_AND_SELECTED
                if created
                else RfidResolutionKind.LINKED_AND_SELECTED
            ),
            scanned_rfid,
            record=record,
            animal=animal,
        )
        self._publish_rfid_resolution(result)
        return result

    @property
    def rfid_reader_status(self):
        return self._rfid_reader_status

    @property
    def rfid_scan_result(self):
        return self._rfid_scan_result

    def set_rfid_reader_status(self, status) -> None:
        previous, self._rfid_reader_status = self._rfid_reader_status, status
        self._on_property_changed(self.Props.RFID_READER_STATUS, status, previous)
        state_value = getattr(getattr(status, "state", None), "value", "failed")
        logger.info(
            "RFID reader state applied: state=%s device=%s reason=%s",
            state_value,
            getattr(status, "device", "unknown"),
            getattr(status, "reason", "") or "none",
        )
        state = {
            "ready": SubsystemState.READY,
            "connecting": SubsystemState.STARTING,
            "reconnecting": SubsystemState.STARTING,
            "stopped": SubsystemState.STOPPED,
            "failed": SubsystemState.FAILED,
        }.get(state_value, SubsystemState.FAILED)
        self._set_subsystem_status(
            SubsystemId.RFID_READER,
            state,
            reason=getattr(status, "reason", "") or state_value,
            error=(getattr(status, "reason", "") if state is SubsystemState.FAILED else ""),
            required_for_recording=False,
        )

    def resolve_entered_rfid(self, value: str) -> RfidResolution:
        """Resolve an identifier typed, pasted or read by a keyboard barcode scanner.

        It is looked up and resolved exactly as an RFID reader scan is.
        """
        rfid = normalize_rfid(value)
        logger.info(
            "Animal identifier entered: rfid=%s",
            rfid,
            extra={ALWAYS_CONSOLE_LOG_ATTRIBUTE: True},
        )
        if self._animal_registry is None:
            result = RfidResolution(
                RfidResolutionKind.UNKNOWN_RFID,
                rfid,
                message="Animal metadata is not configured on this computer",
            )
            self._publish_rfid_resolution(result)
            return result
        record, ledger, cache_stale = lookup_rfid(self._animal_registry, rfid)
        return self.handle_rfid_scan(
            record,
            scanned_rfid=rfid,
            registry_import_id=None if ledger is None else ledger["import_id"],
            source_file_sha256=None if ledger is None else ledger["source_file_sha256"],
            imported_utc=None if ledger is None else ledger["imported_utc"],
            cache_stale=cache_stale,
        )

    def handle_rfid_scan(self, record, **kwargs) -> RfidResolution:
        scanned_rfid = kwargs.get("scanned_rfid", "unknown")
        logger.info(
            "RFID scan resolution started: rfid=%s matched_softmouse=%s",
            scanned_rfid,
            record is not None,
        )
        result = self.resolve_external_record(record, **kwargs)
        self._publish_rfid_resolution(result)
        return result

    def _publish_rfid_resolution(self, result: RfidResolution) -> None:
        previous, self._rfid_scan_result = self._rfid_scan_result, result
        self._on_property_changed(self.Props.RFID_SCAN_RESULT, result, previous)
        resolution_logger = (
            logger.info
            if result.kind in {
                RfidResolutionKind.SELECTED,
                RfidResolutionKind.CREATED_AND_SELECTED,
                RfidResolutionKind.LINKED_AND_SELECTED,
                RfidResolutionKind.SETUP_REQUIRED,
            }
            else logger.warning
        )
        resolution_logger(
            "RFID scan resolution complete: rfid=%s result=%s subject_id=%s "
            "animal_id=%s animal_name=%s message=%s",
            result.rfid,
            result.kind.value,
            None if result.record is None else result.record.identity.subject_id,
            None if result.animal is None else result.animal.id,
            None if result.animal is None else result.animal.name,
            result.message or "none",
        )

    def condense_animal_duplicate(
        self,
        survivor_id: str,
        linked_duplicate_id: str,
    ) -> AnimalSubject:
        survivor = self.get_animal_by_id(survivor_id)
        duplicate = self.get_animal_by_id(linked_duplicate_id)
        if survivor is None or duplicate is None:
            raise ValueError("Both animal JSON records must still exist")
        if duplicate.external_identity is None:
            raise ValueError("The duplicate animal has no SoftMouse/RFID link")
        if (
            survivor.external_identity is not None
            and survivor.external_identity.key != duplicate.external_identity.key
        ):
            raise ValueError(
                "The surviving animal is already linked to a different SoftMouse animal"
            )
        merged = self.condense_animals(
            survivor_id,
            linked_duplicate_id,
            AnimalReconciliationChoices(
                name_from=survivor_id,
                pellet_position_from=survivor_id,
                training_from=survivor_id,
                target_limit_from=survivor_id,
                external_identity_from=linked_duplicate_id,
            ),
        )
        self.selected_animal = merged
        return merged

    def condense_animals(
        self,
        survivor_id: str,
        loser_id: str,
        choices: AnimalReconciliationChoices,
    ) -> AnimalSubject:
        """Condense two local records with explicit field-group decisions.

        Both original JSON files are preserved as backups and the losing UUID
        receives a redirect record. Session directories are never inspected or
        rewritten.
        """
        logger.info(
            "Animal reconciliation requested: survivor_id=%s loser_id=%s choices=%s",
            survivor_id,
            loser_id,
            choices.to_dict(),
        )
        if self.session_recording_status is not SessionRecordingStatus.READY:
            raise RuntimeError("Animals cannot be reconciled while a session is active")
        survivor = self.get_animal_by_id(survivor_id)
        loser = self.get_animal_by_id(loser_id)
        if survivor is None or loser is None:
            raise ValueError("Both survivor and losing UUIDs must be current animals")
        merged = reconcile_animals(survivor, loser, choices)
        animal_directory = Path(self._preferences.animal_location)
        animal_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        survivor_path = animal_directory / f"{survivor.id}.json"
        loser_path = animal_directory / f"{loser.id}.json"
        if not survivor_path.is_file() or not loser_path.is_file():
            raise FileNotFoundError(
                "Both animal JSON files must exist before they can be condensed"
            )

        backups = {}
        for label, path in (("survivor", survivor_path), ("loser", loser_path)):
            backup = animal_directory / (
                f"{path.stem}.{timestamp}.{label}.merge-backup"
            )
            shutil.copy2(path, backup)
            backups[path] = backup

        selected_participant = (
            self._selected_animal
            if self._selected_animal is not None
            and self._selected_animal.id in {
                survivor.id,
                loser.id,
            }
            else None
        )
        if selected_participant is not None:
            # Deselect before moving the losing file: the selection setter saves
            # the outgoing animal and would otherwise recreate that file.
            self.selected_animal = None

        archived_loser = animal_directory / (
            f"{loser.id}.{timestamp}.merged-animal-backup"
        )
        redirect_path = animal_directory / f"{loser.id}.merged-redirect"
        if redirect_path.exists():
            if selected_participant is not None:
                self.selected_animal = selected_participant
            raise FileExistsError(
                f"A merge redirect already exists for losing UUID {loser.id}"
            )
        staged_survivor = survivor_path.with_name(
            f".{survivor_path.name}.{timestamp}.merge-stage"
        )
        temporary_redirect = redirect_path.with_name(
            f".{redirect_path.name}.{timestamp}.tmp"
        )
        redirect = {
            "schemaVersion": 1,
            "mergedUtc": timestamp,
            "losingReachaqId": loser.id,
            "survivingReachaqId": survivor.id,
            "fieldSources": choices.to_dict(),
        }
        merged.to_file(staged_survivor)
        temporary_redirect.write_text(
            json.dumps(redirect, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        try:
            os.replace(staged_survivor, survivor_path)
            os.replace(loser_path, archived_loser)
            os.replace(temporary_redirect, redirect_path)
        except Exception:
            # Restore both authoritative JSON files from the pre-merge copies.
            # Each restore is itself staged so readers never see partial JSON.
            for original, backup in backups.items():
                restore_stage = original.with_name(
                    f".{original.name}.{timestamp}.restore-stage"
                )
                shutil.copy2(backup, restore_stage)
                os.replace(restore_stage, original)
            redirect_path.unlink(missing_ok=True)
            staged_survivor.unlink(missing_ok=True)
            temporary_redirect.unlink(missing_ok=True)
            if selected_participant is not None:
                self.selected_animal = selected_participant
            logger.exception(
                "Animal reconciliation failed and was rolled back: survivor_id=%s "
                "loser_id=%s",
                survivor_id,
                loser_id,
            )
            raise

        self.animals = [
            merged if animal.id == survivor.id else animal
            for animal in self._animals
            if animal.id != loser.id
        ]
        if selected_participant is not None:
            self.selected_animal = merged
        logger.info(
            "Animal reconciliation complete: survivor_id=%s loser_id=%s "
            "archived_loser=%s redirect=%s",
            survivor_id,
            loser_id,
            archived_loser,
            redirect_path,
        )
        return merged

    @property
    def selected_animal(self) -> Optional[AnimalSubject]:
        return self._selected_animal

    @selected_animal.setter
    @_serialized_session_configuration
    def selected_animal(self, animal: Optional[AnimalSubject]):
        if (
            animal != self._selected_animal
            and self._recording_session.status is not SessionRecordingStatus.READY
        ):
            raise RuntimeError(
                "Changing the subject is unavailable while session state is "
                f"{self._recording_session.status.value}"
            )
        prev, self._selected_animal = self._selected_animal, animal
        if animal == prev:
            return
        self._detach_training_plan()  # always
        logger.info(
            "Animal selection changed: animal_id=%s animal_name=%s previous_id=%s "
            "previous_name=%s",
            None if animal is None else animal.id,
            None if animal is None else animal.name,
            None if prev is None else prev.id,
            None if prev is None else prev.name,
        )
        if prev is not None:
            self._save_animal_metadata(prev, sender="selected_animal_detach")  # in case of
        self.property_changed(self.Props.ANIMAL_NAME, *(
            ("(none)", "(none)") if animal is None
            else (animal.name, self.animal_name)
        ))
        algo = self._behavior.algorithm
        self._behavior.system_machine.shift_xyz_handler.reset()

        if animal is None:
            self.training_plan = None
            self._select_ordered_protocol_internal(None, persist_animal=False)
            algo.reset_selected_animal_counts(None)
        else:
            logger.debug("animal pellet=%s is_dcs=%s",
                         (animal.pellet_x, animal.pellet_y, animal.pellet_z), animal.is_pellet_dcs)
            diamond_cfg = algo.diamond_triangle_config
            # A stale DCS is held off (None) but not gone: the position is kept for when
            # DCS is redone, and _set_animal_base_positions does not send it meanwhile.
            # With no DCS file a motor-space position is used as it is, and a DCS one is kept
            # for when a DCS is measured but not sent meanwhile (_set_animal_base_positions). An
            # unusable or invalid file is held off (stale), never taken as no DCS.
            if animal.is_pellet_dcs and diamond_cfg is None and not self._dcs_held_off:
                self.on_error("Notice", f"{animal.name}'s pellet position is in the coordinate system, and there "
                                        "is no coordinate system file: it is kept but not sent")
            algo.reset_selected_animal_counts(animal)
            self._set_animal_base_positions(animal)
            self.training_plan = self.get_training_plan_by_id(
                animal.training.current_protocol
            )
            try:
                self._select_ordered_protocol_internal(
                    animal.training.ordered_protocol_id,
                    persist_animal=False,
                )
            except KeyError:
                logger.warning(
                    "Animal %s preferred ordered protocol %r is unavailable; "
                    "using No protocol",
                    animal.id,
                    animal.training.ordered_protocol_id,
                )
                self._select_ordered_protocol_internal(None, persist_animal=False)
        self._preferences.selected_animal = "" if animal is None else animal.id
        self._on_property_changed(self.Props.SELECTED_ANIMAL, animal, prev)
        self._event_manager.post_event_content(
            ApiEventKind.animalSelected, None if animal is None else animal.to_api_status())
        logger.success("Switched to animal %s", animal)

    @property
    def attached_plan(self) -> Optional[TrainingPlan]:
        return self._attached_plan

    def _derived_api_training_mode(self) -> ApiTrainingMode:
        return protocol_state_to_api_training_mode(
            self._attached_plan,
            automatic_advance=(
                self._behavior.algorithm.active_config.session_control
                .automatic_protocol_advance_enabled
            ),
        )

    @_serialized_session_configuration
    def set_automatic_protocol_advance_enabled(self, enabled: bool) -> None:
        """Apply protocol advancement consistently to config and live runner."""
        self._require_session_ready_for_configuration(
            "Changing automatic protocol advancement"
        )
        enabled = bool(enabled)
        session_control = self._behavior.algorithm.active_config.session_control
        session_control.automatic_protocol_advance_enabled = enabled
        self._protocol_runner.automatic_advance = enabled
        self._save_configuration_soon()
        if self._attached_plan is not None:
            self._attached_plan.is_automatic = enabled
            self._on_property_changed(
                self.Props.TRAINING_PLAN_PROP,
                self._attached_plan,
                self._attached_plan,
            )
        self._event_manager.post_event_content(
            ApiEventKind.trainingModeChanged,
            dict(training_mode=self._derived_api_training_mode()),
        )

    @property
    def training_plan(self) -> Optional[TrainingPlan]:
        return self._training_plan

    @training_plan.setter
    def training_plan(self, plan: Optional[TrainingPlan]):
        self.set_training_plan(plan)

    @_serialized_session_configuration
    def set_training_plan(self, plan: Optional[TrainingPlan], *, force_update: bool = False):
        if (
            plan != self._training_plan
            and self._recording_session.status is not SessionRecordingStatus.READY
        ):
            raise RuntimeError(
                "Changing the selected protocol is unavailable while session "
                f"state is {self._recording_session.status.value}; edit only "
                "future inactive trial rows instead"
            )
        animal = self._selected_animal
        prev, self._training_plan = self._training_plan, plan
        if prev == plan and self._training_plan_animal == animal:
            return
        self._training_plan_animal = animal
        if animal is not None:
            self._detach_training_plan()
            new_plan_id = None if plan is None else plan.plan_id
            prev_plan_id, animal.training.current_protocol = animal.training.current_protocol, new_plan_id
            logger.debug("training_plan attach: animal prev_plan=%s new=%s", prev_plan_id, new_plan_id)
            if new_plan_id != prev_plan_id:
                self._save_animal_metadata(animal, sender="animal_current_plan_changed")
        if plan is None:
            self._detach_training_plan()  # always
        elif animal is not None:
            if self._attach_training_plan(plan, force_update=force_update) is False:
                return
        self._on_property_changed(self.Props.TRAINING_PLAN, plan, prev)
        self._event_manager.post_event_content(
            ApiEventKind.trainingPlanLoad, {'training_plan_id': None if plan is None else plan.plan_id})
        self._event_manager.post_event_content(
            ApiEventKind.trainingModeChanged,
            dict(training_mode=self._derived_api_training_mode()),
        )

    @property
    def output_location(self) -> str:
        return self._output_location

    def _require_session_ready_for_configuration(self, action: str) -> None:
        status = self._recording_session.status
        if status is not SessionRecordingStatus.READY:
            raise RuntimeError(
                f"{action} is unavailable while session state is {status.value}"
            )

    @_serialized_session_configuration
    def update_behavior_configuration(
        self,
        action: str,
        update: Callable[[BehaviorAlgorithm], None],
    ) -> None:
        """Apply a Preferences mutation through the session-state boundary."""
        self._require_session_ready_for_configuration(action)
        update(self._behavior.algorithm)
        self._save_configuration_soon()

    @_serialized_session_configuration
    def set_live_inference_enabled(self, enabled: bool) -> None:
        self._require_session_ready_for_configuration(
            "Changing live inference"
        )
        self._inference.is_enabled = bool(enabled)
        # The operator's choice replaces a --live-inference override, which
        # would otherwise keep the file at its loaded value.
        self._runtime_live_inference_override = None
        self._save_configuration_soon()

    @_serialized_session_configuration
    def set_inference_model_location(self, value: str) -> None:
        self._require_session_ready_for_configuration(
            "Changing the inference model"
        )
        self._inference.model_location = str(value)
        self._save_configuration_soon()

    @property
    def pose_training(self) -> PoseTrainingModel:
        """The in-app pose training run, created on first use.

        It may only train while the session is READY, and it is paused when a
        recording arms: every route into a recording passes through ARMING,
        and the transition is published synchronously on the thread that
        starts the recording, so the cameras do not start until the training
        process has checkpointed and exited.
        """
        # Not getattr: Events answers any unknown attribute with an event.
        training = self.__dict__.get("_pose_training")
        if training is None:
            training = self._pose_training = PoseTrainingModel(
                is_ready=lambda: (
                    self._recording_session.status is SessionRecordingStatus.READY
                ),
            )
            self.property_changed += self._pause_pose_training_for_recording
        return training

    def _pause_pose_training_for_recording(self, name, value, _previous) -> None:
        if (
            name == self.Props.SESSION_RECORDING_STATUS
            and value is SessionRecordingStatus.ARMING
            and not self._pose_training.pause()
        ):
            logger.error("pose training did not stop before the recording started")

    def deploy_pose_model(self, path: str) -> None:
        """Make a trained model the live one, remembering the model it replaces."""
        self._require_session_ready_for_configuration("Changing the inference model")
        previous = self._inference.model_location
        self.set_inference_model_location(path)
        record_deploy(self.pose_training.models_root, previous, str(path))

    def revert_pose_model(self) -> str:
        """Go back to the model the last deploy replaced; returns its location."""
        entry = last_deploy(self.pose_training.models_root)
        if entry is None:
            raise RuntimeError("no pose model has been deployed from pose training")
        self.deploy_pose_model(entry["previous"])
        return entry["previous"]

    @_serialized_session_configuration
    def update_user_preference(self, name: str, value) -> None:
        self._require_session_ready_for_configuration(
            f"Changing preference {name}"
        )
        if not hasattr(self._preferences, name):
            raise AttributeError(f"Unknown user preference: {name}")
        setattr(self._preferences, name, value)

    @output_location.setter
    @_serialized_session_configuration
    def output_location(self, value: str):
        self._require_session_ready_for_configuration("Changing the output location")
        if self._output_location == value and self._project_info is not None:
            return
        old_value = self._output_location
        self._output_location = value
        self.property_changed(self.Props.OUTPUT_LOCATION, value, old_value)
        new_prj = self.make_project_info()
        self.project = new_prj
        logger.success("Set new project to %s", dataclasses.asdict(new_prj))
        log_path = new_prj.get_log_file_path(auto_new=False)
        self.set_log_location(log_path)
        # A load sets it from the file it is reading; only an edit saves.
        if not self._configuration_load_incomplete:
            self._save_configuration_soon()

    @property
    def animal_name(self) -> str:
        animal = self._selected_animal
        return "(none)" if animal is None else animal.name

    @property
    def notes(self) -> str:
        return self._notes

    @notes.setter
    def notes(self, value: str):
        prev, self._notes = self._notes, value
        if self._editable_notes_project is not None and value != prev:
            self._notes_revision += 1
        self._on_property_changed(self.Props.NOTES, value, prev)

    def persist_stopped_session_notes(self) -> bool:
        """Atomically update notes for the most recently stopped session.

        While a validation reads the session the save waits: it returns False
        and the validation's end state replays it once.
        """
        with self._session_publication_lock:
            project = self._editable_notes_project
            if project is None:
                return False
            validation = self._session_validation.state
            if validation.active:
                self._notes_save_pending = True
                logger.info(
                    "Session notes wait for the running %s validation",
                    validation.profile,
                )
                return False
            try:
                self._save_project_metadata(
                    project,
                    caller="session_notes_updated",
                )
            except Exception as exc:
                logger.exception("Failed to update stopped-session notes")
                self.on_error("Session notes were not saved", str(exc))
                return False
            # Saved now, so a replay still queued would only repeat it.
            self._notes_save_pending = False
            return True

    def _flush_stopped_session_notes_now(self) -> None:
        """Save the stopped session's notes before Record or close drops them.

        Unsaved notes cannot wait for a running validation any longer, so it
        is cancelled; its cancelled-state callback replays the save. Notes
        already saved leave a running validation alone.
        """
        with self._session_publication_lock:
            unsaved = self._editable_notes_project is not None and (
                self._notes_save_pending
                or self._notes_revision != self._notes_saved_revision
            )
            active = self._session_validation.state.active
            if active and unsaved:
                self._notes_save_pending = True
        if active:
            if not unsaved:
                return
            # Cancelled with the publication lock released: its callback
            # takes that lock to replay the save.
            if self._session_validation.cancel():
                logger.warning(
                    "Cancelled the running session validation: notes were "
                    "waiting to be saved"
                )
                return
            # The validation ended on its own meanwhile: save directly.
        self.persist_stopped_session_notes()

    @property
    def session_validation_state(self):
        return dataclasses.asdict(self._session_validation.state)

    @property
    def last_stopped_session_path(self):
        return self._last_stopped_session_path

    def validate_last_session(self, profile="fast") -> bool:
        if self._recording_session.status is not SessionRecordingStatus.READY:
            raise RuntimeError("Session validation is unavailable during recording/finalization")
        path = self._last_stopped_session_path
        if path is None or not path.is_dir():
            raise RuntimeError("No successfully stopped session is available")
        with self._session_publication_lock:
            self._session_validation.start(path, profile, automatic=False)
        return True

    def cancel_session_validation(self) -> bool:
        return self._session_validation.cancel()

    def _on_session_validation_state(self, state) -> None:
        self.property_changed(
            self.Props.SESSION_VALIDATION_STATE,
            dataclasses.asdict(state),
            None,
        )
        if state.active:
            return
        # Delivered with the controller's lock released, so taking the
        # publication lock here keeps the order: publication, then controller.
        with self._session_publication_lock:
            pending, self._notes_save_pending = self._notes_save_pending, False
            if pending:
                self.persist_stopped_session_notes()

    @property
    def trial_protocol_rows(self) -> Tuple[dict, ...]:
        return self._trial_protocol_schedule.to_records()

    @property
    def selected_ordered_protocol(self) -> Optional[TrialProtocolDocument]:
        return self._selected_ordered_protocol

    def save_tone_profile(
        self, profile_id: str, frequency_hz: int, duration_ms: int,
    ) -> ToneProfile:
        self._require_session_ready_for_configuration("Editing tone profiles")
        profile_id = str(profile_id).strip()
        previous = self._tone_profiles.get(profile_id)
        profile = ToneProfile(
            profile_id,
            1 if previous is None else previous.revision + 1,
            int(frequency_hz),
            int(duration_ms),
        )
        tones = {**self._tone_profiles, profile_id: profile}
        self._save_stimulus_profiles(tones, self._laser_profiles)
        return profile

    def laser_profile(self, profile_id: str) -> Optional[LaserPulseProfile]:
        """The saved laser profile with this identifier, or None.

        The protocol state only carries each profile's name and a summary
        line, which is enough to list them but not to rebuild the pulse train
        they describe.
        """
        return self._laser_profiles.get(str(profile_id))

    def save_laser_profile(self, **values) -> LaserPulseProfile:
        self._require_session_ready_for_configuration("Editing laser profiles")
        profile_id = str(values.pop("profile_id")).strip()
        previous = self._laser_profiles.get(profile_id)
        profile = LaserPulseProfile(
            profile_id=profile_id,
            revision=1 if previous is None else previous.revision + 1,
            **values,
        )
        lasers = {**self._laser_profiles, profile_id: profile}
        self._save_stimulus_profiles(self._tone_profiles, lasers)
        return profile

    def save_automatic_shift_policy(self, **values) -> AutomaticShiftPolicy:
        self._require_session_ready_for_configuration(
            "Editing automatic shift policies"
        )
        policy_id = str(values.pop("policy_id")).strip()
        previous = self._automatic_shift_policies.get(policy_id)
        profile = AutomaticShiftPolicy(
            policy_id=policy_id,
            revision=1 if previous is None else previous.revision + 1,
            **values,
        )
        policies = {**self._automatic_shift_policies, policy_id: profile}
        self._save_stimulus_profiles(
            self._tone_profiles,
            self._laser_profiles,
            policies,
        )
        return profile

    def delete_stimulus_profile(self, kind: str, profile_id: str) -> None:
        self._require_session_ready_for_configuration("Deleting stimulus profiles")
        kind, profile_id = str(kind), str(profile_id)
        if kind not in {"tone", "laser", "automatic_shift"}:
            raise ValueError(
                "Profile kind must be tone, laser, or automatic_shift"
            )
        field = {
            "tone": "tone_profile_id",
            "laser": "laser_profile_id",
            "automatic_shift": "automatic_shift_policy_id",
        }[kind]
        if kind == "automatic_shift" and profile_id == "default":
            raise ValueError("The default automatic shift policy cannot be deleted")
        referenced = []
        for document in self._trial_protocol_repository.documents:
            if any(getattr(item.row, field) == profile_id for item in document.resolve()):
                referenced.append(document.name)
        if referenced:
            raise RuntimeError(
                f"Profile {profile_id!r} is used by: {', '.join(referenced)}"
            )
        tones, lasers = dict(self._tone_profiles), dict(self._laser_profiles)
        automatic_shifts = dict(self._automatic_shift_policies)
        target = {
            "tone": tones,
            "laser": lasers,
            "automatic_shift": automatic_shifts,
        }[kind]
        if target.pop(profile_id, None) is None:
            raise KeyError(f"Unknown {kind} profile {profile_id!r}")
        self._save_stimulus_profiles(tones, lasers, automatic_shifts)

    def _save_stimulus_profiles(self, tones, lasers, automatic_shifts=None) -> None:
        library = self._stimulus_profile_repository.library
        automatic_shifts = (
            self._automatic_shift_policies
            if automatic_shifts is None
            else automatic_shifts
        )
        saved = self._stimulus_profile_repository.save(
            StimulusProfileLibrary(
                revision=library.revision,
                tone_profiles=tuple(tones[key] for key in sorted(tones)),
                cue_interval_profiles=tuple(
                    self._cue_interval_profiles[key]
                    for key in sorted(self._cue_interval_profiles)
                ),
                stimulus_trigger_profiles=tuple(
                    self._stimulus_trigger_profiles[key]
                    for key in sorted(self._stimulus_trigger_profiles)
                ),
                laser_profiles=tuple(lasers[key] for key in sorted(lasers)),
                automatic_shift_profiles=tuple(
                    automatic_shifts[key] for key in sorted(automatic_shifts)
                ),
            ),
            expected_revision=library.revision,
        )
        self._tone_profiles = {item.profile_id: item for item in saved.tone_profiles}
        self._cue_interval_profiles = {
            item.profile_id: item for item in saved.cue_interval_profiles
        }
        self._stimulus_trigger_profiles = {
            item.profile_id: item for item in saved.stimulus_trigger_profiles
        }
        self._laser_profiles = {item.profile_id: item for item in saved.laser_profiles}
        self._automatic_shift_policies = {
            item.policy_id: item for item in saved.automatic_shift_profiles
        }
        self._notify_trial_protocol_state()

    def _selected_protocol_requires_stim_camera(self) -> bool:
        if self._selected_ordered_protocol is None:
            return False
        return any(
            row.enabled
            and row.stimulus_assignment is not StimulusAssignment.DISABLED
            and row.stimulus_trigger is StimulusTrigger.FIRST_REACH
            for row in self._trial_protocol_schedule.rows
        )

    def _configure_stim_camera_for_selected_protocol(self) -> None:
        camera = self._stim_camera
        if camera is None or not camera.is_enabled:
            return
        camera.configure_stim_session_mode(
            self._selected_protocol_requires_stim_camera()
        )

    @property
    def protocol_readiness(self) -> Tuple[ReadinessFinding, ...]:
        """The selected protocol's check, as the next recording runs it.

        A recording starts at trial 1, so every enabled row is still to run:
        the rows the last session completed are checked too.
        """
        return self._protocol_readiness

    @property
    def protocol_check_notice(self) -> str:
        """'Protocol check: N warnings (see Check protocol)', or empty."""
        count = sum(1 for item in self._protocol_readiness if item.severity == "warning")
        if not count:
            return ""
        return "Protocol check: {} warning{} (see Check protocol)".format(
            count, "" if count == 1 else "s")

    def check_selected_protocol(self) -> Tuple[ReadinessFinding, ...]:
        """The check as Check protocol shows it: run now, on the rows still to run.

        During a session those are the rows it has not completed; otherwise
        every row, as protocol_readiness has them.
        """
        completed = ()
        if self._recording_session.status is not SessionRecordingStatus.READY:
            completed = tuple(self.trial_protocol_state["completed_trial_ids"])
        try:
            inputs = self._protocol_readiness_snapshot(completed)
            return () if inputs is None else check_protocol_readiness(*inputs)
        except Exception as error:
            return self._protocol_check_fault(error)[1]

    def note_laser_tab_profile(self, channel_id, profile_id) -> None:
        """The profile now picked on a laser's Laser Control tab, for the check.

        Run Pulse and Test stim fire it. A protocol row fires its own, and the
        check says so for a laser the protocol fires with none picked: on
        2026-10-02 laser 2's empty tab read as the reason it did not fire.
        """
        number, profile_id = int(channel_id), profile_id or None
        if number in self._laser_tab_profiles and self._laser_tab_profiles[number] == profile_id:
            return
        self._laser_tab_profiles[number] = profile_id
        self._refresh_protocol_readiness()

    def _on_protocol_readiness_input_changed(self, name, _value, _old_value) -> None:
        # Only what the check reads: the laser's feedback samples and the
        # stream's status text change often and tell it nothing.
        if name in {
            LaserModel.CONFIGURATION,
            LaserModel.IS_CONNECTED,
            NidaqSignalMonitorModel.CONFIGURATION,
            NidaqSignalMonitorModel.HARDWARE_ENABLED,
            NidaqSignalMonitorModel.IS_STARTING,
            NidaqSignalMonitorModel.IS_RUNNING,
            NidaqSignalMonitorModel.ERROR_MESSAGE,
            NidaqSignalMonitorModel.TIMING_PLAN,
        }:
            self._refresh_protocol_readiness()

    def _protocol_readiness_snapshot(self, completed_trial_ids=()):
        """What the check reads, taken at once; None with no protocol selected."""
        with self._trial_protocol_lock:
            if self._selected_ordered_protocol is None:
                return None
            # The schedule, not the document: its rows are the ones
            # _compile_protocol_trial compiles.
            schedule = self._trial_protocol_schedule
            library = StimulusProfileLibrary(
                tone_profiles=tuple(self._tone_profiles.values()),
                cue_interval_profiles=tuple(self._cue_interval_profiles.values()),
                stimulus_trigger_profiles=tuple(self._stimulus_trigger_profiles.values()),
                laser_profiles=tuple(self._laser_profiles.values()),
                automatic_shift_profiles=tuple(self._automatic_shift_policies.values()),
            )
        monitor = self._nidaq_signal_monitor
        camera = self._stim_camera
        return (
            schedule,
            ProtocolRigConfiguration(
                laser=self._laser.configuration,
                nidaq_stream=monitor.configuration,
            ),
            library,
            ReadinessLiveState(
                laser_connected=self._laser.is_connected,
                laser_close_refusal=self.laser_controller_close_refusal(),
                nidaq_stream_state=monitor.stream_state,
                timing_plan=monitor.timing_plan,
                laser_timing_plan=(
                    self._laser_timing_plan if self._laser.is_connected else None
                ),
                device_aliases=monitor.runtime_device_aliases,
                stim_camera_enabled=camera is not None and camera.is_enabled,
                laser_tab_profiles=dict(self._laser_tab_profiles),
                completed_trial_ids=tuple(completed_trial_ids),
            ),
        )

    def _protocol_check_fault(self, error):
        """A fault in the check itself, as a snapshot and its findings.

        An error, which holds Record back rather than letting the protocol run
        unchecked. Logged, with its traceback, the first time it is met: the
        snapshot equals nothing, so every refresh runs the check again, and
        each one logged it and put it on the status bar.
        """
        message = f"the protocol check could not run: {error}"
        with self._protocol_readiness_lock:
            first = message not in self._protocol_check_faults
            self._protocol_check_faults.add(message)
        if first:
            logger.exception("The protocol check could not run")
        return object(), (ReadinessFinding("error", None, message),)

    def _refresh_protocol_readiness(
        self, *, publish: bool = True, wait_s: float = 0.0,
    ) -> None:
        """Run the protocol check again if what it reads has changed.

        Called where that changes: the selected protocol, its revision and the
        profile library (_notify_trial_protocol_state); the laser and the
        stream (_on_protocol_readiness_input_changed); a subsystem's status; a
        configuration load; a laser tab's pick; and Record. One caller runs it
        at a time, holding no other lock, and a change asked about meanwhile
        is run by that caller's loop: what is kept is never older than the
        last state asked about. RECORDING_BLOCKERS is published when Record's
        lines change.

        A caller that finds another computing returns at once, unless it gives
        `wait_s`: then it waits that long for that caller's loop, which runs
        its request too, to end. Record does, so that it reads the check of
        the state as it is when it is taken.
        """
        with self._protocol_readiness_lock:
            if not self._protocol_readiness_enabled:
                return
            self._protocol_readiness_requests += 1
            if self._protocol_readiness_busy:
                if wait_s > 0 and not self._protocol_readiness_idle.wait_for(
                        lambda: not self._protocol_readiness_busy, wait_s):
                    logger.warning(
                        "The protocol check was still running %.1f s later; "
                        "Record reads it as it last ran", wait_s)
                return
            self._protocol_readiness_busy = True
        changed = False
        try:
            while True:
                with self._protocol_readiness_lock:
                    request = self._protocol_readiness_requests
                findings = None
                try:
                    inputs = self._protocol_readiness_snapshot()
                    if inputs != self._protocol_readiness_inputs:
                        findings = () if inputs is None else check_protocol_readiness(*inputs)
                except Exception as error:
                    inputs, findings = self._protocol_check_fault(error)
                if findings is not None:
                    lines = protocol_blocker_lines(findings)
                    changed = changed or lines != self._protocol_blocker_lines
                    self._protocol_readiness_inputs = inputs
                    self._protocol_readiness = findings
                    self._protocol_blocker_lines = lines
                with self._protocol_readiness_lock:
                    if request == self._protocol_readiness_requests:
                        self._protocol_readiness_busy = False
                        self._protocol_readiness_idle.notify_all()
                        break
        except BaseException:
            with self._protocol_readiness_lock:
                self._protocol_readiness_busy = False
                self._protocol_readiness_idle.notify_all()
            raise
        if changed and publish:
            self.property_changed(
                self.Props.RECORDING_BLOCKERS,
                self.recording_blockers,
                None,
            )

    @property
    def ordered_protocols(self) -> Tuple[TrialProtocolDocument, ...]:
        return self._trial_protocol_repository.documents

    @property
    def trial_protocol_sets(self):
        with self._trial_protocol_lock:
            return self._trial_protocol_set_repository.documents

    @property
    def experiment_compositions(self):
        with self._trial_protocol_lock:
            return self._experiment_repository.documents

    def _refuse_protocol_not_from_experiment(self, experiment_id: str) -> None:
        """Refuse when a protocol with the experiment's id came from elsewhere.

        A compile saves its protocol under the experiment's id, which replaced
        a hand-built protocol of that id without a word (B5-07). Compiled
        protocols are told apart by the description the compiler writes.
        """
        existing = self._trial_protocol_repository.get(experiment_id)
        if existing is None:
            return
        if not existing.description.startswith(
            "Compiled from experiment {} revision ".format(experiment_id)
        ):
            raise ValueError(
                "A protocol {!r} already exists that was not compiled from "
                "this experiment; choose another experiment ID".format(experiment_id)
            )

    def create_experiment(self, experiment_id: str, name: str):
        """Start an empty experiment for the builder to fill."""
        with self._trial_protocol_lock:
            if self._experiment_repository.get(experiment_id) is not None:
                raise ValueError(
                    "Experiment {!r} already exists".format(experiment_id)
                )
            self._refuse_protocol_not_from_experiment(experiment_id)
            return self._experiment_repository.save(
                ExperimentComposition(experiment_id=experiment_id, name=name)
            )

    def save_experiment_entries(self, experiment_id: str, entries):
        """Replace an experiment's ordered set list.

        Entries are not checked against the set library here: an experiment is
        a draft until it is compiled, and compile_experiment is where a missing
        set or a stale revision pin is reported against the offending entry.
        """
        with self._trial_protocol_lock:
            composition = self._experiment_repository.get(experiment_id)
            if composition is None:
                raise ValueError("Unknown experiment {!r}".format(experiment_id))
            return self._experiment_repository.save(
                composition.with_entries(tuple(entries))
            )

    @_serialized_session_configuration
    def compile_and_save_experiment(self, experiment_id: str):
        """Compile an experiment and publish it as a selectable protocol."""
        # It overwrites a protocol a session may be running.
        self._require_session_ready_for_configuration("Compiling an experiment")
        with self._trial_protocol_lock:
            composition = self._experiment_repository.get(experiment_id)
            if composition is None:
                raise ValueError("Unknown experiment {!r}".format(experiment_id))
            self._refuse_protocol_not_from_experiment(experiment_id)
            compiled = compile_experiment(
                composition, self._trial_protocol_set_repository.library()
            )
            # Persist any seed the compiler drew before publishing the protocol
            # it produced, so the compile can always be reproduced.
            saved_composition = self._experiment_repository.save(compiled.composition)
            # The save is a new revision and the only one kept: name that one (B5-18).
            document = dataclasses.replace(
                compiled.document,
                description=describe_compilation(saved_composition, compiled.instances),
            )
            saved = self._trial_protocol_repository.save(document)
        self._published_protocol_revision(saved)
        return saved

    def _published_protocol_revision(self, saved) -> None:
        """Follow a new revision of the selected protocol, published by id.

        A compile or a set opened as a protocol saves over an existing id.
        Left alone, the selection and schedule stayed on the old revision:
        the sidebar named the new one while Record ran the old (prod25-01).
        """
        selected = self._selected_ordered_protocol
        if selected is not None and selected.protocol_id == saved.protocol_id:
            self._select_ordered_protocol_internal(saved.protocol_id, persist_animal=False)
        else:
            self._notify_trial_protocol_state()

    def save_protocol_as_set(self, protocol_id: str, set_id: str, name: str):
        """Capture a protocol you have built in the editor as a reusable set."""
        with self._trial_protocol_lock:
            document = self._trial_protocol_repository.get(protocol_id)
            if document is None:
                raise ValueError("Unknown protocol {!r}".format(protocol_id))
            return self._trial_protocol_set_repository.save(
                set_from_document(document, set_id=set_id, name=name)
            )

    @_serialized_session_configuration
    def open_set_as_protocol(self, set_id: str, protocol_id: str, name: str):
        """Publish a set as an editable protocol, to revise and capture again."""
        self._require_session_ready_for_configuration("Opening a set as a protocol")
        with self._trial_protocol_lock:
            protocol_set = self._trial_protocol_set_repository.get(set_id)
            if protocol_set is None:
                raise ValueError("Unknown set {!r}".format(set_id))
            saved = self._trial_protocol_repository.save(
                document_from_set(protocol_set, protocol_id=protocol_id, name=name)
            )
        self._published_protocol_revision(saved)
        return saved

    @property
    def trial_protocol_state(self) -> dict:
        ledger = self._trial_ledger
        attempts = () if ledger is None else ledger.attempts
        active = None if ledger is None else ledger.active_attempt
        active_trial_id = None if active is None else active.trial_id
        prepared_operation = self._trial_action_executor.operation
        if (
            active_trial_id is None
            and prepared_operation is not None
            and prepared_operation.state not in prepared_operation.TERMINAL
        ):
            active_trial_id = prepared_operation.recipe.logical_trial_id
        session_control = self._behavior.algorithm.active_config.session_control
        estimate = self._intertrial_analysis.timing_estimate(1.0)
        if active is not None and active_trial_id is None and active.protocol_context:
            active_trial_id = (
                active.protocol_context.get("trial_row") or {}
            ).get("trial_id")
        return {
            "rows": self.trial_protocol_rows,
            "selected_protocol": (
                None
                if self._selected_ordered_protocol is None
                else {
                    "protocol_id": self._selected_ordered_protocol.protocol_id,
                    "name": self._selected_ordered_protocol.name,
                    "revision": self._selected_ordered_protocol.revision,
                }
            ),
            "protocols": tuple(
                {
                    "protocol_id": document.protocol_id,
                    "name": document.name,
                    "revision": document.revision,
                    "trial_count": document.trial_count,
                }
                for document in self.ordered_protocols
            ),
            "repository_errors": dict(self._trial_protocol_repository.errors),
            # Set while stimulus_profiles.json is unreadable; edits are refused.
            "stimulus_profile_error": self._stimulus_profile_repository.error,
            "tone_profiles": tuple(
                {
                    "profile_id": profile.profile_id,
                    "revision": profile.revision,
                    "summary": f"{profile.frequency_hz} Hz, {profile.duration_ms} ms",
                }
                for profile in self._tone_profiles.values()
            ),
            "laser_profiles": tuple(
                {
                    "profile_id": profile.profile_id,
                    "revision": profile.revision,
                    "summary": profile.summary(),
                }
                for profile in self._laser_profiles.values()
            ),
            "automatic_shift_profiles": tuple(
                {
                    "profile_id": profile.policy_id,
                    "policy_id": profile.policy_id,
                    "revision": profile.revision,
                    "summary": (
                        f"{profile.reduction_method.value}, "
                        f"{','.join(sorted(profile.eligible_outcomes))}, "
                        f"max update {profile.maximum_update_mm} mm"
                    ),
                }
                for profile in self._automatic_shift_policies.values()
            ),
            "cue_interval_profiles": tuple(
                {
                    "profile_id": profile.profile_id,
                    "revision": profile.revision,
                    "summary": (
                        f"{profile.preset}, "
                        f"{len(profile.distribution().values)} intervals"
                    ),
                }
                for profile in self._cue_interval_profiles.values()
            ),
            "stimulus_trigger_profiles": tuple(
                {
                    "profile_id": profile.profile_id,
                    "revision": profile.revision,
                    "summary": (
                        f"{len([c for c in profile.categories if c.enabled])} "
                        f"of {len(profile.categories)} triggers enabled"
                    ),
                }
                for profile in self._stimulus_trigger_profiles.values()
            ),
            "active_trial_id": active_trial_id,
            "completed_trial_ids": tuple(sorted({
                attempt.trial_id
                for attempt in attempts
                if attempt.trial_id is not None and attempt.logical_trial_complete
            })),
            "analysis": {
                "enabled": session_control.intertrial_analysis_enabled,
                "progression_mode": session_control.intertrial_progression_mode,
                "pending_attempts": (
                    0
                    if ledger is None
                    else ledger.summary().get("pending_analysis_attempts", 0)
                ),
                "send_block_reason": self._behavior.algorithm.pellet_send_block_reason,
                "resolution_required": self._intertrial_resolution_request is not None,
                "resolution_reason": self._intertrial_resolution_reason,
                "seconds_per_tracking_second": estimate.mean_realtime_factor,
                "estimate": estimate.display_text,
            },
        }

    @_serialized_session_configuration
    def update_trial_protocol_row(self, trial_id: int, field: str, value) -> bool:
        result = self.apply_ordered_protocol_values(
            (trial_id,),
            {field: value},
            scope_kind="trials",
        )
        return bool(result["changed_trial_ids"])

    @_serialized_session_configuration
    def apply_ordered_protocol_values(
        self,
        trial_ids,
        values,
        *,
        scope_kind: str = "trials",
        scope_name: str = "",
        parent_epoch: str = "",
    ) -> dict:
        """Atomically apply a typed patch at one authoring hierarchy level."""
        with self._trial_protocol_lock:
            state = self.trial_protocol_state
            document = self._selected_ordered_protocol
            if document is None:
                return {
                    "changed_trial_ids": (),
                    "skipped_trial_ids": (),
                    "reason": "No ordered protocol is selected",
                }
            requested = tuple(sorted({int(value) for value in trial_ids}))
            valid_range = set(range(1, document.trial_count + 1))
            if not set(requested) <= valid_range:
                raise ValueError("Protocol edit contains out-of-range trial IDs")
            locked = set(state["completed_trial_ids"])
            if state["active_trial_id"] is not None:
                locked.add(int(state["active_trial_id"]))
            changed = tuple(value for value in requested if value not in locked)
            skipped = tuple(value for value in requested if value in locked)
            if scope_kind == "protocol":
                if locked:
                    return {
                        "changed_trial_ids": (),
                        "skipped_trial_ids": tuple(sorted(locked)),
                        "reason": (
                            "Protocol defaults cannot change after a trial is "
                            "active or completed; edit future trials instead"
                        ),
                    }
                changed = tuple(range(1, document.trial_count + 1))
            if not changed:
                return {
                    "changed_trial_ids": (),
                    "skipped_trial_ids": skipped,
                    "reason": "Every selected trial is locked",
                }

            patch = ProtocolPatch.from_mapping(values)
            overrides = {
                item.trial_id: item.patch.to_mapping()
                for item in document.trial_overrides
            }
            epochs = document.epochs
            blocks = document.blocks
            bulk = document.bulk_overrides
            defaults = document.defaults
            if scope_kind == "trials":
                for trial_id in changed:
                    merged = overrides.setdefault(trial_id, {})
                    merged.update(patch.to_mapping())
            elif scope_kind == "bulk":
                bulk = (*bulk, ProtocolScope.create(
                    scope_name or f"bulk-{document.revision + 1}",
                    changed,
                    patch.to_mapping(),
                ))
            elif scope_kind == "epoch":
                if skipped:
                    raise ValueError("An epoch cannot include locked trials")
                epochs = tuple(item for item in epochs if item.name != scope_name)
                epochs = (*epochs, ProtocolScope.create(
                    scope_name,
                    changed,
                    patch.to_mapping(),
                ))
            elif scope_kind == "block":
                if skipped:
                    raise ValueError("A block cannot include locked trials")
                blocks = tuple(item for item in blocks if item.name != scope_name)
                blocks = (*blocks, ProtocolScope.create(
                    scope_name,
                    changed,
                    patch.to_mapping(),
                    parent_epoch=parent_epoch,
                ))
            elif scope_kind == "protocol":
                merged = defaults.to_mapping()
                merged.update(patch.to_mapping())
                defaults = ProtocolPatch.from_mapping(merged)
            else:
                raise ValueError(f"Unknown protocol edit scope: {scope_kind}")

            updated = dataclasses.replace(document,
                defaults=defaults,
                epochs=epochs,
                blocks=blocks,
                bulk_overrides=bulk,
                trial_overrides=tuple(
                    TrialOverride.create(key, overrides[key])
                    for key in sorted(overrides)
                ),
            )
            saved = self._trial_protocol_repository.save(
                updated,
                expected_revision=document.revision,
            )
            self._selected_ordered_protocol = saved
            self._trial_protocol_schedule = TrialProtocolSchedule.from_document(saved)
        self._notify_trial_protocol_state()
        return {
            "changed_trial_ids": changed,
            "skipped_trial_ids": skipped,
            "reason": "",
            "revision": saved.revision,
        }

    @_serialized_session_configuration
    def apply_ordered_protocol_row_patches(self, row_patches) -> dict:
        """Apply differing per-row values in one protocol revision."""
        with self._trial_protocol_lock:
            document = self._selected_ordered_protocol
            if document is None:
                return {
                    "changed_trial_ids": (),
                    "skipped_trial_ids": (),
                    "reason": "No ordered protocol is selected",
                }
            state = self.trial_protocol_state
            locked = set(state["completed_trial_ids"])
            if state["active_trial_id"] is not None:
                locked.add(int(state["active_trial_id"]))
            patches = {int(key): value for key, value in row_patches.items()}
            valid = set(range(1, document.trial_count + 1))
            if not set(patches) <= valid:
                raise ValueError("Protocol edit contains out-of-range trial IDs")
            changed = tuple(sorted(set(patches) - locked))
            skipped = tuple(sorted(set(patches) & locked))
            if not changed:
                return {
                    "changed_trial_ids": (),
                    "skipped_trial_ids": skipped,
                    "reason": "Every selected trial is locked",
                }
            overrides = {
                item.trial_id: item.patch.to_mapping()
                for item in document.trial_overrides
            }
            for trial_id in changed:
                patch = ProtocolPatch.from_mapping(patches[trial_id])
                overrides.setdefault(trial_id, {}).update(patch.to_mapping())
            updated = dataclasses.replace(
                document,
                trial_overrides=tuple(
                    TrialOverride.create(key, overrides[key])
                    for key in sorted(overrides)
                ),
            )
            saved = self._trial_protocol_repository.save(
                updated,
                expected_revision=document.revision,
            )
            self._selected_ordered_protocol = saved
            self._trial_protocol_schedule = TrialProtocolSchedule.from_document(saved)
        self._notify_trial_protocol_state()
        return {
            "changed_trial_ids": changed,
            "skipped_trial_ids": skipped,
            "reason": "",
            "revision": saved.revision,
        }

    @_serialized_session_configuration
    def select_ordered_protocol(self, protocol_id: Optional[str]) -> bool:
        self._require_session_ready_for_configuration(
            "Changing the ordered trial protocol"
        )
        self._select_ordered_protocol_internal(protocol_id, persist_animal=True)
        return True

    def _select_ordered_protocol_internal(
        self,
        protocol_id: Optional[str],
        *,
        persist_animal: bool,
    ) -> None:
        with self._trial_protocol_lock:
            if protocol_id in {None, "", "none"}:
                document = None
                schedule = TrialProtocolSchedule.with_placeholder_rows()
            else:
                document = self._trial_protocol_repository.get(str(protocol_id))
                if document is None:
                    raise KeyError(f"Unknown ordered protocol {protocol_id!r}")
                schedule = TrialProtocolSchedule.from_document(document)
            self._selected_ordered_protocol = document
            self._trial_protocol_schedule = schedule
            animal = self._selected_animal
            if persist_animal and animal is not None:
                animal.training.ordered_protocol_id = (
                    None if document is None else document.protocol_id
                )
                self._save_animal_metadata(
                    animal,
                    sender="ordered_protocol_selection",
                )
        self._notify_trial_protocol_state()

    @_serialized_session_configuration
    def save_ordered_protocol(
        self,
        document: TrialProtocolDocument,
        *,
        expected_revision: Optional[int] = None,
        select: bool = True,
    ) -> TrialProtocolDocument:
        self._require_session_ready_for_configuration("Saving an ordered protocol")
        saved = self._trial_protocol_repository.save(
            document,
            expected_revision=expected_revision,
        )
        if select:
            self._select_ordered_protocol_internal(
                saved.protocol_id,
                persist_animal=True,
            )
        else:
            self._notify_trial_protocol_state()
        return saved

    @_serialized_session_configuration
    def restore_ordered_protocol_document(
        self,
        document: TrialProtocolDocument,
    ) -> TrialProtocolDocument:
        """Publish a historical editor snapshot as a new auditable revision."""
        current = self._selected_ordered_protocol
        if current is None or current.protocol_id != document.protocol_id:
            raise RuntimeError("Undo/redo snapshot does not match the selected protocol")
        restored = dataclasses.replace(document, revision=current.revision)
        return self.save_ordered_protocol(
            restored,
            expected_revision=current.revision,
            select=True,
        )

    @_serialized_session_configuration
    def create_ordered_protocol(
        self,
        protocol_id: str,
        name: str,
        *,
        trial_count: int = 15,
    ) -> TrialProtocolDocument:
        document = TrialProtocolDocument(
            protocol_id=protocol_id,
            name=name,
            trial_count=int(trial_count),
            description="New disabled protocol; validate rows before use.",
        )
        return self.save_ordered_protocol(document, select=True)

    @_serialized_session_configuration
    def duplicate_ordered_protocol(
        self,
        source_id: str,
        *,
        protocol_id: str,
        name: str,
    ) -> TrialProtocolDocument:
        self._require_session_ready_for_configuration(
            "Duplicating an ordered protocol"
        )
        saved = self._trial_protocol_repository.duplicate(
            source_id,
            protocol_id=protocol_id,
            name=name,
        )
        self._select_ordered_protocol_internal(
            saved.protocol_id,
            persist_animal=True,
        )
        return saved

    @_serialized_session_configuration
    def rename_ordered_protocol(
        self,
        source_id: str,
        *,
        protocol_id: str,
        name: str,
    ) -> TrialProtocolDocument:
        self._require_session_ready_for_configuration("Renaming an ordered protocol")
        source = self._trial_protocol_repository.get(source_id)
        if source is None:
            raise KeyError(source_id)
        saved = self._trial_protocol_repository.rename(
            source_id,
            protocol_id=protocol_id,
            name=name,
            expected_revision=source.revision,
        )
        self._select_ordered_protocol_internal(
            saved.protocol_id,
            persist_animal=True,
        )
        return saved

    @_serialized_session_configuration
    def import_ordered_protocol(self, path: Path) -> TrialProtocolDocument:
        self._require_session_ready_for_configuration("Importing an ordered protocol")
        saved = self._trial_protocol_repository.import_file(path)
        self._select_ordered_protocol_internal(
            saved.protocol_id,
            persist_animal=True,
        )
        return saved

    def export_ordered_protocol(self, protocol_id: str, path: Path) -> Path:
        return self._trial_protocol_repository.export_file(protocol_id, path)

    @_serialized_session_configuration
    def reload_ordered_protocols(self) -> bool:
        self._require_session_ready_for_configuration("Reloading ordered protocols")
        selected_id = (
            None
            if self._selected_ordered_protocol is None
            else self._selected_ordered_protocol.protocol_id
        )
        self._trial_protocol_repository.reload()
        if selected_id is not None and self._trial_protocol_repository.get(selected_id):
            self._select_ordered_protocol_internal(
                selected_id,
                persist_animal=False,
            )
        else:
            self._select_ordered_protocol_internal(None, persist_animal=False)
        return True

    def request_pellet_send(
        self,
        *,
        force: bool = True,
        automatic: bool = False,
    ) -> bool:
        """Prepare a selected row off the Qt thread, then dispatch SEND."""
        pellet = self._behavior.system_machine.pellet
        if (
            self._selected_ordered_protocol is None
            or not self._behavior.algorithm.is_in_session
        ):
            return bool(pellet.send_pellet(force=force))
        token = self._recording_session.token()
        if token is None or self._recording_session.status is not SessionRecordingStatus.RECORDING:
            self.on_error(
                "Pellet trial unavailable",
                "A selected ordered protocol can send pellets only while recording.",
            )
            return False
        trial_id = self._pellet_cycles.planned_trial_id
        try:
            row = self._trial_protocol_schedule.row(trial_id)
        except KeyError:
            self.on_error("Protocol complete", "No future pellet-trial row is available.")
            return False
        if automatic and row.pellet_behavior.value == "manual_trial":
            return False
        if automatic and self._protocol_laser_hold == (token.generation, row):
            # Already refused and told. Asked again here, and not waited for
            # as an event: a stalled stream that goes on reports nothing.
            if self._board_laser_refusal():
                return False
            logger.success(
                "The NI-DAQ input stream runs again; trial %s goes on with its laser", trial_id)
            self._protocol_laser_hold = None
        with self._protocol_action_lock:
            operation = self._trial_action_executor.operation
            if (
                operation is not None
                and operation.state is PreparedState.PREPARED
                and operation.recipe.session_generation == token.generation
                and operation.recipe.logical_trial_id == trial_id
            ):
                return bool(pellet.send_pellet(force=force))
            if self._protocol_action_thread is not None and self._protocol_action_thread.is_alive():
                return False
            thread = threading.Thread(
                target=self._prepare_and_dispatch_protocol_send,
                args=(token, trial_id, force),
                name=f"PreparePelletTrial-{trial_id}",
                daemon=True,
            )
            self._protocol_action_thread = thread
            thread.start()
        self._notify_trial_protocol_state()
        return True

    def _prepare_and_dispatch_protocol_send(
        self,
        token: SessionGeneration,
        trial_id: int,
        force: bool,
    ) -> None:
        try:
            recipe = self._compile_protocol_trial(token, trial_id)
            operation = self._trial_action_executor.prepare(recipe)
            if not self._recording_session.is_current(
                token,
                statuses=(SessionRecordingStatus.RECORDING,),
            ):
                self._trial_action_executor.cancel(
                    generation=token.generation,
                    reason="session generation ended during preparation",
                )
                return
            # The latency record's first CAN stage: the trial asks for SEND.
            self._session_data_recorder.latency_events.record_can(
                "trial_send", {"kind": "SEND_PELLET", "perf": time.perf_counter()})
            # The pellet machine's triggers are relayed to the behaviour
            # algorithm's thread without waiting, and the relay returns
            # nothing. Wait for this one, so the state below says whether
            # the SEND was taken: unwaited, every protocol Send was failed
            # here before that thread ran it (reference rig, 2026-10-02).
            with BehaviorAlgorithm.set_put_func_call_mode(True):
                self._behavior.system_machine.pellet.send_pellet(force=force)
            if operation.state is PreparedState.PREPARED:
                self._trial_action_executor.fail(
                    RuntimeError("pellet state machine did not accept SEND")
                )
                raise RuntimeError("Pellet SEND was not accepted after preparation")
        except Exception as error:
            # Preparation may have reserved one-shot cover/tone/STIM actions
            # before a later motor or laser step failed. Never let those
            # actions leak into the next manual or protocol SEND.
            self._behavior.system_machine.pellet.cancel_prepared_cover_policy()
            if _preparation_was_cancelled(self._trial_action_executor, token):
                # Stop or Abort cancelled it mid-preparation: not a failure.
                logger.info("Pellet-trial preparation stopped: %s", error)
                return
            logger.exception("Pellet-trial preparation failed")
            self.on_error(
                "Pellet trial was not sent",
                f"Preparation failed without consuming a trial: {error}",
            )
        finally:
            with self._protocol_action_lock:
                if self._protocol_action_thread is threading.current_thread():
                    self._protocol_action_thread = None
            self._notify_trial_protocol_state()

    def _dcs_held_for_protocol(self, diamond: Optional[DiamondTriangleOffsetConfig]) -> bool:
        """Whether a DCS exists but cannot convert `diamond` (the configuration its consumers
        were given, read once by the caller): held off (stale, or live 3D off), or, between a
        reload and its refresh while the state is still the previous one, loaded but held, or
        not loadable. False with no DCS file at all."""
        algo = self._behavior.algorithm
        return self._dcs_unusable or (diamond is None and (
            algo.loaded_diamond_triangle_config is not None or bool(algo.dcs_load_error)))

    def _no_dcs_protocol_blocker(self) -> Optional[str]:
        """With no DCS file, why the selected ordered protocol cannot record: the first enabled
        row with a DCS-valued part, or a training plan that moves the pellet target; None
        when there is a DCS, or nothing needs one."""
        if self._behavior.algorithm.diamond_triangle_config is not None:
            return None
        animal = self._selected_animal
        for row in self._trial_protocol_schedule.rows:
            if row.enabled:
                part = _no_dcs_part(row, animal)
                if part is not None:
                    return _no_dcs_refusal(row.trial_id, part)
        plan = self._protocol_runner.plan
        for phase in () if plan is None else plan.phases:
            if _phase_moves_pellet_target(phase.document):
                return (f"Training plan phase {phase.phase_id} moves the pellet target, which is given in the "
                        "coordinate system, and there is no coordinate system file")
        return None

    def _compile_protocol_trial(
        self,
        token: SessionGeneration,
        trial_id: int,
    ):
        algo = self._behavior.algorithm
        with self._dcs_state_lock:
            # One read of the state and the configuration together: a refresh_dcs_state between
            # two reads could hold the DCS off after the check, and None would then convert by
            # the identity.
            diamond = algo.diamond_triangle_config
            held = self._dcs_held_for_protocol(diamond)
        if held:
            # The DCS is kept but unusable: without it the DCS targets below would be sent
            # as motor positions (no flips, no used_position, no stage scale).
            raise RuntimeError(ORDERED_PROTOCOL_DCS_BLOCKER)
        document = self._selected_ordered_protocol
        animal = self._selected_animal
        if document is None or animal is None:
            raise RuntimeError("A selected protocol and subject are required")
        row = self._trial_protocol_schedule.row(trial_id)
        if diamond is None:
            # No DCS file (a held-off one refused above): only motor positions can be sent.
            part = _no_dcs_part(row, animal)
            if part is not None:
                raise RuntimeError(_no_dcs_refusal(row.trial_id, part))
        attempts = () if self._trial_ledger is None else self._trial_ledger.attempts
        attempt_id = 1 + max(
            (item.attempt_id for item in attempts if item.trial_id == trial_id),
            default=0,
        )

        def dcs_to_motor(values):
            offset = Offset3DTuple(*values)
            converted = offset if diamond is None else diamond.diamond_to_motor(offset)
            return tuple(converted)

        delivery = self._behavior.algorithm.active_config.pellet_delivery
        lane_offsets = {
            "center": (0.0, 0.0, 0.0),
            "left": tuple(delivery.lane_left_offset_dcs),
            "right": tuple(delivery.lane_right_offset_dcs),
        }
        automatic = None
        if row.position_mode.value == "reach_derived_automatic":
            controller = self._automatic_shift_controller(row)
            automatic = controller.latest
            if automatic is not None and automatic.apply_automatically:
                controller.accept(automatic.generation)
        directive = self._protocol_runner.next_trial_directive(
            self._training_draw_key(trial_id, attempt_id)
        )
        if diamond is None and directive is not None and any(directive.target_offset_dcs):
            raise RuntimeError(_no_dcs_refusal(row.trial_id, "a training-plan pellet offset"))
        context = TrialCompileContext(
            session_id=token.session_id,
            session_generation=token.generation,
            protocol_id=document.protocol_id,
            protocol_revision=document.revision,
            logical_trial_id=trial_id,
            attempt_id=attempt_id,
            session_seed=self._protocol_session_seed,
            animal_base_dcs=(animal.pellet_x, animal.pellet_y, animal.pellet_z),
            lane_offsets_dcs=lane_offsets,
            automatic_target_dcs=(
                None
                if automatic is None or not automatic.apply_automatically
                else automatic.resolved_target_dcs
            ),
            automatic_generation=(
                None if automatic is None else automatic.generation
            ),
            automatic_reach_ids=(
                () if automatic is None else automatic.reach_ids
            ),
            automatic_policy=(
                None
                if row.position_mode.value != "reach_derived_automatic"
                else controller.policy.to_record()
            ),
            automatic_recommendation=(
                None if automatic is None else automatic.to_record()
            ),
            training_offset_dcs=(
                (0.0, 0.0, 0.0) if directive is None else directive.target_offset_dcs
            ),
            training_directive=None if directive is None else directive.to_record(),
        )
        if (
            row.position_lane.value != "center"
            and lane_offsets[row.position_lane.value] == (0.0, 0.0, 0.0)
        ):
            raise RuntimeError(
                f"{row.position_lane.label} pellet lane has no calibrated DCS offset"
            )
        compiler = TrialActionCompiler(
            tone_profiles=self._tone_profiles,
            laser_profiles=self._laser_profiles,
            cue_interval_profiles=self._cue_interval_profiles,
            stimulus_trigger_profiles=self._stimulus_trigger_profiles,
            laser_configuration=self._laser.configuration,
            dcs_to_motor=dcs_to_motor,
        )
        recipe = compiler.compile(row, context)
        if recipe.laser_firing is not None and recipe.laser_firing.is_board_trigger:
            refusal = self._board_laser_refusal()
            if refusal:
                # Before the stage moves or a tone plays: the arm, which comes
                # after them, would be refused for the same reason.
                self._protocol_laser_hold = (token.generation, row)
                raise RuntimeError(
                    f"trial {trial_id}'s laser runs on the NI-DAQ input stream's clock, "
                    f"and {refusal}. {_BOARD_LASER_RECOVERY}")
        return recipe

    def _automatic_shift_controller(self, row):
        base_policy = self._automatic_shift_policies.get(
            row.automatic_shift_policy_id
        )
        if base_policy is None:
            raise RuntimeError(
                "Unknown automatic shift policy: "
                f"{row.automatic_shift_policy_id}"
            )
        # One controller per lane: its targets are absolute DCS around that
        # lane's baseline, so sharing one sent rows to another lane (B5-03).
        key = (
            row.automatic_shift_policy_id,
            base_policy.revision,
            row.automatic_window_method.value,
            row.automatic_window_size,
            row.position_lane.value,
        )
        controller = self._automatic_protocol_shifts.get(key)
        if controller is None:
            controller = AutomaticPelletShiftController(dataclasses.replace(
                base_policy,
                window_method=row.automatic_window_method.value,
                window_size=row.automatic_window_size,
                minimum_y_dcs=(
                    None
                    if self._selected_animal is None
                    else self._selected_animal.target_y_limit
                ),
            ))
            self._automatic_protocol_shifts[key] = controller
        return controller

    def _move_protocol_motor_target(self, target) -> None:
        # All three axes or none: a refusal after x was set would leave a mixed position.
        if self._hardware.refuse_xyz_outside_travel(tuple(target)):
            raise RuntimeError(
                f"Pellet target {tuple(round(float(v), 3) for v in target)} lies outside the "
                "configured travel; no axis was moved"
            )
        self._protocol_positioning_active = True
        try:
            for axis, value in zip("xyz", target):
                command = getattr(self._hardware, f"set_{axis}")
                token = command(value, absolute=True, sender="ordered_protocol")
                if token is None:
                    raise RuntimeError(f"Pellet {axis.upper()} target was not queued")
                self._hardware.wait_pending_command_acked(token, timeout=15.0)
        finally:
            self._protocol_positioning_active = False

    def _configure_protocol_cover(self, policy: str, recipe) -> None:
        row = recipe.requested_row
        if recipe.stimulus_selected and row["stimulus_trigger"] == "pre_reveal":
            firing = recipe.laser_firing
            if firing is None or not firing.is_board_trigger:
                raise RuntimeError(
                    "Pre-reveal stimulation requires a board STIM laser row"
                )
            if policy != "reveal":
                raise RuntimeError(
                    "Pre-reveal stimulation requires the pellet cover policy Reveal"
                )
            # The laser's own board line: laser 2 on the reference rig is wired
            # to STIM2, and a board pulse on STIM3 never triggered it.
            self._behavior.system_machine.pellet.prepare_pre_reveal_stimulus(
                row["pre_reveal_ms"],
                firing.trigger_pulse_us,
                stim_line=firing.stim_line,
            )
            return
        self._behavior.system_machine.pellet.prepare_cover_policy(policy)

    def _play_protocol_tone(self, profile: ToneProfile, phase: str) -> None:
        if phase == "embedded_in_sequence":
            self._behavior.system_machine.pellet.prepare_embedded_tone(
                profile.frequency_hz,
                profile.duration_ms,
            )
            return
        token = self._hardware.play_tone(
            profile.frequency_hz,
            profile.duration_ms / 1000.0,
        )
        if token is None:
            raise RuntimeError(f"Tone {profile.profile_id} was not queued at {phase}")
        # The board acknowledges a tone when it ends.
        self._hardware.wait_pending_command_acked(token, timeout=5.0 + profile.duration_ms / 1000.0)

    def _prepare_protocol_laser(self, profile, recipe):
        prepare = getattr(self._laser, "prepare_pulse_profile", None)
        if prepare is None:
            raise RuntimeError("Asynchronous protocol laser preparation is unavailable")
        firing = recipe.laser_firing
        if firing.trigger_terminal:
            firing = dataclasses.replace(
                firing,
                trigger_terminal=remap_nidaq_physical_channel(
                    firing.trigger_terminal,
                    self._nidaq_signal_monitor.runtime_device_aliases,
                ),
            )
        # Armed for the whole trial: it is made before the SEND, and a First
        # Reach can come long after the controller's own waveform + 5 s.
        handle = prepare(
            profile, firing, recipe, armed_window_seconds=PROTOCOL_LASER_ARM_WINDOW_S)
        add_terminal_callback = getattr(handle, "add_terminal_callback", None)
        if add_terminal_callback is not None:
            add_terminal_callback(self._on_protocol_laser_ended)
        return handle

    def _on_protocol_laser_ended(self, handle) -> None:
        """End the trial whose laser lost the NI-DAQ stream's clock, as a hardware failure.

        On the laser's thread, its shutter already closed
        (NidaqLaserController._watch_stream_clock). At once, and not at the
        cycle's end, which judges every other laser failure: a trial not yet
        sent must not be sent without its laser. The session goes on (Ben,
        2026-12-08).
        """
        error = getattr(handle, "error", None)
        if not isinstance(error, LaserStreamClockLost):
            return
        operation_id = str(handle.context.get("trial_operation_id"))
        try:
            # Before the operation is failed: a cycle ending, or an attempt
            # beginning, meanwhile on the behaviour thread finds it here, and
            # ends the attempt the same way (_complete_pellet_trial_window).
            self._protocol_laser_lost = (operation_id, f"laser stopped: {error}")
            operation = self._trial_action_executor.fail(error, operation_id=operation_id)
            if operation is None:
                return
            self._persist_protocol_operation()
            self._finalize_attempt_without_its_laser(get_perf_now())
            self._notify_trial_protocol_state()
            self.on_error("Laser stopped", f"{error}. {_BOARD_LASER_RECOVERY}")
            self._evaluate_automatic_stop_policy(
                protocol_complete=self._protocol_runner.protocol_complete)
        except Exception:
            logger.exception("Could not end the trial whose laser lost the NI-DAQ stream's clock")

    #: The trial operation whose laser lost the stream's clock, and why, as
    #: (operation id, error); class-level so a bare instance has the default.
    _protocol_laser_lost = (None, "")

    def _finalize_attempt_without_its_laser(self, perf_c: float) -> bool:
        """End the active attempt as a hardware error if its laser lost the stream's clock."""
        lost_operation_id, error = self._protocol_laser_lost
        if lost_operation_id is None:
            return False
        operation = self._trial_action_executor.operation
        attempt = self._pellet_cycles.active_attempt
        if (
            operation is None
            or attempt is None
            or operation.state is not PreparedState.FAILED
            or operation.recipe.operation_id != lost_operation_id
            or not self._trial_action_executor.matches_send_context(attempt.operation_id)
        ):
            return False
        self._pellet_cycles.finalize_active_hardware_error(perf_c, time.time(), error=error)
        return True

    def _board_laser_refusal(self) -> str:
        """Why the NI-DAQ stream cannot clock a board-triggered laser pulse now, or ""."""
        if self._laser.configuration.backend != "nidaq":
            return ""
        return self._nidaq_signal_monitor.stream_clock.refusal()

    def _pellet_roi_states(self):
        """Pellet ROI states of the enabled cameras that have one, in camera order."""
        return tuple(
            camera.pellet_roi_state
            for camera in self._reach_cameras
            if camera.is_enabled and camera.pellet_roi_state is not None
        )

    def _withdraw_protocol_laser_trigger(self, handle) -> bool:
        withdraw = getattr(self._laser, "withdraw_direct_trigger", None)
        if withdraw is None:
            # Cannot say whether a start was taken: the cycle waits for it.
            return True
        return withdraw(handle)

    def _prepare_protocol_stim_detector(self, recipe):
        camera = self._stim_camera
        if camera is None or not camera.is_enabled:
            raise RuntimeError("First Reach requires the enabled stimCam")
        if camera._stim_detection_configuration is None:
            raise RuntimeError(
                "First Reach requires stimCam stimulation mode at 900 Hz"
            )
        handle = {
            "session_generation": recipe.session_generation,
            "operation_id": recipe.operation_id,
            "logical_trial_id": recipe.logical_trial_id,
            "attempt_id": recipe.attempt_id,
            "nonce": uuid.uuid4().hex,
            "trigger_route": recipe.laser_firing.trigger_route.value,
        }
        return handle

    def _arm_protocol_stim_detector(self, handle) -> None:
        self._laser.bind_direct_trigger_nonce(
            handle["operation_id"], handle["nonce"],
        )
        self._stim_camera.arm_stim_detector(handle)

    def _cancel_protocol_stim_detector(self, handle) -> None:
        if self._stim_camera is not None:
            self._stim_camera.disarm_stim_detector(handle.get("operation_id"))

    def _trigger_protocol_stim3(self, profile, recipe, detail) -> None:
        firing = recipe.laser_firing
        called = time.perf_counter()
        token = self._hardware.pulse_stim(
            firing.trigger_pulse_us, stim_line=firing.stim_line
        )
        self._session_data_recorder.latency_events.record_stim3_pulse(
            getattr(recipe, "operation_id", ""), token, called, time.perf_counter())
        if token is None:
            raise RuntimeError("Firmware STIM{} pulse was not queued".format(firing.stim_line))
        timeout = max(3.0, firing.trigger_pulse_us / 1e6 + 2.0)
        self._hardware.wait_pending_command_acked(token, timeout=timeout)

    def run_stim_bench_test(self, profile, channel_id, route) -> StimTestResult:
        """Fire one pulse profile on one laser, the way a trial would, off any session.

        Arms the analog output as a trial does, then starts it by the chosen
        route: on hardware_stim3 the board's firmware-timed STIM pulse into the
        trigger terminal starts the waveform; on direct_ni_software the host
        starts it, which is the start a trial's stim-camera trigger makes.

        The terminal, board line and trigger pulse come from resolve_laser_firing,
        which reads them off this laser's own configuration - not from the
        profile - so the same profile fires correctly on whichever laser and
        route the caller names.
        """
        close_refusal = self.laser_controller_close_refusal()
        if close_refusal:
            raise RuntimeError(f"Test stim is unavailable: {close_refusal}")
        if profile is None:
            raise RuntimeError("Select a saved laser profile, or the builder draft, to test.")
        try:
            firing = resolve_laser_firing(self._laser.configuration, channel_id, route)
            refusal = amplitude_refusal(
                profile, self._laser.configuration.get_channel(firing.channel_id))
        except ValueError as error:
            raise RuntimeError(str(error)) from None
        refusal = refusal or refuse_reason(
            profile=profile,
            firing=firing,
            recording_status_value=self.session_recording_status.value,
            trial_operation_active=(
                self._trial_action_executor.operation is not None
            ),
            laser_backend=self._laser.configuration.backend,
            firmware_capabilities=self._hardware.firmware_compatibility.get(
                "reported_capabilities", ()
            ),
        )
        if refusal:
            raise RuntimeError(refusal)

        finished = threading.Event()
        prepared = self._laser.prepare_pulse_profile(profile, firing, BenchRecipe())
        add_terminal_callback = getattr(prepared, "add_terminal_callback", None)
        if add_terminal_callback is not None:
            add_terminal_callback(lambda _operation: finished.set())
        software_start = not firing.is_board_trigger
        started = time.perf_counter()
        try:
            if software_start:
                prepared.trigger()
            else:
                token = self._hardware.pulse_stim(
                    int(firing.trigger_pulse_us), stim_line=firing.stim_line
                )
                if token is None:
                    raise RuntimeError(
                        "Firmware STIM{} pulse was not queued".format(firing.stim_line)
                    )
                timeout = max(3.0, firing.trigger_pulse_us / 1e6 + 2.0)
                self._hardware.wait_pending_command_acked(token, timeout=timeout)
            completed = finished.wait(bench_wait_seconds(profile, firing))
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if not completed:
                # Not ended: on the board route the output is still armed on
                # its trigger terminal, and a later edge there would fire it.
                self._cancel_protocol_laser(prepared)
            elif getattr(prepared, "error", None) is not None:
                # Ended, and not by running: it was told as completed.
                raise prepared.error
        except Exception:
            # Never leave an armed analog output behind on a failed test.
            cancel = getattr(prepared, "cancel", None)
            if cancel is not None:
                cancel()
            raise
        finally:
            self._laser.release_prepared_profile(prepared)

        return StimTestResult(
            profile_id=profile.profile_id,
            channel_id=firing.channel_id,
            trigger_terminal=firing.trigger_terminal,
            trigger_pulse_us=int(firing.trigger_pulse_us),
            arm_to_terminal_ms=elapsed_ms if completed else None,
            stim_line=firing.stim_line,
            detail=(
                "completed"
                if completed
                else "started, but the waveform did not report terminal"
                if software_start
                else "board acknowledged but the waveform did not report terminal"
            ),
            trigger_route=firing.trigger_route.value,
        )

    def _on_stim_camera_trigger(self, camera_index, decision) -> None:
        """Accept only the detector decision owned by the current attempt."""
        received = time.perf_counter()
        if decision.get("trigger_route") == "hardware_stim3":
            # The direct route is recorded where its NI start returns; this
            # message is the only GUI hop the STIM3 route has.
            try:
                self._session_data_recorder.latency_events.record_stim_dispatch(
                    decision, gui_recv_perf=received)
            except Exception:
                logger.exception("STIM3 dispatch latency row was not recorded")
        camera = self._stim_camera
        token = self._recording_session.token()
        operation = self._trial_action_executor.operation
        if (
            camera is None
            or int(camera_index) != camera.camera_index
            or token is None
            or self._recording_session.status is not SessionRecordingStatus.RECORDING
            or operation is None
        ):
            logger.warning("Ignoring unowned stim-camera trigger: %s", decision)
            return
        try:
            operation_id = str(decision["operation_id"])
            generation = int(decision["session_generation"])
            if generation != token.generation:
                raise RuntimeError("stim trigger belongs to a stale session generation")
            if operation.recipe.operation_id != operation_id:
                raise RuntimeError("stim trigger belongs to a stale trial operation")
            if operation.state is not PreparedState.ACTIVE:
                raise RuntimeError(
                    "stim trigger requires active pellet attempt, found "
                    f"{operation.state.value}"
                )
            payload = dict(decision)
            captured = self._session_data_recorder.capture_external_event(
                "stimCameraFirstReach",
                payload,
                perf_time=float(payload["frame_perf_time"]),
                event_index=int(payload["stim_frame_id"]),
                timestamp_method="stim_camera_acquired_frame_perf_time",
            )
            if not captured:
                raise RuntimeError("stim trigger could not enter the session event ledger")
            if (
                operation.recipe.laser_firing.trigger_route
                is LaserTriggerRoute.HARDWARE_STIM3
            ):
                self._trial_action_executor.trigger_stimulus(
                    operation_id,
                    generation,
                    detail=f"stim-camera frame {payload['stim_frame_id']}",
                )
            self._persist_protocol_operation()
        except Exception as error:
            logger.exception("Stim-camera trigger rejected: %s", error)
            try:
                self._trial_action_executor.fail(error)
                self._persist_protocol_operation()
            except Exception:
                logger.exception("Could not fail the rejected stim operation")

    @property
    def stim_latency_budget(self) -> StimLatencyBudget:
        """Rolling Tier 1 stim-loop latency view, aggregated from trigger records."""
        return self._stim_latency_budget

    #: Whether this session's p99 feed has already reported a failure. A feed
    #: that fails does so on every trigger, and one line per trigger would bury
    #: the log; class-level so a bare instance has the default.
    _stim_p99_failure_logged = False

    def _begin_session_telemetry(self, started_perf=None) -> None:
        """Start the session counters and the stim p99 that goes with them over.

        Together because the p99 is read from a budget that has to be cleared at
        the same moments the counters are: any begin() that left the budget
        alone would show an earlier session's triggers in this one's figure.
        """
        self._session_telemetry.begin(started_perf)
        self._session_stim_latency_budget.reset()
        self._stim_p99_failure_logged = False

    def _log_stim_latency_budget(self) -> None:
        """Emit the Tier 1 breakdown once per capture stop, when triggers occurred."""
        try:
            summary = self._stim_latency_budget.summary()
            if summary.accepted == 0 and summary.rejected == 0:
                return
            report = self._stim_latency_budget.format_report()
            if summary.total is not None and not summary.meets_budget:
                logger.warning("Stim loop exceeded its p99 budget\n%s", report)
            else:
                logger.notice("%s", report)
        except Exception:
            logger.exception("Failed to report the stim latency budget")

    def _on_direct_stim_trigger_result(self, result) -> None:
        payload = dict(result)
        # Aggregate before anything that can raise, so a recorder or capture
        # failure does not also lose the latency sample.
        self._stim_latency_budget.observe(payload)
        try:
            self._session_data_recorder.latency_events.record_stim_dispatch(payload)
        except Exception:
            logger.exception("Direct stim dispatch latency row was not recorded")
        # Its own try, so a failure here is not reported as a lost latency row
        # and cannot stop the trigger's event record below.
        try:
            session_budget = self._session_stim_latency_budget
            session_budget.observe(payload)
            total = session_budget.summary().total
            if total is not None and math.isfinite(total.p99):
                self._session_telemetry.record_stim_p99(total.p99 * 1000.0)
        except Exception:
            if not self._stim_p99_failure_logged:
                self._stim_p99_failure_logged = True
                logger.exception("Live stim p99 was not updated")
        perf_time = float(
            payload.get("daqmx_start_entry_perf_time")
            or payload.get("ipc_receive_perf_time")
            or time.perf_counter()
        )
        captured = self._session_data_recorder.capture_external_event(
            "stimCameraDirectNiStart",
            payload,
            perf_time=perf_time,
            event_index=int(payload.get("stim_frame_id", -1)),
            timestamp_method="stim_camera_direct_ni_ipc",
        )
        if not payload.get("accepted"):
            logger.error("Direct stim-to-NI trigger failed: %s", payload.get("error"))
        elif not captured:
            logger.warning("Direct stim-to-NI trigger occurred outside event capture")

    def _on_stim_camera_evidence_status(
        self,
        camera_index,
        path,
        diagnostics,
        error,
        message_generation,
    ) -> None:
        camera = self._stim_camera
        token = self._recording_session.token()
        if (
            camera is None
            or int(camera_index) != camera.camera_index
            or token is None
            or message_generation != token.generation
        ):
            logger.warning(
                "Ignoring stale stim evidence status: camera=%s generation=%s active=%s",
                camera_index, message_generation, token,
            )
            return
        session_dir = Path(self._project_info.get_session_path().location)
        evidence_path = Path(path)
        try:
            relative_path = evidence_path.relative_to(session_dir).as_posix()
        except ValueError:
            relative_path = "streams/stim_camera_evidence.h5"
            error = str(error or f"evidence path escaped session directory: {path}")
        self._session_data_recorder.set_source_result(
            "stim_camera_evidence",
            sample_count=int(diagnostics.get("rows_written", 0)),
            path=relative_path,
            failure=str(error or ""),
            diagnostics=dict(diagnostics),
        )

    @staticmethod
    def _cancel_protocol_laser(handle) -> None:
        cancel = getattr(handle, "cancel", None)
        if cancel is not None:
            cancel()
            # Ended before the trial goes on: the next trial's pulse is armed
            # straight after, and is refused while the board is still held by
            # this one's cleanup. The abort ends it in milliseconds.
            wait_until_cancelled_ends(handle)

    def _pellet_axes_needing_home(self) -> Tuple[str, ...]:
        axes = getattr(self._hardware, "pellet_axes_needing_home", ())
        return axes if isinstance(axes, tuple) else ()

    def _pellet_axes_with_driver_fault(self) -> Tuple[str, ...]:
        axes = getattr(self._hardware, "pellet_axes_with_driver_fault", ())
        return axes if isinstance(axes, tuple) else ()

    def _pellet_motion_readiness(self) -> bool:
        """Whether the board will accept automatic pellet motion: no stop is outstanding and
        no axis needs a home.

        While a stop holds, or a refusal says an axis needs a home, the board or the host
        would refuse automatic motion as well, so automation waits for an acknowledged
        home. It is asked before every automatic load, send, cover, release, retract and
        drift or periodic home; a forced (manual) command is not held.
        """
        if getattr(self._hardware, "pellet_stop_outstanding", False) is True:
            return False
        return not self._pellet_axes_needing_home()

    def _pellet_send_readiness(self) -> bool:
        """Whether an automatic send may go: asked for every send that is not forced.

        While a stop holds, or a refusal says an axis needs a home, the board
        would refuse the send as well, so automation waits for an acknowledged
        home. Asked each time, it cannot outlive the state; a manual (forced)
        send is not held.
        """
        if not self._pellet_motion_readiness():
            return False
        return self._protocol_send_readiness()

    def _protocol_send_readiness(self) -> bool:
        if (
            self._selected_ordered_protocol is None
            or not self._behavior.algorithm.is_in_session
        ):
            return True
        token = self._recording_session.token()
        operation = self._trial_action_executor.operation
        if token is not None and operation is not None:
            try:
                operation.require_generation(token.generation)
            except RuntimeError:
                return False
            if (
                operation.state is PreparedState.PREPARED
                and operation.recipe.logical_trial_id == self._pellet_cycles.planned_trial_id
            ):
                return True
        self.request_pellet_send(force=False, automatic=True)
        return False

    def _training_draw_key(self, trial_id, attempt_id) -> str:
        """Seeds a training plan's random trial actions: one draw per attempt."""
        return f"{self._protocol_session_seed}:{trial_id}:{attempt_id}"

    def _apply_training_send_actions(self) -> None:
        """The attached plan's tone, played right before every SEND.

        Pellet-target offsets are applied only through an ordered protocol's
        compiled trial, whose positioning waits for each axis; a SEND without
        one is left where the operator put the pellet.
        """
        directive = self._protocol_runner.next_trial_directive(
            self._training_draw_key(self._pellet_cycles.planned_trial_id, "send")
        )
        if directive is None:
            return
        if directive.tone is not None:
            # A cue that fails must not stop the SEND it accompanies.
            try:
                token = self._hardware.play_tone(
                    directive.tone.frequency_hz,
                    directive.tone.duration_ms / 1000.0,
                )
            except Exception:
                logger.exception("Training plan tone failed for phase %s", directive.phase_id)
            else:
                if token is None:
                    logger.warning("Training plan tone was not queued for phase %s", directive.phase_id)
        if (
            self._selected_ordered_protocol is None
            and any(directive.target_offset_dcs)
            and not self._training_offset_warned
        ):
            self._training_offset_warned = True
            logger.warning(
                "Training plan %s phase %s moves the pellet target, which needs an "
                "ordered protocol; this SEND uses the current pellet position",
                directive.plan_id, directive.phase_id,
            )

    def _on_training_trial_recorded(self, attempt_label: str) -> None:
        """Hold automatic SENDs for the current phase's between-trials pause."""
        directive = self._protocol_runner.next_trial_directive(
            f"{self._protocol_session_seed}:after:{attempt_label}"
        )

        def release():
            # A timer cancelled too late must not release a newer pause.
            with self._training_pause_lock:
                if self._training_pause_timer is timer:
                    self._clear_training_pause()

        with self._training_pause_lock:
            self._clear_training_pause()
            if directive is None or directive.pause_seconds <= 0.0:
                return
            self._send_block_reasons.set(
                TRAINING_PAUSE_BLOCK_NAME,
                f"training plan pause {directive.pause_seconds:.1f} s",
            )
            timer = threading.Timer(directive.pause_seconds, release)
            timer.daemon = True
            self._training_pause_timer = timer
            timer.start()
        logger.info("Training plan %s phase %s: pausing %.3f s before the next automatic SEND",
                    directive.plan_id, directive.phase_id, directive.pause_seconds)

    def _clear_training_pause(self) -> None:
        with self._training_pause_lock:
            timer, self._training_pause_timer = self._training_pause_timer, None
            if timer is not None:
                timer.cancel()
            self._send_block_reasons.clear(TRAINING_PAUSE_BLOCK_NAME)

    def _guard_protocol_send(self) -> None:
        if (
            self._selected_ordered_protocol is not None
            and self._behavior.algorithm.is_in_session
        ):
            token = self._recording_session.token()
            operation = self._trial_action_executor.operation
            if token is None or operation is None:
                raise RuntimeError("Ordered protocol SEND has not been prepared")
            self._trial_action_executor.require_send_permission(
                operation.recipe.operation_id,
                token.generation,
            )
        # Only once the SEND is allowed: no cue without a pellet.
        self._apply_training_send_actions()

    def _cancel_protocol_operation(
        self,
        token: Optional[SessionGeneration],
        reason: str,
    ) -> None:
        operation = self._trial_action_executor.operation
        if operation is None:
            return
        try:
            self._trial_action_executor.cancel(
                generation=(None if token is None else token.generation),
                reason=reason,
            )
        except RuntimeError:
            logger.info("Ignored stale protocol-operation cancellation: %s", reason)
        self._behavior.system_machine.pellet.cancel_prepared_cover_policy()
        self._persist_protocol_operation()

    def _persist_protocol_operation(self) -> None:
        operation = self._trial_action_executor.operation
        attempt = self._pellet_cycles.active_attempt
        if operation is None or attempt is None or self._project_info is None:
            return
        if not self._trial_action_executor.matches_send_context(attempt.operation_id):
            return
        try:
            self._pellet_cycles.annotate_protocol_operation(
                self._project_info,
                attempt.operation_id,
                self._trial_action_executor.operation_record(),
            )
        except (KeyError, RuntimeError):
            logger.exception("Could not persist prepared protocol-operation evidence")

    @_serialized_session_configuration
    def set_intertrial_analysis_enabled(self, enabled: bool) -> None:
        self._require_session_ready_for_configuration(
            "Changing intertrial analysis"
        )
        control = self._behavior.algorithm.active_config.session_control
        control.intertrial_analysis_enabled = bool(enabled)
        if not enabled:
            control.behavioral_retry_outcomes = tuple(
                outcome
                for outcome in control.behavioral_retry_outcomes
                if outcome == TrialOutcome.PELLET_MISSING.value
            )
            if control.trial_count_basis == TrialCountBasis.SCORED.value:
                control.trial_count_basis = TrialCountBasis.COMPLETED.value
        self._save_configuration_soon()
        self._notify_trial_protocol_state()
        return True

    @_serialized_session_configuration
    def update_session_control_option(self, field: str, value) -> bool:
        """Validate and apply one operator session-policy option while Ready."""
        self._require_session_ready_for_configuration(
            "Changing recording-session configuration"
        )
        control = self._behavior.algorithm.active_config.session_control
        if field not in {item.name for item in dataclasses.fields(control)}:
            raise ValueError(f"Unknown session-control option: {field}")
        candidate = dataclasses.replace(control, **{str(field): value})
        setattr(control, str(field), getattr(candidate, str(field)))
        self._save_configuration_soon()
        self._notify_trial_protocol_state()
        return True

    def retry_pending_intertrial_analysis(self) -> bool:
        request = self._intertrial_resolution_request
        if (
            request is None
            or self._recording_session.status is not SessionRecordingStatus.RECORDING
        ):
            return False
        token = self._recording_session.token()
        if (
            token is None
            or request.generation != token.generation
            or request.session_id != token.session_id
            or not self._intertrial_analysis.submit(request)
        ):
            return False
        self._intertrial_resolution_request = None
        self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations.add(request.operation_id)
        estimate = self._intertrial_analysis.timing_estimate(
            request.window.end_perf - request.window.start_perf
        )
        self._send_block_reasons.set(
            INTERTRIAL_ANALYSIS_BLOCK_NAME,
            "waiting for retried pellet trial analysis; " + estimate.display_text,
        )
        self._notify_trial_protocol_state()
        return True

    def continue_without_pending_intertrial_result(self) -> bool:
        request = self._intertrial_resolution_request
        if (
            request is None
            or self._recording_session.status is not SessionRecordingStatus.RECORDING
        ):
            return False
        ledger = self._trial_ledger
        attempt = next(
            (
                item
                for item in (() if ledger is None else ledger.attempts)
                if item.trial_id == request.trial_id
                and item.attempt_id == request.attempt_id
                and item.operation_id == request.operation_id
            ),
            None,
        )
        if attempt is None or attempt.outcome is not TrialOutcome.PENDING_ANALYSIS:
            return False
        tone_references, laser_references = (
            self._session_data_recorder.trial_stream_references(
                request.window.start_perf,
                request.window.end_perf,
            )
        )
        self._pellet_cycles.finalize_intertrial_unavailable(
            self._project_info,
            attempt,
            perf_time=request.window.end_perf,
            wall_time=attempt.capture_end_wall_time or time.time(),
            reason=(
                "operator continued without an analysis result; behavioral retry "
                "decision was skipped"
            ),
            pellet_presence=request.pellet_state.presence.value,
            pellet_misplacement=request.pellet_state.misplacement.value,
            window=request.window,
            tone_references=tone_references,
            laser_references=laser_references,
        )
        self._intertrial_resolution_request = None
        self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations.discard(request.operation_id)
        self._refresh_intertrial_send_block()
        self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)
        self._notify_trial_protocol_state()
        self._evaluate_automatic_stop_policy(
            protocol_complete=self._protocol_runner.protocol_complete,
        )
        return True

    def _hold_intertrial_resolution(
        self,
        request: IntertrialAnalysisRequest,
        reason: str,
    ) -> None:
        self._intertrial_resolution_request = request
        self._intertrial_resolution_reason = str(reason)
        self._send_block_reasons.set(
            INTERTRIAL_ANALYSIS_BLOCK_NAME,
            "pellet trial analysis needs operator action",
        )
        logger.error("%s", reason)
        self._notify_trial_protocol_state()

    def _publish_pellet_send_block_reason(self, rendered: str) -> None:
        """Publish the combined holds to the single string BehaviorAlgorithm reads."""
        self._behavior.algorithm.pellet_send_block_reason = rendered

    def _on_intertrial_timing_evaluated(self, evaluation) -> None:
        """Record how the inter-trial interval actually came out.

        Lateness is evidence, not a correction: the policy releases a late
        trial immediately rather than padding it further.
        """
        if evaluation.lateness_seconds:
            logger.notice(
                "inter-trial target missed by %.3f s", evaluation.lateness_seconds,
            )
        self._notify_trial_protocol_state()

    def _refresh_intertrial_send_block(self) -> None:
        if self._intertrial_resolution_request is not None:
            self._send_block_reasons.set(
                INTERTRIAL_ANALYSIS_BLOCK_NAME,
                "pellet trial analysis needs operator action",
            )
        elif self._intertrial_waiting_operations:
            self._send_block_reasons.set(
                INTERTRIAL_ANALYSIS_BLOCK_NAME,
                "waiting for pellet trial analysis",
            )
        else:
            self._send_block_reasons.clear(INTERTRIAL_ANALYSIS_BLOCK_NAME)

    def _on_intertrial_callback_failed(
        self,
        request: IntertrialAnalysisRequest,
        error: Exception,
    ) -> None:
        """Turn an asynchronous callback failure into an explicit resolution."""
        token = self._recording_session.token()
        if (
            token is None
            or token.generation != request.generation
            or token.session_id != request.session_id
        ):
            return
        self._intertrial_waiting_operations.discard(request.operation_id)
        ledger = self._trial_ledger
        attempt = next((
            item
            for item in (() if ledger is None else ledger.attempts)
            if item.operation_id == request.operation_id
        ), None)
        if attempt is not None and attempt.outcome is TrialOutcome.PENDING_ANALYSIS:
            self._hold_intertrial_resolution(
                request,
                f"Applying analysis for {request.attempt_label} failed: {error}",
            )
        else:
            # The authoritative result was already committed and only a
            # downstream optional action failed. Do not deadlock the next SEND.
            self._recording_session.add_data_error(
                f"post-analysis action failed for {request.attempt_label}: {error}"
            )
            self._refresh_intertrial_send_block()
            self._notify_trial_protocol_state()

    def _notify_trial_protocol_state(self) -> None:
        # First, so that what follows the state reads the check of it. A
        # trial's progress changes nothing the check reads, and reruns nothing.
        self._refresh_protocol_readiness()
        self.property_changed(
            self.Props.TRIAL_PROTOCOL_STATE,
            self.trial_protocol_state,
            None,
        )

    @property
    def rpc_service(self) -> Optional[RpcService]:
        return self._rpc_service

    @rpc_service.setter
    def rpc_service(self, value: Optional[RpcService]):
        prev, self._rpc_service = self._rpc_service, value
        if value == prev:
            return
        logger.info("Updating rpc service to %s", value)
        if prev is not None:
            prev.command_request_delegate = None
        if value is not None:
            value.command_request_delegate = self._handle_rpc_service_command

    @property
    def training_plans(self) -> List[PlanInfo]:
        return self._training_plans

    @training_plans.setter
    def training_plans(self, value: List[PlanInfo]):
        self._training_plans = value
        self._training_plan_by_plan_id = {
            plan.plan_id: plan
            for idx, plan in enumerate(self._training_plans)
        }
        self._detach_training_plan()  # always
        animal = self._selected_animal
        if animal is not None:
            plan_id = animal.training.current_protocol
            if plan_id is not None:
                logger.info("reattaching %s to animal", plan_id)
                self.training_plan = self.get_training_plan_by_id(animal.training.current_protocol)
        self.property_changed(self.Props.TRAINING_PLANS, value, None)

    @property
    def check_diamond_coord_enabled(self):
        return self._coordinates.enabled

    @check_diamond_coord_enabled.setter
    def check_diamond_coord_enabled(self, value):
        self._coordinates.enabled = bool(value)

    def get_training_plan_by_id(self, plan_id: Optional[str]) -> Optional[TrainingPlan]:
        if plan_id is None:
            return None
        return self._plan_repo.get_plan(plan_id)

    def _attach_training_plan(self, plan: TrainingPlan, *, force_update: bool = False) -> Optional[bool]:
        """Returns False if attach not done"""
        algo = self._behavior.algorithm
        animal = self._selected_animal
        if animal is None:
            # if animal not created yet
            return
        assert isinstance(animal, AnimalSubject)
        attached = self._attached_plan
        if attached is not None:
            if attached.plan_id == plan.plan_id and animal == self._attached_animal:
                logger.verbose("Plan %s already attached", plan.plan_id)
                return
            self._detach_training_plan()
        prog = animal.training.get_plan_progress(plan.plan_id)
        # if prog is None:
        #     logger.debug("plan first use, using plan.serialize_progress")
        #     prog = plan.serialize_progress()
        # do we ?
        if prog is not None:
            logger.debug("%s: deserializing plan progress: %s", animal, prog)
            load_result = plan.deserialize_progress(prog, force_update=force_update)
            self.training_plan_deserialized(plan, load_result, force_update=force_update)
            if load_result != LoadProgressResult.OK:
                return False

        session_control = algo.active_config.session_control
        is_auto = session_control.automatic_protocol_advance_enabled
        logger.success("Animal %s: attaching auto=%s to plan %s (%s) ..",
                       animal.name, is_auto, plan.plan_id, hex(id(plan)))
        plan.is_automatic = is_auto
        pellet_dev = self._hardware
        self._protocol_runner.automatic_advance = is_auto
        self._protocol_runner.attach(plan, algo, pellet_dev)
        self._attached_plan = plan
        self._attached_animal = animal
        plan.property_changed += self._on_training_plan_property_changed  # first, to be sure get everything
        plan.progress_updated += self._on_training_plan_progress_updated
        self._attach_training_phase(plan.current_phase)
        plan.resume()

    def _attach_training_phase(self, phase: Optional[TrainingPhase]):
        self._detach_training_phase()  # always
        self._attached_phase = phase
        if phase is not None:
            phase.property_changed += self._on_training_phase_property_changed
            self._event_manager.post_event_content(
                ApiEventKind.trainingPhaseEnter, {'training_phase_id': phase.phase_id})

    def _detach_training_plan(self):
        plan = self._attached_plan
        if plan is None:
            return
        self._clear_training_pause()
        self._detach_training_phase()
        plan.property_changed -= self._on_training_plan_property_changed
        plan.progress_updated -= self._on_training_plan_progress_updated
        animal = self._attached_animal
        assert isinstance(animal, AnimalSubject)
        logger.notice("%s: detaching from plan %s (%s)", animal.name, plan.plan_id, hex(id(plan)))
        if self._protocol_runner.plan is plan:
            self._protocol_runner.detach()
        else:
            plan.detach()
        self._attached_plan = None
        self._attached_animal = None
        prog = plan.serialize_progress()
        animal.training.set_plan_progress(plan.plan_id, prog)
        self._save_animal_metadata(animal, sender="detach_plan")

    def _detach_training_phase(self):
        phase = self._attached_phase
        if phase is not None:
            phase.property_changed -= self._on_training_phase_property_changed
            self._attached_phase = None
            self._event_manager.post_event_content(
                ApiEventKind.trainingPhaseExit, {'training_phase_id': phase.phase_id})

    #

    def add_animal(self, name: str, select: bool = False) -> Optional[AnimalSubject]:
        if not name:
            if select:
                self.selected_animal = None
            return None

        matching_animals = [x for x in self._animals if x.name == name]

        if len(matching_animals) == 0:
            logger.info("Adding new animal name=%s", name)
            animal = AnimalSubject(name=name)
            self._save_animal_metadata(animal, sender="add_animal")
            self._event_manager.post_event_content(
                ApiEventKind.animalCreated, animal.to_api_status(),
            )

            # Ensure property change events for listeners
            animals = self._animals
            animals.append(animal)
            self._animals = None
            self.animals = animals
        else:
            animal = matching_animals[0]

        if select:
            self.selected_animal = animal
        return animal

    def make_project_info(self) -> ProjectInfo:
        camera_names = tuple(
            camera.name
            for camera in self._reach_cameras
            if camera.is_enabled and camera.is_recording_enabled
        )
        return ProjectInfo(
            root=self._output_location,
            device_id=self._preferences.serial_number,
            ensure_exists=True,
            camera_names=camera_names,
            mp_manager=self._mp_manager,  # required,
            # so to have shared values that can be put to multiprocess queue.
            # The active ProjectInfo must effectively be shared across all processes/threads.
            # and/but some of the sub-processes are started early (and kept alive after),
            # so using mp manager allows to put this ProjectInfo instance, along the shared values created via this
            # manager, to any of these already alive sub-processes, via a multiprocess.Queue().put() call/transfer.
        )

    # keep previous name temporarily:
    def on_capture_start(self, *args, **kwargs):
        warnings.warn(f"{self.__class__.__name__}.on_capture_start is renamed to capture_start. please update",
                      PendingDeprecationWarning, stacklevel=2)
        return self.capture_start(**kwargs)

    def on_capture_stop(self, *args, **kwargs):
        warnings.warn(f"{self.__class__.__name__}.on_capture_stop is renamed to capture_stop. please update",
                      PendingDeprecationWarning, stacklevel=2)
        return self.capture_stop(**kwargs)

    def _prepare_camera_domain(
        self,
        camera: VideoCaptureModel,
        inference_queue,
        inference_index: Optional[int],
    ) -> bool:
        subsystem_id = SubsystemId.camera(camera.name)
        generation = self._begin_subsystem_start(
            subsystem_id,
            reason="starting camera process",
        )
        started = time.perf_counter()
        try:
            did_start = camera.on_prepare_capture(
                inference_queue,
                inference_index=inference_index,
            )
            if not did_start:
                raise RuntimeError(camera.last_error or "camera process did not start")
            if (
                not camera.wait_for_capture_status(
                    (CaptureProcessStatus.RUNNING, CaptureProcessStatus.FAILED),
                    timeout=5,
                )
                or camera.video_status != CaptureProcessStatus.RUNNING
            ):
                raise RuntimeError(camera.last_error or "camera process did not become ready")
        except Exception as exc:
            try:
                camera.on_capture_stop()
            except Exception:
                logger.exception("Failed to clean up camera %s", camera.name)
            self._set_subsystem_status(
                subsystem_id,
                SubsystemState.FAILED,
                error=str(exc) or exc.__class__.__name__,
                generation=generation,
            )
            logger.exception("Camera %s initialization failed", camera.name)
            return False
        log_hardware_initialization(
            logger,
            "READY | camera process | name=%s status=%s elapsed=%.3fs",
            camera.name,
            camera.video_status.name,
            time.perf_counter() - started,
        )
        return True

    def _enable_camera_capture_domain(
        self,
        camera: VideoCaptureModel,
        generation: int,
        *,
        wait_for_first_frame: bool = True,
    ) -> bool:
        subsystem_id = SubsystemId.camera(camera.name)
        try:
            camera.on_capture_start()
            if not wait_for_first_frame:
                return True
        except Exception as exc:
            try:
                camera.on_capture_stop()
            except Exception:
                logger.exception("Failed to stop camera %s after capture failure", camera.name)
            self._set_subsystem_status(
                subsystem_id,
                SubsystemState.FAILED,
                error=str(exc) or exc.__class__.__name__,
                generation=generation,
            )
            logger.exception("Camera %s capture failed", camera.name)
            return False
        return self._wait_camera_first_frame_domain(camera, generation)

    def _wait_camera_first_frame_domain(
        self,
        camera: VideoCaptureModel,
        generation: int,
    ) -> bool:
        subsystem_id = SubsystemId.camera(camera.name)
        try:
            if not camera.wait_for_first_frame(timeout=5):
                raise RuntimeError(camera.last_error or "camera delivered no frame")
        except Exception as exc:
            try:
                camera.on_capture_stop()
            except Exception:
                logger.exception("Failed to stop camera %s after capture failure", camera.name)
            self._set_subsystem_status(
                subsystem_id,
                SubsystemState.FAILED,
                error=str(exc) or exc.__class__.__name__,
                generation=generation,
            )
            logger.exception("Camera %s first-frame validation failed", camera.name)
            return False
        self._set_subsystem_status(
            subsystem_id,
            SubsystemState.READY,
            reason=f"first frame {camera.last_captured_frame_index}",
            generation=generation,
        )
        return True

    def _start_reach_camera_domains(
        self,
        inference_camera_indices,
    ) -> bool:
        all_cameras = self._ordered_reach_cameras(enabled_only=True)
        independent_stim = next((
            camera for camera in all_cameras
            if self._is_independent_stim_camera(camera)
        ), None)
        cameras = tuple(
            camera for camera in all_cameras if camera is not independent_stim
        )
        if independent_stim is not None:
            stim_status = self._acquisition.subsystems.get(
                SubsystemId.camera(independent_stim.name)
            )
            if stim_status is None or not stim_status.is_ready:
                stim_index = inference_camera_indices.get(independent_stim)
                if self._prepare_camera_domain(
                    independent_stim,
                    self._inference_queue if stim_index is not None else None,
                    stim_index,
                ):
                    stim_generation = self._acquisition.subsystems.get(
                        SubsystemId.camera(independent_stim.name)
                    ).generation
                    self._enable_camera_capture_domain(
                        independent_stim,
                        stim_generation,
                        wait_for_first_frame=True,
                    )
        if not cameras:
            self._set_subsystem_status(
                SubsystemId.REACH_SYNCHRONIZATION,
                SubsystemState.DISABLED,
                reason="no enabled synchronized behavioral cameras",
            )
            return False
        configured_primaries = tuple(
            camera for camera in cameras if camera.is_primary
        )
        topology_error = (
            None
            if len(cameras) == 1 or len(configured_primaries) == 1
            else (
                "multiple enabled reach cameras require exactly one primary; "
                f"found {len(configured_primaries)}"
            )
        )
        primary = cameras[0]
        prepared = {}
        generation = self._begin_subsystem_start(
            SubsystemId.REACH_SYNCHRONIZATION,
            reason="validating reach camera topology",
        )
        primary_index = inference_camera_indices.get(primary)
        primary_ready = self._prepare_camera_domain(
            primary,
            self._inference_queue if primary_index is not None else None,
            primary_index,
        )
        if not primary_ready:
            for secondary in cameras[1:]:
                self._set_subsystem_status(
                    SubsystemId.camera(secondary.name),
                    SubsystemState.BLOCKED,
                    reason="primary trigger unavailable",
                )
            self._set_subsystem_status(
                SubsystemId.REACH_SYNCHRONIZATION,
                SubsystemState.FAILED,
                error=f"primary camera {primary.name} unavailable",
                generation=generation,
            )
            return False
        prepared[primary] = self._acquisition.subsystems.get(
            SubsystemId.camera(primary.name)
        ).generation

        for secondary in cameras[1:]:
            time.sleep(0.5)
            inference_index = inference_camera_indices.get(secondary)
            if self._prepare_camera_domain(
                secondary,
                self._inference_queue if inference_index is not None else None,
                inference_index,
            ):
                prepared[secondary] = self._acquisition.subsystems.get(
                    SubsystemId.camera(secondary.name)
                ).generation

        # Triggered secondaries must be armed before the primary emits edges.
        for secondary in cameras[1:]:
            if secondary in prepared and not self._enable_camera_capture_domain(
                    secondary,
                    prepared[secondary],
                    wait_for_first_frame=False,
            ):
                prepared.pop(secondary)
        primary_capture_started = self._enable_camera_capture_domain(
            primary,
            prepared[primary],
            wait_for_first_frame=False,
        )
        primary_capture_ready = (
            primary_capture_started
            and self._wait_camera_first_frame_domain(primary, prepared[primary])
        )
        for secondary in cameras[1:]:
            if secondary in prepared:
                self._wait_camera_first_frame_domain(
                    secondary,
                    prepared[secondary],
                )
        all_ready = topology_error is None and primary_capture_ready and all(
            (
                status := self._acquisition.subsystems.get(
                    SubsystemId.camera(camera.name)
                )
            ) is not None
            and status.is_ready
            for camera in cameras
        )
        self._set_subsystem_status(
            SubsystemId.REACH_SYNCHRONIZATION,
            SubsystemState.READY if all_ready else SubsystemState.FAILED,
            reason=(
                "standalone camera ready"
                if all_ready and len(cameras) == 1
                else "all enabled reach cameras synchronized"
                if all_ready
                else topology_error or "one or more enabled reach cameras unavailable"
            ),
            error="" if all_ready else topology_error or "reach synchronization incomplete",
            generation=generation,
        )
        return all_ready

    def _start_can_domain(self, *, wait_connected: bool) -> bool:
        hard = self._hardware
        if not hard.requires_connection:
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.DISABLED,
                reason="CAN/pellet controller disabled",
            )
            return False
        generation = self._begin_subsystem_start(
            SubsystemId.CAN_PELLET,
            reason="connecting CAN/pellet controller",
        )
        started = time.perf_counter()
        # Connected in Idle, the board may still run a manual command the operator sent
        # there; it stays under its own ack deadline. Only a connect made here has
        # commands of its own to wait for.
        was_connected = hard.connected
        try:
            self._ensure_pellet_controller_connected()
            if was_connected:
                # Kept connected since Idle: apply motor_config.yaml / move_config.yaml
                # edited meanwhile before any automation, as a connect would.
                hard.reload_motion_configuration()
            if wait_connected:
                deadline = time.perf_counter() + 3.0
                for token in (() if was_connected else tuple(hard.pending_tokens)):
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise TimeoutError("timed out waiting for pending CAN command")
                    hard.wait_pending_command_acked(token, timeout=remaining)
                while not hard.connected:
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("timed out waiting for CAN hardware connection")
                    time.sleep(0.05)
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
            logger.exception("CAN/pellet initialization failed")
            try:
                hard.safety_shutdown(
                    f"CAN/pellet initialization failure: {error}",
                    wait=True,
                )
            except Exception:
                logger.exception("CAN safety shutdown failed")
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.FAILED,
                error=error,
                generation=generation,
            )
            return False
        self._set_subsystem_status(
            SubsystemId.CAN_PELLET,
            SubsystemState.READY,
            reason="CAN/pellet controller connected",
            generation=generation,
        )
        log_hardware_initialization(
            logger,
            "READY | CAN/pellet controller | connected=%s elapsed=%.3fs",
            hard.connected,
            time.perf_counter() - started,
        )
        return True

    def _nidaq_stream_idle(self) -> bool:
        """Whether the stream is the application's rather than System Mode's."""
        acquisition = self._acquisition
        return not (
            acquisition.started or acquisition.starting or acquisition.stopping
        )

    def _nidaq_stream_may_start(self) -> bool:
        """Whether the input stream may start by itself now.

        Only while idle with a whole configuration loaded. While System Mode
        starts, runs or stops, _start_nidaq_domain owns the stream, and a
        failure there is retried from the Hardware panel, not from here.
        """
        return (
            self._nidaq_stream_idle()
            and not self._closing_event.is_set()
            and self._loaded_configuration is not None
            and not self._configuration_load_incomplete
            # A refused plan: there is nothing valid to start until Edit DAQ
            # Ports saves one.
            and not self._nidaq_plan_error
            # Nor while a laser close given up on is still inside the driver:
            # a controller still closing can hold inputs on the stream's
            # lines, as a ramp's does. The ramp let go of its hold on the
            # stream as it ended, and the stream restarted over that close
            # (final re-review, d000df96). The close's late finish asks for
            # the stream again.
            and not self._given_up_close_refusal()
        )

    def _show_nidaq_stream_held_for_laser_close(self) -> None:
        """Say why the idle input stream stays stopped: a close given up on.

        _nidaq_stream_may_start refuses while one is listed, and the stream
        read only "stopped". Taken back once none is, for a stream that has
        not started since. Not for a stream disabled, which is never held
        back; not in System Mode, whose stream state is the acquisition's to
        tell; nor over a refused plan's, which is held.
        """
        monitor = self._nidaq_signal_monitor
        if not (monitor.hardware_enabled and monitor.configuration.is_enabled
                and self._nidaq_stream_idle() and not self._nidaq_plan_error):
            return
        monitor.show_held_back(self._given_up_close_refusal())

    def _on_nidaq_stream_released(self) -> None:
        """The last hold on the stream is let go: say what still holds it back."""
        if not self._hold_nidaq_plan_blocked():
            self._show_nidaq_stream_held_for_laser_close()

    @property
    def nidaq_plan_error(self) -> str:
        """Why the loaded NI-DAQ plan was refused, or an empty string."""
        return self._nidaq_plan_error

    @property
    def nidaq_plan_remedy(self) -> str:
        """What to do about a refused plan, as the refusal's log line says it.

        "fix it in Edit → Edit DAQ Ports" by default. Headless has no such
        dialog and names the configuration file instead; each refusal names
        its own field.
        """
        return self._nidaq_plan_remedy

    @nidaq_plan_remedy.setter
    def nidaq_plan_remedy(self, value: str) -> None:
        self._nidaq_plan_remedy = str(value)

    def _nidaq_plan_blocked_reason(self) -> str:
        # The remedy first: the status bar cuts an error at 320 characters,
        # which two or three refusals run past.
        return (
            f"NI-DAQ plan refused; {self._nidaq_plan_remedy}: "
            f"{self._nidaq_plan_error}"
        )

    def _hold_nidaq_plan_blocked(
        self, *, required_for_recording: Optional[bool] = None,
    ) -> bool:
        """Hold the NI-DAQ stream BLOCKED on a refused plan, and say why.

        The one writer of the stream's state while a plan is refused. The
        stream then has no channels, which every other writer reads as
        "disabled", and the reason an operator can act on was lost: after a
        Run and Stop, and in the monitor's own status message, which the
        laser tabs and Analysis show. Returns whether a refusal is held.
        """
        monitor = self._nidaq_signal_monitor
        if not (self._nidaq_plan_error and monitor.hardware_enabled):
            return False
        reason = self._nidaq_plan_blocked_reason()
        monitor.show_blocked(reason)
        self._set_subsystem_status(
            SubsystemId.NIDAQ_STREAM,
            SubsystemState.BLOCKED,
            reason=reason,
            required_for_recording=required_for_recording,
        )
        return True

    def _request_nidaq_stream(self, reason: str) -> None:
        """Start the shared NI-DAQ input stream if it should be running.

        It runs whenever NI-DAQ is enabled and has something to acquire, in
        Idle as well as in System Mode, so no view has a Start button for it.
        Returns at once; the start happens on the rule's own thread.
        """
        logger.debug("NI-DAQ input stream requested: %s", reason)
        monitor = self._nidaq_signal_monitor
        if monitor.is_running and self._nidaq_stream_may_start():
            # _configure_subsystem_intent marks the domain "not started"
            # whatever the stream is doing; a stream that kept running
            # through a settings change is still ready.
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.READY,
                reason="NI-DAQ tasks running",
            )
        self._show_nidaq_stream_held_for_laser_close()
        self._nidaq_stream_autostart.request()

    def pause_nidaq_stream(self, holder, reason: str) -> None:
        """Stop the input stream until `holder` resumes it.

        For whatever needs the NI-DAQ lines to itself, such as the DAQ
        Monitor, which opens its own tasks on them. `reason` completes
        "NI-DAQ signal stream paused: ..." where the stream state is shown.

        Refused unless idle with the recording session ready. In System Mode
        the stream is the acquisition's: stopping it for the monitor marked
        it stopped rather than failed, so a recording carried on without its
        NI data, and nothing restarted it when the monitor closed. Each
        refusal names its own reason; an operator already in Idle was told
        to set System Mode to Idle while a recording session finished.
        """
        if not self._nidaq_stream_idle():
            raise RuntimeError(
                "the NI-DAQ input stream belongs to System Mode while it runs; "
                "set System Mode to Idle first"
            )
        recording_status = self._recording_session.status
        if recording_status is not SessionRecordingStatus.READY:
            raise RuntimeError(
                f"the recording session is still {recording_status.value}; "
                "try again once it is ready"
            )
        self._hold_nidaq_stream_unless_calibrating(
            holder,
            reason,
            "a laser calibration ramp holds the NI-DAQ lines; wait for it to finish",
        )

    def resume_nidaq_stream(self, holder) -> None:
        self._nidaq_stream_autostart.resume(holder)

    def _hold_nidaq_stream_unless_calibrating(self, holder, reason: str, refusal: str) -> None:
        """Take the stream for `holder`, or refuse with `refusal` while a ramp holds it.

        The DAQ Monitor, a configuration load and a DAQ ports save all come
        through here: each opens tasks on the ramp's lines or closes the
        controller under it. Checked again once the hold is taken, because a
        ramp sets its flag and then checks for other holders, so of two that
        start together at least one sees the other and backs out.
        """
        if self._laser_calibration_active:
            raise RuntimeError(refusal)
        self._nidaq_stream_autostart.pause(holder, reason)
        if self._laser_calibration_active:
            self._nidaq_stream_autostart.resume(holder)
            raise RuntimeError(refusal)

    def laser_calibration_refusal(self) -> str:
        """Why a laser calibration ramp cannot start now, or an empty string.

        Idle only (Ben, 2026-09-25). In System Mode the stream is the
        acquisition's, and the laser controller System Mode opens is fed by
        it, which makes the controller refuse a ramp. In Idle the ramp takes
        the stream through the same hold as the DAQ Monitor and opens a
        controller of its own; see run_laser_calibration_ramp.
        """
        if self._laser_calibration_active:
            return "a laser calibration ramp is already running"
        return self._laser_calibration_conditions_refusal()

    @property
    def laser_calibration_active(self) -> bool:
        return self._laser_calibration_active

    def _announce_laser_calibration(self, active: bool) -> None:
        # For the menus, which disable what a ramp would refuse. Not under
        # _laser_calibration_lock: a handler on this thread runs at once.
        self.property_changed(self.Props.LASER_CALIBRATION_ACTIVE, active, not active)

    def _laser_calibration_conditions_refusal(self) -> str:
        if self._closing_event.is_set():
            # Not while closing: nothing would wait for it, and the process
            # could end with the laser driven.
            return "reachAQ is closing"
        close_refusal = self.laser_controller_close_refusal()
        if close_refusal:
            return close_refusal
        recording_status = self._recording_session.status
        if recording_status is not SessionRecordingStatus.READY:
            return (
                f"a session is {recording_status.value}; calibrate in Idle "
                "once it has finished"
            )
        acquisition = self._acquisition
        if acquisition.starting:
            return "System Mode is starting; the ramp runs only in Idle"
        if acquisition.stopping:
            return "System Mode is stopping; wait for Idle"
        if acquisition.started or self._status is not AppModelStatus.IDLE:
            return "System Mode is running; set it to Idle to calibrate"
        if self._loaded_configuration is None or self._configuration_load_incomplete:
            return "the system configuration has not finished loading"
        laser = self._laser.configuration
        if laser.backend == "disabled":
            return "the laser is disabled in the system configuration"
        if laser.backend == "nidaq":
            # The NI-DAQ controller's own conditions for a ramp: it clocks the
            # diode input from the command's sample clock.
            missing = [
                name
                for name, present in (
                    ("hardwareTimed: true", laser.hardware_timed),
                    ("sampleRateHz", laser.sample_rate_hz is not None),
                )
                if not present
            ]
            if missing:
                return (
                    "the laser configuration needs " + " and ".join(missing)
                    + " for a calibration ramp"
                )
        holders = self._nidaq_stream_autostart.pause_reasons
        if holders:
            return f"the NI-DAQ lines are in use: {holders[-1]}"
        return ""

    def run_laser_calibration_ramp(self, ramp: LaserCalibrationRamp):
        """Run one calibration ramp in Idle, on a laser controller of its own.

        The ramp reads the diode on its own finite task, so the shared input
        stream is held stopped for it, through the same holder mechanism as
        the DAQ Monitor, and the auto-start cannot restart it mid-ramp. It
        stopped the stream directly before, which nothing prevented from
        being started again over its tasks. The controller is opened without
        the stream feeding it and is never given to the laser model; both
        are handed back in finally, whatever the ramp does.
        """
        with self._laser_calibration_lock:
            if self._laser_calibration_active:
                raise RuntimeError(
                    "Laser calibration is unavailable: a laser calibration ramp "
                    "is already running")
            # on_close waits on this, for as long as the ramp may take.
            self._laser_calibration_done.clear()
            self._laser_calibration_close_wait_s = self._laser_calibration_wait_seconds(ramp)
            self._laser_calibration_active = True
            self._laser_calibration_ramp = ramp
            self._laser_calibration_opened = False
            self._laser_calibration_commanded = False
        try:
            self._announce_laser_calibration(True)
            # After the flag is set: Run and every other holder set theirs
            # first and check this one after, and so does closing.
            refusal = self._laser_calibration_conditions_refusal()
            if refusal:
                raise RuntimeError(f"Laser calibration is unavailable: {refusal}")
            configuration = self._laser.configuration
            try:
                # Inside the try that lets go: the hold is registered before
                # the stream is stopped, and a stop that raised left it held.
                self._nidaq_stream_autostart.pause(
                    _LASER_CALIBRATION, _LASER_CALIBRATION_REASON)
                try:
                    controller = self._laser.open_controller(
                        self._runtime_laser_configuration(configuration),
                        timing_plan=(
                            self._nidaq_signal_monitor.timing_plan
                            if configuration.hardware_timed
                            else None
                        ),
                        analog_terminal_config=self._laser_analog_terminal_config(),
                    )
                except Exception as error:
                    # Its partial close may go on past the ramp's end, which
                    # clears the ramp's own refusal.
                    self._watch_failed_open_close(error, "The ramp stops")
                    raise
                with self._laser_calibration_lock:
                    self._laser_calibration_controller = controller
                    self._laser_calibration_opened = True
                ramp_error = None
                try:
                    if self._closing_event.is_set():
                        # Closing began while the controller opened; the
                        # close path may already have stopped waiting.
                        raise RuntimeError("Laser calibration is unavailable: reachAQ is closing")
                    # Set before the ramp is given the controller, so that
                    # closing never says a ramp that may have driven the
                    # output has not.
                    with self._laser_calibration_lock:
                        self._laser_calibration_commanded = True
                    return self._laser.run_calibration_ramp(ramp, controller=controller)
                except BaseException as error:
                    ramp_error = error
                    raise
                finally:
                    # close() drives the command to its minimum and closes the
                    # shutters. Unless the close path already closed it.
                    self._close_laser_calibration_controller_within_bound(
                        ramp, keep_error=ramp_error is not None)
            finally:
                self._nidaq_stream_autostart.resume(_LASER_CALIBRATION)
        finally:
            with self._laser_calibration_lock:
                self._laser_calibration_active = False
                self._laser_calibration_ramp = None
                self._laser_calibration_done.set()
            self._announce_laser_calibration(False)

    @staticmethod
    def _laser_calibration_timeout_seconds(ramp: LaserCalibrationRamp, configuration) -> float:
        """How long the controller lets the ramp's own waits take."""
        if ramp.timeout_seconds is not None:
            return float(ramp.timeout_seconds)
        rate = configuration.sample_rate_hz or 1.0
        return ramp.steps * ramp.samples_per_step / rate + 5.0

    def _laser_calibration_wait_seconds(self, ramp: LaserCalibrationRamp) -> float:
        return (
            self._laser_calibration_timeout_seconds(ramp, self._laser.configuration)
            + _LASER_CALIBRATION_CLOSE_MARGIN_S
        )

    def _close_laser_calibration_controller_within_bound(
        self, ramp: LaserCalibrationRamp, *, keep_error: bool,
    ) -> None:
        """The ramp's own close of its controller, bounded as every laser close is.

        Unbounded, a driver hung in it held the ramp's thread in its finally:
        the calibration stayed active, the panel stuck, and nothing was said
        until reachAQ closed. Past the bound it is watched as a close given
        up on, so laser work is refused by name until it ends, LASER says so
        meanwhile, and the ramp ends without it. The input stream stays
        stopped meanwhile too (_nidaq_stream_may_start). A close that raised
        is raised here, as before.
        """
        closing = _BoundedClose(
            lambda: self._close_laser_calibration_controller(keep_error=keep_error),
            "laser calibration controller")
        finished = closing.run(_LASER_CONTROLLER_CLOSE_S)
        if not finished and self._watch_given_up_laser_close(
                closing.done.wait, "laser calibration controller",
                ended="The laser calibration controller finished closing",
                late=("the laser calibration controller finished closing, late, "
                      "after a driver hang"),
                refusal=_LASER_CALIBRATION_CLOSE_PENDING_REFUSAL):
            logger.critical(
                "The calibration controller for laser %s did not close within "
                "%.1f s. %s The ramp ends without it.",
                int(ramp.channel_id), _LASER_CONTROLLER_CLOSE_S,
                self._laser_calibration_output_note(ramp))
            # As a failed open's close still in the driver writes it
            # (_watch_failed_open_close): the refusal showed only once laser
            # work was tried. The close's late finish sets it back.
            self._set_laser_status_after_close(
                lambda refusal: (SubsystemState.FAILED, dict(error=refusal)) if refusal else None)
            return
        if closing.error is not None:
            raise closing.error

    def _laser_calibration_output_note(self, ramp: Optional[LaserCalibrationRamp]) -> str:
        """What a ramp's output may hold, as far as the application knows.

        A ramp that never opened its controller, or never started on it,
        wrote no command. One that did may hold up to its highest command,
        whichever end that is: stopped part-way, its output holds a level
        between the two, and a falling ramp's stop, named alone, said 0 V.
        """
        with self._laser_calibration_lock:
            opened = self._laser_calibration_opened
            commanded = self._laser_calibration_commanded
        if commanded:
            return (
                "Its analog output may still hold up to %g V, the ramp's highest "
                "command (a %g V to %g V ramp), and its shutter may be open: "
                "make the laser safe by hand." % (
                    float("nan") if ramp is None else max(ramp.start_volts, ramp.stop_volts),
                    float("nan") if ramp is None else ramp.start_volts,
                    float("nan") if ramp is None else ramp.stop_volts,
                ))
        if opened:
            return "The ramp had not started, so it wrote no command."
        return ("The ramp never wrote a command, so it has not driven the "
                "laser's output.")

    def _close_laser_calibration_controller(self, *, keep_error: bool) -> bool:
        """Close the ramp's controller once, whichever thread gets here first.

        Returns whether this call had a controller to close; False when the
        other thread took it first.
        """
        with self._laser_calibration_lock:
            controller, self._laser_calibration_controller = (
                self._laser_calibration_controller, None)
        if controller is None:
            return False
        try:
            controller.close()
        except Exception:
            if not keep_error:
                raise
            # The ramp's own error is the one to report.
            logger.exception("Laser calibration controller did not close cleanly")
        return True

    def _finish_laser_calibration_for_close(self) -> None:
        """Wait for a ramp in progress; past its own timeout, close its controller.

        The ramp's controller is never the laser model's, so the laser close
        below never reached it, and nothing waited for the ramp: the process
        could end before its finally, with the 6713 holding its last sample
        and the shutter line high. The controller's close aborts the ramp's
        tasks first, which is safe while the ramp thread is inside DAQmx
        (NidaqLaserController._abort_calibration_ramp).
        """
        wait_seconds = self._laser_calibration_close_wait_s
        if self._laser_calibration_done.wait(wait_seconds):
            return
        with self._laser_calibration_lock:
            has_controller = self._laser_calibration_controller is not None
            opened = self._laser_calibration_opened
        # Not "which puts the command to its minimum": that reset can be
        # refused, and the forced close can fail or hang. Nor "closing its
        # laser controller" when there is none here to close: the ramp has not
        # opened it yet, or its own thread has taken it to close.
        if has_controller:
            action = (
                "closing its laser controller, which aborts the ramp and tries "
                "to put the command to its minimum and close the shutters")
        elif opened:
            action = "its own thread is closing its laser controller"
        else:
            action = "it had not opened its laser controller, so there is none to close"
        logger.error(
            "A laser calibration ramp was still running %.1f s after reachAQ "
            "began closing; %s",
            wait_seconds,
            action,
        )
        ramp = self._laser_calibration_ramp
        # Bounded, as every laser controller close is (_BoundedClose). Past
        # the bound the operator is told what may still be driven, and closing
        # goes on.
        closing = _BoundedClose(
            lambda: self._close_laser_calibration_controller(keep_error=False),
            "laser calibration controller")
        finished = closing.run(_LASER_CONTROLLER_CLOSE_S)
        failure = closing.failure(_LASER_CONTROLLER_CLOSE_S, finished)
        if not failure and closing.result:
            return  # Closed cleanly: the laser was reset.
        with self._laser_calibration_lock:
            opened = self._laser_calibration_opened
        if not failure:
            # Nothing here to close: the ramp's own thread took the controller
            # first, and closes it, or the ramp had not opened one yet.
            failure = (
                "is being closed by the ramp's own thread" if opened
                else "had not finished opening")
        output = self._laser_calibration_output_note(ramp)
        # Before the wait below, whatever it finds: with a raise as with a
        # hang reachAQ exits next, and nothing else will reset the laser.
        logger.critical(
            "The calibration controller for laser %s %s. %s reachAQ is closing "
            "without it.",
            "?" if ramp is None else int(ramp.channel_id),
            failure,
            output,
        )
        # A ramp let go by its driver after the forced close tries to write
        # the command back itself, on its closed branch; the process must not
        # end before it can. Bounded, as everything on this path. What that
        # reset did is the ramp's own to log, not this path's to assume.
        if self._laser_calibration_done.wait(_LASER_CALIBRATION_RAMP_END_WAIT_S):
            logger.warning(
                "The laser calibration ramp ended; see above for any error "
                "from its own reset")
        else:
            logger.error(
                "The laser calibration ramp had not ended %.1f s later; "
                "reachAQ closes with it still running",
                _LASER_CALIBRATION_RAMP_END_WAIT_S)

    def laser_controller_close_refusal(self) -> str:
        """Why laser work is refused, or an empty string.

        While a System Mode controller close is still running: the laser
        model still holds that controller, and Run, Run Pulse, Test stim, a
        ramp, a refresh, a configuration load or a DAQ ports save would call
        into its driver, or open a second controller over the same lines.
        Past its bound, in a driver that hung, that close stays pending until
        it ends, and so do a partial close of a controller that failed to
        open and a pulse train or ramp a close stopped waiting for (each
        watched as a close given up on). Clears by itself when they end.
        """
        refusal = self._given_up_close_refusal()
        if refusal:
            return refusal
        with self._pending_laser_closes_lock:
            closing = bool(self._pending_laser_closes)
        return _LASER_CLOSING_REFUSAL if closing else ""

    def _given_up_close_refusal(self) -> str:
        """The refusal of a close given up on, or of a watch, still listed.

        Not a close still within its bound, whose owner sets LASER's status
        when it ends. Listed, not unfinished: an entry is taken off only as
        whatever follows it is listed (_watch_laser_work_left_running), so
        laser work never reads free while a pulse it gave up on still runs.
        """
        with self._pending_laser_closes_lock:
            held = [pending for pending in self._pending_laser_closes
                    if pending.given_up or pending.is_watch]
        return held[0].refusal if held else ""

    def _laser_status_generation(self) -> int:
        with self._acquisition.lock:
            status = self._acquisition.subsystems.get(SubsystemId.LASER)
        return 0 if status is None else status.generation

    def _set_laser_status_after_close(self, decide) -> str:
        """Set LASER from whether a laser close is pending, in order; the refusal.

        `decide(refusal)` gives the status to set, as (state, fields for the
        registry's transition), or None to leave it. Decided and set under
        _laser_close_status_lock, so that a Stop, a failed start, a settings
        save and a close's late finish land in the order they decided in.
        Announced after the lock, with the statuses as they are then: the
        announcement runs every property-change handler there and then, and
        none of them runs under this lock.
        """
        with self._laser_close_status_lock:
            refusal = self.laser_controller_close_refusal()
            change = decide(refusal)
            if change is None:
                return refusal
            state, fields = change
            with self._acquisition.lock:
                previous = self._acquisition.subsystems.statuses
                self._acquisition.subsystems.transition(SubsystemId.LASER, state, **fields)
        with self._acquisition.lock:
            current = self._acquisition.subsystems.statuses
        self.property_changed(self.Props.SUBSYSTEM_STATUSES, current, previous)
        # A laser close's refusal changes with this status; the check reads it.
        self._refresh_protocol_readiness(publish=False)
        self.property_changed(self.Props.RECORDING_BLOCKERS, self.recording_blockers, None)
        return refusal

    def _watch_given_up_laser_close(
        self, wait: Callable[[], object], name: str, *, ended: str, late: str,
        refusal: str = _LASER_CLOSE_PENDING_REFUSAL,
        replacing: Optional["_BoundedClose"] = None,
    ) -> bool:
        """Hold laser work off until `wait` returns; whether it had not yet.

        For what goes on inside the driver after the close that started it
        has returned: listed as a close given up on, so every refusal and the
        LASER status follow it, and taken off, and said, when it ends.
        `ended` is what the log says then; `late` what LASER says. Listed in
        the same hold of the lock that takes `replacing`, the close it
        follows, off.
        """
        generation = self._laser_status_generation()
        watch = _BoundedClose(
            wait, name,
            on_late_finish=lambda closing: self._on_laser_close_finished_late(
                closing, generation, ended, late),
            refusal=refusal, is_watch=True)
        with self._pending_laser_closes_lock:
            self._pending_laser_closes.append(watch)
            if replacing in self._pending_laser_closes:
                self._pending_laser_closes.remove(replacing)
        if watch.run(0.0):
            with self._pending_laser_closes_lock:
                if watch in self._pending_laser_closes:
                    self._pending_laser_closes.remove(watch)
            return False
        return True

    @staticmethod
    def _still_closing_after_failed_open(error: BaseException) -> Optional[threading.Event]:
        """The event a failed open's close sets when it ends, however `error` wraps it."""
        seen = set()
        while error is not None and id(error) not in seen:
            if isinstance(error, LaserControllerStillClosing):
                return error.still_closing
            seen.add(id(error))
            error = error.__cause__ or error.__context__
        return None

    def _watch_failed_open_close(
        self, error: BaseException, going_on: str, *, write_status: bool = True,
    ) -> None:
        """Hold laser work off while a controller that failed to open closes.

        NidaqLaserController closes what it had opened when opening fails,
        bounded; past the bound that close goes on inside the driver, and it
        raises LaserControllerStillClosing, with an event set when it ends.
        Found on the error's chain, so a wrapped one still holds laser work
        off. LASER says so while it lasts, in Idle as in System Mode.
        """
        still_closing = self._still_closing_after_failed_open(error)
        if still_closing is None:
            return
        if not self._watch_given_up_laser_close(
                still_closing.wait, "laser controller that failed to open",
                ended="The laser controller that failed to open finished closing",
                late=("the laser controller that failed to open finished "
                      "closing, late, after a driver hang")):
            return
        logger.critical(
            "The laser controller that failed to open is still closing what "
            "it had opened, inside the driver. Its outputs may still hold a "
            "command, and its shutters may be open: make the laser safe by "
            "hand. %s without it.", going_on)
        if write_status:
            # A failed Run start writes its own, once, with the open's error.
            self._set_laser_status_after_close(
                lambda refusal: (SubsystemState.FAILED, dict(error=refusal)) if refusal else None)

    def stop_laser_for_operator_stop(self) -> None:
        """Operator STOP: put every laser out now (operator_actions.operator_stop, audit B7-06).

        Through the paths that already make the laser safe, never a direct NI write: an Idle
        calibration ramp's own controller is closed as reachAQ's close closes it, and System
        Mode's controller as Stop closes it (_close_laser_within_bound): shutters closed first,
        any pulse, stim test or ramp cancelled, the analog output driven to its minimum, the
        laser process ended. LASER is then FAILED, so that Refresh Hardware, or the next Run,
        reopens it; a recording in progress is told the laser is gone, as for any laser loss.
        Blocks for as long as the bounded close; call it off the Qt thread.
        """
        try:
            if self._close_laser_calibration_controller(keep_error=False):
                logger.warning("STOP closed the laser calibration controller; its ramp ends")
        except Exception:
            logger.exception("STOP: closing the laser calibration controller failed")
        if not self._laser.is_connected:
            return
        logger.warning("STOP: closing the laser controller (%s)", _LASER_OPERATOR_STOP_REASON)
        self._laser_closed_by_stop = True
        try:
            try:
                self._laser.stop_direct_trigger_receiver()
            except Exception:
                logger.exception("STOP: stopping the direct laser trigger receiver failed")
            self._close_laser_within_bound("STOP goes on")
        finally:
            self._laser_closed_by_stop = False
        if self._acquisition.started and not self._acquisition.stopping:
            # Not left STOPPED, which Refresh Hardware does not retry.
            self._set_laser_status_after_close(
                lambda refusal: (SubsystemState.FAILED,
                                 dict(error=refusal or _LASER_OPERATOR_STOP_REASON)))

    def _close_laser_within_bound(self, going_on: str) -> None:
        """Close System Mode's laser controller, waiting for it with a bound.

        Every path that closes it comes here: Stop, a Run start that failed,
        and closing. It waited without a bound, and a driver hung in the close
        hung Stop, or exit, with nothing said. `going_on` completes the
        CRITICAL's "... without it", such as "System Mode stops".
        """
        deadline = time.monotonic() + _LASER_CONTROLLER_CLOSE_S
        closing = None
        while True:
            # Looked for and listed in one hold of the lock: a Stop and closing
            # that both looked before either listed its close ran two on one
            # controller at once. A watch is no close: nothing waits for one.
            with self._pending_laser_closes_lock:
                closes = [pending for pending in self._pending_laser_closes
                          if not pending.done.is_set() and not pending.is_watch]
                hung = [pending for pending in closes if pending.given_up]
                under_way = [pending for pending in closes if not pending.given_up]
                if hung:
                    break
                if not under_way:
                    if self._laser.is_connected:
                        channels = self._laser.configuration.channels
                        commands = self._laser.last_command_volts
                        # The generation as the close is listed, the one its
                        # late finish writes with.
                        generation = self._laser_status_generation()
                        closing = _BoundedClose(
                            self._laser.close, "laser controller",
                            on_late_finish=lambda ended: self._on_laser_close_finished_late(
                                ended, generation, "The laser controller finished closing",
                                "laser controller closed, late, after a driver hang"))
                        # Listed before it runs, so that one ending just past
                        # its bound is still found and taken off by
                        # _on_laser_close_finished_late.
                        self._pending_laser_closes.append(closing)
                    break
            # One already running is this one: waited for, for as long as it
            # is bounded, not run a second time beside it.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            under_way[0].done.wait(remaining)
        if hung:
            # Not started again over one still in the driver, which would
            # hang the same way; that one's CRITICAL has been logged.
            logger.error(
                "The laser controller is still closing after a driver hang; "
                "%s without closing it again", going_on)
            return
        if under_way:
            logger.error(
                "A laser controller close on another path had not ended within "
                "%.1f s; %s without closing the laser again",
                _LASER_CONTROLLER_CLOSE_S, going_on)
            return
        if closing is None:
            # Nothing connected, or a close that came first has just closed
            # it: nothing to close. The model's close would be a no-op.
            return
        finished = closing.run(_LASER_CONTROLLER_CLOSE_S)
        if finished:
            # Taken off as what it left running is listed, in one hold.
            self._watch_laser_work_left_running(replacing=closing)
        failure = closing.failure(_LASER_CONTROLLER_CLOSE_S, finished)
        if not failure:
            return
        lasers = ", ".join(
            "laser {} {:g} V".format(
                int(channel.channel_id),
                commands.get(int(channel.channel_id), channel.minimum_command_volts))
            for channel in channels)
        # With a raise as with a hang: the close is what resets the laser.
        logger.critical(
            "The laser controller %s. Each output may still hold its last "
            "command (%s), and the shutters may be open: make the laser safe "
            "by hand. %s without it.",
            failure,
            lasers or "no laser configured",
            going_on,
        )

    def _watch_laser_work_left_running(
        self, replacing: Optional["_BoundedClose"] = None,
    ) -> None:
        """Hold laser work off until what a close stopped waiting for ends.

        The controller's close waits a bounded time for each pulse train it
        cancels, and for a ramp to let go; past that it goes on, and that
        work can still act on the lines, releasing a route or writing a line,
        after a new controller has opened on them. The close itself has
        finished, so the refusal says what is still running, not "closing".
        `replacing`, the close that has just ended, is taken off here: in the
        hold that lists the watch, or at once when nothing is left running.
        """
        try:
            left = self._laser.work_left_running_after_close()
        except Exception:
            # The finished close is taken off all the same: left listed, it
            # refused laser work until reachAQ restarted.
            logger.exception(
                "Could not tell what the laser controller's close left "
                "running; laser work is not held off for it")
            left = ()
        if not left:
            if replacing is not None:
                with self._pending_laser_closes_lock:
                    if replacing in self._pending_laser_closes:
                        self._pending_laser_closes.remove(replacing)
            return
        operations = any(item.startswith("laser operation") for item in left)
        ramp = "the calibration ramp" in left
        what = (
            "a laser operation or the calibration ramp" if operations and ramp
            else "the calibration ramp" if ramp else "a laser operation")
        if self._watch_given_up_laser_close(
                self._laser.wait_for_work_left_running_after_close,
                "laser work its close left running",
                ended="What the laser controller's close left running ended",
                late=f"{what} the close gave up on has ended",
                refusal=_LASER_WORK_LEFT_REFUSAL.format(what=what),
                replacing=replacing):
            logger.error(
                "The laser controller closed without %s, which had not ended; "
                "laser work is refused until it does", ", ".join(left))

    def _on_laser_close_finished_late(
        self, closing: "_BoundedClose", generation: int, ended: str, late: str,
    ) -> None:
        """A close given up on has ended: laser work may start again.

        LASER's status is set with the generation the close began in, so that
        a start made since keeps its own, and only once nothing else is
        pending. Not "stopped" while System Mode is on: that close was a
        failed start's, and the laser stays failed until Refresh Hardware
        opens it again.
        """
        # Taken off as what it left running, if anything, is listed: in one
        # hold, so laser work never reads free in between.
        self._watch_laser_work_left_running(replacing=closing)
        logger.warning(
            "%s after it was given up on%s", ended,
            "" if closing.error is None
            else f", with an error ({closing.failure(0.0, True)}); see above")
        acquisition = self._acquisition
        disabled = self._laser.configuration.backend == "disabled"

        def decide(refusal):
            held = self._given_up_close_refusal()
            if held:
                # Another close given up on, or work this one left running:
                # laser work is refused, and LASER says why.
                return SubsystemState.FAILED, dict(error=held, generation=generation)
            if refusal:
                # A close still within its bound; its owner sets the status.
                return None
            with acquisition.lock:
                system_mode_on = (
                    (acquisition.starting or acquisition.started)
                    and not acquisition.stopping)
            if system_mode_on:
                return SubsystemState.FAILED, dict(
                    error=f"{late}; Refresh Hardware can open it again",
                    generation=generation)
            # Tells the laser panel and the menus, which follow the statuses.
            return (
                SubsystemState.DISABLED if disabled else SubsystemState.STOPPED,
                dict(reason=late, generation=generation))

        self._set_laser_status_after_close(decide)
        # The idle stream was held back while it lasted (_nidaq_stream_may_start),
        # and nothing else asks for it: it starts, or says what still holds it.
        self._request_nidaq_stream("a laser close given up on has ended")

    def _start_nidaq_domain(self, *, timeout: float = 12.0, restart: bool = False) -> bool:
        """Start the NI-DAQ domain; `restart` replaces a stream already running.

        System Mode passes restart=True. NI sample times are the worker's
        task-start anchor plus sample index over rate, anchored once, and are
        compared with host perf_counter times (the tone-2 trial window, for
        one); the two clocks drift apart. A stream started in Idle, carried
        into System Mode, would bring its whole age of drift into a recording.
        A retry keeps whatever is running.
        """
        monitor = self._nidaq_signal_monitor
        if self._hold_nidaq_plan_blocked():
            # The stream has no channels, which read as "disabled" below; it
            # is held back, with the refusal an operator can fix.
            return False
        if not (monitor.hardware_enabled and monitor.configuration.is_enabled):
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.DISABLED,
                reason="NI-DAQ stream disabled",
            )
            return False
        pause_reasons = self._nidaq_stream_autostart.pause_reasons
        if pause_reasons:
            # The DAQ Monitor holds tasks on the same lines. Starting over it
            # fails inside DAQmx at a reservation error that names neither.
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.BLOCKED,
                reason=f"NI-DAQ stream is paused: {pause_reasons[-1]}",
            )
            return False
        # The stream reports its own starts and stops as this status too
        # (_on_nidaq_monitor_property_changed), and the start made below
        # used to begin an attempt newer than this one. The registry then
        # dropped this start's verdict as stale: independent device clocks
        # read READY, so Record stayed allowed, and a start that timed out
        # read "starting" after it had been stopped. While this runs, the
        # verdict is its own.
        self._nidaq_domain_start_active = True
        try:
            generation = self._begin_subsystem_start(
                SubsystemId.NIDAQ_STREAM,
                reason="starting synchronized NI-DAQ tasks",
            )
            return self._finish_nidaq_domain_start(
                generation, timeout=timeout, restart=restart)
        finally:
            self._nidaq_domain_start_active = False

    def _finish_nidaq_domain_start(
        self, generation: int, *, timeout: float, restart: bool,
    ) -> bool:
        """Start the stream for _start_nidaq_domain and write its verdict."""
        monitor = self._nidaq_signal_monitor
        try:
            # Refuse a channel map the boards cannot honour, before any task
            # is built from it. The alternative is what this replaces: a
            # DAQmx status code from inside a running task, naming neither the
            # configuration line responsible nor the remedy.
            self._require_valid_nidaq_configuration()
            # An automatic start that decided to run just before System Mode
            # began can still be in discovery or the preflight here, holding
            # the monitor without yet saying it is starting. Decided now, the
            # stop below was skipped and start() handed System Mode that Idle
            # worker once it launched. Let it finish first, within the same
            # bound as the start; past that, carry on rather than hang Run.
            if restart and not self._nidaq_stream_autostart.wait(timeout):
                logger.warning(
                    "An automatic NI-DAQ input stream start was still running "
                    "after %g seconds; System Mode may keep its worker instead "
                    "of a fresh one",
                    timeout,
                )
            if restart and (monitor.is_running or monitor.is_starting):
                logger.info(
                    "Restarting the NI-DAQ input stream so System Mode's "
                    "samples are timed from a fresh task-start anchor"
                )
                monitor.stop()
            if not monitor.start():
                raise RuntimeError(
                    monitor.error_message or "NI-DAQ stream did not start"
                )
            deadline = time.perf_counter() + timeout
            while monitor.is_starting and time.perf_counter() < deadline:
                time.sleep(0.02)
            if not monitor.is_running:
                raise RuntimeError(
                    monitor.error_message
                    or f"NI-DAQ stream was not ready within {timeout:g} seconds"
                )
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
            logger.exception("NI-DAQ initialization failed")
            monitor.stop()
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.FAILED,
                error=error,
                generation=generation,
            )
            return False
        timing_plan = monitor.timing_plan
        if (
            timing_plan is not None
            and timing_plan.resolved_mode == "independent"
            and len(timing_plan.task_start_order) > 1
        ):
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.BLOCKED,
                reason=(
                    "NI-DAQ diagnostic preview is running with independent device "
                    "clocks; deterministic session recording is unavailable"
                ),
                generation=generation,
            )
            self._fail_nidaq_domain_if_stream_lost(generation)
            return False
        self._set_subsystem_status(
            SubsystemId.NIDAQ_STREAM,
            SubsystemState.READY,
            reason="synchronized NI-DAQ tasks running",
            generation=generation,
        )
        return not self._fail_nidaq_domain_if_stream_lost(generation)

    def _fail_nidaq_domain_if_stream_lost(self, generation: int) -> bool:
        """Write FAILED if the stream failed while its verdict was written.

        The verdict follows a check that the stream runs. A worker that died
        after that check was written FAILED at the same generation, and the
        verdict then replaced it: a required subsystem read ready on a dead
        stream. Checked after the write, a failure either came first and is
        seen here, or comes later and stands.
        """
        monitor = self._nidaq_signal_monitor
        # Running first. A dying worker sets its error before it clears
        # running (NidaqSignalMonitorModel._run, then _finalize_worker), so
        # read the other way round a crash between the two reads showed a
        # stopped stream with no error, written as the generic FAILED below.
        running = monitor.is_running
        error = monitor.error_message
        if running and not error:
            return False
        self._set_subsystem_status(
            SubsystemId.NIDAQ_STREAM,
            SubsystemState.FAILED,
            error=error or "NI-DAQ stream stopped as System Mode started it",
            generation=generation,
        )
        return True

    def _require_valid_nidaq_configuration(self) -> None:
        """Check the configuration against the installed boards, or refuse.

        Discovery is reused when the stream has already resolved device
        aliases, so this costs nothing on the usual path. An empty probe means
        the hardware could not be asked, which is unknown rather than invalid
        and is left to the domain start to report.
        """
        configuration = self._loaded_configuration
        if configuration is None:
            return
        devices, discovery_error = discover_nidaq_devices()
        if discovery_error or not devices:
            return
        # A plan a refused start left has no clock, and the laser's route
        # check reads the clock's board off the plan: it went unasked beside
        # the refusal. Only then is a clock put in: the one the refused plan's
        # own master would have given. With no plan yet, and with a valid one
        # that shares no clock (one board, or independent boards), the check
        # is skipped, as it always was. Independent boards run the laser on
        # its own clock: a clock guessed for them made Run check, and refuse,
        # a route that mode never uses.
        plan = self._nidaq_signal_monitor.timing_plan
        require_valid_nidaq_configuration(
            devices,
            stream=configuration.nidaq_stream,
            ports=configuration.nidaq_ports,
            laser=configuration.laser,
            timing_plan=plan,
            clock_source=refused_plan_clock_source(
                plan, configuration.nidaq_ports.timing),
        )

    def _start_laser_domain(self) -> bool:
        configuration = self._laser.configuration
        if configuration.backend == "disabled":
            self._set_subsystem_status(
                SubsystemId.LASER,
                SubsystemState.DISABLED,
                reason="laser disabled",
            )
            return False
        # Not over a close still running, for a Run as for a retry: opening
        # builds a second controller on the same lines, and then closes the
        # laser model's, the one whose close is still in the driver, calling
        # into it again (LaserModel.configure_nidaq, then set_controller).
        # Before the generation moves on, so that the close's late finish
        # still sets the status (_on_laser_close_finished_late).
        if self._set_laser_status_after_close(
                lambda refusal: (SubsystemState.FAILED, dict(
                    error=f"laser controller not opened: {refusal}"))
                if refusal else None):
            return False
        generation = self._begin_subsystem_start(
            SubsystemId.LASER,
            reason="opening laser controller",
        )
        try:
            runtime_configuration = self._runtime_laser_configuration(configuration)
            feedback_reader = (
                self._read_nidaq_feedback_channel
                if (
                    configuration.backend == "nidaq"
                    and self._nidaq_signal_monitor.is_running
                )
                else None
            )
            timing_plan = (
                self._nidaq_signal_monitor.timing_plan
                if configuration.hardware_timed
                else None
            )
            # Before the open, which announces the connection the protocol
            # check then reads this beside.
            self._laser_timing_plan = timing_plan
            self._laser.load_configuration(
                runtime_configuration,
                feedback_reader=feedback_reader,
                persisted_configuration=configuration,
                timing_plan=timing_plan,
                analog_terminal_config=self._laser_analog_terminal_config(),
                stream_clock=self._nidaq_signal_monitor.stream_clock,
            )
            self._laser.start_direct_trigger_receiver(
                self._stim_direct_trigger_queue,
                self._on_direct_stim_trigger_result,
            )
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
            logger.exception("Laser initialization failed")
            self._close_laser_within_bound("System Mode goes on")
            self._watch_failed_open_close(exc, "System Mode goes on", write_status=False)
            self._set_laser_status_after_close(
                lambda refusal: (SubsystemState.FAILED, dict(
                    error=f"{error}; {refusal}" if refusal else error,
                    generation=generation)))
            return False
        self._set_subsystem_status(
            SubsystemId.LASER,
            SubsystemState.READY,
            reason=self._laser_ready_reason(),
            generation=generation,
        )
        return True

    def _laser_ready_reason(self) -> str:
        """READY's reason; it says so when an NI laser can only hold a DC command.

        With hardwareTimed false the NI controller refuses every pulse train
        and the calibration ramp (NidaqLaserController.run_synchronized_pulse_train),
        which a protocol, Test stim and Run Pulse all need.
        """
        configuration = self._laser.configuration
        if configuration.backend == "nidaq" and not configuration.hardware_timed:
            logger.warning(
                "The NI laser is configured with hardwareTimed: false, so pulse "
                "trains, Test stim, Run Pulse and the calibration ramp are refused")
            return ("laser controller connected; hardwareTimed is false, so pulses "
                    "and the calibration ramp are refused")
        if (
            self._laser_timing_plan is not None
            and self._laser_timing_plan.is_valid
            and any(channel.trigger_source for channel in configuration.channels)
        ):
            refusal = self._board_laser_refusal()
            if refusal:
                return f"{_BOARD_LASER_OFF}: {refusal}"
        return "laser controller connected"

    def _refresh_laser_ready_reason(self) -> None:
        """Say on a READY laser whether the NI-DAQ stream lets it fire board-triggered pulses.

        It stays READY: Run Pulse and Direct NI pulses have a clock of their
        own. Only a READY laser's reason is written, in one hold of the lock,
        so that a failure set meanwhile stands.
        """
        current = self._acquisition.subsystems.get(SubsystemId.LASER)
        if current is None or current.state is not SubsystemState.READY:
            return
        reason = self._laser_ready_reason()
        with self._acquisition.lock:
            current = self._acquisition.subsystems.get(SubsystemId.LASER)
            if (current is None or current.state is not SubsystemState.READY
                    or current.reason == reason):
                return
            previous = self._acquisition.subsystems.statuses
            self._acquisition.subsystems.transition(
                SubsystemId.LASER, SubsystemState.READY, reason=reason)
            statuses = self._acquisition.subsystems.statuses
        self.property_changed(self.Props.SUBSYSTEM_STATUSES, statuses, previous)
        if reason.startswith(_BOARD_LASER_OFF):
            self.on_error("Laser limited", f"{reason}. {_BOARD_LASER_RECOVERY}")
        elif current.reason.startswith(_BOARD_LASER_OFF):
            logger.success("Board-triggered laser pulses are available again: the "
                           "NI-DAQ input stream runs")

    def _laser_analog_terminal_config(self):
        """The stream's analogTerminalConfig, which the laser's own inputs use.

        One source: the stream's configuration, as the stream reads it, or,
        with a refused plan, as the operator stored it. None leaves the
        laser's inputs to DAQmx's default.
        """
        stream = (
            self._loaded_configuration.nidaq_stream
            if self._nidaq_plan_error and self._loaded_configuration is not None
            else self._nidaq_signal_monitor.configuration
        )
        return getattr(stream, "analog_terminal_config", "") or None

    def _runtime_laser_configuration(self, configuration):
        """The laser configuration under the device names NI-DAQmx uses now.

        Shared by System Mode's laser domain and the Idle calibration ramp.
        """
        if not (
            configuration.backend == "nidaq"
            and self._nidaq_ports.device_identities
        ):
            return configuration
        aliases = self._nidaq_signal_monitor.runtime_device_aliases
        if not aliases:
            devices, discovery_error = discover_nidaq_devices()
            if discovery_error:
                raise RuntimeError(discovery_error)
            aliases = resolve_nidaq_device_aliases(
                self._nidaq_ports.device_identities,
                devices,
            )
        return self._remap_laser_configuration(configuration, aliases)

    @staticmethod
    def _remap_laser_configuration(configuration, aliases):
        def remap(value):
            return (
                None
                if value is None
                else remap_nidaq_physical_channel(value, aliases)
            )

        return dataclasses.replace(
            configuration,
            channels=tuple(
                dataclasses.replace(
                    channel,
                    analog_output=remap(channel.analog_output),
                    diode_input=remap(channel.diode_input),
                    shutter_output=remap(channel.shutter_output),
                    auxiliary_output=remap(channel.auxiliary_output),
                    command_copy_input=remap(channel.command_copy_input),
                    trigger_source=remap(channel.trigger_source),
                    trigger_output=remap(channel.trigger_output),
                    timing_trigger_output=remap(
                        channel.timing_trigger_output
                    ),
                )
                for channel in configuration.channels
            ),
            pmt_shutter_output=remap(configuration.pmt_shutter_output),
            trigger_listener_inputs=tuple(
                remap(value)
                for value in configuration.trigger_listener_inputs
            ),
        )

    def _read_nidaq_feedback_channel(self, physical_channel: str) -> float:
        monitor = self._nidaq_signal_monitor
        if not monitor.is_running:
            raise RuntimeError("shared NI-DAQ input stream is not running")
        configuration = monitor.configuration
        channel_index = next(
            (
                index
                for index, channel in enumerate(configuration.channels)
                if remap_nidaq_physical_channel(
                    channel.physical_channel,
                    monitor.runtime_device_aliases,
                ) == physical_channel
            ),
            None,
        )
        if channel_index is None:
            raise KeyError(
                f"NI-DAQ input channel is not in the acquisition plan: {physical_channel}"
            )
        ring = monitor.sample_ring
        scratch = np.empty(
            (max(1, len(ring.channel_names)), 1),
            dtype=np.float32,
        )
        for _ in range(5):
            end_sample_index = ring.current_end_sample_index()
            if end_sample_index is None:
                continue
            if end_sample_index <= 0:
                break
            read = ring.copy_since(end_sample_index - 1, scratch)
            if read is not None and read.sample_count == 1:
                return float(scratch[channel_index, 0])
        raise RuntimeError(
            f"No current NI-DAQ feedback sample is available for {physical_channel}"
        )

    def _start_inference_domain(
        self,
        *,
        reach_synchronization_ready: bool,
        preflight_error: Optional[str],
    ) -> bool:
        if not self._inference.is_enabled:
            self._set_subsystem_status(
                SubsystemId.LIVE_INFERENCE,
                SubsystemState.DISABLED,
                reason="live inference disabled",
            )
            return False
        if preflight_error:
            return False
        if not reach_synchronization_ready:
            self._set_subsystem_status(
                SubsystemId.LIVE_INFERENCE,
                SubsystemState.BLOCKED,
                reason="enabled reach camera synchronization is not ready",
            )
            return False
        generation = self._begin_subsystem_start(
            SubsystemId.LIVE_INFERENCE,
            reason="starting live inference",
        )
        try:
            if not self._inference.start(
                self._inference_queue,
                camera_names=tuple(camera.name for camera in self._inference_cameras),
            ):
                raise RuntimeError("live inference process did not start")
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
            logger.exception("Live inference initialization failed")
            try:
                self._inference.stop()
            except Exception:
                logger.exception("Live inference cleanup failed")
            self._set_subsystem_status(
                SubsystemId.LIVE_INFERENCE,
                SubsystemState.FAILED,
                error=error,
                generation=generation,
            )
            return False
        self._set_subsystem_status(
            SubsystemId.LIVE_INFERENCE,
            SubsystemState.READY,
            reason="live inference running",
            generation=generation,
        )
        return True

    def _validate_session_logs_domain(self) -> bool:
        generation = self._begin_subsystem_start(
            SubsystemId.SESSION_LOGS,
            reason="validating session output location",
        )
        try:
            output_location = Path(self._output_location).expanduser()
            session_config = self._behavior.algorithm.active_config.session_control
            preflight = preflight_storage(
                output_location,
                estimated_bytes_per_second=self._estimate_session_bytes_per_second(),
                configured_duration_seconds=session_config.duration_limit_seconds,
            )
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
            logger.exception("Session output validation failed")
            self._set_subsystem_status(
                SubsystemId.SESSION_LOGS,
                SubsystemState.FAILED,
                error=error,
                generation=generation,
            )
            return False
        self._set_subsystem_status(
            SubsystemId.SESSION_LOGS,
            SubsystemState.READY,
            reason=(
                f"session output durable-write test passed: {output_location}; "
                f"free={preflight.free_bytes} bytes; projected maximum="
                f"{preflight.projected_maximum_minutes:.1f} minutes"
            ),
            generation=generation,
        )
        return True

    def _log_acquisition_startup_summary(self) -> None:
        statuses = self._acquisition.subsystems.statuses
        for subsystem_id, status in statuses.items():
            detail = status.error or status.reason or "no detail"
            log_hardware_initialization(
                logger,
                "SUMMARY | %s | state=%s detail=%s",
                subsystem_id,
                status.state.value,
                detail,
            )

        failed_cameras = tuple(
            subsystem_id
            for subsystem_id, status in statuses.items()
            if subsystem_id.startswith("camera.")
            and status.state in {SubsystemState.FAILED, SubsystemState.BLOCKED}
        )
        nidaq_status = statuses.get(SubsystemId.NIDAQ_STREAM.value)
        if (
            failed_cameras
            and nidaq_status is not None
            and nidaq_status.state in {SubsystemState.FAILED, SubsystemState.BLOCKED}
        ):
            log_hardware_initialization(
                logger,
                "CORRELATION | camera failure(s)=%s and NI-DAQ=%s occurred "
                "during the same startup. They may share a physical power, "
                "timing, trigger, or ground dependency; NI-DAQ software "
                "initialization does not trigger the cameras.",
                ",".join(failed_cameras),
                nidaq_status.state.value,
                level=logging.WARNING,
            )

    @operator_action
    def retry_failed_subsystems(self) -> str:
        """Retry failed acquisition domains without disturbing healthy domains."""
        if not self._acquisition.started:
            raise RuntimeError("Subsystem retry requires System Mode to be running")
        if self._recording_session.status is not SessionRecordingStatus.READY:
            raise RuntimeError("Subsystem retry is unavailable during recording or analysis")

        failed = {
            subsystem_id
            for subsystem_id, status in self._acquisition.subsystems.statuses.items()
            if status.state in {SubsystemState.FAILED, SubsystemState.BLOCKED}
        }
        retried = []
        reach_failed = any(
            subsystem_id == SubsystemId.REACH_SYNCHRONIZATION.value
            or subsystem_id.startswith("camera.")
            and any(
                subsystem_id == SubsystemId.camera(camera.name)
                for camera in self._reach_cameras
            )
            for subsystem_id in failed
        )
        inference = self._acquisition.subsystems.get(SubsystemId.LIVE_INFERENCE)
        inference_lost = (
            self._inference.is_enabled
            and self._inference_queue is not None
            and (inference is None or not inference.is_ready)
        )
        # Asked before the cameras are stopped: they are not interrupted for live
        # inference that cannot come back.
        inference_unavailable = (
            inference_lost and not self._inference.can_start_live_inference()
        )
        restart_for_inference = inference_lost and not inference_unavailable
        if reach_failed or restart_for_inference:
            if self._retry_reach_camera_domains(
                restart_for_inference=restart_for_inference,
            ):
                retried.append("reach cameras")
            # Also after a partial retry: each camera it brought back needs
            # supervising, as at Run.
            self._register_ready_camera_watchdogs()
        if SubsystemId.CAN_PELLET.value in failed:
            if self._start_can_domain(wait_connected=True):
                retried.append("CAN/pellet")
        if SubsystemId.NIDAQ_STREAM.value in failed:
            if self._start_nidaq_domain():
                retried.append("NI-DAQ")
        if SubsystemId.LASER.value in failed:
            if self._start_laser_domain():
                retried.append("laser")
        if SubsystemId.SESSION_LOGS.value in failed:
            if self._validate_session_logs_domain():
                retried.append("session output")

        synchronization = self._acquisition.subsystems.get(
            SubsystemId.REACH_SYNCHRONIZATION
        )
        inference = self._acquisition.subsystems.get(SubsystemId.LIVE_INFERENCE)
        if inference_unavailable:
            self._set_subsystem_status(
                SubsystemId.LIVE_INFERENCE,
                SubsystemState.FAILED,
                error="live inference cannot start: no GPU or no usable pose model; see the log",
            )
        elif (
            self._inference.is_enabled
            and synchronization is not None
            and synchronization.is_ready
            and (inference is None or not inference.is_ready)
            and self._start_inference_domain(
                reach_synchronization_ready=True,
                preflight_error=None,
            )
        ):
            self._analysis.watchdog_monitor.register_watchdog(
                WatchdogItems.POSE_DATA_MONITOR_PROC,
                lambda: self._inference.watchdog_monitor_data_proc_perf_c,
            )
            retried.append("live inference")
        remaining = self._acquisition.subsystems.recording_blockers()
        if remaining:
            return (
                f"Retried {', '.join(retried) if retried else 'failed subsystems'}; "
                f"Record remains blocked: {'; '.join(remaining)}"
            )
        return (
            f"Ready after retry: {', '.join(retried)}"
            if retried
            else "All required subsystems are already ready"
        )

    def _register_ready_camera_watchdogs(self) -> None:
        """Supervise every camera whose domain is READY.

        Run and a subsystem retry both call this. A camera brought back by a
        retry had no watchdog, so a later stall in it was never detected and
        the session finalized with its video cut short.
        """
        register = self._analysis.watchdog_monitor.register_watchdog
        for cam in self._cameras:
            status = self._acquisition.subsystems.get(
                SubsystemId.camera(cam.name)
            )
            if status is not None and status.is_ready:
                register(f"camera.{cam.name}", lambda cam=cam: cam.watchdog_capture_perf_c)

    def _retry_reach_camera_domains(self, *, restart_for_inference: bool = False) -> bool:
        """Bring the reach cameras back, the synchronized ones all together or not at all.

        Every synchronized camera restarts when one of them is not ready, and for
        `restart_for_inference`: live inference can only come back on a new queue, and a
        camera takes its queue when it starts. The independent stimCam restarts alone.
        """
        all_cameras = self._ordered_reach_cameras(enabled_only=True)
        independent_stim = next((
            camera for camera in all_cameras
            if self._is_independent_stim_camera(camera)
        ), None)
        cameras = tuple(
            camera for camera in all_cameras if camera is not independent_stim
        )
        stim_ready = independent_stim is None
        if independent_stim is not None:
            status = self._acquisition.subsystems.get(
                SubsystemId.camera(independent_stim.name)
            )
            if status is not None and status.is_ready:
                stim_ready = True
            else:
                independent_stim.on_capture_stop()
                inference_indices = {
                    camera: index
                    for index, camera in enumerate(self._inference_cameras)
                }
                inference_index = inference_indices.get(independent_stim)
                if self._prepare_camera_domain(
                    independent_stim,
                    self._inference_queue if inference_index is not None else None,
                    inference_index,
                ):
                    camera_generation = self._acquisition.subsystems.get(
                        SubsystemId.camera(independent_stim.name)
                    ).generation
                    stim_ready = self._enable_camera_capture_domain(
                        independent_stim,
                        camera_generation,
                    )
        if not cameras:
            return stim_ready
        all_ready = all(
            (
                status := self._acquisition.subsystems.get(
                    SubsystemId.camera(camera.name)
                )
            ) is not None
            and status.is_ready
            for camera in cameras
        )
        if restart_for_inference or not all_ready:
            # A camera's frame ids start again when it does, and poses, videos and
            # timing all pair the cameras by that id. One restarted alone would be
            # paired with the others' frames from another time.
            self._restart_synchronized_cameras(cameras)
            synchronization = self._acquisition.subsystems.get(
                SubsystemId.REACH_SYNCHRONIZATION
            )
            return synchronization.is_ready and stim_ready

        # Only the independent stimCam had failed.
        self._set_subsystem_status(
            SubsystemId.REACH_SYNCHRONIZATION,
            SubsystemState.READY,
            reason="all enabled reach cameras synchronized",
        )
        return stim_ready

    def _restart_synchronized_cameras(self, cameras: Tuple[VideoCaptureModel, ...]) -> None:
        """Stop every synchronized camera, and live inference, then start the cameras together.

        Live inference reads the queue these cameras write, so it is stopped with them
        and left for the caller to start on the new queue. A queue is never reused: its
        reader's stop closes it for good, and a new reader starts at slot 0 whatever
        slot the writers are on.
        """
        # Not ready from here on, so Record stays refused until they are back.
        self._begin_subsystem_start(
            SubsystemId.REACH_SYNCHRONIZATION,
            reason="restarting the synchronized reach cameras",
        )
        unregister = self._analysis.watchdog_monitor.unregister_watchdog
        if self._inference_queue is not None:
            inference = self._acquisition.subsystems.get(SubsystemId.LIVE_INFERENCE)
            if inference is not None and inference.is_ready:
                # Before the stop: a stop while READY is reported as a failure.
                self._set_subsystem_status(
                    SubsystemId.LIVE_INFERENCE,
                    SubsystemState.BLOCKED,
                    reason="reach cameras restarting",
                )
            unregister(WatchdogItems.POSE_DATA_MONITOR_PROC)
            try:
                self._inference.stop()
            except Exception:
                logger.exception("Failed to stop live inference for a camera restart")
        for camera in cameras:
            # A restart outlasts the camera watchdog; the caller registers them again.
            unregister(f"camera.{camera.name}")
        for camera in cameras:
            try:
                camera.on_capture_stop()
            except Exception:
                logger.exception("Failed to reset reach camera %s", camera.name)
        if self._inference_queue is not None:
            self._inference_queue = self._new_inference_queue(self._inference_cameras)
        self._start_reach_camera_domains({
            camera: index
            for index, camera in enumerate(self._inference_cameras)
        })

    @staticmethod
    def _new_inference_queue(cameras: Tuple[VideoCaptureModel, ...]) -> FixedArrayMultiQueue:
        """A live inference queue for `cameras`, all of one frame size, in queue order."""
        return FixedArrayMultiQueue(
            # Depth 2, with PoseProcess draining to the newest batch.
            #
            # Depth 1 looked like the low-latency choice and is not.
            # get_output frees the slot as soon as it has copied the
            # frame out, at the start of predict, so the producer
            # refills it immediately and then has nowhere to put
            # anything else; the batch waiting at the next call is
            # already a predict-period old. Measured on the rig at
            # 150 fps, cspnext_m went 17.637 ms p50 / 22.185 p99 at
            # depth 1 to 13.854 / 17.611 at depth 2, and the share of
            # batches the capture loop could not hand over at all fell
            # from 35.2% to 0.7%. cspnext_s, which is faster than the
            # frame period and so never backs up, is unchanged:
            # 7.000 / 7.486 against 6.981 / 7.521.
            #
            # Not deeper than 2: at depth 4 the drain pays a full
            # frame copy and RGB expansion for each batch it skips,
            # and cspnext_s regressed to 10.167 / 13.330.
            #
            # None of this touches acquisition. The capture loop puts
            # with block=False and records on a separate queue, so a
            # slow pose process can never stall capture or cost a
            # recorded frame; what is skipped here is inference work.
            2,
            len(cameras),
            # One frame per camera: the batch is released as soon as a frame
            # arrives instead of accumulating three, which removes two frame
            # periods of staleness. PoseProcess pads up to the model batch
            # size, so the DeepLabCut graph and the offline path are unchanged.
            1,
            shape=cameras[0].shape,
            primary=0,
            name="inference_q",
            mp_ctx=get_mp_ctx(),
        )

    @operator_action
    def capture_start(
        self,
        *,
        target_status: AppModelStatus = AppModelStatus.RUNNING,
        wait_connected: bool = True,
    ) -> bool:
        """Request to start the acquisition"""
        hardware_init_started = time.perf_counter()
        log_hardware_initialization(
            logger,
            "START | acquisition hardware | target_status=%s wait_connected=%s",
            target_status.value,
            wait_connected,
        )
        if target_status == AppModelStatus.IDLE:
            raise ValueError("AppModelStatus.IDLE not accepted as target for capture_start")
        with self.app_lock:
            before_status = self._status
            if target_status == before_status:
                logger.verbose("AppModelStatus already %s", before_status)
                return True
            if self._acquisition.started:
                if self.is_target_status_valid(target_status):
                    self.status = target_status
                    return True
                self.on_error("AppModelStatus change error",
                              f"Target status {target_status} not valid for source status {before_status}")
                return False
            # A refresh rebinds the hardware this start would open; the GUI disables Run
            # during its own, and a local API refresh holds the same lock (operator_actions).
            from reachaq.app.model.operator_actions import REFRESH_IN_PROGRESS, refresh_in_progress
            if refresh_in_progress():
                logger.error("Acquisition not started: %s", REFRESH_IN_PROGRESS)
                return False
            if not self._acquisition.begin_start():
                logger.warning("Acquisition already starting")
                return False
            # After begin_start, which a ramp checks for once its own flag is
            # set, so of the two only one goes ahead. A ramp holds the NI-DAQ
            # lines and a laser controller of its own: a Run would restart the
            # stream over its tasks and open a second controller on the same
            # lines. Nothing but the start flag has been changed yet.
            if self._laser_calibration_active:
                self._acquisition.mark_stopped()
                self.on_error(
                    "Run unavailable",
                    "System Mode cannot start while a laser calibration ramp "
                    "runs; wait for it to finish",
                )
                return False
            # The laser model still holds a controller whose close hung in the
            # driver; a Run would call into it, or open a second one over it.
            close_refusal = self.laser_controller_close_refusal()
            if close_refusal:
                self._acquisition.mark_stopped()
                self.on_error("Run unavailable", f"System Mode cannot start: {close_refusal}")
                return False
            previous_internal_error = self._internal_error_diagnostic
            self._internal_error_diagnostic = None
            self._session_invariant_unknown = False
            self._start_count += 1
            is_first_start = self._start_count == 1
        try:
            return self._capture_start_begun(
                target_status=target_status,
                wait_connected=wait_connected,
                hardware_init_started=hardware_init_started,
                previous_internal_error=previous_internal_error,
            )
        except BaseException:
            # The start flag is cleared only by mark_started or a stop; left
            # set, Run and Stop both refused for the rest of the run and
            # whatever had opened stayed open. Tear down what started. Once
            # marked started, Stop works and what failed was a notification
            # after it: acquisition stays running, as before.
            if not self._acquisition.started:
                logger.exception("Acquisition start failed; stopping what it started")
                try:
                    self.capture_stop(force=True)
                except Exception:
                    logger.exception("Stopping a failed acquisition start also failed")
            raise

    def _capture_start_begun(
        self,
        *,
        target_status: AppModelStatus,
        wait_connected: bool,
        hardware_init_started: float,
        previous_internal_error,
    ) -> bool:
        """The rest of capture_start, once its start flag is set."""
        if previous_internal_error is not None:
            self._on_property_changed(
                self.Props.INTERNAL_ERROR_DIAGNOSTIC,
                None,
                previous_internal_error,
            )
            self._set_subsystem_status(
                SubsystemId.RUNTIME_DIAGNOSTICS,
                SubsystemState.READY,
                reason="internal-error diagnostic cleared by acquisition restart",
                required_for_recording=False,
            )

        # Freeze the third camera's mutually exclusive session contract before
        # declaring subsystem intent. Intent must be established before any
        # preflight publishes a terminal failure, otherwise the intent reset
        # would erase that first diagnostic.
        self._configure_stim_camera_for_selected_protocol()
        self._configure_subsystem_intent(self._loaded_configuration)

        inference_preflight_error = None
        if self._inference.is_enabled:
            runtime_check = getattr(self._inference, "check_live_inference_runtime", None)
            if callable(runtime_check):
                gpu_status = runtime_check()
                if not gpu_status.is_available:
                    # Name the engine that was actually probed. This said
                    # "TensorFlow" whatever the probe ran, so a torch-only rig
                    # was told to fix a TensorFlow runtime it never installed.
                    probed = gpu_status.backend or "configured"
                    installed = ", ".join(available_backends()) or "none"
                    inference_preflight_error = (
                        f"Live inference cannot start because a compatible {probed} GPU "
                        f"runtime was not found (engines installed: {installed}). "
                        "Cameras and independent hardware will continue without live inference. "
                        "Disable Live inference in Preferences or launch with --no-live-inference "
                        "to suppress this failure.\n\n"
                        f"{gpu_status.error}"
                    )
                    logger.error(inference_preflight_error)
                    self._set_subsystem_status(
                        SubsystemId.LIVE_INFERENCE,
                        SubsystemState.FAILED,
                        error=inference_preflight_error,
                    )

        algo = self._behavior.algorithm
        analysis = self._analysis

        # first:
        self._behavior.system_machine.intersession.reset_to_idle()
        # to ensure clear state on start, previous segmentation/detection could have fails,
        # and left behind their context.

        # also:
        project_info = self.project = self.make_project_info()

        algo.reload_diamond_triangle_config()
        # Before anything below uses it: a stale file stays held off.
        self.refresh_dcs_state()

        self._behavior.on_prepare_capture()  # might be better at the end...

        self._ensure_reach_primary_camera()
        self._warn_if_stereo_capture_binning_differs()
        self._inference_queue = None
        self._inference_cameras = ()
        inference_camera_indices = {}

        if self._inference.is_enabled and inference_preflight_error is None:
            inference_cameras = self._select_inference_cameras()
            inference_error = None
            if len(inference_cameras) < 2:
                inference_error = (
                    "Live inference requires at least two enabled reach cameras; "
                    f"found {len(inference_cameras)}."
                )
            else:
                shape = inference_cameras[0].shape
                mismatched_cameras = [
                    camera.name
                    for camera in inference_cameras
                    if camera.shape != shape
                ]
                if len(mismatched_cameras) > 0:
                    inference_error = (
                        "Live inference requires all enabled reach cameras to use the same frame size; "
                        f"mismatched cameras: {', '.join(mismatched_cameras)}."
                    )
            if inference_error is None:
                self._inference_queue = self._new_inference_queue(inference_cameras)
                inference_camera_indices = {
                    camera: camera_index
                    for camera_index, camera in enumerate(inference_cameras)
                }
                self._inference_cameras = inference_cameras
            else:
                logger.error(inference_error)
                self.on_error("Inference configuration error", inference_error)
                self._set_subsystem_status(
                    SubsystemId.LIVE_INFERENCE,
                    SubsystemState.FAILED,
                    error=inference_error,
                )
                inference_preflight_error = inference_error
        else:
            self._inference_queue = None

        reach_synchronization_ready = self._start_reach_camera_domains(
            inference_camera_indices,
        )
        # Each hardware domain starts and fails independently. Readiness is
        # aggregated only when Record is requested.
        can_ready = self._start_can_domain(wait_connected=wait_connected)
        # A fresh worker, not the one started in Idle: see _start_nidaq_domain.
        self._start_nidaq_domain(restart=True)
        self._start_laser_domain()
        self._validate_session_logs_domain()

        watchdog_mon_register = self._analysis.watchdog_monitor.register_watchdog
        if can_ready:
            watchdog_mon_register(
                WatchdogItems.DEVICE_READER,
                lambda: self._hardware.watchdog_reader_perf_c,
            )
            watchdog_mon_register(
                WatchdogItems.DEVICE_WRITER,
                lambda: self._hardware.watchdog_writer_perf_c,
            )

        self._register_ready_camera_watchdogs()

        if __debug__ and os.getenv("_REACHAQ_TEST_WATCHDOG") == "1":
            def fake_watchdog(t_end):
                return t_end
            watchdog_mon_register("test-watchdog", lambda t=time.perf_counter() + 180: fake_watchdog(t))

        # once cameras successfully started:
        self._save_project_metadata(project_info, when=datetime.now(), session=None, caller="capture_start")
        #
        # Start inference only after the required reach camera topology is ready.
        if self._start_inference_domain(
            reach_synchronization_ready=reach_synchronization_ready,
            preflight_error=inference_preflight_error,
        ):
            watchdog_mon_register(WatchdogItems.POSE_DATA_MONITOR_PROC,
                                  lambda: self._inference.watchdog_monitor_data_proc_perf_c)

        if not algo.algo_paused:
            analysis.restart()

        animal = self._selected_animal
        plan = (
            None if (animal is None or animal.training.current_protocol is None)
            else self.get_training_plan_by_id(animal.training.current_protocol)
        )
        self.training_plan = plan if animal is not None else None

        if animal is not None:
            self._set_animal_base_positions(animal)

        self._acquisition.mark_started()
        # Start counting as soon as the system is acquiring, not only when
        # a recording starts. Demo playback and plain preview run frames
        # through the same pipeline, and the operator has no way to see the
        # inference rate or percentage there - the panel simply showed a
        # dash. A recording re-baselines this at its first recorded frame,
        # so session figures stay session-relative.
        self._begin_session_telemetry()
        self.status = target_status
        self.property_changed(self.Props.ACQUISITION_RUNNING, True, False)
        self._event_manager.post_event_content(
            ApiEventKind.applicationModeChanged,
            dict(mode=app_status_to_api_app_mode(target_status))
        )

        self._log_acquisition_startup_summary()
        log_hardware_initialization(
            logger,
            "READY | acquisition hardware | status=%s elapsed=%.3fs",
            target_status.value,
            time.perf_counter() - hardware_init_started,
        )

        return True

    def save_session_before_stop(self, timeout_s: Optional[float] = None) -> bool:
        """Stop a recording normally and wait, bounded, until it is saved.

        True once the session is READY. An arming session is waited for until
        it records, then stopped; a stopping, analyzing or aborting one is
        waited for. False when the bound passed first: the session is left as
        it is, nothing is deleted or discarded.
        """
        if timeout_s is None:
            timeout_s = SESSION_SAVE_BEFORE_STOP_TIMEOUT_S
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        stop_requested_at = -math.inf
        announced = False
        while True:
            status = self._recording_session.status
            if status is SessionRecordingStatus.READY:
                return True
            if not announced:
                logger.notice(
                    "Saving the session (%s) before acquisition stops",
                    status.value,
                )
                announced = True
            # A refused stop leaves it RECORDING; ask again, once a second.
            now = time.monotonic()
            if (
                status is SessionRecordingStatus.RECORDING
                and now - stop_requested_at >= 1.0
            ):
                stop_requested_at = now
                self.stop_recording()
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def capture_stop(self, force: bool = False, *, save_timeout_s: Optional[float] = None):
        logger.debug("AppModel.capture_stop")
        # Before begin_stop: while the session finishes, acquisition is still
        # running, so a subsystem failure meanwhile is still handled as one.
        # A stop never deletes a session; only an operator Abort does.
        saved = self.save_session_before_stop(save_timeout_s)
        with self.app_lock:
            if not self._acquisition.begin_stop(force=force):
                logger.verbose("acquisition not running or already stopping")
                return
            before_status = self._status
            session_token = self._recording_session.token()
        if not saved:
            message = (
                "The session was not saved before acquisition stopped "
                f"(still {self._recording_session.status.value}). Its files "
                "are kept on disk, unfinalized; nothing was deleted."
            )
            logger.error(message)
            self.on_error("Session not finalized", message)
        # always remove status-file on stop:
        status_file_path = self.status_file_path.expanduser()
        status_file_path.unlink(missing_ok=True)
        try:
            self._capture_stop()
        finally:
            # always:
            self._nidaq_signal_monitor.stop()
            # must be set before try reload training plans, given checked in it
            self._acquisition.mark_stopped()
            if self._recording_session.status == SessionRecordingStatus.ABORTING:
                # An operator Abort still finishing: it deletes, as asked.
                self._finish_abort_recording(token=session_token)
            elif self._recording_session.status != SessionRecordingStatus.READY:
                # Given up on above: Idle needs READY, but the recorder keeps
                # what it holds, and closing keeps the spool with the files.
                self._session_left_unsaved = True
                self._set_session_recording_status(
                    SessionRecordingStatus.READY,
                    token=session_token,
                )
            analysis = self._analysis
            analysis.project_info = None
            self.status = AppModelStatus.IDLE
            if before_status is AppModelStatus.IDLE:
                # force:
                self.property_changed(self.Props.STATUS, AppModelStatus.IDLE, None)
            if self._reload_plans_needed:
                self._reload_plans_needed = False
                self.reload_training_plans(refresh=True)
            self._event_manager.post_event_content(
                ApiEventKind.applicationModeChanged,
                dict(mode=app_status_to_api_app_mode(AppModelStatus.IDLE))
            )
            self.property_changed(self.Props.ACQUISITION_RUNNING, False, True)
            # Stopped above with the rest of acquisition; back in Idle it runs
            # again by itself. Not while the application closes: the rule
            # refuses once closing has begun.
            self._request_nidaq_stream("acquisition stopped")

    def _capture_stop(self):
        self._detach_training_plan()  # always

        watchdog_mon_unregister = self._analysis.watchdog_monitor.unregister_watchdog
        for item in WatchdogItems:
            watchdog_mon_unregister(item)

        can_status = self._acquisition.subsystems.get(SubsystemId.CAN_PELLET)
        if can_status is not None and can_status.state is SubsystemState.READY:
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.STOPPING,
                reason="stopping CAN/pellet controller",
            )
            try:
                tok = self._hardware.set_color_led(0, 0, 0)
                self._hardware.wait_pending_command_acked(
                    tok,
                    timeout=2,
                    raise_on_timeout=False,
                )
            except Exception:
                logger.exception("Failed to turn off pellet controller LED")

        self._set_subsystem_status(
            SubsystemId.LIVE_INFERENCE,
            SubsystemState.STOPPING,
            reason="stopping live inference",
        )
        try:
            self._inference.stop()
        except Exception:
            logger.exception("Failed to stop live inference")
        self._set_subsystem_status(
            SubsystemId.LIVE_INFERENCE,
            (
                SubsystemState.DISABLED
                if not self._inference.is_enabled
                else SubsystemState.STOPPED
            ),
            reason="live inference stopped",
        )

        self._set_subsystem_status(
            SubsystemId.LASER,
            SubsystemState.STOPPING,
            reason="closing laser controller",
        )
        try:
            self._laser.stop_direct_trigger_receiver()
        except Exception as err:
            logger.exception("Failed to stop the direct laser trigger receiver: %s", err)
        self._close_laser_within_bound("System Mode stops")
        self._log_stim_latency_budget()
        # Not "stopped" while its close is still inside the driver; the
        # close's late finish says when it ends.
        stopped = (
            SubsystemState.DISABLED
            if self._laser.configuration.backend == "disabled"
            else SubsystemState.STOPPED
        )
        self._set_laser_status_after_close(
            lambda refusal: (SubsystemState.FAILED, dict(error=refusal)) if refusal
            else (stopped, dict(reason="laser controller stopped")))

        self._set_subsystem_status(
            SubsystemId.NIDAQ_STREAM,
            SubsystemState.STOPPING,
            reason="stopping NI-DAQ stream",
        )
        try:
            self._nidaq_signal_monitor.stop()
        except Exception:
            logger.exception("Failed to stop NI-DAQ stream")
        # A refused plan keeps its BLOCKED and reason: its empty stream reads
        # as disabled below.
        if not self._hold_nidaq_plan_blocked():
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                (
                    SubsystemState.DISABLED
                    if not (
                        self._nidaq_signal_monitor.hardware_enabled
                        and self._nidaq_signal_monitor.configuration.is_enabled
                    )
                    else SubsystemState.STOPPED
                ),
                reason="NI-DAQ stream stopped",
            )

        # The pellet board stays connected in Idle, as it is after start-up and Refresh
        # Hardware, so the operator can still jog, set and home it. Its host supervision
        # (ack deadlines, ESTOP, needs-home) runs while connected. Closing the application
        # disconnects it (on_close).
        self._set_subsystem_status(
            SubsystemId.CAN_PELLET,
            (
                SubsystemState.DISABLED
                if not self._hardware.requires_connection
                else SubsystemState.STOPPED
            ),
            reason=(
                "System Mode stopped; pellet board still connected"
                if self._hardware.connected
                else "CAN/pellet controller stopped"
            ),
        )
        # The IO modules are on that connection, so nothing above has turned their outputs off.
        if self._hardware.io_module_enabled:
            self._turn_io_module_outputs_off("System Mode stopped")
        self._set_subsystem_status(
            SubsystemId.CAN_IO_MODULE,
            (
                SubsystemState.STOPPED
                if self._hardware.io_module_enabled
                else SubsystemState.DISABLED
            ),
            reason=(
                "IO module disabled"
                if not self._hardware.io_module_enabled
                else "System Mode stopped; power outputs off"
                if self._hardware.connected
                else "CAN connection stopped"
            ),
        )

        for camera in self._cameras:
            watchdog_mon_unregister(f"camera.{camera.name}")
            if camera.is_enabled and not camera.is_primary:
                logger.verbose("notifying end to %s", camera.name)
                try:
                    camera.on_capture_notify_end()
                except Exception:
                    logger.exception("Failed to notify camera %s to end", camera.name)

        time.sleep(0.01)

        for camera in self._cameras:
            if camera.is_enabled and camera.is_primary:
                logger.verbose("notifying end to %s", camera.name)
                try:
                    camera.on_capture_notify_end()
                except Exception:
                    logger.exception("Failed to notify camera %s to end", camera.name)

        for camera in self._cameras:
            if camera.is_enabled and not camera.is_primary:
                logger.verbose("stopping capture to %s", camera.name)
                try:
                    camera.on_capture_stop()
                except Exception:
                    logger.exception("Failed to stop camera %s", camera.name)

        for camera in self._cameras:
            if camera.is_enabled and camera.is_primary:
                logger.verbose("stopping capture to %s", camera.name)
                try:
                    camera.on_capture_stop()
                except Exception:
                    logger.exception("Failed to stop camera %s", camera.name)

        for camera in self._cameras:
            self._set_subsystem_status(
                SubsystemId.camera(camera.name),
                (
                    SubsystemState.STOPPED
                    if camera.is_enabled
                    else SubsystemState.DISABLED
                ),
                reason="camera stopped" if camera.is_enabled else "camera disabled",
            )
        self._set_subsystem_status(
            SubsystemId.REACH_SYNCHRONIZATION,
            (
                SubsystemState.STOPPED
                if any(camera.is_enabled for camera in self._reach_cameras)
                else SubsystemState.DISABLED
            ),
            reason="reach camera synchronization stopped",
        )

    def set_log_location(self, location: Optional[Path] = None):
        if location is None:
            prj = self._project_info
            if prj is None:
                prj = self.make_project_info()
            location = prj.get_log_file_path()
        prev_loc = self._log_file_path
        if location == prev_loc:
            return
        logger.info("switching to log location %s", location)
        set_log_location(location)
        self._log_file_path = location
        if prev_loc is not None:
            logger.success("Switched from %s to %s ; app_version=%s", prev_loc, location, self._app_version)

    def get_config_location(self, location: Optional[str] = None) -> Path:
        return get_config_location(self._preferences, location)

    @classmethod
    def get_config_from_location(cls, location: Path):
        if location.exists():
            logger.info("using configuration from %r", location.as_posix())
            configuration = SystemConfiguration.load_yaml_file(location, save_backup=True)
        else:
            logger.info("using default configuration")
            configuration = SystemConfiguration()
            configuration.save_file(location, as_yaml=True)
        return configuration

    @_serialized_session_configuration
    def load_configuration(self, location: Optional[Path] = None, *, random_cameras: bool = False):
        # A load closes the laser model's controller: over a close still
        # inside the driver it would call into the driver that hung, part-way
        # through the load. Refused before anything is held or applied.
        close_refusal = self.laser_controller_close_refusal()
        if close_refusal:
            raise RuntimeError(f"Loading a configuration is unavailable: {close_refusal}")
        # The input stream now runs while idle, and the timing below is
        # refused while it runs, so it is held stopped for the load and starts
        # again from the new plan afterwards. In System Mode it belongs to the
        # acquisition and is left as it was.
        if not self._nidaq_stream_idle():
            return self._load_configuration(location, random_cameras=random_cameras)
        holder = _CONFIGURATION_LOAD
        # Not while a calibration ramp runs: the load replaces the laser
        # configuration and the NI-DAQ plan the ramp is running on.
        self._hold_nidaq_stream_unless_calibrating(
            holder,
            "the configuration is loading",
            "Loading a configuration is unavailable while a laser calibration "
            "ramp runs; wait for it to finish",
        )
        try:
            return self._load_configuration(location, random_cameras=random_cameras)
        finally:
            self._nidaq_stream_autostart.resume(holder)

    def _load_configuration(self, location: Optional[Path] = None, *, random_cameras: bool = False):
        self._require_session_ready_for_configuration("Loading configuration")
        # Everything below reconfigures live objects one after another, and
        # several steps can raise. A load that stops part-way leaves the cameras
        # on the new configuration and the rest on the old, and save_configuration
        # builds what it writes from those live objects. On 2026-09-17 exactly
        # that wrote a demo run's playback cameras over the reference rig's real
        # ones. So nothing may be saved until this load reaches its last line.
        # An edit still waiting belongs to the file it was made on.
        self.flush_configuration_save()
        self._configuration_load_incomplete = True
        if location is None:
            location = self.get_config_location()

        config_started = time.perf_counter()
        log_hardware_initialization(
            logger,
            "START | hardware configuration | path=%s random_cameras=%s",
            location,
            random_cameras,
        )
        configuration: SystemConfiguration = self.get_config_from_location(location)
        if random_cameras:
            logger.notice("Using random camera override for this run")
            self._apply_random_camera_override(configuration)
        self._ensure_optional_stim_camera(configuration)
        # Every camera is named by its id, camera1..N left to right; the old labels become nicknames.
        self._apply_camera_order(configuration)

        # The NI-DAQ plan first, before anything is applied. Built after the
        # lasers, as it was, a refused line - a duplicate pin, a PFI pin, a
        # port1 tone - left the load half done: nothing kept the configuration,
        # so Edit DAQ Ports would not open, and the file had to be fixed by
        # hand. A refused plan now loads everything else, and holds the NI-DAQ
        # stream back with the reason until Edit DAQ Ports saves a valid one.
        try:
            nidaq_acquisition = build_nidaq_acquisition_configuration(
                configuration.nidaq_stream,
                configuration.nidaq_ports,
                configuration.laser,
            )
            nidaq_plan_error = ""
        except ValueError as error:
            nidaq_acquisition = None
            nidaq_plan_error = str(error) or error.__class__.__name__

        self._sync_reach_cameras_to_configuration(configuration)

        frame_rate = None
        reach_camera_configs = []
        for camera in self._reach_cameras:
            camera_config = configuration.get_camera(camera.camera_id)
            if camera_config is None:
                continue
            reach_camera_configs.append((camera, camera_config))
            if frame_rate is None:
                frame_rate = camera_config.params.get("fps")

        pose_algo = self._pose_algorithm
        pose_algo.frame_rate = frame_rate
        # also reset it to inference:
        self._inference.pose_algorithm = pose_algo
        # which force a sync to pose-result process.
        self._behavior.system_machine.intersession.frame_rate = frame_rate

        for camera, camera_config in reach_camera_configs:
            if camera_config.record_mode != VideoRecordMode.TRIGGER:
                logger.warning(
                    "Ignoring continuous camera mode for manual recording: %s=%s",
                    camera.name,
                    camera_config.record_mode,
                )
            camera_config.record_mode = VideoRecordMode.TRIGGER
            if camera_config.record_prebuffer_duration != 0:
                logger.warning(
                    "Ignoring camera prebuffer for manual recording alignment: %s=%s",
                    camera.name,
                    camera_config.record_prebuffer_duration,
                )
            camera_config.record_prebuffer_duration = 0

        for camera, camera_config in reach_camera_configs:
            camera.load_configuration(camera_config)
        # A renamed camera's subsystem is known by its new id only.
        current_ids = {SubsystemId.camera(camera.name) for camera in self._cameras}
        for subsystem_id in list(self._acquisition.subsystems.statuses):
            if subsystem_id.startswith("camera.") and subsystem_id not in current_ids:
                self._acquisition.subsystems.discard(subsystem_id)
        for camera in self._cameras:
            self._acquisition.subsystems.ensure(
                SubsystemId.camera(camera.name), state=SubsystemState.DISABLED, reason="camera disabled")
        for camera, camera_config in reach_camera_configs:
            log_hardware_initialization(
                logger,
                "CONFIGURED | camera | name=%s enabled=%s primary=%s source=%s shape=%s fps=%s",
                camera.name,
                camera_config.is_enabled,
                camera_config.params.get("primary", "no"),
                camera.camera_source.url,
                camera.shape,
                camera_config.params.get("fps"),
            )
        self._ensure_reach_primary_camera()

        self._behavior.algorithm.record_prebuffer_duration = 0

        self._hardware.load_config(configuration.hardware)
        log_hardware_initialization(
            logger,
            "CONFIGURED | hardware flags | CAN=%s pellet_controller=%s NI-DAQ=%s RFID=%s",
            configuration.hardware.can_enabled,
            configuration.hardware.pellet_controller_enabled,
            configuration.hardware.nidaq_enabled,
            configuration.hardware.rfid_reader_enabled,
        )
        self.inference.load_configuration(configuration.inference)
        log_hardware_initialization(
            logger,
            "CONFIGURED | live inference | enabled=%s model=%s",
            configuration.inference.is_enabled,
            configuration.inference.pose_model_location,
        )
        # Configuration loading must remain side-effect free. The laser controller
        # is opened as its own acquisition domain in capture_start().
        self.laser.set_configuration_offline(configuration.laser)
        self._nidaq_ports = configuration.nidaq_ports
        self.nidaq_signal_monitor.set_hardware_enabled(
            configuration.hardware.nidaq_enabled,
            auto_start=False,
        )
        hardware_timed_output_devices = tuple(
            dict.fromkeys(
                device_name
                for channel in configuration.laser.channels
                for device_name in (device_name_from_channel(channel.analog_output),)
                if configuration.laser.hardware_timed and device_name is not None
            )
        )
        self.nidaq_signal_monitor.configure_timing(
            configuration.nidaq_ports.timing,
            hardware_timed_output_devices=hardware_timed_output_devices,
            hardware_timed_output_channels=tuple(
                channel.analog_output
                for channel in configuration.laser.channels
                if configuration.laser.hardware_timed
            ),
            device_identities=configuration.nidaq_ports.device_identities,
            laser=configuration.laser,
        )
        self._nidaq_plan_error = nidaq_plan_error
        if nidaq_plan_error:
            # The stream gets no channels, and the configuration keeps the
            # operator's own stream, ports and lasers: what Edit DAQ Ports
            # shows marked invalid, and what a save writes back unchanged.
            # The remedy first: the status bar shows this line cut at 320
            # characters, which two or three refusals run past.
            logger.error(
                "NI-DAQ inputs are not acquired; %s. Refused: %s",
                self._nidaq_plan_remedy,
                nidaq_plan_error,
            )
            self.nidaq_signal_monitor.load_configuration(NidaqSignalStreamConfiguration())
        else:
            configuration.nidaq_stream = nidaq_acquisition
            self.nidaq_signal_monitor.load_configuration(nidaq_acquisition)
        self.behavior.load_configuration(configuration.behavior)
        # That re-read the DCS file. Against the calibration still active, before the
        # animals below are loaded and positioned: a stale file stays held off.
        self.refresh_dcs_state()

        self._analysis.watchdog_monitor.config = configuration.watchdog

        self._loaded_configuration = configuration
        self._loaded_config_dir_path = location.parent.resolve()
        self._loaded_configuration_path = Path(location).resolve()
        self._loaded_configuration_has_runtime_override = random_cameras
        self._runtime_live_inference_override = None

        with self._trial_protocol_lock:
            self._trial_protocol_repository = TrialProtocolRepository(
                self._loaded_config_dir_path / "trial_protocols"
            )
            self._trial_protocol_repository.reload()
            # A loaded configuration brings its own set and experiment
            # libraries, the same way it brings its own protocols.
            self._trial_protocol_set_repository = TrialProtocolSetRepository(
                self._loaded_config_dir_path / "trial_protocol_sets"
            )
            self._trial_protocol_set_repository.reload()
            self._experiment_repository = ExperimentCompositionRepository(
                self._loaded_config_dir_path / "trial_experiments"
            )
            self._experiment_repository.reload()
            self._selected_ordered_protocol = None
            self._trial_protocol_schedule = (
                TrialProtocolSchedule.with_placeholder_rows()
            )
            self._stimulus_profile_repository = StimulusProfileRepository(
                self._loaded_config_dir_path / "stimulus_profiles.json"
            )
            profile_library = self._stimulus_profile_repository.load()
            self._tone_profiles = {
                profile.profile_id: profile
                for profile in profile_library.tone_profiles
            }
            # Kept from startup before, so a configuration from another
            # directory showed the startup directory's cue-interval and trigger
            # profiles, and the next profile save wrote them into this one.
            self._cue_interval_profiles = {
                profile.profile_id: profile
                for profile in profile_library.cue_interval_profiles
            }
            self._stimulus_trigger_profiles = {
                profile.profile_id: profile
                for profile in profile_library.stimulus_trigger_profiles
            }
            self._laser_profiles = {
                profile.profile_id: profile
                for profile in profile_library.laser_profiles
            }
            self._automatic_shift_policies = {
                profile.policy_id: profile
                for profile in profile_library.automatic_shift_profiles
            }
        # No protocol is selected now, and the check of the last one goes.
        self._refresh_protocol_readiness()
        for path, error in self._trial_protocol_repository.errors.items():
            logger.error("Ordered protocol %s was not loaded: %s", path, error)
        if self._stimulus_profile_repository.error:
            logger.error(
                "Stimulus profile library was not loaded: %s",
                self._stimulus_profile_repository.error,
            )

        # only at the end:
        self.output_location = configuration.persistence.output_location
        self._configure_subsystem_intent(configuration)

        # A loaded configuration brings its own plans, as it brings its own
        # protocols. Plan files are operator-written: a bad one is reported
        # and leaves the library empty rather than failing the load.
        self._plan_repo.root = self._loaded_config_dir_path / "training_plans"
        self._training_plans = []
        self.reload_training_plans()

        # and:
        self._load_animals()
        self._configure_animal_metadata_services()

        # The 3D calibration again, now that the cameras are configured: a
        # format-2 calibration's preset is picked by the left camera's
        # configured geometry, which the startup load could not know. The
        # folder is the one last loaded, which DCS and the 3D calibration set;
        # with none, the default. A calibration that fails to load turns live
        # 3D off rather than failing this load, and this reload, unlike the
        # constructor's, tells the operator why.
        self._reload_calib_guarded(self._active_calibration_dir, report=True)
        self.refresh_dcs_state()

        self.configuration_loaded_event(configuration)

        self._configuration_load_incomplete = False
        log_hardware_initialization(
            logger,
            "READY | hardware configuration | elapsed=%.3fs",
            time.perf_counter() - config_started,
        )

        return True

    def reload_training_plans(self, *, refresh: bool = False, reraise_on_error: bool = False):
        if self._acquisition.started or self._status != AppModelStatus.IDLE:
            logger.notice("delaying reload training plans given acquisition started(%s) or status not idle: %s",
                          self._acquisition.started, self._status)
            self._reload_plans_needed = True
            return
        try:
            plan_infos = self._plan_repo.get_plans(refresh=refresh)
        except Exception as err:
            logger.exception("Could not load plans: %s", err)
            if reraise_on_error:
                raise RuntimeError(f"Could not load training plans: {err}") from None
            self.on_error("Reload training protocols error",
                          f"Could not reload plans:\n\n"
                          f"{err}\n\nPrevious plans are retained.")
            return
        self._training_plans = plan_infos

    def _save_configuration_soon(self) -> None:
        """Save once the edits stop; exit and a load write a pending save first."""
        with self._session_lifecycle_command_lock:
            if self._pending_configuration_save is not None:
                self._pending_configuration_save.cancel()
            timer = threading.Timer(
                _PREFERENCES_SAVE_DELAY_SECONDS, self._flush_configuration_save_from_timer)
            timer.daemon = True
            self._pending_configuration_save = timer
            timer.start()

    def _flush_configuration_save_from_timer(self) -> None:
        try:
            self.flush_configuration_save()
        except Exception:
            logger.exception("Could not save the configuration after a Preferences edit")

    def flush_configuration_save(self) -> None:
        """Write a Preferences save still waiting; nothing when none is."""
        with self._session_lifecycle_command_lock:
            timer, self._pending_configuration_save = self._pending_configuration_save, None
            if timer is None:
                return
            timer.cancel()
            self.save_configuration()

    def save_configuration(self):
        if self._loaded_configuration is None:
            # do not save if loaded_config is still None, which signify the load configuration failed,
            # so we won't overwrite the (currently) bad user config file with one having all defaults.
            return
        if self._loaded_configuration_has_runtime_override:
            logger.info("Skipping configuration save because this run used runtime camera source overrides")
            return
        if self._configuration_load_incomplete:
            logger.warning(
                "Not saving configuration: the last configuration load did not complete, "
                "so what is running is part old and part new"
            )
            return
        # Back to the file it was loaded from. The preferences location is only
        # where the application looks when no file is named; saving there meant
        # a run started with -c on a copy overwrote the real configuration on
        # exit, which on the reference rig wrote a test run's settings into
        # ~/reachAQ on 2026-09-16.
        loc = self._loaded_configuration_path
        logger.info("Saving configuration to %s", loc)
        # A training phase's device settings are not the operator's configuration.
        plan = self._attached_plan
        with contextlib.nullcontext() if plan is None else plan.device_settings_restored():
            conf = self._create_configuration()
        conf.save_file(loc, as_yaml=True)

    @_serialized_session_configuration
    def set_runtime_live_inference_override(self, enabled: bool) -> None:
        """Override configured live inference without persisting the CLI choice."""
        self._require_session_ready_for_configuration(
            "Changing the runtime inference override"
        )
        if self._loaded_configuration is None:
            raise RuntimeError("Cannot override live inference before configuration is loaded")
        enabled = bool(enabled)
        self._inference.is_enabled = enabled
        self._runtime_live_inference_override = enabled
        logger.notice("Runtime live inference override: enabled=%s", enabled)

    @_serialized_session_configuration
    def update_daq_port_configuration(
        self,
        nidaq_ports: NidaqPortConfiguration,
        laser_configuration: LaserSystemConfiguration,
    ) -> None:
        self._require_session_ready_for_configuration(
            "Changing the DAQ port configuration"
        )
        # As for a load: saving the ports closes the laser model's controller.
        close_refusal = self.laser_controller_close_refusal()
        if close_refusal:
            raise RuntimeError(
                f"Changing the DAQ port configuration is unavailable: {close_refusal}")
        if self._loaded_configuration is None:
            raise RuntimeError("Cannot update DAQ port configuration before a system configuration is loaded")
        # Held stopped while the plan changes, then started on the new one.
        # Only while idle, as for a configuration load: in System Mode the
        # stream is the acquisition's and is left to it.
        if not self._nidaq_stream_idle():
            self._apply_daq_port_configuration(nidaq_ports, laser_configuration)
            return
        self._hold_nidaq_stream_unless_calibrating(
            _DAQ_PORTS_UPDATE,
            "the DAQ ports are being saved",
            "Saving DAQ ports is unavailable while a laser calibration ramp "
            "runs; wait for it to finish",
        )
        try:
            self._apply_daq_port_configuration(nidaq_ports, laser_configuration)
        finally:
            self._nidaq_stream_autostart.resume(_DAQ_PORTS_UPDATE)

    def _apply_daq_port_configuration(
        self,
        nidaq_ports: NidaqPortConfiguration,
        laser_configuration: LaserSystemConfiguration,
    ) -> None:
        # Built first, because building is what refuses two roles on one
        # input or a trigger readback the stream cannot acquire. Built after
        # the lasers were applied, a refused save had already changed them.
        # After a refused plan at load the stream has no channels, so the
        # operator's own stored stream is the one to build on.
        acquisition = build_nidaq_acquisition_configuration(
            (
                self._loaded_configuration.nidaq_stream
                if self._nidaq_plan_error
                else self._nidaq_signal_monitor.configuration
            ),
            nidaq_ports,
            laser_configuration,
        )
        self._nidaq_ports = nidaq_ports
        self._laser.set_configuration_offline(laser_configuration)
        self._loaded_configuration.nidaq_ports = nidaq_ports
        self._loaded_configuration.laser = laser_configuration
        if self._nidaq_plan_error:
            # Fixed: the stream may start again, once the hold is let go. Its
            # state and requirement are the fixed plan's, as a load would set
            # them, not the refused one's: a fix can leave nothing to acquire.
            self._nidaq_plan_error = ""
            enabled = (
                self._nidaq_signal_monitor.hardware_enabled
                and acquisition.is_enabled
            )
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.STOPPED if enabled else SubsystemState.DISABLED,
                reason="configured; not started" if enabled else "disabled",
                required_for_recording=enabled,
            )
        self._nidaq_signal_monitor.load_configuration(acquisition)
        hardware_timed_output_devices = tuple(
            dict.fromkeys(
                device_name
                for channel in laser_configuration.channels
                for device_name in (device_name_from_channel(channel.analog_output),)
                if laser_configuration.hardware_timed and device_name is not None
            )
        )
        self._nidaq_signal_monitor.configure_timing(
            nidaq_ports.timing,
            hardware_timed_output_devices=hardware_timed_output_devices,
            hardware_timed_output_channels=tuple(
                channel.analog_output
                for channel in laser_configuration.channels
                if laser_configuration.hardware_timed
            ),
            device_identities=nidaq_ports.device_identities,
            laser=laser_configuration,
        )
        self._loaded_configuration.nidaq_stream = acquisition
        self.configuration_loaded_event(self._loaded_configuration)
        self.save_configuration()

    def update_nidaq_signal_stream_channels(self, channels) -> None:
        """Apply and persist plot selection without changing DAQ acquisition."""
        if self._loaded_configuration is None:
            raise RuntimeError("Cannot update NI-DAQ stream channels before a system configuration is loaded")
        if self._nidaq_plan_error:
            # The stream has no channels to select, and the stored stream is
            # the operator's, kept for Edit DAQ Ports; neither is replaced.
            raise RuntimeError(self._nidaq_plan_blocked_reason())
        channel_names = tuple(
            channel.name if hasattr(channel, "name") else str(channel)
            for channel in channels
        )
        self._nidaq_signal_monitor.set_display_channels(channel_names)
        self._loaded_configuration.nidaq_stream = self._nidaq_signal_monitor.save_configuration()
        self.save_configuration()

    def update_hardware_configuration(
        self,
        *,
        can_enabled: bool,
        pellet_controller_enabled: bool,
        nidaq_enabled: bool,
        rfid_reader_enabled: bool,
        rfid_device: str,
        rehome_after_can_failure: Optional[bool] = None,
    ) -> str:
        """Apply and persist rig-level hardware settings (rehome_after_can_failure None: unchanged)."""
        if self._loaded_configuration is None:
            raise RuntimeError("Cannot update hardware settings before configuration is loaded")
        if self._acquisition.started or self._status != AppModelStatus.IDLE:
            raise RuntimeError("Hardware settings can only be changed while acquisition is idle")

        rfid_device = str(rfid_device).strip()
        if rfid_reader_enabled and not rfid_device:
            raise ValueError("RFID serial device is required when the reader is enabled")

        hardware_configuration = self._loaded_configuration.hardware
        if rehome_after_can_failure is None:
            rehome_after_can_failure = hardware_configuration.rehome_after_can_failure
        previous_settings = {
            "can_enabled": hardware_configuration.can_enabled,
            "pellet_controller_enabled": hardware_configuration.pellet_controller_enabled,
            "nidaq_enabled": hardware_configuration.nidaq_enabled,
            "rfid_reader_enabled": hardware_configuration.rfid_reader_enabled,
            "rfid_device": hardware_configuration.rfid_device,
            "rehome_after_can_failure": hardware_configuration.rehome_after_can_failure,
        }
        requested_settings = {
            "can_enabled": bool(can_enabled),
            "pellet_controller_enabled": bool(pellet_controller_enabled),
            "nidaq_enabled": bool(nidaq_enabled),
            "rfid_reader_enabled": bool(rfid_reader_enabled),
            "rfid_device": rfid_device,
            "rehome_after_can_failure": bool(rehome_after_can_failure),
        }
        logger.info(
            "Hardware configuration update requested: previous=%s requested=%s",
            previous_settings,
            requested_settings,
        )
        was_can_required = self._hardware.requires_connection
        will_require_can = bool(can_enabled and pellet_controller_enabled)
        if was_can_required and not will_require_can and self._hardware.connected:
            self._hardware.disconnect()

        hardware_configuration.can_enabled = bool(can_enabled)
        hardware_configuration.pellet_controller_enabled = bool(
            pellet_controller_enabled
        )
        hardware_configuration.nidaq_enabled = bool(nidaq_enabled)
        hardware_configuration.rfid_reader_enabled = bool(rfid_reader_enabled)
        hardware_configuration.rfid_device = rfid_device
        hardware_configuration.rehome_after_can_failure = bool(rehome_after_can_failure)

        self._hardware.load_config(hardware_configuration)
        self._nidaq_signal_monitor.set_hardware_enabled(
            hardware_configuration.nidaq_enabled,
            auto_start=False,
        )
        self._configure_subsystem_intent(self._loaded_configuration)
        # Enabling NI-DAQ starts its stream; disabling it stopped it above.
        self._request_nidaq_stream("hardware settings changed")
        self._configure_animal_metadata_services()
        if self._rfid_metadata_controller is not None:
            self._rfid_metadata_controller.start()
        self.save_configuration()
        self.configuration_loaded_event(self._loaded_configuration)
        logger.info("Hardware configuration update applied: settings=%s", requested_settings)
        return "Hardware settings saved; refresh hardware to connect newly enabled devices"

    def on_activated(self):
        """Must be called at start"""
        with self.app_lock:
            self._on_activated()

    def _on_activated(self):
        logger.notice("Activated app_model with version %s", app_version)
        logger.debug("start cmdline=%s", shlex.join(sys.argv))
        logger.debug("start env:\n%s", '\n'.join(f"{k}={v!r}" for k, v in os.environ.items()))
        # getoutput doesn't raise if pstree isn't installed, for instance.
        pstree_output = subprocess.getoutput(f"pstree -a -l -p -t -s -S -u -U {os.getpid()}")
        logger.debug("start pstree:\n%s", pstree_output)
        #
        now = datetime.now()
        today = self._current_day = now.date()
        delay = (
            datetime.combine(today, datetime.min.time()) + timedelta(days=1, seconds=1)
            - now
        ).total_seconds()
        prev = self._timer_daily
        prev.cancel()
        # delay = 45  # uncomment for manual testing
        timer = self._timer_daily = _daily_timer(delay, self._on_daily_timer)
        timer.start()
        logger.notice("Created daily timer in %.1f seconds ; today=%s", delay, today)
        self._analysis.start()
        if self._rfid_metadata_controller is not None:
            self._rfid_metadata_controller.start()
        if getattr(self._preferences, "softmouse_nightly_refresh", False):
            self._request_animal_metadata_catchup()

    def _stop_periodic_timers(self):
        self._closing_event.set()
        for timer in (
                self._timer_one_minute_repeat,
                self._timer_daily,
                self.__dict__.get("_writer_close_timer", no_op_timer),
        ):
            logger.debug("stopping timer %s", timer)
            timer.cancel()

    def _prepare_application_shutdown(self) -> None:
        self._stop_periodic_timers()

    def on_close(self):
        logger.debug("AppModel.on_close")
        # A stage still moving is stopped first, before the session save below can wait:
        # nothing on a v1.2 pellet board stops a stepper once the host is gone.
        self._hardware.estop_if_moving("reachAQ is closing")
        # Closing saves a running session first, as a stop does, while it can
        # still finish. The window has already stopped acquisition, asking and
        # waiting, so this is for a headless close. The stop below does not
        # wait out the bound a second time.
        if self._acquisition.started:
            self.save_session_before_stop()
        # Stop command producers first so none can race with CAN teardown or
        # reschedule themselves after their current timer is cancelled.
        self._prepare_application_shutdown()
        # Closing has begun, so no ramp starts now; one running must hand the
        # laser back before anything below can end the process.
        self._finish_laser_calibration_for_close()
        self._storage_monitor.abort()
        # Cancelling a validation for the notes below would start a queued one.
        self._session_validation.drop_queued()
        try:
            self._flush_stopped_session_notes_now()
        except Exception as err:
            logger.exception("Failed to save the stopped session's notes on close: %s", err)

        if self._rfid_metadata_controller is not None:
            self._rfid_metadata_controller.stop()
        metadata_thread = self._animal_metadata_refresh_thread
        if metadata_thread is not None and metadata_thread.is_alive():
            metadata_thread.join(5)

        try:
            self._system_message_handler.decoded_message_received -= (
                self._on_intertrial_device_message
            )
        except (KeyError, ValueError):
            pass
        if not self._intertrial_analysis.close():
            logger.warning("Intertrial analysis worker did not stop cleanly")
        # A session the bound gave up on keeps its NI-DAQ spool with the rest
        # of its files.
        self._session_data_recorder.close(
            keep_spool=(
                self._session_left_unsaved
                or self._recording_session.status is not SessionRecordingStatus.READY
            ),
        )
        self._analysis.stop()

        # ensure go back to IDLE mode + stop cameras & inference & analysis :
        try:
            self.capture_stop(save_timeout_s=0.0)
        finally:
            # The pellet board stays connected across a System Mode Stop, and capture_stop
            # does nothing from Idle: the close disconnects it here (stopping a stage still
            # moving), also when the stop above failed.
            try:
                self._hardware.disconnect()
            except Exception:
                logger.exception("Failed to disconnect CAN/pellet controller")

        self._close_laser_within_bound("reachAQ is closing")

        try:
            # Closing has begun, so the rule starts nothing new; this waits
            # briefly for a start already under way, which close() then stops.
            self._nidaq_stream_autostart.close()
            self._nidaq_signal_monitor.close()
        except Exception as err:
            logger.exception("Failed to close NI-DAQ signal monitor: %s", err)

        if self._inference is not None:
            # fully terminate inference, which keeps a background process alive between different stop/start
            self._inference.terminate()

        # also fully close cameras now:
        for camera in self._cameras:
            camera.on_close()

        # Now stop the multi-proc messages handler thread:
        logger.debug("Putting None to process messages thread")
        self._multiproc_msg_queue.put(None)
        logger.debug("Joining process messages thread")
        self._handle_proc_msg_thread.join(5)
        if self._handle_proc_msg_thread.is_alive():
            logger.warning("Handle process messages thread still alive ; closing queue")
        # self._multiproc_msg_queue.close()
        # do not close to allow multiple on_close() calls.

        # at this point all background processes are normally stopped and fully joined,
        # there only remains the system message handler thread:
        self._system_message_handler.request_terminate()
        # request terminate post a stop message on the thread input queue,
        # given the queue is ordered, if there are any other unprocessed message(s) in it at this point,
        # then these will be naturally processed before the stop message is processed.
        self._system_message_handler.wait_terminated()

        # somehow if many AppModel are created (like in test cases), this makes the ones following an on_close on any
        # of them to fails hardly. MP manager looks be a singleton per python process so it might be smth related.
        # commenting to prevent this bad effect for now.
        # TODO: could investigate to see if can close it or not, might be at cli main() level is where to do
        # mp_mgr = self._mp_manager
        # logger.debug("shutting down multiprocess manager %s", mp_mgr)
        # mp_mgr.shutdown()
        # mp_mgr.join()

        self._preferences.save()
        # Only a Preferences edit still waiting for its save is written here.
        # Each operator edit of a stored setting saves itself; what changed
        # while running (a stim session's camera mode, a CLI override, the
        # protocol's progress) is the session's, and its metadata records it.
        # Saving on exit wrote that runtime state over the file every run.
        self.flush_configuration_save()
        unregister_fatal_exception_callback(self._on_fatal_exception)

    def _on_fatal_exception(self, source: str, exception: BaseException) -> None:
        # Fatal callbacks are process-wide and may originate from cameras,
        # analysis, NI-DAQ, or UI code. They must never reset or disconnect an
        # otherwise healthy shared CAN interface.
        previous = self._internal_error_diagnostic
        if previous is None:
            token = self._recording_session.token()
            diagnostic = {
                "source": str(source),
                "exceptionType": exception.__class__.__name__,
                "message": str(exception) or exception.__class__.__name__,
                "wallTime": time.time(),
                "sessionStatus": self._recording_session.status.value,
                "sessionId": None if token is None else token.session_id,
                "sessionGeneration": None if token is None else token.generation,
                "operationChanged": False,
            }
            self._internal_error_diagnostic = diagnostic
            self._on_property_changed(
                self.Props.INTERNAL_ERROR_DIAGNOSTIC,
                dict(diagnostic),
                None,
            )
            self._set_subsystem_status(
                SubsystemId.RUNTIME_DIAGNOSTICS,
                SubsystemState.FAILED,
                error=(
                    f"{diagnostic['exceptionType']}: {diagnostic['message']} "
                    f"({diagnostic['source']})"
                ),
                required_for_recording=False,
            )
            self.on_error(
                "Internal software error",
                "The error was logged without stopping recording, moving hardware, "
                "resetting CAN, or disconnecting unrelated systems. Stop and Abort "
                "remain available.",
            )
        logger.error(
            "Fatal callback from %s left the active operation and CAN ownership "
            "unchanged: %s",
            source,
            exception,
        )

    def _load_animals(self):
        animals = []
        animals_dir_path = Path(self._preferences.animal_location)

        if animals_dir_path.is_dir():
            files = list(animals_dir_path.glob("*.json"))
            loaded = {}
            skipped = []
            for path in files:
                try:
                    animal = AnimalSubject.from_file(path)
                    if animal is None:
                        raise ValueError("unsupported or invalid animal schema")
                except Exception as error:
                    logger.exception("Skipping invalid animal file %s", path)
                    skipped.append((path.name, str(error) or error.__class__.__name__))
                    continue
                loaded[path] = animal
            animals: Dict[Path, AnimalSubject] = loaded
            if skipped:
                self.on_error(
                    "Some animal files were skipped",
                    "\n".join(f"{name}: {reason}" for name, reason in skipped),
                )

            loaded_by_path = animals
            paths_by_id = {}
            for source_path, animal in loaded_by_path.items():
                previous_path = paths_by_id.get(animal.id)
                if previous_path is not None:
                    raise ValueError(
                        "Duplicate reachAQ animal UUID "
                        f"{animal.id!r} in {previous_path.name!r} and "
                        f"{source_path.name!r}; remove or archive one copy"
                    )
                paths_by_id[animal.id] = source_path
            animals = sorted(loaded_by_path.values(), key=lambda a: a.name)

            # New persistence is UUID-addressed so duplicate display names are
            # safe. Preserve a recoverable copy of every legacy name-based file.
            for source_path, animal in loaded_by_path.items():
                destination = animals_dir_path / f"{animal.id}.json"
                if source_path == destination:
                    continue
                if destination.exists():
                    raise ValueError(
                        f"Cannot migrate {source_path.name!r}: canonical path "
                        f"{destination.name!r} already exists"
                    )
                backup = source_path.with_suffix(source_path.suffix + ".legacy-name-backup")
                if backup.exists():
                    backup = source_path.with_suffix(
                        source_path.suffix
                        + datetime.now(timezone.utc).strftime(
                            ".%Y%m%dT%H%M%S%fZ.legacy-name-backup"
                        )
                    )
                os.replace(source_path, backup)
                try:
                    animal.to_file(destination)
                except Exception:
                    os.replace(backup, source_path)
                    raise

        pref_animal = self._preferences.selected_animal
        self.animals = animals
        for animal in animals:
            if pref_animal in {animal.id, animal.name}:
                self.selected_animal = animal
                break

    def _update_status_text_overlay(self):
        parts = []
        cur_inf_status = self._inference.status
        is_running = cur_inf_status in {InferenceStatus.live, InferenceStatus.intersession}
        if not is_running:
            parts.append(f"Inference: {cur_inf_status}")
        cur_inter_state = self._behavior.system_machine.intersession.state
        if cur_inter_state != IntersessionState.idle:
            parts.append(f"Post-session analysis: {cur_inter_state}")
        text_overlay = None if len(parts) == 0 else "\n".join(parts)
        for camera in self._reach_cameras:
            camera.text_overlay = text_overlay

    def _set_animal_base_positions(self, animal: AnimalSubject):
        xyz = Offset3DTuple(animal.pellet_x, animal.pellet_y, animal.pellet_z)
        logger.verbose("Setting animal base positions and sending to %s is_pellet_dcs=%s",
                       xyz.humanize(n_digits=1), animal.is_pellet_dcs)
        algo = self._behavior.algorithm
        diamond_cfg = algo.diamond_triangle_config
        self._dcs_presentation_block = None
        if diamond_cfg is None and animal.is_pellet_dcs:
            # Kept, not zeroed or saved: it means the same place again once DCS is redone
            # (stale), live 3D is on again, or a DCS is measured (no file). Presentation is
            # blocked until X, Y and Z are SET, so the previous animal's position is not used.
            why = ("which is unavailable (out of date, or live 3D is off)" if self._dcs_held_off
                   else "and there is no coordinate system file")
            message = f"{animal.name}'s pellet position is in the coordinate system, {why}"
            logger.warning("Not sending %s", message)
            self._hardware.block_presentation(f"{message}; set X, Y and Z, or select another animal")
            self._dcs_presentation_block = message
            self.property_changed(self.Props.RECORDING_BLOCKERS, self.recording_blockers, None)
            return
        if animal.is_pellet_dcs:
            assert diamond_cfg is not None
            _xyz = xyz
            xyz = diamond_cfg.diamond_to_motor(xyz)
            logger.verbose("converted %s to %s", _xyz.humanize(), xyz.humanize())
        else:
            if diamond_cfg is not None:
                assert not animal.is_pellet_dcs
                save_xyz = diamond_cfg.motor_to_diamond(xyz)
                logger.notice("Converting animal pellet XYZ to DCS: %s -> %s",
                              xyz.humanize(), save_xyz.humanize())
                animal.pellet_x = save_xyz.x
                animal.pellet_y = save_xyz.y
                animal.pellet_z = save_xyz.z
                animal.is_pellet_dcs = True
                self._save_animal_metadata(animal, backup_previous=True, sender="selected_animal")
        hardware = self._hardware
        if not hardware.connected:
            logger.notice("Not setting animal base positions on hardware given not connected (yet?)")
        elif hardware.refuse_xyz_outside_travel(xyz):
            # All three axes or none: setting the others would present at a mix of this
            # animal's position and the previous one. The previous animal's position stays
            # SET, so presentation is blocked until x, y and z are SET again.
            logger.error("Not sending %s's pellet position %s: it lies outside the configured travel",
                         animal.name, xyz.humanize(n_digits=3))
            hardware.block_presentation(
                f"{animal.name}'s pellet position {xyz.humanize(n_digits=3)} lies outside the "
                "configured travel; set X, Y and Z, or select an animal whose position is inside it")
            message = (
                f"{animal.name}'s pellet position {xyz.humanize(n_digits=3)} (motor mm) lies outside "
                "the configured travel (min_pos / max_pos in motor_config.yaml), so it was not sent. "
                "No pellet is presented until a position inside the travel is set: set X, Y and Z "
                "in Hardware Control, or select an animal whose position is inside the travel.")
            if animal.training.current_protocol is not None:
                # While a protocol is attached, Hardware Control SETs are not saved to the animal.
                message += (
                    f" {animal.name} has a protocol, so X, Y and Z set in Hardware Control apply to "
                    "this session only and are not saved to the animal. To keep the new position, "
                    "select Manual pellet control in Protocol, set X, Y and Z in Hardware Control, "
                    "then select the protocol again.")
            self.on_error("Pellet position refused", message)
        else:
            hardware.set_x(xyz.x)
            hardware.set_y(xyz.y)
            hardware.set_z(xyz.z)
            # don't :
            #   pellet_m = self.behavior.system_machine.pellet
            #   pellet_m.send_pellet(force=True)
            # yet, it will be done by pellet-machine automatically if/when status goes to animal-in-training

    def _on_preferences_property_changed(self, name: str, value, old_value):
        prefs = UserPreferences
        if name == prefs.SELECTED_ANIMAL:
            for animal in self._animals:
                if value in {animal.id, animal.name}:
                    self.selected_animal = animal
                    break

    def _update_led_color(self):
        color = self._behavior.get_led_color()
        cur_led = self._hardware.color_led
        if cur_led is None or color != (cur_led.red, cur_led.green, cur_led.blue):
            self._hardware.set_color_led(*color)

    def _on_watchdog_property_changed(self, name, value, old_value):
        # Every watchdog that times out, not only the first: the is_engaged
        # edge missed a second one while the first was still out (audit B6-02).
        wd_mon = self._analysis.watchdog_monitor
        if name == wd_mon.TIMED_OUT_PROPERTY:
            for watchdog_id in value:
                self._handle_watchdog_timeout(watchdog_id)

    def _handle_watchdog_timeout(self, watchdog_id) -> None:
        watchdog_key = (
            watchdog_id.value
            if isinstance(watchdog_id, enum.Enum)
            else str(watchdog_id)
        )
        error = f"watchdog timed out: {watchdog_key}"
        if watchdog_key.startswith("camera."):
            camera_name = watchdog_key.partition(".")[2]
            camera = next(
                (item for item in self._cameras if item.name == camera_name),
                None,
            )
            if camera is None:
                logger.error("Unknown camera watchdog timed out: %s", watchdog_key)
                return
            try:
                camera.on_capture_stop()
            except Exception:
                logger.exception("Failed to stop timed-out camera %s", camera_name)
            self._analysis.watchdog_monitor.unregister_watchdog(watchdog_key)
            root_error = camera.last_error or error
            self._set_subsystem_status(
                SubsystemId.camera(camera_name),
                SubsystemState.FAILED,
                error=root_error,
            )
            if camera in self._reach_cameras:
                if camera.is_primary:
                    for secondary in self._reach_cameras:
                        if not secondary.is_enabled or secondary is camera:
                            continue
                        try:
                            secondary.on_capture_stop()
                        except Exception:
                            logger.exception(
                                "Failed to suspend secondary camera %s",
                                secondary.name,
                            )
                        self._analysis.watchdog_monitor.unregister_watchdog(
                            f"camera.{secondary.name}"
                        )
                        self._set_subsystem_status(
                            SubsystemId.camera(secondary.name),
                            SubsystemState.BLOCKED,
                            reason="primary trigger unavailable",
                        )
                self._set_subsystem_status(
                    SubsystemId.REACH_SYNCHRONIZATION,
                    SubsystemState.FAILED,
                    error=(
                        f"reach camera unavailable: {camera_name}; {root_error}"
                    ),
                )
                try:
                    self._inference.stop()
                except Exception:
                    logger.exception("Failed to stop inference after camera timeout")
                self._set_subsystem_status(
                    SubsystemId.LIVE_INFERENCE,
                    SubsystemState.BLOCKED,
                    reason=f"reach camera unavailable: {camera_name}",
                )
            else:
                logger.error("Unknown camera watchdog failed: %s", camera_name)
            self._handle_recording_subsystem_failure(
                SubsystemId.camera(camera_name),
                root_error,
            )
        elif watchdog_key in {
            WatchdogItems.DEVICE_READER.value,
            WatchdogItems.DEVICE_WRITER.value,
        }:
            try:
                self._hardware.report_can_watchdog_failure(error)
            except Exception:
                logger.exception("Failed to start CAN recovery after watchdog timeout")
            self._analysis.watchdog_monitor.unregister_watchdog(watchdog_id)
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.FAILED,
                error=error,
            )
        elif watchdog_key in {
            WatchdogItems.POSE_PROCESS.value,
            WatchdogItems.POSE_DATA_MONITOR_PROC.value,
        }:
            try:
                self._inference.stop()
            except Exception:
                logger.exception("Failed to stop inference after watchdog timeout")
            self._analysis.watchdog_monitor.unregister_watchdog(watchdog_id)
            self._set_subsystem_status(
                SubsystemId.LIVE_INFERENCE,
                SubsystemState.FAILED,
                error=error,
            )
            self._handle_recording_subsystem_failure(
                SubsystemId.LIVE_INFERENCE,
                error,
            )
        else:
            logger.error("Unowned watchdog timed out: %s", watchdog_key)
            return
        self.on_error(
            "Hardware subsystem failure",
            f"{error}. Unrelated hardware remains running; Record is blocked "
            "until the required subsystem is ready.",
        )

    def _on_nidaq_monitor_property_changed(self, name, value, _old_value):
        monitor = self._nidaq_signal_monitor
        if name == monitor.IS_STARTING and value:
            # A start during _start_nidaq_domain is that attempt, not a new
            # one; the domain writes its READY, BLOCKED or FAILED itself.
            # It says "starting" again, over whatever an Idle stream said
            # since the domain began.
            self._nidaq_stream_started_by_domain = self._nidaq_domain_start_active
            self._nidaq_status_before_hang = None
            if self._nidaq_stream_started_by_domain:
                self._set_subsystem_status(
                    SubsystemId.NIDAQ_STREAM,
                    SubsystemState.STARTING,
                    reason="starting synchronized NI-DAQ tasks",
                )
            else:
                self._begin_subsystem_start(SubsystemId.NIDAQ_STREAM)
        elif name == monitor.IS_RUNNING:
            if value and self._nidaq_status_before_hang is not None:
                # A stream that hung delivers again. It is what it was, also in
                # System Mode, whose domain wrote the status and is long done.
                before, self._nidaq_status_before_hang = self._nidaq_status_before_hang, None
                self._set_subsystem_status(
                    SubsystemId.NIDAQ_STREAM, before.state, reason=before.reason)
            elif value:
                # Not while the domain runs: an Idle start that turns ready
                # then is about to be replaced, and its READY stood through
                # the fresh start. Nor for the domain's own start, whose
                # READY can arrive after the verdict: the monitor settles its
                # flags before telling anyone, and the domain polls them.
                if not (self._nidaq_stream_started_by_domain
                        or self._nidaq_domain_start_active):
                    self._set_subsystem_status(
                        SubsystemId.NIDAQ_STREAM,
                        SubsystemState.READY,
                        reason="NI-DAQ tasks running",
                    )
            elif (
                monitor.configuration.is_enabled
                and monitor.hardware_enabled
                and not monitor.error_message
                # The domain's own restart; it stays "starting" throughout.
                and not self._nidaq_domain_start_active
            ):
                self._set_subsystem_status(
                    SubsystemId.NIDAQ_STREAM,
                    SubsystemState.STOPPED,
                    reason="NI-DAQ stream stopped",
                )
        elif name == monitor.ERROR_MESSAGE and value:
            if monitor.is_stalled:
                current = self._acquisition.subsystems.get(SubsystemId.NIDAQ_STREAM)
                if current is not None and current.state in (
                        SubsystemState.READY, SubsystemState.BLOCKED):
                    self._nidaq_status_before_hang = current
            self._set_subsystem_status(
                SubsystemId.NIDAQ_STREAM,
                SubsystemState.FAILED,
                error=str(value),
            )
            self._handle_recording_subsystem_failure(
                SubsystemId.NIDAQ_STREAM,
                str(value),
            )
        if name in (monitor.IS_RUNNING, monitor.ERROR_MESSAGE):
            self._refresh_laser_ready_reason()

    def _on_laser_runtime_property_changed(self, name, value, _old_value):
        if name == self._laser.CONTROLLER_FAULT:
            self._on_laser_process_fault(str(value))
            return
        if name != self._laser.IS_CONNECTED:
            return
        if value:
            self._set_subsystem_status(
                SubsystemId.LASER,
                SubsystemState.READY,
                reason=self._laser_ready_reason(),
            )
        elif self._laser.configuration.backend != "disabled":
            current = self._acquisition.subsystems.get(SubsystemId.LASER)
            if (
                self._acquisition.started
                and not self._acquisition.stopping
                and current is not None
                and current.state is SubsystemState.READY
            ):
                reason = (
                    _LASER_OPERATOR_STOP_REASON if self._laser_closed_by_stop
                    else "laser controller disconnected unexpectedly")
                self._set_subsystem_status(
                    SubsystemId.LASER,
                    SubsystemState.FAILED,
                    error=reason,
                )
                self._handle_recording_subsystem_failure(
                    SubsystemId.LASER,
                    reason,
                )
            else:
                # Not STOPPED while laser work is refused: a close that ended
                # late disconnects here, with the work it left still running.
                def decide(refusal):
                    held = self._given_up_close_refusal()
                    if held:
                        return SubsystemState.FAILED, dict(error=held)
                    if refusal:
                        # In the middle of a close within its bound: closing,
                        # until its owner writes the outcome.
                        return SubsystemState.STOPPING, dict(reason="closing laser controller")
                    return SubsystemState.STOPPED, dict(reason="laser controller disconnected")

                self._set_laser_status_after_close(decide)

    def _on_laser_process_fault(self, reason: str) -> None:
        """The laser process failed (laser_process): the laser latches FAILED.

        The process drove the laser safe, or the application reset it from a
        new process; the reason says which, or that it must be made safe by
        hand. Laser service stays off until the next Run or Refresh Hardware
        opens a controller again (Ben, 2026-11-18).
        """
        error = f"laser process failed: {reason}"
        self._set_subsystem_status(SubsystemId.LASER, SubsystemState.FAILED, error=error)
        if self._acquisition.started and not self._acquisition.stopping:
            self._handle_recording_subsystem_failure(SubsystemId.LASER, error)

    def _handle_recording_subsystem_failure(
        self,
        subsystem_id,
        reason: str,
    ) -> None:
        status = self._acquisition.subsystems.get(subsystem_id)
        recording_status = self._recording_session.status
        if status is None or recording_status not in {
            SessionRecordingStatus.ARMING,
            SessionRecordingStatus.RECORDING,
        }:
            return
        subsystem_key = status.subsystem_id
        if subsystem_key.startswith("camera."):
            camera_name = subsystem_key.split(".", 1)[1]
            camera = next(
                (item for item in self._reach_cameras if item.name == camera_name),
                None,
            )
            is_session_reference = (
                camera is not None
                and camera.camera_index == self._identify_session_reference_cam_idx()
            )
            if is_session_reference:
                if recording_status is SessionRecordingStatus.RECORDING:
                    logger.error(
                        "Primary camera failed during recording: %s; requesting "
                        "normal Stop and preserving partial data",
                        reason,
                    )
                    self._stop_recording(
                        RecordingEndingReason.REQUIRED_SOURCE_FAILURE,
                        token=self._recording_session.token(),
                    )
                else:
                    logger.error(
                        "Primary camera failed before the recording boundary: %s; "
                        "cleaning the empty armed session",
                        reason,
                    )
                    self.abort_recording(token=self._recording_session.token())
            else:
                logger.error(
                    "Secondary camera failed; healthy primary recording continues: %s",
                    reason,
                )
            return
        logger.error(
            "%s failed during recording; remaining streams and the active "
            "operation continue: %s",
            subsystem_key,
            reason,
        )
        if subsystem_key == SubsystemId.LIVE_INFERENCE:
            self._live_inference_failed_reason = reason

    def _on_intersession_property_changed(self, name, value, _):
        if name == IntersessionMachine.Properties.STATE_PROPERTY:
            self._update_status_text_overlay()

    def _on_session_starting_before_record_start(self):
        session_config = self._behavior.algorithm.active_config.session_control
        token = self._recording_session.token()
        if token is None:
            logger.warning(
                "Behavior session started outside the recording controller; "
                "intertrial results will not be applied"
            )
            analysis_generation = 0
            analysis_session_id = self._project_info.short_id
        else:
            analysis_generation = token.generation
            analysis_session_id = token.session_id
        self._live_tracking.clear()
        self._trial_window_start = None
        self._tone2_active = False
        self._tone2_status_active = False
        self._intertrial_resolution_request = None
        self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations.clear()
        self._send_block_reasons.clear_all()
        self._intertrial_analysis.begin_session(
            analysis_generation,
            analysis_session_id,
        )
        self._pellet_cycles.start_session(
            self._project_info.short_id,
            TrialAccountingConfiguration(
                assignment_policy=AttemptAssignmentPolicy(
                    session_config.attempt_assignment
                ),
                retry_settings_policy=RetrySettingsPolicy(
                    session_config.retry_settings
                ),
                count_basis=TrialCountBasis(
                    session_config.trial_count_basis
                ),
                counted_outcomes=frozenset(
                    TrialOutcome(outcome)
                    for outcome in session_config.counted_trial_outcomes
                ),
            ),
        )
        self._notify_trial_protocol_state()
        self._cancel_automatic_stop_timers()
        self._session_stop_policy = SessionStopPolicy(
            SessionStopConfiguration(
                duration_seconds=session_config.duration_limit_seconds,
                trial_limit=session_config.trial_limit,
                stop_on_protocol_complete=(
                    session_config.stop_on_protocol_complete
                ),
                drain_timeout_seconds=(
                    session_config.stop_drain_timeout_seconds
                ),
            ),
        )
        self._session_stop_evaluation = None
        self._recording_ending_reason = RecordingEndingReason.NA
        self._cams_record_start_perf.value = math.nan
        drained = 0
        while self._record_stop_sema.acquire(block=False):
            drained += 1
        if drained:
            logger.verbose("drained record_stop_sema by %s", drained)
        prepare_pose = getattr(
            type(self._inference),
            "prepare_session_recording",
            None,
        )
        if prepare_pose is not None:
            prepare_pose(self._inference, self._project_info)

    def _on_session_capture_ended(self, reason: RecordingEndingReason):
        self._recording_ending_reason = RecordingEndingReason(reason)
        logger.debug("session capture trigger ended: %s", reason)
        # Here and not after end_capture_session returns: this fires on every real end, the delayed one
        # (a stop within 1.5 s of Record returns False and ends later on a timer) and one whose caller then
        # raises included, and not on a refusal, which leaves the session recording with its outputs as they were.
        self._turn_io_module_outputs_off("session ended")
        # Freeze the counters here rather than waiting for finalization. The
        # pose process finishes its backlog after capture stops, and those
        # predicts are not frames of this session getting a live pose - once
        # the model was fast enough to keep up, letting them in took a session
        # that ran at 99.8% of frames inferenced and reported 125%.
        #
        # end() is idempotent, so the later call in _complete_stopped_recording
        # still covers any ending path that does not reach here.
        self._session_telemetry.end()

    def _on_session_ending(self, project: ProjectInfo, result: CaptureAnalysisResult):
        if project.short_id in self._aborted_session_ids:
            logger.info("ignoring session-ending callback for aborted %s", project.short_id)
            return
        session_token = self._recording_session.token()
        project_generation = int(getattr(project, "session_generation", 0))
        if session_token is not None and (
            project.short_id != session_token.session_id
            or project_generation not in (0, session_token.generation)
        ):
            logger.warning(
                "ignoring stale session-ending callback: project=%s "
                "generation=%s active=%s",
                project.short_id,
                project_generation,
                session_token,
            )
            return
        if self._recording_session.status not in {
            SessionRecordingStatus.STOPPING,
            SessionRecordingStatus.ANALYZING,
        }:
            logger.warning(
                "ignoring session-ending callback while state is %s: project=%s",
                self._recording_session.status.value,
                project.short_id,
            )
            return
        logger.info(
            "capture lifecycle ended for %s (%s); waiting for closed "
            "pellet-window analyses after writers close",
            project.short_id,
            result.value,
        )

    def _complete_stopped_recording(
        self,
        project: ProjectInfo,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> None:
        token = token or self._recording_session.token()
        if token is not None and (
            not self._recording_session.is_current(
                token,
                statuses=(SessionRecordingStatus.STOPPING,),
            )
            or project.short_id != token.session_id
        ):
            logger.warning(
                "ignoring stale stopped-recording completion: project=%s active=%s",
                project.short_id,
                token,
            )
            return
        end_perf = (
            self._recording_session.pending_end_perf
            if token is None
            else self._recording_session.take_pending_end(token)
        )
        if token is None:
            logger.warning("stopped recording completion has no active token")
        if end_perf is None:
            end_perf = get_perf_now()
            logger.warning("Primary camera did not report a final recorded-frame timestamp")
        boundary = self._recording_session.boundary
        if boundary is None or boundary.session_id != project.short_id:
            raise RuntimeError(
                f"Missing canonical recording boundary for {project.short_id}"
            )
        completed_boundary = boundary.with_end(end_perf)
        if token is None:
            logger.warning("cannot update stopped boundary without a session token")
            return
        elif not self._recording_session.set_boundary(completed_boundary, token):
            logger.warning("stopped-recording boundary became stale: %s", token)
            return
        project.start_record_timestamp = self._recording_session.boundary.start_wall_time
        storage_telemetry = self._storage_monitor.stop()
        current_storage = dict(self._recording_session.storage_telemetry)
        current_storage["recording"] = storage_telemetry
        self._recording_session.set_storage_telemetry(current_storage)
        stream_result = None
        try:
            self._pellet_cycles.snapshot_for_stop(
                end_perf,
                self._recording_session.boundary.end_wall_time,
            )
            self._session_telemetry.end(end_perf)
            exact_capture = self._exact_session_capture(project)
            self._recording_session.set_capture_telemetry({
                **self._session_telemetry.summary(),
                "exact": exact_capture,
            })
            self._session_telemetry.set_exact_capture(
                exact_capture,
                completed_boundary.to_metadata()["durationSeconds"],
            )
            stream_result = self._session_data_recorder.stop(end_perf)
        except Exception as first_error:
            logger.exception(
                "Initial session auxiliary finalization failed; retrying retained data"
            )
            try:
                stream_result = self._session_data_recorder.retry_pending_finalization()
            except Exception as retry_error:
                logger.exception("Failed to save retained session auxiliary streams")
                self.on_error("Session stream save failed", str(retry_error))
                self._recording_session.add_data_error(
                    "auxiliary stream finalization remains pending: "
                    f"{first_error}"
                )
        if isinstance(stream_result, dict):
            camera_alignment = (
                stream_result.get("cameraNidaqAlignment")
            )
            matched_sample_index = (
                None
                if camera_alignment is None
                else camera_alignment.get("matchedSampleIndex")
            )
            if matched_sample_index is not None:
                if token is None or not self._recording_session.update_boundary_nidaq_sample_index(
                    matched_sample_index,
                    token,
                ):
                    logger.warning("NI-DAQ alignment boundary update became stale")
            self._recording_session.set_stream_result(stream_result)
            # A status line is not worth skipping the completeness check, the
            # end-home request or the analysis start below.
            try:
                self._latency_status = dict(stream_result.get("latency") or {})
                self._session_telemetry.set_latency_status(
                    describe_latency_status(self._latency_status))
            except Exception:
                logger.exception("Latency record status was not published")
            if not self._recording_session.data_complete:
                message = (
                    "Session auxiliary data is incomplete: "
                    + "; ".join(self._recording_session.data_errors)
                )
                logger.error(message)
                self.on_error("Session data incomplete", message)
        self._request_session_end_home("stop")
        self._recording_session.set_analysis_started(time.perf_counter())
        self._begin_subsystem_start(
            SubsystemId.INTERTRIAL_ANALYSIS,
            reason="finishing closed pellet-trial analyses",
        )
        transitioned = self._set_session_recording_status(
            SessionRecordingStatus.ANALYZING,
            expected=(SessionRecordingStatus.STOPPING,),
            token=token,
        )
        try:
            self._editable_notes_project = project.to_local_value()
            self._save_project_metadata(
                project,
                caller="raw_writers_closed",
            )
        except Exception as exc:
            self._pending_metadata_project = project.to_local_value()
            self._recording_session.add_data_error(
                f"metadata save failed: {exc}"
            )
            self._set_subsystem_status(
                SubsystemId.INTERTRIAL_ANALYSIS,
                SubsystemState.FAILED,
                error=f"metadata save failed: {exc}",
            )
            logger.exception("Initial stopped-session metadata save failed")
        if not transitioned:
            return
        if self._intertrial_analysis.is_idle():
            self._finish_intertrial_session(project, token)
        else:
            thread = threading.Thread(
                target=self._wait_and_finish_intertrial_session,
                args=(project.to_local_value(), token),
                name="FinishIntertrialSession",
                daemon=True,
            )
            self._intertrial_finalize_thread = thread
            thread.start()

    def _wait_and_finish_intertrial_session(
        self,
        project: ProjectInfo,
        token: Optional[SessionGeneration],
    ) -> None:
        while (
            token is None
            and self._recording_session.status is SessionRecordingStatus.ANALYZING
        ) or self._recording_session.is_current(
            token, statuses=(SessionRecordingStatus.ANALYZING,)
        ):
            if self._intertrial_analysis.wait_for_idle(0.25):
                self._finish_intertrial_session(project, token)
                return

    def _finish_intertrial_session(
        self,
        project: ProjectInfo,
        token: Optional[SessionGeneration],
    ) -> None:
        if not (
            (
                token is None
                and self._recording_session.status
                is SessionRecordingStatus.ANALYZING
            )
            or self._recording_session.is_current(
                token, statuses=(SessionRecordingStatus.ANALYZING,)
            )
        ):
            return
        requests, tracking_errors = (
            self._session_data_recorder.load_trial_tracking_requests(project)
        )
        for error in tracking_errors:
            logger.warning("Stored trial tracking could not be validated: %s", error)
        pending_identities = {
            (attempt.trial_id, attempt.attempt_id, attempt.operation_id)
            for attempt in (self._trial_ledger.attempts if self._trial_ledger else ())
            if attempt.outcome is TrialOutcome.PENDING_ANALYSIS
        }
        for request in requests:
            identity = (
                request.trial_id,
                request.attempt_id,
                request.operation_id,
            )
            if identity not in pending_identities:
                continue
            try:
                result = analyze_tracking_window(request)
                self._session_data_recorder.persist_trial_tracking(
                    project,
                    request,
                    result,
                )
                tone_references, laser_references = (
                    self._session_data_recorder.trial_stream_references(
                        request.window.start_perf,
                        request.window.end_perf,
                    )
                )
                self._pellet_cycles.finalize_intertrial_result(
                    project,
                    result,
                    retry=False,
                    tone_references=tone_references,
                    laser_references=laser_references,
                )
                logger.warning(
                    "Repaired pending trial %s from stored live tracking",
                    request.attempt_label,
                )
            except Exception as error:
                logger.exception(
                    "Stored tracking repair failed for %s: %s",
                    request.attempt_label,
                    error,
                )
        self._pellet_cycles.finalize_pending_without_analysis(
            project,
            perf_time=get_perf_now(),
            wall_time=time.time(),
            reason="intertrial analysis ended without a result",
        )
        self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)
        self._pellet_cycles.end_session()
        pending_api_events = self._session_api.flush_pending()
        if pending_api_events:
            message = (
                f"{pending_api_events} public lifecycle event(s) remain in the "
                "bounded retry outbox"
            )
            logger.warning(message)
            self._recording_session.add_data_error(message)
        self._intertrial_resolution_request = None
        self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations.clear()
        self._send_block_reasons.clear_all()
        self._recording_session.set_analysis_finished(time.perf_counter())
        try:
            # The final save, the seal against late ledger/tracking writes and
            # the start of the quick validation that reads the files are one
            # publication. READY is set after the lock is released: Record can
            # begin once it is, and its notes flush takes this lock.
            with self._session_publication_lock:
                # Sealed before the final save, which hashes the stream
                # manifest: a ledger or tracking write in flight finishes
                # first, and a later one is refused. A failed save leaves the
                # session sealed; _write_session already published its streams.
                self._session_data_recorder.seal_session(project.short_id)
                try:
                    self._save_project_metadata(
                        project,
                        caller="intertrial_analysis_finished",
                    )
                except Exception as error:
                    self._pending_metadata_project = project.to_local_value()
                    self._recording_session.add_data_error(
                        f"final metadata save failed: {error}"
                    )
                    self._set_subsystem_status(
                        SubsystemId.INTERTRIAL_ANALYSIS,
                        SubsystemState.FAILED,
                        error=f"final metadata save failed: {error}",
                    )
                    logger.exception("Final intertrial metadata save failed")
                else:
                    self._pending_metadata_project = None
                    self._last_stopped_session_path = Path(
                        project.get_session_path(skip_ensure=True).location
                    ).resolve()
                    try:
                        self._session_validation.start(
                            self._last_stopped_session_path,
                            "quick",
                            automatic=True,
                        )
                    except Exception:
                        logger.exception("Could not schedule automatic quick session validation")
                    self._set_subsystem_status(
                        SubsystemId.INTERTRIAL_ANALYSIS,
                        (
                            SubsystemState.READY
                            if self._recording_session.data_complete
                            else SubsystemState.FAILED
                        ),
                        reason=(
                            "all closed pellet-trial analyses completed"
                            if self._recording_session.data_complete
                            else "trial analysis completed; session data is incomplete"
                        ),
                        error=(
                            ""
                            if self._recording_session.data_complete
                            else "; ".join(self._recording_session.data_errors)
                        ),
                    )
        finally:
            self._set_session_recording_status(
                SessionRecordingStatus.READY,
                expected=(SessionRecordingStatus.ANALYZING,),
                token=token,
            )

    def _request_session_end_home(self, ending: str) -> None:
        requested_perf = get_perf_now()
        requested_wall = time.time()
        if not self._recording_session.reserve_end_action(
            "pellet_home",
            {
                "ending": str(ending),
                "requestedPerfTime": requested_perf,
                "requestedWallTime": requested_wall,
                "insideRecordedBoundary": False,
            },
        ):
            return
        status = self._acquisition.subsystems.get(SubsystemId.CAN_PELLET)
        if status is None or not status.is_ready or not self._hardware.connected:
            self._recording_session.finish_end_action(
                "pellet_home",
                status="skipped",
                error="pellet board was not Ready at session end",
            )
            logger.warning("Session-end pellet home skipped: pellet board not Ready")
            return
        estop = self._hardware.pellet_estop
        home_options = {}
        if estop is not None and estop.get("kind") == "operator":
            # Only a failure stop may be cleared by the session end (Ben, 2026-11-24).
            self._recording_session.finish_end_action(
                "pellet_home",
                status="skipped",
                error="the pellet stage was stopped by the operator (operator STOP); "
                      "home it with Hardware Control or reconnect",
            )
            logger.warning("Session-end pellet home skipped: the operator pressed STOP")
            return
        if estop is not None:
            # The one automatic home allowed after a stop (Ben, 2026-11-24): it releases
            # the board's latch, and its ack clears needs-home and the stopped state.
            logger.warning("Session-end pellet home after a stop (%s): releasing the ESTOP latch and homing",
                           estop["reason"])
            home_options["release_estop"] = True
        try:
            token = self._hardware.send_home_and_wait(timeout=15.0, **home_options)
        except Exception as error:
            message = str(error) or error.__class__.__name__
            logger.exception("Session-end pellet home failed")
            self._recording_session.finish_end_action(
                "pellet_home",
                status="failed",
                completedPerfTime=get_perf_now(),
                error=message,
            )
            self.on_error("Pellet home failed", message)
            return
        self._recording_session.finish_end_action(
            "pellet_home",
            status="completed",
            completedPerfTime=get_perf_now(),
            commandToken=str(token),
            error=None,
        )

    def _finish_abort_recording(
        self,
        *,
        token: Optional[SessionGeneration] = None,
    ) -> None:
        token = token or self._recording_session.token()
        if token is not None and not self._recording_session.is_current(
            token,
            statuses=(SessionRecordingStatus.ABORTING,),
        ):
            logger.warning("ignoring stale abort completion: %s", token)
            return
        self._record_start_timer.cancel()
        self._storage_monitor.abort()
        self._record_start_timer = no_op_timer
        self._abort_cleanup_timer.cancel()
        self._abort_cleanup_timer = no_op_timer
        project = self._aborting_project
        if project is None:
            logger.error("abort completed without an associated project")
            self._set_session_recording_status(
                SessionRecordingStatus.READY,
                expected=(SessionRecordingStatus.ABORTING,),
                token=token,
            )
            return
        try:
            self._session_data_recorder.abort()
        except Exception as error:
            message = (
                "Session data writer has not stopped yet; abort cleanup will "
                f"retry without deleting files: {error}"
            )
            logger.exception(message)
            self.on_error("Abort cleanup waiting for writer", message)
            self._abort_cleanup_timer = make_daemon_timer(
                1.0,
                lambda token=token: self._finish_abort_recording(token=token),
            )
            self._abort_cleanup_timer.start()
            return
        try:
            day_path = Path(project.get_day_path(skip_ensure=True)[0]).resolve()
            session_path = Path(project.get_session_path(skip_ensure=True).location).resolve()
            try:
                session_path.relative_to(day_path)
            except ValueError as err:
                raise RuntimeError(
                    f"Resolved session path is outside the project day directory: {session_path}"
                ) from err
            if session_path.parent != day_path:
                raise RuntimeError(
                    f"Resolved session path is not a direct session directory: {session_path}"
                )
            if session_path.name != f"session{project.session:03}":
                raise RuntimeError(
                    f"Resolved session directory has an unexpected name: {session_path.name}"
                )
            if session_path.exists():
                shutil.rmtree(session_path)
                logger.notice("aborted session removed: %s", session_path)
            current_project = self._project_info
            if current_project is not None and current_project.session == project.session:
                current_project.session = max(0, project.session - 1)
        except Exception as err:
            logger.exception("Unable to delete aborted session data: %s", err)
            self.on_error("Abort cleanup failed", str(err))
        finally:
            self._request_session_end_home("abort")
            self._pellet_cycles.abort(
                perf_time=get_perf_now(),
                wall_time=time.time(),
            )
            pending_api_events = self._session_api.flush_pending()
            if pending_api_events:
                logger.warning(
                    "%s aborted-session lifecycle event(s) remain queued",
                    pending_api_events,
                )
            self._behavior.algorithm.reset_session_counts()
            self._set_subsystem_status(
                SubsystemId.INTERTRIAL_ANALYSIS,
                SubsystemState.DISABLED,
                reason="aborted session analysis was cancelled",
            )
            self._abort_had_recording_started = False
            self._aborting_project = None
            self._editable_notes_project = None
            self.notes = ""
            previous = self._recording_session.complete_abort(token)
            if previous is None:
                logger.warning(
                    "ignored stale/invalid abort completion: token=%s",
                    token,
                )
            else:
                self._publish_session_recording_transition(
                    previous,
                    SessionRecordingStatus.READY,
                )

    def _remove_timestamps_txt_files(
        self,
        project: ProjectInfo,
        cameras: Optional[Tuple[VideoCaptureModel, ...]] = None,
    ):
        removed = []
        for cam in self._cameras if cameras is None else cameras:
            _, ts_file, _ = project.get_video_path(cam.name, allow_overwrite=True)
            ts_file = Path(ts_file)
            if ts_file.exists():
                ts_file.unlink(missing_ok=True)
                removed.append(ts_file)
        logger.debug("%s: removed timestamps txt files: %s", project.short_id, removed)

    def _on_behavior_algo_property_changed(self, name: str, value, old_value):
        props = BehaviorAlgoProps
        animal = self._selected_animal
        #
        if name == props.DIAMOND_TRIANGLE_CONFIG:
            self._hand_dcs_to_hardware(value)

        elif name == props.PELLET_SHIFT_Y_LIMIT:
            if animal is None:
                return
            prev, animal.target_y_limit = animal.target_y_limit, value
            if prev != value:
                self._save_animal_metadata(animal, sender="pellet_shift_y_limit")
                self._event_manager.post_event_content(
                    ApiEventKind.animalUpdated, animal.to_api_status())

    def _on_hardware_property_changed(self, name: str, value, _):
        try:
            self._track_hardware_property(name, value)
        except Exception:
            logger.exception("hardware event tracking failed for %s", name)
        animal = self._selected_animal
        hard = self._hardware
        if name == hard.CAN_CONNECTION_STATE_PROPERTY:
            self._on_can_connection_state_changed(value)
        elif name == hard.PELLET_ESTOP_PROPERTY:
            if value is not None:
                # Kept with the session the stop happened in; Record resets them.
                self._recording_session.add_estop(value.get("event", value))
        elif name == getattr(hard, "PELLET_STEPPER_FAULT_PROPERTY", None):
            if value is not None:
                # Pellet 2.4.0 STEPPER_FAULTs, with the session they happened in.
                self._recording_session.add_stepper_fault(value)
        elif name in {
            hard.FIRMWARE_COMPATIBILITY_PROPERTY,
            hard.PELLET_NEEDS_HOME_PROPERTY,
            hard.PELLET_DRIVER_FAULT_PROPERTY,
        }:
            self.property_changed(
                self.Props.RECORDING_BLOCKERS,
                self.recording_blockers,
                None,
            )
        elif name == hard.IO_MODULE_STATE_PROPERTY:
            self._refresh_io_module_status()
        elif animal is not None and name in {hard.SET_X, hard.SET_Y, hard.SET_Z}:
            # Protocol actions temporarily move the motors without redefining
            # the animal's manually configured base position.
            if self._attached_plan is not None or self._protocol_positioning_active:
                return
            with self._dcs_state_lock:
                # One read: a refresh between two would save a position mixing two frames.
                cfg = self._behavior.algorithm.diamond_triangle_config
            if animal.is_pellet_dcs and cfg is None:
                # A DCS held off (stale, or live 3D off) or absent would rewrite the saved DCS
                # position as a motor one below; it is kept for when DCS is usable again.
                logger.warning("Not saving %s's pellet position from a motor move: the coordinate "
                               "system is unavailable (out of date, live 3D off, or no file)", animal.name)
                return
            coord = name[-1]
            coord_idx = "xyz".index(coord)
            # prevent NaN if hardware has not yet reported any send_x :
            pos = hard.last_set_position or Offset3DTuple.get_nan()
            t = list(pos)
            t[coord_idx] = value
            if any((math.isnan(v) or v is None) for v in t):
                logger.verbose("hardware set_xyz has NaN/None still: %s", t)
                return
            changed = False
            xyz = Offset3DTuple(*t)
            if cfg is None:
                changed |= animal.is_pellet_dcs
                animal.is_pellet_dcs = False
            else:
                changed |= not animal.is_pellet_dcs
                animal.is_pellet_dcs = True
                xyz = cfg.motor_to_diamond(xyz)
            pellet_dcs_changed = changed
            # only update same animal coordinate,
            # we are supposing the all same axis in the 2 coordinate system are parallel :
            if coord == 'x':
                prev, animal.pellet_x = animal.pellet_x, xyz.x
                new = xyz.x
            elif coord == 'y':
                prev, animal.pellet_y = animal.pellet_y, xyz.y
                new = xyz.y
            else:
                assert coord == 'z'
                prev, animal.pellet_z = animal.pellet_z, xyz.z
                new = xyz.z
            changed |= new != prev
            if changed:
                self._save_animal_metadata(animal, sender=f"hardware_{name}", backup_previous=pellet_dcs_changed)

    def _on_can_connection_state_changed(self, value) -> None:
        if not self._acquisition.started:
            return
        state = str((value or {}).get("state", "failed"))
        error = str((value or {}).get("error", ""))
        watchdog = self._analysis.watchdog_monitor
        if state in {"failed", "recovering", "connecting"}:
            watchdog.unregister_watchdog(WatchdogItems.DEVICE_READER)
            watchdog.unregister_watchdog(WatchdogItems.DEVICE_WRITER)
        if state == "ready":
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.READY,
                reason="CAN/pellet controller ready",
            )
            watchdog.register_watchdog(
                WatchdogItems.DEVICE_READER,
                lambda: self._hardware.watchdog_reader_perf_c,
            )
            watchdog.register_watchdog(
                WatchdogItems.DEVICE_WRITER,
                lambda: self._hardware.watchdog_writer_perf_c,
            )
        elif state in {"recovering", "connecting"}:
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.STARTING,
                reason=(
                    "recovering CAN/pellet controller"
                    if state == "recovering"
                    else "connecting CAN/pellet controller"
                ),
                error=error,
            )
        elif state == "failed":
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.FAILED,
                error=error or "CAN/pellet controller failed",
            )
            # Preserve all remaining recording streams. The in-flight command
            # is explicitly failed/unknown by HardwareModel and no new pellet
            # cycle is allowed until this subsystem returns to Ready.
        elif state == "stopped" and not self._acquisition.stopping:
            self._set_subsystem_status(
                SubsystemId.CAN_PELLET,
                SubsystemState.STOPPED,
                reason="CAN/pellet controller stopped",
            )

    def _refresh_io_module_status(self) -> None:
        """Set the IO modules' status from what they last reported, and tell the operator of each new fault.

        This is all a failure does. A recording goes on: nothing that reads a subsystem's status
        during one stops it, and Record reads recording_blockers only as it is taken. Read and set
        under the acquisition lock, so that two threads cannot leave the older reading behind, and
        announced after it, as _set_laser_status_after_close is.
        """
        hardware = self._hardware
        acquisition = self._acquisition
        with acquisition.lock:
            if (
                not hardware.io_module_enabled
                or not (acquisition.started or acquisition.starting)
                or acquisition.stopping
            ):
                return
            faults = hardware.io_module_faults
            state, reason, error = self._io_module_status(faults)
            to_tell = tuple(
                fault for fault in faults
                if (fault.address, fault.kind) not in self._io_module_faults_told
            )
            self._io_module_faults_told = frozenset((fault.address, fault.kind) for fault in faults)
            status = acquisition.subsystems.get(SubsystemId.CAN_IO_MODULE)
            changed = (status.state, status.reason, status.error) != (state, reason, error)
            if changed:
                previous = acquisition.subsystems.statuses
                acquisition.subsystems.transition(
                    SubsystemId.CAN_IO_MODULE, state, reason=reason, error=error,
                )
                current = acquisition.subsystems.statuses
        if changed:
            self.property_changed(self.Props.SUBSYSTEM_STATUSES, current, previous)
            self.property_changed(self.Props.RECORDING_BLOCKERS, self.recording_blockers, None)
        for fault in to_tell:
            self.on_error(fault.title, fault.message)

    def _io_module_status(self, faults) -> Tuple[SubsystemState, str, str]:
        """The state, reason and error the IO modules come to together: the worst module's, with
        the text naming it. Capabilities not known yet are no verdict, so neither ready nor failed."""
        hardware = self._hardware
        refusal = hardware.io_module_transport_refusal
        if refusal:
            return SubsystemState.FAILED, "", refusal
        if not hardware.io_module_states:
            return SubsystemState.BLOCKED, "IO module not on the bus", ""
        if faults:
            return SubsystemState.FAILED, "", " ".join(fault.message for fault in faults)
        waiting = hardware.io_modules_awaiting_capabilities
        if waiting:
            return SubsystemState.STARTING, f"Module {waiting[0]}: waiting for its capabilities", ""
        return SubsystemState.READY, "IO module qualified and reporting", ""

    def _on_inference_property_changed(self, name: str, value, _):
        if name == InferenceModel.LIVE_POSE_STATS and value is not None:
            # Windowed timing from the pose process, folded into the session
            # counters the operator panel and the metadata read.
            pose_count, mean_ms, max_ms, e2e_mean_ms, e2e_max_ms = value
            self._session_telemetry.record_inference(
                pose_count, mean_ms, max_ms,
                sensor_to_result_mean_ms=e2e_mean_ms,
                sensor_to_result_max_ms=e2e_max_ms)
            return
        if name == InferenceModel.POSE_FILES_FAILED:
            session_id, error = value
            message = (
                f"The live poses of {session_id} could not be written, so its pose files are "
                f"incomplete. Live pose and the recording continue.\n{error}"
            )
            if session_id == self._recording_session.session_id:
                self._session_data_recorder.set_source_result("pose", failure=message)
            self.on_error("Live pose files failed", message)
            return
        if name == InferenceModel.LIVE_RESULTS_FAILED:
            self.on_error(
                "Live pose results stopped",
                "No live pose results are arriving. Whatever waits for them, such as pellet "
                "detection, does not work until they return. Video and the saved poses are "
                f"not affected.\n{value}",
            )
            return
        if name == InferenceModel.STATUS:
            new_is_live = value == InferenceStatus.live
            if new_is_live:
                self._p_inference_live_begin = time.perf_counter()
                # Acquisition starts before inference is ready - the model
                # still has to load - so counting both from capture start
                # charged inference for the couple of seconds it did not
                # exist. The preview panel read 74% rising to 96% on a run
                # that dropped nothing, and carried an 8.5 s end-to-end max
                # from the first frame through the warming pipeline. Rebase
                # here so the percentage measures the two running together.
                # A recording owns the counters from its first frame until it
                # is finalized, so this never moves a session's baseline. That
                # includes Stopping: the pose process handles EOF_RECORDING
                # and comes straight back to live while the session is still
                # being saved, and rebasing there zeroed the saved figures.
                if self._recording_session.status not in {
                    SessionRecordingStatus.RECORDING,
                    SessionRecordingStatus.STOPPING,
                    SessionRecordingStatus.ANALYZING,
                }:
                    self._begin_session_telemetry()
            elif value == InferenceStatus.stopped:
                current = self._acquisition.subsystems.get(
                    SubsystemId.LIVE_INFERENCE
                )
                if (
                    self._acquisition.started
                    and not self._acquisition.stopping
                    and current is not None
                    and current.state is SubsystemState.READY
                ):
                    reason = "live inference stopped unexpectedly"
                    # The pose process's own reason, when it gave one. Its
                    # traceback is in the log, but this is what the status
                    # panel, the degraded tooltip and the Record refusal show.
                    cause = getattr(self._inference, "pose_process_error", None)
                    if cause:
                        reason = f"{reason}: {cause}"
                    self._set_subsystem_status(
                        SubsystemId.LIVE_INFERENCE,
                        SubsystemState.FAILED,
                        error=reason,
                    )
                    self._handle_recording_subsystem_failure(
                        SubsystemId.LIVE_INFERENCE,
                        reason,
                    )
                    # As a pose watchdog timeout would. A pose process that
                    # exits is caught within a poll of the message loop, and
                    # stopping it unregisters that watchdog before it can fire,
                    # so without this a crash while live raised no alert.
                    self.on_error(
                        "Hardware subsystem failure",
                        f"{reason}. Unrelated hardware remains running; Record is "
                        "blocked until the required subsystem is ready.",
                    )

            if new_is_live or value == InferenceStatus.intersession:
                self._analysis.watchdog_monitor.register_watchdog(
                    WatchdogItems.POSE_PROCESS, lambda: self._inference.watchdog_pose_process_perf_c)
            else:
                self._analysis.watchdog_monitor.unregister_watchdog(WatchdogItems.POSE_PROCESS)

            for camera in self._reach_cameras:
                camera.display_dots_detection = new_is_live
            self._update_status_text_overlay()
        elif name == InferenceModel.MODEL_LOCATION:
            if value:
                try:
                    # Routed by backend, not pinned to DeepLabCut: this
                    # reported every YOLO model as broken, an error dialog
                    # on every start for a model that then ran correctly.
                    pre_validate_model(value)
                except Exception as err:
                    self.on_error("Pose model pre-validate failed",
                                  f"\nModel at {value} failed pre-validate:\n\n{err}")

    def _live_tracking_anchor(self, boundary: SessionBoundary) -> FrameTimelineAnchor:
        """Place live pose frames on the session clock.

        Pose responses number frames from the first recorded one (the video
        capture's frame_idx_cat), so frame 0 is the frame whose time is
        boundary.start_perf_time. boundary.primary_frame_id is the camera's own
        count since acquisition began; anchoring on it put every sample earlier
        by however long the camera ran before Record.

        The rate is measured once a second of frames carries its own capture
        times (frame_perf_c, host arrival): the rig's cameras deliver 149.9845
        frames per host second for a configured 150, and the configured rate an
        hour in misplaces a frame by 0.37 s.
        """
        primary = self._ordered_reach_cameras(enabled_only=True)[0]
        frame_rate = float(
            primary.active_config.params.get("fps")
            or self._behavior.system_machine.intersession.frame_rate
        )
        latest = self._live_tracking.latest()
        if latest is not None:
            frame_id = latest.primary_frame_ids[-1]
            elapsed = latest.primary_frame_perf_times[-1] - boundary.start_perf_time
            if frame_id >= frame_rate and elapsed > 0:
                frame_rate = frame_id / elapsed
        return FrameTimelineAnchor(0, boundary.start_perf_time, frame_rate)

    def _on_pose_response_ready(self, response: PoseResponse):
        # One row per pose, on this receive thread rather than the Qt thread:
        # the latency record's last pose stage.
        self._session_data_recorder.latency_events.record_live_pose(response, time.perf_counter())
        boundary = self._recording_session.boundary
        if (
            boundary is not None
            and self._recording_session.status
            in {SessionRecordingStatus.RECORDING, SessionRecordingStatus.STOPPING}
        ):
            try:
                sample = LiveTrackingSample.from_pose_response(
                    response,
                    self._live_tracking_anchor(boundary),
                )
                if sample is not None:
                    self._live_tracking.append(sample)
            except (IndexError, TypeError, ValueError) as error:
                logger.warning("Live tracking sample was not buffered: %s", error)
        message = self._coordinates.validate_pose(
            response,
            self._behavior.algorithm.diamond_triangle_config,
            inference_started_perf=self._p_inference_live_begin,
            paused=self._behavior.algorithm.algo_paused,
        )
        if message is not None:
            self.on_error("Diamond not detected or invalid position", message)

    def _on_intertrial_device_message(
        self,
        kind,
        data,
        perf_time: float,
        _wall_time: float,
    ) -> None:
        """Use immediate CAN tone state only when NI confirmation is unavailable."""
        if kind is SystemStatusMessageKind.TONE_STATUS:
            frequency_hz = int(getattr(data, "frequency_hz", 0))
            active = bool(getattr(data, "time_remaining_ms", 0))
            # The board's own mapping rather than a literal. A frequency
            # compared against a copied constant is a comparison that
            # stops being true the moment the devicetree changes, with
            # nothing failing to say so.
            tone2 = active and frequency_hz == tone_confirmation_frequency(
                "tone2")
            rising = tone2 and not self._tone2_status_active
            self._tone2_status_active = tone2
            if not rising or self._nidaq_tone_is_authoritative("tone2"):
                return
            source_index = getattr(data, "index", 0)
            source_perf = (
                float(source_index) / 1e9
                if isinstance(source_index, int) and source_index > 0
                else float(perf_time)
            )
            self._open_pellet_trial_window(source_perf, source="immediate_can_tone")
            return
        if kind is not SystemStatusMessageKind.STIMULUS_INPUTS:
            return
        if isinstance(data, dict):
            tone2 = bool(data.get("tone2", False))
        elif isinstance(data, (tuple, list)) and len(data) >= 2:
            tone2 = bool(data[1])
        else:
            logger.warning("Cannot decode tone-2 state from stimulus input: %r", data)
            return
        rising = tone2 and not self._tone2_active
        self._tone2_active = tone2
        if not rising or self._nidaq_tone_is_authoritative("tone2"):
            return
        if self._tone2_status_active:
            return
        self._open_pellet_trial_window(
            float(perf_time),
            source="legacy_can_gpio",
        )

    def _nidaq_tone_is_authoritative(self, channel: str) -> bool:
        monitor = self._nidaq_signal_monitor
        return bool(
            # A stream that hangs stays the source: it may deliver again, and a
            # trial must not change source under way.
            (monitor.is_running or monitor.is_stalled)
            and any(
                configured.name == channel
                for configured in monitor.configuration.channels
            )
        )

    @property
    def session_telemetry(self) -> SessionTelemetry:
        """Live capture and inference counters for the current session."""
        return self._session_telemetry

    def _on_intertrial_nidaq_tone_edge(
        self,
        *,
        channel: str,
        perf_time: float,
        wall_time: float,
        sample_index: int,
    ) -> None:
        del wall_time
        if channel != "tone2":
            return
        self._open_pellet_trial_window(
            float(perf_time),
            source=f"nidaq:{channel}:sample={sample_index}",
        )

    def _open_pellet_trial_window(self, perf_time: float, *, source: str) -> None:
        attempt = self._pellet_cycles.active_attempt
        if (
            attempt is None
            or self._recording_session.status is not SessionRecordingStatus.RECORDING
        ):
            logger.warning(
                "Tone-2 edge from %s received without an active recorded pellet attempt",
                source,
            )
            return
        with self._intertrial_lock:
            if self._trial_window_start is None:
                self._trial_window_start = (
                    attempt.operation_id,
                    float(perf_time),
                )
                logger.info(
                    "pellet trial tracking window opened: attempt=%s perf=%.6f source=%s",
                    attempt.attempt_label,
                    perf_time,
                    source,
                )

    def _on_intertrial_analysis_result(
        self,
        result: IntertrialAnalysisResult,
    ) -> None:
        request = result.request
        token = self._recording_session.token()
        if (
            token is None
            or token.generation != request.generation
            or token.session_id != request.session_id
            or self._recording_session.status
            not in {
                SessionRecordingStatus.RECORDING,
                SessionRecordingStatus.STOPPING,
                SessionRecordingStatus.ANALYZING,
            }
        ):
            logger.warning(
                "Ignoring stale intertrial result: %s generation=%s active=%s",
                request.attempt_label,
                request.generation,
                token,
            )
            return
        config = self._behavior.algorithm.active_config.session_control
        retry = result.outcome.value in config.behavioral_retry_outcomes
        self._session_data_recorder.persist_trial_tracking(
            self._project_info,
            request,
            result,
        )
        if result.error and (
            set(config.behavioral_retry_outcomes)
            - {TrialOutcome.PELLET_MISSING.value}
        ):
            self._hold_intertrial_resolution(
                request,
                "Trial analysis failed while a behavioral retry rule requires "
                f"the result: {result.error}",
            )
            return
        tone_references, laser_references = (
            self._session_data_recorder.trial_stream_references(
                request.window.start_perf,
                request.window.end_perf,
            )
        )
        can_affect_next_trial = self._pellet_cycles.result_can_control_next_trial(
            request
        )
        try:
            finalized = self._pellet_cycles.finalize_intertrial_result(
                self._project_info,
                result,
                retry=retry,
                apply_protocol_outcome=can_affect_next_trial,
                tone_references=tone_references,
                laser_references=laser_references,
            )
        except (KeyError, RuntimeError) as error:
            logger.error(
                "Ignoring unusable intertrial result for %s: %s",
                request.attempt_label,
                error,
            )
            return

        if (
            self._intertrial_resolution_request is not None
            and self._intertrial_resolution_request.operation_id
            == request.operation_id
        ):
            self._intertrial_resolution_request = None
            self._intertrial_resolution_reason = ""
        self._intertrial_waiting_operations.discard(request.operation_id)

        protocol_shift_handled = self._update_protocol_automatic_shift(
            result,
            finalized,
        )
        if (
            result.reaches
            and can_affect_next_trial
            and not protocol_shift_handled
            and self._behavior.algorithm.active_config.pellet_delivery
            .is_intersession_pellet_shift_enabled
        ):
            response = IntersessionResponse(
                rh_max_vp_list=[
                    Offset3DTuple(*trajectory.closest_offset)
                    for trajectory in result.reaches
                    if not trajectory.consumed
                ],
                food_consumed=result.consumption_count,
                successful_reaches=result.success_count,
                pellets_presented=1,
                total_reaches=result.reach_count,
            )
            self._behavior.system_machine.shift_xyz_handler.put_intersession_response(
                self._project_info,
                response,
            )
        self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)
        self._refresh_intertrial_send_block()
        self._notify_trial_protocol_state()
        self._evaluate_automatic_stop_policy(
            protocol_complete=self._protocol_runner.protocol_complete,
        )
        logger.success(
            "pellet trial analysis finalized: attempt=%s outcome=%s "
            "reaches=%s analysis=%.3fs",
            finalized.attempt_label,
            finalized.outcome.value,
            finalized.reach_count,
            result.analysis_seconds,
        )

    def _update_protocol_automatic_shift(self, result, finalized) -> bool:
        context = finalized.protocol_context or {}
        row_record = context.get("trial_row") or {}
        if row_record.get("position_mode") != "reach_derived_automatic":
            return False
        try:
            row = self._trial_protocol_schedule.row(finalized.trial_id).from_record(
                row_record
            )
            controller = self._automatic_shift_controller(row)
            animal = self._selected_animal
            if animal is None:
                raise RuntimeError("Automatic shift has no selected subject")
            delivery = self._behavior.algorithm.active_config.pellet_delivery
            lane_offset = {
                "center": (0.0, 0.0, 0.0),
                "left": tuple(delivery.lane_left_offset_dcs),
                "right": tuple(delivery.lane_right_offset_dcs),
            }[row.position_lane.value]
            baseline = tuple(
                value + offset
                for value, offset in zip(
                    (animal.pellet_x, animal.pellet_y, animal.pellet_z),
                    lane_offset,
                )
            )
            # The target this trial ran at; the reach offsets are relative to it.
            ran_at = (context.get("compiled_recipe") or {}).get(
                "resolved_dcs_target"
            )
            latest = None
            for index, trajectory in enumerate(result.reaches, start=1):
                latest = controller.add(
                    ReachPositionObservation(
                        reach_id=f"{finalized.attempt_label}:reach-{index}",
                        outcome=("success" if trajectory.consumed else "failure"),
                        closest_offset_dcs=trajectory.closest_offset,
                        pellet_dcs=None if ran_at is None else tuple(ran_at),
                    ),
                    baseline_dcs=baseline,
                ) or latest
            if latest is not None:
                accepted = controller.accept(latest.generation)
                logger.info(
                    "Automatic pellet target generation %s from reaches %s: "
                    "recommended=%s target=%s accepted=%s",
                    latest.generation,
                    latest.reach_ids,
                    latest.recommended_shift_dcs,
                    latest.resolved_target_dcs,
                    accepted is not None,
                )
            return True
        except (KeyError, RuntimeError, TypeError, ValueError):
            logger.exception(
                "Could not update automatic pellet target for %s",
                finalized.attempt_label,
            )
            return True

    def _sync_session_counts_from_results(
        self,
        ledger: PelletTrialLedger,
    ) -> None:
        """Compatibility wrapper around the authoritative controller summary."""
        if ledger is not self._pellet_cycles.ledger:
            self._pellet_cycles.ledger = ledger
        self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)

    def _on_training_plan_property_changed(self, name, value, _):
        logger.debug("plan prop: %s -> %s", name, value)
        if name == "current_phase":
            if value is not None:
                assert isinstance(value, TrainingPhase)
            self._attach_training_phase(value)
            self.property_changed(self.Props.TRAINING_PHASE, value, _)
        else:
            self.property_changed(self.Props.TRAINING_PLAN_PROP, (name, value), _)

    def _on_training_plan_progress_updated(self):
        plan = self._attached_plan
        logger.debug("plan %s progress updated", plan.plan_id)
        prog = plan.serialize_progress()
        animal = self._attached_animal
        assert animal is not None
        animal.training.set_plan_progress(plan.plan_id, prog)
        self._save_animal_metadata(animal, sender="plan-progress-updated")
        self.property_changed(self.Props.TRAINING_PLAN_PROP, None, None)
        self._event_manager.post_event_content(
            ApiEventKind.trainingProgressUpdate, dict(training_phase_id=plan.current_phase.phase_id))

    def _on_training_phase_property_changed(self, name, value, _):
        logger.debug("phase prop: %s -> %s", name, value)
        self.property_changed(self.Props.TRAINING_PHASE_PROP, (name, value), _)

    def _save_animal_metadata(self, animal: AnimalSubject, *, backup_previous: bool = False, sender: str = "na"):
        prev_animals = self._animals  # in case _animals content is copied, we reset it to current animal
        for idx, prev_animal in enumerate(prev_animals):
            if prev_animal.id == animal.id:
                prev_animals[idx] = animal
                break
        dst = Path(self._preferences.animal_location).joinpath(f"{animal.id}.json")
        logger.verbose("Saving %s to %s ; sender=%s", animal, dst, sender)
        if backup_previous and dst.exists():
            now = datetime.now()
            dst.with_suffix(f'.{now.strftime(DATE_TIME_FORMAT)}.json.bak').write_bytes(dst.read_bytes())
        animal.to_file(dst)

    def _create_configuration(
        self,
        *,
        runtime_camera_modes: bool = False,
    ) -> SystemConfiguration:
        loaded_hardware = (
            self._loaded_configuration.hardware
            if self._loaded_configuration is not None
            else HardwareConfiguration(pellet_identifier="CAN")
        )
        hardware_configuration = HardwareConfiguration(
            pellet_identifier=loaded_hardware.pellet_identifier,
            can_enabled=self._hardware.can_enabled,
            pellet_controller_enabled=self._hardware.pellet_controller_enabled,
            nidaq_enabled=self._hardware.nidaq_enabled,
            rfid_reader_enabled=loaded_hardware.rfid_reader_enabled,
            rfid_device=loaded_hardware.rfid_device,
            min_ack_timeout=loaded_hardware.min_ack_timeout,
            board_status_timeout=loaded_hardware.board_status_timeout,
            rehome_after_can_failure=loaded_hardware.rehome_after_can_failure,
            io_module_enabled=loaded_hardware.io_module_enabled,
            io_module_power_max_on_seconds=loaded_hardware.io_module_power_max_on_seconds,
            io_module_analog_divider_ratio=loaded_hardware.io_module_analog_divider_ratio,
            io_module_analog_modes=loaded_hardware.io_module_analog_modes,
        )

        cameras = []
        for camera in self._cameras:
            cameras.append(camera.save_configuration(
                runtime_mode=runtime_camera_modes,
            ))

        inference_configuration = self._inference.save_configuration()
        if self._runtime_live_inference_override is not None and self._loaded_configuration is not None:
            inference_configuration.is_enabled = self._loaded_configuration.inference.is_enabled

        # With a refused NI-DAQ plan the stream runs no channels; the file
        # keeps the operator's own stream, as loaded, for Edit DAQ Ports to fix.
        nidaq_stream = (
            self._loaded_configuration.nidaq_stream
            if self._nidaq_plan_error and self._loaded_configuration is not None
            else self._nidaq_signal_monitor.save_configuration()
        )
        configuration = SystemConfiguration(cameras=cameras,
                                            camera_order=list(self._camera_order_keys),
                                            hardware=hardware_configuration,
                                            inference=inference_configuration,
                                            laser=self._laser.save_configuration(),
                                            nidaq_ports=self._nidaq_ports,
                                            nidaq_stream=nidaq_stream,
                                            behavior=self._behavior.save_configuration(),
                                            persistence=PersistenceConfiguration(output_location=self.output_location))

        return configuration

    def _save_project_metadata(self, project_info: ProjectInfo, *,
                               when: Optional[datetime] = None, session: Optional[int] = -1,
                               caller: str="NA"):
        """Save the given project_info metadata, if session is None : it's main/global metadata"""
        with self._session_publication_lock:
            # Read before _save_metadata reads the live notes: an edit made
            # meanwhile then still counts as unsaved.
            notes_revision = self._notes_revision
            when = when if when is not None else project_info.when
            file_name = project_info.get_metadata_file(session, when)
            logger.verbose(
                "Saving metadata to %s ; caller=%s when=%s sess=%s prj=%s",
                file_name, caller, when, session, project_info,
            )
            if session is not None and session < 0:
                session = project_info.session  # ensure use this one
            if caller in {
                "raw_writers_closed",
                "session_analysis_ended",
                "intertrial_analysis_finished",
                "session_notes_updated",
                "retained_finalization_retry",
            }:
                boundary = self._recording_session.boundary
                if boundary is None or boundary.session_id != project_info.short_id:
                    raise RuntimeError(
                        f"Cannot finalize {project_info.short_id} without a canonical "
                        "recording boundary"
                    )
                if not (
                    math.isfinite(boundary.start_perf_time)
                    and math.isfinite(boundary.start_wall_time)
                ):
                    raise RuntimeError(
                        f"Cannot finalize {project_info.short_id} with a non-finite "
                        "recording boundary"
                    )
                alignment_path = Path(
                    project_info.get_session_path().location
                ) / "streams" / "alignment.json"
                if not alignment_path.is_file():
                    raise RuntimeError(
                        f"Cannot finalize {project_info.short_id}: "
                        "streams/alignment.json is missing"
                    )
                with alignment_path.open(encoding="utf-8") as stream:
                    alignment = json.load(stream)
                alignment_boundary = alignment.get("canonicalBoundary", {})
                if (
                    alignment_boundary.get("startPerfTime")
                    != boundary.start_perf_time
                    or alignment_boundary.get("startWallTime")
                    != boundary.start_wall_time
                ):
                    raise RuntimeError(
                        f"Cannot finalize {project_info.short_id}: canonical "
                        "boundary differs from streams/alignment.json"
                    )
            self._save_metadata(
                project_info, when, file_name, session,
                notes_only=caller == "session_notes_updated",
            )
            if session is not None:
                # Only session metadata carries the live notes.
                self._notes_saved_revision = notes_revision

    @staticmethod
    def _camera_calibration_metadata(camera, calibrated: Mapping[str, str], reasons: Mapping[str, str]) -> Dict[str, Any]:
        """A camera's identity and its place in the active calibration, for hardware.configured.cameras.

        serial is camera_serial's (None without one); inCalibration says the active
        calibration calibrated this camera, so 3D can use it; uncalibratedReason says why
        not otherwise (uncalibrated_reasons), and is None when it is in.
        """
        return {
            "serial": camera_serial(camera.active_config),
            "cameraId": None if camera.camera_id is None else int(camera.camera_id),
            "inCalibration": camera.name in calibrated,
            "uncalibratedReason": None if camera.name in calibrated else reasons.get(camera.name),
            # Display only; the camera is its id (the key) and its serial.
            "nickname": camera.nickname,
            "role": "stimulation" if camera.camera_id == CameraId.Camera3 else "reach",
        }

    def _save_metadata(
        self,
        project: ProjectInfo,
        when: datetime,
        file_name: str,
        session: Optional[int] = -1,
        *,
        notes_only: bool = False,
    ):
        """Build and publish a metadata document; see notes_only.

        A session document is built from live model state, which is the
        session's own only until the next one is set up. A notes save comes
        later (as late as the next Record), so with notes_only it republishes
        the session's last document with only the notes changed: rebuilt, it
        carried the next session's protocol, stimulus profiles and laser
        configuration into this one.
        """
        previous = self._session_metadata_document
        if (
            notes_only
            and session is not None
            and previous is not None
            and previous.get("sessionId") == project.short_id
        ):
            out = {**previous, "notes": self.notes or ""}
        else:
            if notes_only and session is not None:
                logger.warning(
                    "No published document for %s; its notes save rebuilds it "
                    "from the current state",
                    project.short_id,
                )
            out = self._metadata_document(project, when, file_name, session)
        if session is not None:
            self._session_metadata_document = out
        self._publish_metadata(out, when, file_name, session)

    def _metadata_document(
        self,
        project: ProjectInfo,
        when: datetime,
        file_name: str,
        session: Optional[int],
    ) -> Dict[str, Any]:
        when_as_utc = when.astimezone(timezone.utc)
        metadata_generation_id = (
            f"acquisition-{when_as_utc.timestamp()}"
            if session is None
            else self._recording_session.metadata_generation_id
            or f"{project.short_id}-g{getattr(project, 'session_generation', 0)}"
        )
        boundary = self._recording_session.boundary
        if boundary is not None and boundary.session_id == project.short_id:
            session_boundary = boundary.to_metadata()
        else:
            session_boundary = None
        configuration = asdict(self._create_configuration(
            runtime_camera_modes=True,
        ))
        camera_match = self._camera_match()
        calibrated, reasons = camera_match.calibrated, camera_match.reasons
        hardware_configured = {
            "canEnabled": self._hardware.can_enabled,
            "pelletControllerEnabled": self._hardware.pellet_controller_enabled,
            "nidaqEnabled": self._hardware.nidaq_enabled,
            "laserBackend": self._laser.configuration.backend,
            "liveInferenceEnabled": self._inference.is_enabled,
            "pelletFirmwareCompatibility": self._hardware.firmware_compatibility,
            "cameras": {
                camera.name: {
                    **_camera_configured_metadata(camera),
                    **self._camera_calibration_metadata(camera, calibrated, reasons),
                }
                for camera in self._cameras
            },
            # Left to right as seen from behind the mount, and whether the operator confirmed it.
            "cameraOrder": self._camera_order_metadata(),
            # Beside the cameras, not in them: the calibration is the stereo pair's.
            "calibration3d": self._calibration3d_metadata(),
        }
        runtime_final = self._acquisition.subsystems.snapshot()

        if session is None:
            out = {
                "metadataSchemaVersion": METADATA_SCHEMA_VERSION,
                "metadataGenerationId": metadata_generation_id,
                "scope": "acquisition",
                "createdUtc": when_as_utc.timestamp(),
                "serialNumber": self._preferences.serial_number or "",
                "appVersion": self._app_version,
                "hardware": {
                    "configured": hardware_configured,
                    "runtime": _compact_subsystem_snapshot(runtime_final),
                },
                "configuration": configuration,
            }
        else:
            session_dir = Path(file_name).parent
            artifacts = {
                "alignment": _metadata_reference(
                    session_dir / "streams" / "alignment.json",
                    relative_to=session_dir,
                ),
                "trialSummary": _metadata_reference(
                    session_dir / "streams" / "trial_summary.json",
                    relative_to=session_dir,
                ),
            }
            out = {
                "metadataSchemaVersion": METADATA_SCHEMA_VERSION,
                "metadataGenerationId": metadata_generation_id,
                "scope": "session",
                "sessionId": project.short_id,
                "sessionIndex": session,
                "createdUtc": when_as_utc.timestamp(),
                "serialNumber": self._preferences.serial_number or "",
                "appVersion": self._app_version,
                "boundary": session_boundary,
                "animal": self._recording_session.animal_snapshot,
                "notes": self.notes or "",
                "counts": {
                    "presented": self._behavior.algorithm.pellets_presented,
                    "reaches": self._behavior.algorithm.pellet_reaches,
                    "successfulReaches": self._behavior.algorithm.successful_reaches,
                    "consumed": self._behavior.algorithm.pellets_consumed,
                },
                "recording": {
                    "status": self._recording_session.status.value,
                    "stopReason": (
                        None
                        if self._recording_ending_reason is RecordingEndingReason.NA
                        else self._recording_ending_reason.value
                    ),
                    "dataComplete": self._recording_session.data_complete,
                    "dataErrors": list(self._recording_session.data_errors),
                    "analysisDurationSeconds": (
                        self._recording_session.analysis_duration_seconds
                    ),
                    "firstPelletDeliveryOffsetSeconds": (
                        project.first_pellet_delivery_offset
                    ),
                    "firstPelletPresentationOffsetSeconds": (
                        project.first_pellet_presentation_offset
                    ),
                    "endActions": [
                        dict(action)
                        for action in self._recording_session.end_actions
                    ],
                    "estops": [
                        dict(estop)
                        for estop in self._recording_session.estops
                    ],
                    "stepperFaults": [
                        dict(fault)
                        for fault in self._recording_session.stepper_faults
                    ],
                    "storage": dict(
                        self._recording_session.storage_telemetry
                    ),
                    "internalError": self.internal_error_diagnostic,
                },
                "stopPolicy": (
                    None
                    if self._session_stop_policy is None
                    else dataclasses.asdict(
                        self._session_stop_policy.configuration
                    )
                ),
                "protocolSchedule": list(self._trial_protocol_schedule.to_records()),
                "stimulusProfileLibrary": (
                    self._stimulus_profile_repository.library.to_record()
                ),
                "orderedProtocol": (
                    None
                    if self._selected_ordered_protocol is None
                    else self._selected_ordered_protocol.to_record()
                ),
                "stopResult": (
                    None
                    if self._session_stop_evaluation is None
                    else {
                        "decision": self._session_stop_evaluation.decision.value,
                        "reason": (
                            None
                            if self._session_stop_evaluation.reason is None
                            else self._session_stop_evaluation.reason.value
                        ),
                        "triggeredReasons": [
                            reason.value
                            for reason in (
                                self._session_stop_evaluation.triggered_reasons
                            )
                        ],
                        "requestedPerfTime": (
                            self._session_stop_evaluation.requested_perf_time
                        ),
                        "timeoutSeconds": (
                            self._session_stop_evaluation.timeout_seconds
                        ),
                    }
                ),
                "hardware": {
                    "configured": hardware_configured,
                    # Connect, disconnect, fault and recovery events since Record.
                    "events": [
                        dict(event)
                        for event in self._recording_session.hardware_events
                    ],
                    "atRecord": _compact_subsystem_snapshot(
                        self._recording_session.hardware_status_at_record
                    ),
                    "changesAtFinalize": _subsystem_snapshot_changes(
                        self._recording_session.hardware_status_at_record,
                        runtime_final,
                    ),
                },
                "configuration": configuration,
                "artifacts": artifacts,
                # What the operator watched during the recording, kept so the
                # same numbers can be read back from the session rather than
                # only having existed on screen. Taken as the session was
                # finalized: a notes save rewrites this file later, by when
                # the counters may have been rebased for preview.
                "capture": (
                    self._session_telemetry.summary()
                    if self._recording_session.capture_telemetry is None
                    else self._recording_session.capture_telemetry
                ),
                # The latency record's status: per-loop completeness, the
                # clock fits it used, and why anything is missing.
                "latency": dict(self._latency_status),
            }
            if is_simulation():
                # Marks the session so simulated data is never taken for a recording.
                out["simulation"] = {
                    "enabled": True,
                    "bus": os.environ.get("REACHAQ_SIM_BUS"),
                    "backends": {
                        "camera": "sim", "nidaq": "simulated",
                        "laser": "simulated", "can": "emulation",
                    },
                }
        return _metadata_without_nonfinite_numbers(out)

    def _publish_metadata(
        self,
        out: Dict[str, Any],
        when: datetime,
        file_name: str,
        session: Optional[int],
    ) -> None:
        when_as_utc = when.astimezone(timezone.utc)
        json_path = Path(file_name + ".json")
        yaml_path = Path(file_name + ".yaml")
        session_dir = None if session is None else Path(file_name).parent
        generation_id = str(
            out.get("metadataGenerationId") or f"acquisition-{when_as_utc.timestamp()}"
        )
        # Serialize both representations before publishing either one. This
        # preserves the previous pair if either encoder rejects the snapshot;
        # the generation ID detects the narrower power-loss window between the
        # two atomic replacements.
        json_text = json.dumps(
            out,
            cls=SystemConfigurationJSONEncoder,
            allow_nan=False,
            sort_keys=True,
        ) + "\n"
        yaml_text = yaml.dump(
            out,
            Dumper=SystemConfigurationDumper,
            sort_keys=False,
        )
        atomic_publish_file(
            json_path,
            lambda path: path.write_text(json_text, encoding="utf-8"),
            session_dir=session_dir,
            generation_id=generation_id,
            validate=lambda path: json.loads(path.read_text(encoding="utf-8")),
        )

        atomic_publish_file(
            yaml_path,
            lambda path: path.write_text(yaml_text, encoding="utf-8"),
            session_dir=session_dir,
            generation_id=generation_id,
            validate=lambda path: yaml.safe_load(path.read_text(encoding="utf-8")),
        )
        if session_dir is not None:
            stream_manifest_path = session_dir / "streams" / "stream_manifest.json"
            manifest_files = [json_path, yaml_path, stream_manifest_path]
            manifest = {
                "schemaVersion": 1,
                "metadataGenerationId": generation_id,
                "authoritativeMetadata": json_path.relative_to(session_dir).as_posix(),
                "files": [
                    file_manifest_entry(path, relative_to=session_dir)
                    for path in manifest_files
                    if path.is_file()
                ],
            }
            # This is deliberately last: its presence declares that the current
            # auxiliary generation reached its authoritative metadata publish.
            atomic_write_json(
                session_dir / "manifest.json",
                manifest,
                session_dir=session_dir,
                generation_id=generation_id,
            )

    #

    def _handle_rpc_service_command(self, request: ApiCommandRequest) -> ApiCommandRequestResponse:
        logger.notice("RPC command: %s ; nonce=%s", request.command, request.nonce)
        logger.debug("RPC cmd=%s custom=%s data=%s", request.command, request.custom_command, request.data)
        data = None
        error_message = None
        error_code = ApiCommandRequestErrorKind.NONE
        try:
            rsp = self.__handle_rpc_service_command(request)
        except Exception as err:
            logger.exception("RPC command %s exception: %s", request.command, err)
            result = ApiCommandRequestResult.EXCEPTION
            error_code = ApiCommandRequestErrorKind.COMMAND_ERROR
            error_message = f"Exception executing {request.command}: {type(err)} -> {err}"
        else:
            if isinstance(rsp, ApiCommandRequestResponse):
                return dataclasses.replace(rsp, command=request.command, nonce=request.nonce)
            if isinstance(rsp, ApiCommandRequestResult):
                result = rsp
            elif any(map(lambda x: rsp is x,
                         (None, True, False))):  # to not have to create/return it for all possible request
                if rsp is not False:
                    result = ApiCommandRequestResult.SUCCESS
                else:
                    result = ApiCommandRequestResult.FAILED
                    error_code = ApiCommandRequestErrorKind.COMMAND_ERROR
                    error_message = f"Command request {request.command} failed"
            else:
                result = ApiCommandRequestResult.SUCCESS
                data = rsp

        return ApiCommandRequestResponse(
            nonce=request.nonce,
            command=request.command,
            result=result,
            data=data,
            error_code=error_code,
            error_message=error_message,
        )

    def _handle_rpc_async_command(self, request: ApiCommandRequest, func) -> ApiCommandRequestResult:
        def execute():
            try:
                res = func()
            except BaseException as err:
                logger.exception("Failure during async execution of RPC command %s: %s", request.command, err)
                res = None
                has_err = err
            else:
                has_err = None
            rpc = self._rpc_service
            if rpc is None:
                # service gone
                return
            if has_err is not None:
                result = ApiCommandRequestResult.EXCEPTION
                error_code = ApiCommandRequestErrorKind.SYSTEM_ERROR
                error_message = f"{has_err}"
            else:
                if res is None:
                    res = True
                if res is True:
                    result = ApiCommandRequestResult.SUCCESS
                    error_code = ApiCommandRequestErrorKind.NONE
                    error_message = None
                else:
                    result = ApiCommandRequestResult.FAILED
                    error_code = ApiCommandRequestErrorKind.COMMAND_ERROR
                    error_message = f"{request.command} failed (result=False)"
            #
            message = ApiCommandRequestResponse(
                result=result,
                command=request.command,
                nonce=request.nonce,
                error_code=error_code,
                error_message=error_message,
            )
            rpc.send_command_result(message)

        #
        th = threading.Thread(target=execute, daemon=True, name=f"Handle-{func}")
        th.start()
        return ApiCommandRequestResult.PENDING_WITH_NOTIFICATION

    def __handle_rpc_service_command(self, request: ApiCommandRequest) -> Optional[
        Union[bool, ApiCommandRequestResponse, ApiCommandRequestResult, Any]]:
        cmd = request.command
        rsp = None  # let caller handle it
        if cmd == ApiCommand.START_ACQUISITION:
            # Starting acquisition connects the pellet board, which homes the stage: as for
            # every motion command (remote_commands), the caller confirms it in data.confirm.
            data = request.data if isinstance(request.data, dict) else {}
            if "motion" not in (data.get("confirm") or ()):
                return ApiCommandRequestResponse(
                    result=ApiCommandRequestResult.FAILED,
                    nonce=request.nonce,
                    command=cmd,
                    error_code=ApiCommandRequestErrorKind.COMMAND_ERROR,
                    error_message=(
                        "START_ACQUISITION needs confirmation: motion (data: {\"confirm\": [\"motion\"]}); "
                        "starting acquisition connects the pellet board, which homes the stage"
                    ),
                )
            return self._handle_rpc_async_command(request, self.capture_start)

        elif cmd == ApiCommand.STOP_ACQUISITION:
            # As the GUI: System Mode cannot change while a session runs. This
            # stopped a recording by aborting it, deleting the session.
            recording_status = self._recording_session.status
            if recording_status is not SessionRecordingStatus.READY:
                return ApiCommandRequestResponse(
                    result=ApiCommandRequestResult.FAILED,
                    nonce=request.nonce,
                    command=cmd,
                    error_code=ApiCommandRequestErrorKind.COMMAND_ERROR,
                    error_message=(
                        f"A session is {recording_status.value}; stop it and "
                        "wait for it to be saved before stopping acquisition"
                    ),
                )
            return self._handle_rpc_async_command(request, self.capture_stop)

        elif cmd == ApiCommand.USER_DEFINED:
            # The operator commands (reachaq-ctl): remote_commands.COMMANDS by customCommand.
            from reachaq.app.model.remote_commands import handle_remote_command
            return handle_remote_command(self, request)

        elif cmd == ApiCommand.GET_CONFIGURATION:
            project_info = self._project_info
            if project_info is None:
                raise RuntimeError("No current project info")
            prefs = self._preferences
            return ApiSystemConfiguration(
                application_version=self._app_version,
                device_id=project_info.device_id,
                configuration_location=self._loaded_config_dir_path.as_posix(),
                data_location=self._output_location,
                animal_location=prefs.animal_location,
                log_location=prefs.log_location,
                inference_model=self._inference.model_location,
            )

        elif cmd == ApiCommand.GET_STATUS:
            return self._make_api_system_status_payload()

        elif cmd == ApiCommand.NONE:
            pass

        else:
            rsp = ApiCommandRequestResponse(
                result=ApiCommandRequestResult.UNRECOGNIZED,
                nonce=request.nonce,
                command=cmd,
                error_code=ApiCommandRequestErrorKind.COMMAND_ERROR,
                error_message=f"Unknown/Unhandled request command: {cmd!r}"
            )
        return rsp

    def _send_api_system_status(self):
        system_status = self._make_api_system_status_payload()
        self._event_manager.post_event_content(
            kind=ApiEventKind.systemStatus,
            data=dataclasses.asdict(system_status),
        )

    def _make_api_system_status_payload(self) -> ReachAQSystemStatus:
        hard = self._hardware
        algo = self._behavior.algorithm
        project = self._project_info
        if project is None:
            project = self.make_project_info()
        animal = self._selected_animal
        plan = self._attached_plan
        phase = None if plan is None else plan.current_phase
        return ReachAQSystemStatus(
            schema_version=1,
            acquisition_state=self._status.value,
            recording_state=self._recording_session.status.value,
            synchronization_ready=not any(
                "camera" in blocker.lower()
                for blocker in self._acquisition.subsystems.recording_blockers()
            ),
            animal=None if animal is None else animal.to_api_status(),
            project={
                "dayPath": project.get_day_path()[0],
                "sessionIndex": project.session,
                "sessionId": project.short_id,
            },
            subsystems=self._acquisition.subsystems.snapshot(),
            pellet_device={
                "connected": hard.connected,
                "position": self._offset_record(hard.last_dcs_position),
                "sendPosition": self._offset_record(hard.last_dcs_set_position),
                "loadArm": hard.load_arm_position,
                "coverArm": hard.cover_arm_position,
            },
            session_counts={
                "reaches": algo.pellet_reaches,
                "presented": algo.pellets_presented,
                "success": algo.successful_reaches,
                "consumed": algo.pellets_consumed,
            },
            protocol={
                "selected": None if plan is None else plan.plan_id,
                "phase": None if phase is None else phase.phase_id,
                "complete": self._protocol_runner.protocol_complete,
                "automaticAdvance": self._protocol_runner.automatic_advance,
            },
        )

    #

    # pellet machine events

    def _on_trial_protocol_complete(self) -> None:
        logger.success("Selected pellet-trial protocol is complete")
        self.property_changed(
            self.Props.RECORDING_BLOCKERS,
            self.recording_blockers,
            None,
        )
        self._evaluate_automatic_stop_policy(protocol_complete=True)

    def _on_pellet_loading_for_trial(self):
        if self._pellet_cycles.active_attempt is not None:
            operation = self._trial_action_executor.operation
            if operation is not None and operation.state not in operation.TERMINAL:
                try:
                    self._trial_action_executor.execute_phase("retract")
                    self._trial_action_executor.complete("next pellet load began")
                    self._persist_protocol_operation()
                except RuntimeError as error:
                    logger.exception("Could not finalize prepared pellet-trial operation")
                    self._persist_protocol_operation()
                    self._pellet_cycles.finalize_active_hardware_error(
                        get_perf_now(), time.time(), error=str(error),
                    )
            logger.warning(
                "Pellet loading closed an attempt without a pellet-cycle event"
            )
            self._complete_pellet_trial_window(
                get_perf_now(),
                close_reason="next pellet load began",
            )

    def _on_pellet_cycle_completed(self, *, perf_c: float):
        # The retrieval has been dispatched, so the inter-trial interval
        # starts here rather than when the next trial is prepared.
        self._intertrial_send_gate.arm(perf_c)
        operation = self._trial_action_executor.operation
        if (
            operation is not None
            and operation.state not in operation.TERMINAL
        ):
            try:
                self._trial_action_executor.execute_phase("retract")
                self._trial_action_executor.complete("pellet cycle completed")
                self._persist_protocol_operation()
            except RuntimeError as error:
                logger.exception("Could not finalize prepared pellet-trial operation")
                self._persist_protocol_operation()
                self._pellet_cycles.finalize_active_hardware_error(
                    perf_c, time.time(), error=str(error),
                )
        self._complete_pellet_trial_window(
            perf_c,
            close_reason="pellet cycle completed",
        )

    def _complete_pellet_trial_window(
        self,
        perf_c: float,
        *,
        close_reason: str,
    ) -> None:
        active = self._pellet_cycles.active_attempt
        if active is None:
            return
        if self._finalize_attempt_without_its_laser(perf_c):
            self._notify_trial_protocol_state()
            return
        closed = self._pellet_cycles.finish_active(perf_c, time.time())
        if closed is None:
            # Ended meanwhile by a hardware failure, on its own thread.
            return
        with self._intertrial_lock:
            window_start = self._trial_window_start
            self._trial_window_start = None
        config = self._behavior.algorithm.active_config.session_control
        tracking_window = None
        evidence = None
        unavailable_reason = ""
        if window_start is None:
            unavailable_reason = "decoded pellet-board tone-2 rising edge was not observed"
        elif window_start[0] != closed.operation_id:
            unavailable_reason = "tone-2 window belonged to a different pellet operation"
        else:
            boundary = self._recording_session.boundary
            expected_start_frame_id = expected_end_frame_id = None
            if boundary is not None:
                expected_start_frame_id, expected_end_frame_id = (
                    self._live_tracking_anchor(boundary).frame_id_bounds(
                        window_start[1],
                        perf_c,
                    )
                )
            tracking_window = self._live_tracking.window(
                window_start[1],
                perf_c,
                expected_start_frame_id=expected_start_frame_id,
                expected_end_frame_id=expected_end_frame_id,
            )
            pellet_config = self._behavior.algorithm.active_config.pellet_delivery
            evidence = classify_pellet_state(
                tracking_window,
                expected_triangle_pellet_distance=(
                    pellet_config.triangle_pellet_expected_distance
                ),
                misplacement_threshold=(
                    pellet_config.triangle_pellet_diff_too_far_threshold
                ),
            )

        if not config.intertrial_analysis_enabled:
            unavailable_reason = "live intertrial analysis is disabled"
        elif tracking_window is not None and not tracking_window.samples:
            unavailable_reason = "no live tracking samples covered the pellet trial"

        token = self._recording_session.token()
        request = None
        if token is not None and tracking_window is not None and evidence is not None:
            request = IntertrialAnalysisRequest(
                generation=token.generation,
                session_id=token.session_id,
                trial_id=closed.trial_id,
                attempt_id=closed.attempt_id,
                operation_id=closed.operation_id,
                window=tracking_window,
                pellet_state=evidence,
            )
            self._session_data_recorder.persist_trial_tracking(
                self._project_info,
                request,
            )
            self._pellet_cycles.annotate_intertrial_capture(
                self._project_info,
                request,
            )

        if (
            request is not None
            and evidence.presence is PelletPresence.MISSING
        ):
            tone_references, laser_references = (
                self._session_data_recorder.trial_stream_references(
                    tracking_window.start_perf,
                    tracking_window.end_perf,
                )
            )
            retry = (
                TrialOutcome.PELLET_MISSING.value
                in config.behavioral_retry_outcomes
            )
            finalized = self._pellet_cycles.finalize_intertrial_unavailable(
                self._project_info,
                closed,
                perf_time=perf_c,
                wall_time=closed.capture_end_wall_time or time.time(),
                reason="live tracking confirmed pellet absence",
                pellet_presence=evidence.presence.value,
                pellet_misplacement=evidence.misplacement.value,
                window=tracking_window,
                outcome=TrialOutcome.PELLET_MISSING,
                retry=retry,
                tone_references=tone_references,
                laser_references=laser_references,
            )
            self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)
            self._intertrial_waiting_operations.discard(closed.operation_id)
            self._refresh_intertrial_send_block()
            self._notify_trial_protocol_state()
            self._evaluate_automatic_stop_policy(
                protocol_complete=self._protocol_runner.protocol_complete,
            )
            logger.info(
                "pellet trial %s finalized synchronously as missing; retry=%s",
                finalized.attempt_label,
                retry,
            )
            return

        if unavailable_reason:
            tone_references, laser_references = (
                ((), ())
                if tracking_window is None
                else self._session_data_recorder.trial_stream_references(
                    tracking_window.start_perf,
                    tracking_window.end_perf,
                )
            )
            finalized = self._pellet_cycles.finalize_intertrial_unavailable(
                self._project_info,
                closed,
                perf_time=perf_c,
                wall_time=closed.capture_end_wall_time or time.time(),
                reason=f"{close_reason}: {unavailable_reason}",
                pellet_presence=(
                    "unknown" if evidence is None else evidence.presence.value
                ),
                pellet_misplacement=(
                    "unknown" if evidence is None else evidence.misplacement.value
                ),
                window=tracking_window,
                outcome=(
                    TrialOutcome.UNSCORED
                    if not config.intertrial_analysis_enabled
                    else TrialOutcome.INCOMPLETE
                ),
                tone_references=tone_references,
                laser_references=laser_references,
            )
            self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)
            self._notify_trial_protocol_state()
            self._evaluate_automatic_stop_policy(
                protocol_complete=self._protocol_runner.protocol_complete,
            )
            logger.warning(
                "pellet trial %s finalized without trajectory analysis: %s",
                finalized.attempt_label,
                unavailable_reason,
            )
            return

        if request is None:
            return
        must_wait = (
            config.intertrial_progression_mode
            == AnalysisProgressionMode.WAIT.value
            or config.automatic_protocol_advance_enabled
            or self._behavior.algorithm.active_config.pellet_delivery
            .is_intersession_pellet_shift_enabled
            or bool(
                set(config.behavioral_retry_outcomes)
                - {TrialOutcome.PELLET_MISSING.value}
            )
        )
        if must_wait:
            self._intertrial_waiting_operations.add(request.operation_id)
            estimate = self._intertrial_analysis.timing_estimate(
                tracking_window.end_perf - tracking_window.start_perf
            )
            self._send_block_reasons.set(
                INTERTRIAL_ANALYSIS_BLOCK_NAME,
                "waiting for pellet trial analysis; " + estimate.display_text,
            )
        if not self._intertrial_analysis.submit(request):
            self._intertrial_waiting_operations.discard(request.operation_id)
            if must_wait:
                self._hold_intertrial_resolution(
                    request,
                    "Intertrial analysis queue is full. Retry this analysis, "
                    "continue without its result, Stop, or Abort.",
                )
                return
            self._refresh_intertrial_send_block()
            tone_references, laser_references = (
                self._session_data_recorder.trial_stream_references(
                    tracking_window.start_perf,
                    tracking_window.end_perf,
                )
            )
            finalized = self._pellet_cycles.finalize_intertrial_unavailable(
                self._project_info,
                closed,
                perf_time=perf_c,
                wall_time=closed.capture_end_wall_time or time.time(),
                reason="intertrial analysis queue was full",
                pellet_presence=evidence.presence.value,
                pellet_misplacement=evidence.misplacement.value,
                window=tracking_window,
                tone_references=tone_references,
                laser_references=laser_references,
            )
            self._pellet_cycles.sync_behavior_counts(self._behavior.algorithm)
            logger.error(
                "Intertrial analysis queue full; attempt %s was not analyzed",
                finalized.attempt_label,
            )
        self._notify_trial_protocol_state()

    def _on_pellet_sending(self, *, perf_c: float, context: str):
        algo = self._behavior.algorithm
        if self._trial_ledger is None or not algo.is_in_session:
            return
        wall_time = time.time()
        with self._intertrial_lock:
            self._trial_window_start = None
        shift = self._behavior.system_machine.shift_xyz_handler
        with self._trial_protocol_lock:
            operation = self._trial_action_executor.operation
            if self._selected_ordered_protocol is not None:
                if operation is None:
                    raise RuntimeError("Ordered protocol SEND has no prepared operation")
                self._trial_action_executor.bind_send(
                    operation.recipe.operation_id,
                    operation.recipe.session_generation,
                    context,
                )
            attempt = self._pellet_cycles.begin_send(
                perf_c,
                wall_time,
                operation_id=context,
                pellet_position=self._offset_record(
                    self._hardware.last_dcs_set_position
                ),
                planned_shift=self._offset_record(shift.last_shift_xyz),
                applied_shift=self._offset_record(shift.last_processed_shift_xyz),
                protocol_context=self._current_trial_protocol_context(
                    self._pellet_cycles.planned_trial_id
                ),
            )
            self._persist_protocol_operation()
        self._notify_trial_protocol_state()
        logger.info(
            "pellet trial attempt started: session=%s attempt=%s context=%s",
            self._trial_ledger.session_id,
            attempt.attempt_label,
            context,
        )

    def _on_hardware_command_failed(self, failure: CanFailure) -> None:
        """Finalize the matching physical pellet attempt as a hardware error."""
        operation = self._trial_action_executor.operation
        if self._is_refused_trial_stimulus(failure, operation):
            # The trial's board STIM pulse goes out after the pellet, under its
            # own token: a refused one fails the attempt it belongs to, as a
            # refused send does.
            failure = dataclasses.replace(
                failure, context=self._pellet_cycles.active_attempt.operation_id)
        if (
            operation is not None
            and operation.state not in operation.TERMINAL
            and self._trial_action_executor.matches_send_context(failure.context)
        ):
            try:
                self._trial_action_executor.fail(RuntimeError(failure.error))
                self._persist_protocol_operation()
            except RuntimeError:
                logger.exception("Could not fail prepared pellet-trial operation")
        finalized = self._pellet_cycles.finalize_hardware_failure(
            failure,
            in_session=self._behavior.algorithm.is_in_session,
        )
        if failure.category == "board_refusal":
            # Every refusal, in a trial or not (a refused home, a manual move).
            # The main window shows on_error in its footer: it blocks nothing.
            # Last, so the footer ends on this text rather than a log line.
            self.on_error("Pellet command refused", failure.error)
        if finalized is None:
            return
        self._notify_trial_protocol_state()
        self._evaluate_automatic_stop_policy(
            protocol_complete=self._protocol_runner.protocol_complete,
        )

    def _is_refused_trial_stimulus(self, failure: CanFailure, operation) -> bool:
        """A refused board pulse that is the active attempt's hardware_stim3 stimulus."""
        attempt = self._pellet_cycles.active_attempt
        firing = None if operation is None else getattr(operation.recipe, "laser_firing", None)
        return (
            failure.category == "board_refusal"
            and failure.command is SystemCommandKind.PULSE_DIGITAL_OUTPUT
            and attempt is not None
            and firing is not None
            and firing.trigger_route is LaserTriggerRoute.HARDWARE_STIM3
            and self._trial_action_executor.matches_send_context(attempt.operation_id)
        )

    def _on_pellet_sent(
        self,
        *,
        perf_c: Optional[float] = None,
        context: Optional[str] = None,
    ):
        algo = self._behavior.algorithm
        logger.debug("on_pellet_sent: recording=%s in_session=%s",
                     self._recording_session.status, algo.is_in_session)
        if algo.is_in_session:
            ledger = self._trial_ledger
            if ledger is not None and self._pellet_cycles.active_attempt is not None:
                operation = self._trial_action_executor.operation
                if operation is not None and operation.state is PreparedState.SEND_ACCEPTED:
                    try:
                        self._trial_action_executor.acknowledge_presentation(context)
                        self._persist_protocol_operation()
                    except RuntimeError:
                        logger.exception("Pellet acknowledgement did not bind to prepared trial")
                attempt = self._pellet_cycles.acknowledge_presentation(
                    get_perf_now() if perf_c is None else perf_c,
                    time.time(),
                    operation_id=context,
                )
                if attempt is None:
                    return
                if operation is not None:
                    behavior = operation.recipe.requested_row["pellet_behavior"]
                    if behavior in {"send_and_hold", "manual_trial"}:
                        algo.pellet_automation_stop_requested = True
                    elif behavior == "send_then_retract":
                        self._behavior.system_machine.pellet.move_retract(force=True)
                self._notify_trial_protocol_state()
            if ledger is not None:
                # Presentation is acknowledgement-derived immediately. The
                # other three counts update together when this pellet window's
                # live tracking result is finalized.
                algo.pellets_presented = self._pellet_cycles.count(
                    TrialCountBasis.PRESENTED
                )
            self._evaluate_automatic_stop_policy(
                protocol_complete=self._protocol_runner.protocol_complete,
            )

    @staticmethod
    def _offset_record(value):
        return offset_record(value)

    def _current_trial_protocol_context(self, trial_id: Optional[int] = None):
        plan = self._attached_plan
        phase = None if plan is None else plan.current_phase
        ordered = self._selected_ordered_protocol
        if trial_id is None:
            trial_id = self._pellet_cycles.planned_trial_id
        operation = self._trial_action_executor.operation
        prepared = (
            operation is not None
            and operation.recipe.logical_trial_id == trial_id
            and operation.state not in operation.TERMINAL
        )
        return {
            "protocol_id": None if ordered is None else ordered.protocol_id,
            "protocol_revision": None if ordered is None else ordered.revision,
            "training_plan_id": None if plan is None else plan.plan_id,
            "phase_id": None if phase is None else phase.phase_id,
            "automatic_advance": self._protocol_runner.automatic_advance,
            "trial_row": (
                dict(operation.recipe.requested_row)
                if prepared
                else self._trial_protocol_schedule.row(trial_id).to_record()
            ),
            "compiled_recipe": (
                operation.recipe.to_record() if prepared else None
            ),
            "prepared_operation": (
                operation.to_record() if prepared else None
            ),
        }
