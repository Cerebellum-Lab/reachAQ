"""Whether the DCS configuration was measured against the active 3D calibration.

DCS (Tools > Calibrate Coordinate System) is measured in the oriented 3D frame of the
calibration active at the time. A new 3D calibration changes that frame, so DCS must be
redone before anything uses DCS-space coordinates again. A format-2 calibration has an id,
which DCS records. A legacy calibration has none: a DCS without an id is taken to fit it,
as before ids existed, but a DCS that records an id was measured in a format-2 motor frame,
which is not the legacy frame, so it is stale under a legacy calibration (after a rollback
to a legacy backup, for example).

A format-3 calibration's 3D is in the motor frame, so its DCS must say it was measured
there (frame: motor); one measured in a left-right pair frame before that change is stale.

A calibration's id is not its only identity: a reference copy made by "Capture reference
images now" has a new id but its parent's fit (library.fit_lineage), so a DCS measured
against any id of that lineage fits it.
"""

import math
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

import yaml

from reachaq.core.diamond_triangle_config import STAGE_SCALE_BOUND, DiamondTriangleOffsetConfig
from reachaq.core.logging import get_verbose_logger
from reachaq.inference.multires_calibration.library import (
    ACTIVE_FILE, active_id, fit_lineage, library_root, read_settings, settings_path,
)
from reachaq.inference.multires_calibration.store import CalibrationIndex, is_multires_calibration, load_index
from reachaq.inference.triangulation import MOTOR_FRAME_MARKER

logger = get_verbose_logger(__name__)

#: The library setting (calibrations/settings.yaml) that gives the stage scale per motor axis,
#: [x, y, z] true mm per commanded mm, measured on the rig. It replaces the calibration's for
#: every format-2/3 calibration: a similarity fit forces one scale on all three axes, and
#: christielab10's stage is not uniform (2026-11-30: x 0.985, y 0.999, z 0.987).
STAGE_SCALE_SETTING = "stage_axis_scale"
#: Set in the settings stage_scale_of is given, instead of STAGE_SCALE_SETTING, when
#: calibrations/settings.yaml exists but cannot be read: its stage_axis_scale is unknown, and
#: falling back to the calibration's scale would record the wrong one at the next DCS.
SETTINGS_UNREADABLE = "settings_unreadable"

#: Why DCS-space coordinates are unusable while DCS is stale, whichever calibration is active:
#: the reason Record is blocked.
STALE_RECORDING_BLOCKER = (
    "Coordinate system out of date: it was measured against a different 3D calibration. "
    "Redo Tools → Calibrate Coordinate System"
)
#: The reason when DCS was measured against the active format-3 calibration's fit but not in its
#: motor frame: saved by a version that measured in the left-right pair frame (v4.1.0 and earlier).
STALE_FRAME_BLOCKER = (
    "Coordinate system out of date: it was measured by an earlier version, in a different 3D "
    "frame than this calibration's motor frame. Redo Tools → Calibrate Coordinate System"
)
#: Why an ordered protocol cannot record or send a trial while DCS is held off (stale, or live
#: 3D off): its pellet targets (animal base, lanes, training and automatic offsets) are DCS
#: values, and with no DCS to convert them they would be sent as motor positions.
ORDERED_PROTOCOL_DCS_BLOCKER = (
    "The ordered protocol's pellet positions are in the coordinate system, which is "
    "unavailable (out of date, or live 3D is off)"
)
#: Why DCS is held off when its file exists but cannot be used (a stage_scale out of bounds or
#: null, a bad value, unparseable YAML); followed by the file and the error.
DCS_FILE_UNUSABLE = (
    "Coordinate system file cannot be used. Fix it or restore its backup, then reload the configuration"
)
#: What the operator is told once, as DCS becomes stale.
STALE_NOTICE = f"{STALE_RECORDING_BLOCKER} before running sessions."
#: The reason when DCS was measured against the active calibration but records another stage
#: scale than it measures: in practice, saved before the scale was recorded.
STAGE_SCALE_RECORDING_BLOCKER = (
    "Coordinate system out of date: it does not record the stage scale in use (the active 3D "
    f"calibration's, or {STAGE_SCALE_SETTING} in calibrations/settings.yaml). Redo Tools → Calibrate Coordinate System"
)
#: The reason when the active calibration's stage scale cannot be used for moves at all
#: (redoing DCS is refused too); followed by the calibration's own error.
STAGE_SCALE_UNUSABLE = (f"The stage scale is unusable; fix {STAGE_SCALE_SETTING} in calibrations/settings.yaml, "
                        "or make or activate another 3D calibration")


def stage_scale_of(index: Optional[CalibrationIndex],
                   settings: Optional[Mapping] = None) -> Tuple[float, float, float]:
    """The stage scale a DCS measured against the calibration with `index` records: true mm per
    commanded mm along each motor axis. That is the library `settings`' STAGE_SCALE_SETTING
    when it has one (measured on the rig), else the index's stage_axis_scale when it has one
    (a per-axis placement fit), else its motor_scale on every axis; (1, 1, 1) for a legacy
    calibration (None), whose frame was scaled by the board alone and never measured the
    stage, whatever the settings say. Raises ValueError for a scale that is not three finite
    numbers within STAGE_SCALE_BOUND of 1: moves converted with it would go far from where
    they should."""
    if index is None:
        return (1.0, 1.0, 1.0)
    unreadable = (settings or {}).get(SETTINGS_UNREADABLE)
    if unreadable:
        raise ValueError(f"calibrations/settings.yaml cannot be read ({unreadable}), so its {STAGE_SCALE_SETTING} "
                         "is unknown; fix the file and restart")
    if STAGE_SCALE_SETTING in (settings or {}):
        measured = settings[STAGE_SCALE_SETTING]
        # A list of three plain numbers only: not null, a string or booleans, which float()
        # would read as a scale.
        numbers = isinstance(measured, (list, tuple)) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in measured)
        scale = tuple(float(v) for v in measured) if numbers else ()
        if len(scale) != 3 or not all(math.isfinite(v) and abs(v - 1.0) <= STAGE_SCALE_BOUND for v in scale):
            raise ValueError(f"{STAGE_SCALE_SETTING} {measured!r} in calibrations/settings.yaml is not three numbers "
                             f"within {STAGE_SCALE_BOUND} of 1 (true mm per commanded mm, x y z)")
        return scale
    per_axis = getattr(index, "stage_axis_scale", None)
    if per_axis is None and (getattr(index, "capture", None) or {}).get("placement") == "affine":
        # Written before the per-axis scale was recorded: motor_scale is the geometric mean
        # of the axes, wrong on each by the fit's anisotropy.
        logger.warning("calibration %s has an affine stage placement but no per-axis scale; "
                       "using motor_scale %s on every axis", index.id, index.motor_scale)
    scale = tuple(float(v) for v in per_axis) if per_axis is not None else (float(index.motor_scale),) * 3
    if len(scale) != 3 or not all(math.isfinite(v) and abs(v - 1.0) <= STAGE_SCALE_BOUND for v in scale):
        raise ValueError(f"calibration {index.id}: stage scale {scale} is not three numbers within "
                         f"{STAGE_SCALE_BOUND} of 1 (true mm per commanded mm); its stage fit is not usable for moves")
    return scale


def invalid_file_reason(cfg: Optional[DiamondTriangleOffsetConfig]) -> Optional[str]:
    """Why a DCS configuration that loaded is not fully valid (an old version, or a value that
    is not finite), for DCS_FILE_UNUSABLE; None when it is, or when none loaded."""
    if cfg is None or cfg.fully_valid:
        return None
    if cfg.version != cfg.current_config_version:
        return f"version {cfg.version}, expected {cfg.current_config_version}"
    bad = [name for name in ("used_position", "measured_offset", "diamond_coord", "raw_diamond_coord")
           if not all(math.isfinite(v) for v in getattr(cfg, name))]
    return f"{', '.join(bad)} not finite"


class DcsState(Enum):
    VALID = "valid"
    # measured against another 3D calibration than the active one, or recorded another
    # stage scale than the active one measures (a DCS saved before the scale was recorded)
    STALE = "stale"
    MISSING = "missing"  # none loaded, or not fully valid


def dcs_state(
    cfg: Optional[DiamondTriangleOffsetConfig],
    active_index: Optional[CalibrationIndex],
    same_fit_ids: Iterable[str] = (),
    settings: Optional[Mapping] = None,
) -> DcsState:
    """The state of `cfg` against the active calibration, whose index is None for a legacy one.

    `same_fit_ids` are other ids with the active calibration's fit (library.fit_lineage); a
    DCS measured against any of them is as valid as one measured against the active id.

    A DCS that fits by id must also record the stage scale the active calibration measures
    (stage_scale_of): one saved before the scale was recorded reads as (1, 1, 1) and would
    move the stage motor_scale short, so it is stale until redone. So is any DCS when the
    active calibration's scale is unusable."""
    if cfg is None or not cfg.fully_valid:
        return DcsState.MISSING
    if active_index is None:
        # A recorded id means a format-2 frame, which a legacy calibration is not; a legacy
        # calibration never measured the stage, so a recorded scale other than 1 is not its.
        legacy = cfg.calibration_id is None and tuple(cfg.stage_scale) == (1.0, 1.0, 1.0)
        return DcsState.VALID if legacy else DcsState.STALE
    fits = cfg.calibration_id == active_index.id or cfg.calibration_id in set(same_fit_ids)
    if not fits or not _in_frame(cfg, active_index):
        return DcsState.STALE
    return DcsState.STALE if stage_scale_reason(cfg, active_index, settings) else DcsState.VALID


def _in_frame(cfg: DiamondTriangleOffsetConfig, active_index: CalibrationIndex) -> bool:
    """A format-3 calibration's 3D is in the motor frame; a DCS measured in a pair frame is not."""
    return active_index.format < 3 or cfg.frame == MOTOR_FRAME_MARKER


def stale_reason(
    cfg: Optional[DiamondTriangleOffsetConfig],
    active_index: Optional[CalibrationIndex],
    same_fit_ids: Iterable[str] = (),
    settings: Optional[Mapping] = None,
) -> Optional[str]:
    """Why dcs_state is STALE, for the operator (notice, Record blocker, refused moves); None
    when it is not. `settings` are the library settings (stage_scale_of)."""
    if dcs_state(cfg, active_index, same_fit_ids, settings) is not DcsState.STALE:
        return None
    if active_index is not None and (cfg.calibration_id == active_index.id
                                     or cfg.calibration_id in set(same_fit_ids)):
        if not _in_frame(cfg, active_index):
            return STALE_FRAME_BLOCKER
        return stage_scale_reason(cfg, active_index, settings)
    if active_index is None and cfg.calibration_id is None:
        # Stale under a legacy calibration only by recording a scale other than its 1.
        return STAGE_SCALE_RECORDING_BLOCKER
    return STALE_RECORDING_BLOCKER


def stage_scale_reason(cfg: DiamondTriangleOffsetConfig, active_index: CalibrationIndex,
                       settings: Optional[Mapping] = None) -> Optional[str]:
    """Why `cfg`, measured against `active_index`'s fit, cannot convert moves with its stage
    scale; None when it can."""
    try:
        expected = stage_scale_of(active_index, settings)
    except ValueError as error:
        return f"{STAGE_SCALE_UNUSABLE} ({error})"
    if not all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(cfg.stage_scale, expected)):
        return STAGE_SCALE_RECORDING_BLOCKER
    return None


#: Why DCS-valued moves refuse when there is no DCS file at all.
NO_DCS_FILE = "There is no coordinate system file"


def dcs_usability(cfg: Optional[DiamondTriangleOffsetConfig], load_error: Optional[str],
                  active_index: Optional[CalibrationIndex], same_fit_ids: Iterable[str] = (),
                  settings: Optional[Mapping] = None) -> Tuple[DcsState, Optional[str]]:
    """(the state of the DCS file as loaded, why it is STALE or None): the one decision the
    acquisition app (refresh_dcs_state) and the pellet-delivery tool both take.

    A file that exists but cannot be used (`load_error`, from load_config_or_error) or that
    loaded but is not fully valid is STALE with DCS_FILE_UNUSABLE and the reason, never taken
    as no DCS. Otherwise dcs_state and stale_reason decide (calibration id and fit lineage,
    frame, stage scale)."""
    unusable_file = load_error or invalid_file_reason(cfg)
    if unusable_file:
        return DcsState.STALE, f"{DCS_FILE_UNUSABLE} ({unusable_file})"
    return (dcs_state(cfg, active_index, same_fit_ids, settings),
            stale_reason(cfg, active_index, same_fit_ids, settings))


def unreadable_settings(path: Path) -> Optional[str]:
    """Why the library settings file at `path` cannot be read as a mapping; None when it is
    missing, empty, or reads. read_settings gives {} for all of these alike."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as err:
        return f"{type(err).__name__}: {err}"
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as err:
        return f"YAML error: {' '.join(str(err).split())[:200]}"
    if data is None or isinstance(data, dict):
        return None
    return f"not a mapping ({type(data).__name__})"


def stage_scale_settings(root: Path, settings: Optional[Mapping] = None) -> Dict:
    """The stage-scale part of the library settings in `root` (read_settings, or `settings`
    as already read), as stage_scale_of takes it: {STAGE_SCALE_SETTING: value} when set,
    {SETTINGS_UNREADABLE: why} when the file exists but cannot be read, else {}."""
    if settings is None:
        settings = read_settings(root)
    if STAGE_SCALE_SETTING in settings:
        return {STAGE_SCALE_SETTING: settings[STAGE_SCALE_SETTING]}
    if not settings:
        # read_settings gives {} for a missing, empty or unreadable file alike; only the
        # last hides a stage_axis_scale, and a DCS redo would then record the wrong scale.
        unreadable = unreadable_settings(settings_path(root))
        if unreadable:
            return {SETTINGS_UNREADABLE: unreadable}
    return {}


def same_fit_ids(root: Path, index: Optional[CalibrationIndex],
                 cfg: Optional[DiamondTriangleOffsetConfig]) -> Tuple[str, ...]:
    """The ids with the library calibration `index`'s fit (library.fit_lineage): its own
    ancestors with the same sensor/fit.yaml, and the DCS's calibration when `index` is among
    that one's ancestors (a DCS redone on a reference copy, its parent made active again)."""
    if index is None:
        return ()
    ids = fit_lineage(root, index.id)
    measured = None if cfg is None else cfg.calibration_id
    if measured and measured not in ids and index.id in fit_lineage(root, measured):
        ids += (measured,)
    return ids


def active_library_index(config_dir: Path) -> Tuple[Optional[CalibrationIndex], Optional[str]]:
    """(the index of the library's active calibration, None) for a tool that reads the
    library without changing it; index None for a legacy entry, and for an entry whose
    calibration.yaml does not read as a format-2/3 one (is_multires_calibration), as the
    acquisition app takes it too. (None, why) when there is no usable active calibration: no
    active.yaml (the acquisition app imports and activates on its first start; this never
    does), an unreadable pointer, or a format-2/3 index that does not load."""
    root = library_root(Path(config_dir).expanduser())
    if not (root / ACTIVE_FILE).is_file():
        return None, f"there is no active 3D calibration in {root} (start reachAQ once)"
    calibration_id = active_id(root)
    if calibration_id is None:
        return None, f"the active 3D calibration in {root} cannot be read"
    folder = root / calibration_id
    if not is_multires_calibration(folder):
        return None, None  # a legacy calibration: no index
    try:
        return load_index(folder), None
    except Exception as error:
        return None, f"the active 3D calibration {calibration_id} cannot be read: {error}"


def library_dcs_gate(config_dir: Path, dcs_path: Path) -> Tuple[Optional[DiamondTriangleOffsetConfig], Optional[str]]:
    """(the DCS configuration at `dcs_path` if it may convert moves, None) or (None, why not),
    taken against the active calibration of the library under `config_dir` as the acquisition
    app takes it (dcs_usability), for a tool that loads the DCS file on its own: the
    pellet-delivery tool. Live 3D is the acquisition app's own hold and is not part of it.
    The settings are read now; the app reads them at its last calibration load, so after an
    edit of settings.yaml the two agree once the app has reloaded (its DCS records its scale)."""
    cfg, load_error = DiamondTriangleOffsetConfig.load_config_or_error(dcs_path)
    if cfg is None and load_error is None:
        return None, NO_DCS_FILE
    index, unresolved = active_library_index(config_dir)
    if unresolved is not None:
        return None, f"Coordinate system cannot be checked: {unresolved}"
    root = library_root(Path(config_dir).expanduser())
    state, reason = dcs_usability(cfg, load_error, index, same_fit_ids(root, index, cfg), stage_scale_settings(root))
    if state is DcsState.VALID:
        return cfg, None
    return None, reason or STALE_RECORDING_BLOCKER
