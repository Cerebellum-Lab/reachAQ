"""Whether the DCS configuration was measured against the active 3D calibration.

DCS (Tools > Calibrate Coordinate System) is measured in the oriented 3D frame of the
calibration active at the time. A new 3D calibration changes that frame, so DCS must be
redone before anything uses DCS-space coordinates again. A format-2 calibration has an id,
which DCS records. A legacy calibration has none: a DCS without an id is taken to fit it,
as before ids existed, but a DCS that records an id was measured in a format-2 motor frame,
which is not the legacy frame, so it is stale under a legacy calibration (after a rollback
to a legacy backup, for example).

A calibration's id is not its only identity: a reference copy made by "Capture reference
images now" has a new id but its parent's fit (library.fit_lineage), so a DCS measured
against any id of that lineage fits it.
"""

import math
from enum import Enum
from typing import Iterable, Optional, Tuple

from reachaq.core.diamond_triangle_config import DiamondTriangleOffsetConfig
from reachaq.inference.multires_calibration.store import CalibrationIndex

#: Why DCS-space coordinates are unusable while DCS is stale, whichever calibration is active:
#: the reason Record is blocked.
STALE_RECORDING_BLOCKER = (
    "Coordinate system out of date: it was measured against a different 3D calibration. "
    "Redo Tools → Calibrate Coordinate System"
)
#: What the operator is told once, as DCS becomes stale.
STALE_NOTICE = f"{STALE_RECORDING_BLOCKER} before running sessions."


def stage_scale_of(index: Optional[CalibrationIndex]) -> Tuple[float, float, float]:
    """The stage scale a DCS measured against the calibration with `index` records: true mm per
    commanded mm along each motor axis. That is the index's stage_axis_scale when it has one
    (a per-axis placement fit), else its motor_scale on every axis; (1, 1, 1) for a legacy
    calibration (None), whose frame was scaled by the board alone and never measured the
    stage. Raises ValueError for a scale that is not positive and finite: moves converted
    with it would go anywhere."""
    if index is None:
        return (1.0, 1.0, 1.0)
    per_axis = getattr(index, "stage_axis_scale", None)
    scale = tuple(float(v) for v in per_axis) if per_axis is not None else (float(index.motor_scale),) * 3
    if len(scale) != 3 or not all(math.isfinite(v) and v > 0 for v in scale):
        raise ValueError(f"calibration {index.id}: stage scale {scale} is not three positive finite numbers")
    return scale


class DcsState(Enum):
    VALID = "valid"
    STALE = "stale"  # measured against another 3D calibration than the active one
    MISSING = "missing"  # none loaded, or not fully valid


def dcs_state(
    cfg: Optional[DiamondTriangleOffsetConfig],
    active_index: Optional[CalibrationIndex],
    same_fit_ids: Iterable[str] = (),
) -> DcsState:
    """The state of `cfg` against the active calibration, whose index is None for a legacy one.

    `same_fit_ids` are other ids with the active calibration's fit (library.fit_lineage); a
    DCS measured against any of them is as valid as one measured against the active id."""
    if cfg is None or not cfg.fully_valid:
        return DcsState.MISSING
    if active_index is None:
        # A recorded id means a format-2 frame, which a legacy calibration is not.
        return DcsState.STALE if cfg.calibration_id is not None else DcsState.VALID
    fits = cfg.calibration_id == active_index.id or cfg.calibration_id in set(same_fit_ids)
    return DcsState.VALID if fits else DcsState.STALE
