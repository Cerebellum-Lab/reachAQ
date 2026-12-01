"""The Hardware Status panel's rows, built from cached model values only
(docs/design/hardware-section.md). Nothing here calls a device, so a rebuild is cheap and safe
on the GUI thread. Each row is (device, binding / model, status).

Every reader is defensive: the panel must still draw when a model (or a test stub) lacks a
value, so a missing attribute reads as "not reported" rather than failing the whole panel.
"""
from __future__ import annotations

import math
import time
from typing import Iterable, List, Optional, Sequence, Tuple

from reachaq.app.model.calibration_geometry import camera_serial
from reachaq.app.model.hardware_tracking import HardwareEvent

Row = Tuple[str, str, str]

#: Shown until the hardware model reports the board's boot chain (docs/design/hardware-section.md
#: 5.3: the connect-time query belongs to the pellet model, which adds it separately).
BOOT_CHAIN_NOT_REPORTED = "not reported by host"
#: The hardware-model fields that may carry the boot chain; the first one present is shown.
BOOT_CHAIN_FIELDS = ("pellet_boot_chain", "boot_chain")


def boot_chain_text(hardware) -> Optional[str]:
    """The boot chain the hardware model reports, as text, or None when it reports none."""
    for name in BOOT_CHAIN_FIELDS:
        value = _read(hardware, name)
        if value is None or value == "" or value == {}:
            continue
        if isinstance(value, dict):
            return " · ".join(f"{key} {item}" for key, item in value.items() if item not in (None, ""))
        if isinstance(value, (list, tuple)):
            return " -> ".join(str(item) for item in value)
        return str(value)
    return None


def _read(obj, name: str, default=None):
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


# -- cameras -------------------------------------------------------------


def camera_display_name(camera) -> str:
    """The camera's id with its nickname beside it, as "camera3 (stimCam)"."""
    name = str(_read(camera, "name", "") or "camera")
    nickname = str(_read(camera, "nickname", "") or "")
    return f"{name} ({nickname})" if nickname and nickname != name else name


def camera_serial_of(camera) -> Optional[str]:
    serial = camera_serial(_read(camera, "active_config"))
    if serial:
        return serial
    source = _read(camera, "camera_source")
    url = str(_read(source, "url", "") or "")
    if url.lower().startswith("spinnaker://"):
        return url[len("spinnaker://"):].split("?", 1)[0].split("/", 1)[0] or None
    return None


def camera_details(camera) -> str:
    """Serial, sync role, capture preset and stim mode, as far as the camera reports them."""
    parts: List[str] = []
    serial = camera_serial_of(camera)
    if serial:
        parts.append(f"SN {serial}")
        # The role only means anything for a hardware-synchronized Spinnaker camera.
        is_primary = _read(camera, "is_primary")
        if is_primary is not None:
            parts.append("primary" if is_primary else "secondary")
    else:
        source = _read(camera, "camera_source")
        parts.append(str(_read(source, "name", "") or _read(source, "url", "") or "not bound"))
    binning = _read(camera, "effective_capture_binning")
    shape = _read(camera, "capture_shape")
    preset = []
    if binning:
        preset.append(f"bin{int(binning)}")
    if isinstance(shape, tuple) and len(shape) == 2 and all(shape):
        rows, cols = shape
        preset.append(f"{int(cols)}x{int(rows)}")
    if preset:
        parts.append(" ".join(preset))
    params = _read(_read(camera, "active_config"), "params", None) or {}
    if isinstance(params, dict) and params.get("stim_mode") == "stimulation":
        fps = params.get("fps")
        parts.append(f"stim mode{f' {fps} fps' if fps else ''}")
    return " · ".join(parts)


def configured_camera_serials(cameras: Iterable) -> Tuple[Tuple[str, str], ...]:
    """(display name, serial) of every enabled camera that names a Spinnaker serial."""
    out = []
    for camera in cameras:
        if not _read(camera, "is_enabled", False):
            continue
        serial = camera_serial_of(camera)
        if serial:
            out.append((camera_display_name(camera), serial))
    return tuple(out)


# -- pellet stage --------------------------------------------------------


def _format_mm(value) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{value:.2f}" if math.isfinite(value) else "—"


def pellet_rows(
    hardware,
    *,
    can_state: Optional[dict] = None,
    motor_scale: Optional[float] = None,
) -> List[Row]:
    """The pellet board's link, capabilities, ESTOP, positions, travel and stage scale.

    `can_state` is the last CAN connection state the tracker saw ({state, error})."""
    rows: List[Row] = []
    if can_state:
        rows.append((
            "CAN link",
            str(can_state.get("error", "") or "no error"),
            str(can_state.get("state", "") or "unknown"),
        ))
    compatibility = _read(hardware, "firmware_compatibility") or {}
    if not isinstance(compatibility, dict):
        compatibility = {}
    reported = tuple(compatibility.get("reported_capabilities") or ())
    schema = compatibility.get("wire_schema_version")
    if not reported and schema is None:
        rows.append(("capabilities", "not reported", "unknown"))
    else:
        rows.append((
            "capabilities",
            ", ".join(str(name) for name in reported) or "none",
            "wire schema " + ("?" if schema is None else str(schema)),
        ))
    qualification = str(compatibility.get("qualification_status", "") or "")
    release = str(compatibility.get("hardware_release", "") or "")
    if qualification or release:
        rows.append(("qualification", release or "-", qualification or "unknown"))
    boot_chain = boot_chain_text(hardware)
    rows.append((
        "boot chain",
        boot_chain or BOOT_CHAIN_NOT_REPORTED,
        "reported" if boot_chain else "unknown",
    ))
    estop = _read(hardware, "pellet_estop")
    if estop:
        event = estop.get("event", estop) if isinstance(estop, dict) else {}
        rows.append(("ESTOP", str((event or {}).get("reason", "") or "stopped"), "ACTIVE · home to clear"))
    else:
        rows.append(("ESTOP", "not active", "clear"))
    position = _read(hardware, "last_position")
    stale = bool(_read(hardware, "pellet_status_timeout_engaged", False))
    if position is not None:
        try:
            x, y, z = (_format_mm(value) for value in position)
            rows.append(("position", f"X {x} · Y {y} · Z {z} mm", "stale" if stale else "live"))
        except (TypeError, ValueError):
            pass
    configurations = _read(hardware, "motor_configurations")
    limits = []
    for axis in "xyz":
        pair = _read(configurations, f"{axis}_config")
        config = pair[1] if isinstance(pair, tuple) and len(pair) == 2 else None
        low = _read(config, "minimum_position")
        high = _read(config, "maximum_position")
        if low is None and high is None:
            continue
        limits.append(
            f"{axis.upper()} {'-∞' if low is None else f'{low:g}'}..{'∞' if high is None else f'{high:g}'}"
        )
    rows.append((
        "travel",
        " · ".join(limits) + " mm" if limits else "not configured",
        "from motor config" if limits else "unlimited" if configurations is not None else "not connected",
    ))
    rows.append((
        "stage scale",
        "not calibrated" if motor_scale is None else f"{float(motor_scale):.4f} (3D mm per motor mm)",
        "from active calibration" if motor_scale is not None else "none",
    ))
    return rows


# -- calibration ---------------------------------------------------------


def calibration_rows(app_model) -> Tuple[List[Row], str]:
    """The active 3D calibration and the DCS state, and the panel state ("ok", "warning", "idle")."""
    index = _read(app_model, "active_calibration_index")
    folder = _read(app_model, "active_calibration_dir")
    dcs = _read(_read(app_model, "dcs_state"), "value", None)
    live_3d = _read(app_model, "live_3d_enabled")
    rows: List[Row] = []
    if index is not None:
        created = _read(index, "created")
        created_text = created.strftime("%Y-%m-%d %H:%M") if hasattr(created, "strftime") else str(created or "?")
        rows.append(("calibration", str(_read(index, "id", "?")), f"format {_read(index, 'format', '?')}"))
        rows.append(("created", created_text, str(_read(index, "verdict", "") or "no verdict")))
        for camera in _read(index, "cameras", None) or ():
            if not isinstance(camera, dict):
                continue
            name = str(camera.get("name", "?"))
            serial = camera.get("serial")
            calibrated = camera.get("calibrated", True)
            rows.append((
                f"  {name}",
                f"SN {serial}" if serial else "no serial",
                "calibrated" if calibrated else f"not calibrated: {camera.get('reason', '')}".rstrip(": "),
            ))
    elif folder is not None:
        rows.append(("calibration", str(getattr(folder, "name", folder)), "legacy"))
    else:
        rows.append(("calibration", "none active", "no 3D"))
    reasons = _read(app_model, "uncalibrated_reasons") or {}
    for name, reason in (reasons.items() if isinstance(reasons, dict) else ()):
        rows.append((str(name), "2D only", str(reason)))
    rows.append(("DCS", "coordinate system", dcs or "unknown"))
    if live_3d is not None:
        rows.append(("live 3D", "library setting", "on" if live_3d else "off"))
    # 2D-only cameras are listed, not warned about: a stim camera or a disabled one is never
    # in the calibration, and Record's setup check already judges the cameras selected.
    if dcs == "stale":
        state = "warning"
    elif index is not None or folder is not None:
        state = "ok"
    else:
        state = "idle"
    return rows, state


def active_motor_scale(app_model) -> Optional[float]:
    scale = _read(_read(app_model, "active_calibration_index"), "motor_scale")
    try:
        return None if scale is None else float(scale)
    except (TypeError, ValueError):
        return None


# -- pose ----------------------------------------------------------------


def pose_rows(app_model) -> List[Row]:
    inference = _read(app_model, "inference")
    location = str(_read(inference, "model_location", "") or "")
    status = _read(inference, "status")
    status_text = str(_read(status, "name", None) or status or "unknown").lower()
    if not location:
        return [("pose model", "not configured", status_text)]
    return [("pose model", location, status_text)]


# -- history -------------------------------------------------------------


def history_rows(events: Sequence[HardwareEvent], limit: int = 50) -> List[Row]:
    """The newest `limit` events, newest first, as (time, source, kind: detail)."""
    rows: List[Row] = []
    for event in reversed(tuple(events)[-limit:]):
        rows.append((event.time_text, event.source, f"{event.kind.value}: {event.detail}".rstrip(": ")))
    return rows


def refresh_age_text(refreshed_wall_time: Optional[float]) -> str:
    if refreshed_wall_time is None:
        return "not refreshed yet"
    return f"as of refresh at {time.strftime('%H:%M:%S', time.localtime(refreshed_wall_time))}"
