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
from reachaq.device.device_interface import PelletBootChain

Row = Tuple[str, str, str]

#: Shown while HardwareModel.pellet_boot_chain is None: disconnected, firmware before 2.4.0,
#: a 2.4.0 board without the stage-0 layout, or no answer (docs/design/hardware-section.md 5.3).
BOOT_CHAIN_NOT_REPORTED = "not reported by host"
#: PelletBootChain.running_build_number: the semver build of the running 2.4.0 image.
_BUILD_NAMES = {0: "release", 1: "migration image"}


def boot_chain_row(hardware) -> Row:
    """The pellet board's boot chain row, from HardwareModel.pellet_boot_chain."""
    chain = read_attr(hardware, "pellet_boot_chain")
    if not isinstance(chain, PelletBootChain):
        return ("boot chain", BOOT_CHAIN_NOT_REPORTED, "unknown")
    parts = ["stage 0 " + ("present" if chain.stage0_present else "absent")]
    if chain.mcuboot_valid:
        mcuboot = "MCUboot valid"
        if chain.descriptor_sequence is not None:
            mcuboot += f" seq {chain.descriptor_sequence}"
        if chain.mcuboot_sha256_prefix:
            mcuboot += f" sha256 {chain.mcuboot_sha256_prefix}"
        parts.append(mcuboot)
    else:
        parts.append("MCUboot invalid")
    build = chain.running_build_number
    if build is not None:
        name = _BUILD_NAMES.get(build)
        parts.append(f"build +{build}" + (f" ({name})" if name else ""))
    status = "read error: incomplete" if chain.read_error else "reported"
    return ("boot chain", " · ".join(parts), status)


def pellet_ready_row(hardware) -> Optional[Row]:
    """HardwareModel.pellet_ready: True only once this connection's HOME was acknowledged.
    None for a model without it."""
    ready = read_attr(hardware, "pellet_ready")
    if ready is None:
        return None
    if ready:
        return ("ready", "connect HOME acknowledged", "ready")
    if read_attr(hardware, "pellet_version"):
        return ("ready", "connecting / homing", "not ready")
    return ("ready", "not connected", "not ready")


def read_attr(obj, name: str, default=None):
    """getattr that also falls back on an ObservableObject, whose __getattr__ raises
    EventsException (not AttributeError) for a name it does not have."""
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


# -- cameras -------------------------------------------------------------


def camera_display_name(camera) -> str:
    """The camera's id with its nickname beside it, as "camera3 (stimCam)"."""
    name = str(read_attr(camera, "name", "") or "camera")
    nickname = str(read_attr(camera, "nickname", "") or "")
    return f"{name} ({nickname})" if nickname and nickname != name else name


def camera_serial_of(camera) -> Optional[str]:
    serial = camera_serial(read_attr(camera, "active_config"))
    if serial:
        return serial
    source = read_attr(camera, "camera_source")
    url = str(read_attr(source, "url", "") or "")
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
        is_primary = read_attr(camera, "is_primary")
        if is_primary is not None:
            parts.append("primary" if is_primary else "secondary")
    else:
        source = read_attr(camera, "camera_source")
        parts.append(str(read_attr(source, "name", "") or read_attr(source, "url", "") or "not bound"))
    binning = read_attr(camera, "effective_capture_binning")
    shape = read_attr(camera, "capture_shape")
    preset = []
    if binning:
        preset.append(f"bin{int(binning)}")
    if isinstance(shape, tuple) and len(shape) == 2 and all(shape):
        rows, cols = shape
        preset.append(f"{int(cols)}x{int(rows)}")
    if preset:
        parts.append(" ".join(preset))
    params = read_attr(read_attr(camera, "active_config"), "params", None) or {}
    if isinstance(params, dict) and params.get("stim_mode") == "stimulation":
        fps = params.get("fps")
        parts.append(f"stim mode{f' {fps} fps' if fps else ''}")
    return " · ".join(parts)


def configured_camera_serials(cameras: Iterable) -> Tuple[Tuple[str, str], ...]:
    """(display name, serial) of every enabled camera that names a Spinnaker serial."""
    out = []
    for camera in cameras:
        if not read_attr(camera, "is_enabled", False):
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
    compatibility = read_attr(hardware, "firmware_compatibility") or {}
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
    ready_row = pellet_ready_row(hardware)
    if ready_row is not None:
        rows.append(ready_row)
    rows.append(boot_chain_row(hardware))
    estop = read_attr(hardware, "pellet_estop")
    if estop:
        event = estop.get("event", estop) if isinstance(estop, dict) else {}
        rows.append(("ESTOP", str((event or {}).get("reason", "") or "stopped"), "ACTIVE · home to clear"))
    else:
        rows.append(("ESTOP", "not active", "clear"))
    position = read_attr(hardware, "last_position")
    stale = bool(read_attr(hardware, "pellet_status_timeout_engaged", False))
    if position is not None:
        try:
            x, y, z = (_format_mm(value) for value in position)
            rows.append(("position", f"X {x} · Y {y} · Z {z} mm", "stale" if stale else "live"))
        except (TypeError, ValueError):
            pass
    configurations = read_attr(hardware, "motor_configurations")
    limits = []
    for axis in "xyz":
        pair = read_attr(configurations, f"{axis}_config")
        config = pair[1] if isinstance(pair, tuple) and len(pair) == 2 else None
        low = read_attr(config, "minimum_position")
        high = read_attr(config, "maximum_position")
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
    index = read_attr(app_model, "active_calibration_index")
    folder = read_attr(app_model, "active_calibration_dir")
    dcs = read_attr(read_attr(app_model, "dcs_state"), "value", None)
    live_3d = read_attr(app_model, "live_3d_enabled")
    rows: List[Row] = []
    if index is not None:
        created = read_attr(index, "created")
        created_text = created.strftime("%Y-%m-%d %H:%M") if hasattr(created, "strftime") else str(created or "?")
        rows.append(("calibration", str(read_attr(index, "id", "?")), f"format {read_attr(index, 'format', '?')}"))
        rows.append(("created", created_text, str(read_attr(index, "verdict", "") or "no verdict")))
        for camera in read_attr(index, "cameras", None) or ():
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
    reasons = read_attr(app_model, "uncalibrated_reasons") or {}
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
    scale = read_attr(read_attr(app_model, "active_calibration_index"), "motor_scale")
    try:
        return None if scale is None else float(scale)
    except (TypeError, ValueError):
        return None


# -- pose ----------------------------------------------------------------


def pose_rows(app_model) -> List[Row]:
    inference = read_attr(app_model, "inference")
    location = str(read_attr(inference, "model_location", "") or "")
    status = read_attr(inference, "status")
    status_text = str(read_attr(status, "name", None) or status or "unknown").lower()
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
