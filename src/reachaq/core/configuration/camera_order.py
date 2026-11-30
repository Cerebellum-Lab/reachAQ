"""Camera ids camera1..N, numbered left to right as seen from behind the camera mount.

Every camera's name, the key of its files, metadata, timing columns and every piece of logic, is
its id `camera<position>` in the rig's camera order. The order is SystemConfiguration.camera_order:
camera keys (camera_key: the serial, or "slot<n>" for a camera without one), leftmost first,
which the operator confirms in Preferences. A camera's nickname (CameraConfiguration.nickname) is
for display only, shown beside the id ("camera2 · camera4").

- A configured camera the order does not list follows the listed ones in configuration-slot
  order, and the order is then unconfirmed (a warning, never a Record block).
- Ids are always contiguous: removing a camera renumbers the cameras to its right.
- A session records each camera's id, serial, nickname and slot, so analysis reads the ids of
  the session in hand; calibrations match cameras by serial, never by id.
- The stimulation camera is numbered by its position like any camera. Its role comes from its
  configuration slot (CameraId.Camera3) and its stimulation settings, never from its name.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from reachaq.core.configuration.camera_configuration import CameraConfiguration, CameraId

CAMERA_ID_PATTERN = re.compile(r"camera([1-9][0-9]*)")
STIM_SLOT = CameraId.Camera3


def camera_id_name(position: int) -> str:
    """The id of the camera at 1-based `position` from the left."""
    return f"camera{int(position)}"


def is_camera_id_name(name: str) -> bool:
    return bool(CAMERA_ID_PATTERN.fullmatch(str(name or "")))


def camera_order_position(name: str) -> int:
    """n for camera<n>; names that are not ids sort after every id."""
    match = CAMERA_ID_PATTERN.fullmatch(str(name or ""))
    return int(match.group(1)) if match else 1_000_000


def camera_serial_of(conf: CameraConfiguration) -> Optional[str]:
    """The serial a configuration opens: a Spinnaker camera's host; None otherwise."""
    if str(conf.scheme or "").lower() != "spinnaker":
        return None
    host = str(conf.host or "").strip()
    return host or None


def camera_key(conf: CameraConfiguration) -> str:
    """The key camera_order lists a camera by: its serial, or "slot<n>" without one."""
    return camera_serial_of(conf) or f"slot{int(conf.id)}"


def slot_label(slot) -> str:
    """The name a configuration slot's camera had before ids: left, right, stimCam, camera4..6.

    What a calibration made before ids, which may have no serials, calls that camera.
    """
    slot = CameraId(int(slot))
    return "stimCam" if slot == STIM_SLOT else str(slot)


def legacy_nickname(conf: CameraConfiguration) -> str:
    """The label a camera had before ids: its slot's name, or the stimulation camera's configured one."""
    if conf.id == STIM_SLOT and conf.name and not is_camera_id_name(conf.name):
        return conf.name
    return str(conf.id)


@dataclass(frozen=True)
class CameraOrder:
    """The ids the configuration's cameras get, and whether the operator's order covers them all."""

    ids: Dict[CameraId, str]  # slot -> camera<n>
    keys: Dict[CameraId, str]  # slot -> camera key
    confirmed: bool
    unlisted: Tuple[CameraId, ...] = ()  # configured cameras the order does not list
    missing: Tuple[str, ...] = ()  # keys the order lists that no configured camera has

    def warning(self) -> Optional[str]:
        """Why the order needs the operator's look, or None when it is confirmed."""
        if self.confirmed:
            return None
        if not self.unlisted and not self.missing:
            return "the camera order is not confirmed yet"
        parts = []
        if self.unlisted:
            parts.append("not in the confirmed order: " + ", ".join(
                f"{self.ids[slot]} ({self.keys[slot]})" for slot in self.unlisted))
        if self.missing:
            parts.append("in the order but not configured: " + ", ".join(self.missing))
        return "the cameras changed since the order was confirmed; " + "; ".join(parts)


def assign_camera_ids(cameras: Sequence[CameraConfiguration], order: Sequence[str]) -> CameraOrder:
    """The id of each configured camera: listed ones in `order`, then the rest in slot order."""
    keys = {conf.id: camera_key(conf) for conf in cameras}
    by_key: Dict[str, CameraId] = {}
    for slot, key in keys.items():
        by_key.setdefault(key, slot)
    listed: List[CameraId] = []
    missing: List[str] = []
    for key in order:
        slot = by_key.get(str(key))
        if slot is None:
            missing.append(str(key))
        elif slot not in listed:
            listed.append(slot)
    unlisted = tuple(sorted((slot for slot in keys if slot not in listed), key=int))
    ids = {slot: camera_id_name(i) for i, slot in enumerate([*listed, *unlisted], start=1)}
    confirmed = bool(order) and not unlisted and not missing
    return CameraOrder(ids=ids, keys=keys, confirmed=confirmed, unlisted=unlisted if order else (),
                       missing=tuple(missing))


def apply_camera_ids(cameras: Sequence[CameraConfiguration], order: Sequence[str]) -> CameraOrder:
    """Name every camera by its id, keeping its old label as its nickname when it has none yet."""
    result = assign_camera_ids(cameras, order)
    for conf in cameras:
        if not conf.nickname:
            conf.nickname = legacy_nickname(conf)
        conf.name = result.ids[conf.id]
    return result


def order_keys(cameras: Sequence[CameraConfiguration], left_to_right: Sequence[CameraId]) -> List[str]:
    """camera_order for the cameras in slots `left_to_right`, leftmost first."""
    by_slot = {conf.id: conf for conf in cameras}
    return [camera_key(by_slot[slot]) for slot in left_to_right]


def suggest_left_to_right(poses: Mapping[str, Tuple[np.ndarray, np.ndarray]]) -> List[str]:
    """Calibrated cameras {name: (rvec, tvec) motor frame -> camera}, left to right from behind them.

    "Forward" is the cameras' mean viewing direction and "down" their mean image-down direction,
    so this assumes cameras mounted image-upright; it is a suggestion for the operator to confirm.
    """
    import cv2

    if len(poses) < 2:
        return list(poses)
    rotations = {name: cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0] for name, (rvec, _) in poses.items()}
    centres = {name: -rotations[name].T @ np.asarray(tvec, float).reshape(3) for name, (_, tvec) in poses.items()}
    forward = sum(R[2] for R in rotations.values())
    down = sum(R[1] for R in rotations.values())
    right = np.cross(forward, -down)
    norm = np.linalg.norm(right)
    if norm == 0:
        return list(poses)
    right /= norm
    return sorted(poses, key=lambda name: float(right @ centres[name]))
