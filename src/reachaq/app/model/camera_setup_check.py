"""Whether the cameras about to record still match the active 3D calibration, without a dialog.

Record asks before it starts when cameras were added, removed or swapped since the active
calibration, or when the reference-image check finds one moved. The GUI asks with a
question box (view/calibration_dialog.confirm_camera_setup); the local API refuses unless
the caller accepted the difference up front. Both read it from check_camera_setup.

Also here: which cameras a 3D calibration can use (camera_unavailable_reason), shared by the
calibration dialog and the local API.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from reachaq.app.model.reference_image_check import CANT_TELL, MOVED, moved_detail

MOVED_HEADER = "Moved since the calibration's reference images:"
_SWAPPED_PREFIX = "swapped: "


def camera_unavailable_reason(camera) -> Optional[str]:
    """Why `camera` (a VideoCaptureModel) cannot be calibrated, or None when it can."""
    if not camera.is_enabled:
        return "disabled"
    config = camera.active_config
    scheme = str(getattr(config, "scheme", "") or "").lower()
    if scheme != "spinnaker":
        return f"no hardware (scheme {scheme or 'none'})"
    return None


def setup_difference_details(difference, reasons: Dict[str, str]) -> List[str]:
    """The details lines of the confirmation: which cameras were added, removed or swapped."""
    lines = []
    if difference.added:
        lines.append(f"Added, not in the calibration: {', '.join(difference.added)}")
    if difference.removed:
        lines.append(f"Removed, calibrated but no longer configured: {', '.join(difference.removed)}")
    for name in difference.swapped:
        reason = reasons.get(name, "")
        reason = reason[len(_SWAPPED_PREFIX):] if reason.startswith(_SWAPPED_PREFIX) else reason
        lines.append(f"Swapped for another camera body: {name}" + (f", {reason}" if reason else ""))
    return lines


def two_d_only_lines(app_model) -> List[str]:
    """"2D only: <camera> (<reason>)", one per recording camera that will not be 3D-posed:
    one the active calibration left 2D only or does not have (the stimCam among them), a
    swapped one, or every camera when there is no active calibration."""
    reasons = app_model.uncalibrated_reasons
    return [f"2D only: {name} ({reasons[name]})" for name in app_model.recording_camera_names if name in reasons]


def uncalibrated_off_note(difference) -> Optional[str]:
    if not difference.uncalibrated_off:
        return None
    return f"Calibrated cameras not recording: {', '.join(difference.uncalibrated_off)}"


def cant_tell_note(verdicts: Mapping) -> Optional[str]:
    """The passive note for cameras the reference-image check could not judge; None when there are none."""
    lines = [f"{v.camera} ({v.reason})" for v in verdicts.values() if v.status == CANT_TELL]
    return f"Reference image check can't tell: {', '.join(lines)}" if lines else None


@dataclass(frozen=True)
class CameraSetupCheck:
    """`needs_confirmation`: Record must be confirmed (a difference, or a moved camera);
    `details`: what differs, the moved cameras' measurements and the 2D-only cameras, as the
    confirmation shows them; `note`: the passive note said as Record starts."""
    needs_confirmation: bool
    details: List[str] = field(default_factory=list)
    note: Optional[str] = None


def check_camera_setup(app_model, frames: Optional[Mapping] = None) -> CameraSetupCheck:
    """Compare the recording cameras with the active calibration and run the reference-image
    check over `frames` (the cameras' current frames by name). The check's result is kept
    for this start: the caller then acknowledges (app_model.acknowledge_setup_difference) or
    discards it (app_model.discard_reference_check)."""
    difference = app_model.camera_setup_difference(app_model.recording_camera_names)
    verdicts = app_model.check_reference_images(dict(frames or {}))
    moved = [verdict for verdict in verdicts.values() if verdict.status == MOVED]
    two_d_only = two_d_only_lines(app_model)
    details: List[str] = []
    if difference.differs or moved:
        details = setup_difference_details(difference, app_model.uncalibrated_reasons)
        if moved:
            details += [MOVED_HEADER, *(moved_detail(verdict) for verdict in moved)]
        details += two_d_only
    notes = [*two_d_only, *(note for note in (uncalibrated_off_note(difference), cant_tell_note(verdicts)) if note)]
    return CameraSetupCheck(
        needs_confirmation=bool(difference.differs or moved),
        details=details,
        note=" | ".join(notes) or None,
    )


def current_frames(app_model) -> Dict[str, object]:
    """Each recording camera's newest frame by name, from the cameras themselves (no GUI needed);
    a camera without a recent one is absent, so the reference-image check can't tell."""
    frames = {}
    for camera in app_model.cameras:
        frame = camera.latest_frame()
        if frame is not None:
            frames[camera.name] = frame
    return frames
