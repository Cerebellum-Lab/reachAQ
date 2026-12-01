import math
from datetime import datetime
from types import SimpleNamespace

import pytest

from reachaq.app.model import hardware_inventory as inventory
from reachaq.app.model.hardware_tracking import HardwareEventKind, HardwareEventLog
from reachaq.core import Offset3DTuple
from reachaq.device.device_interface import PelletBootChain


def _camera(name, serial=None, *, nickname="", primary=False, binning=None, shape=(1080, 1440),
            params=None, enabled=True, url=None):
    params = dict(params or {})
    config = SimpleNamespace(
        scheme="spinnaker" if serial else "web",
        host=serial or "",
        params=params,
    )
    source_url = url or (f"spinnaker://{serial}" if serial else "web://0")
    return SimpleNamespace(
        name=name,
        nickname=nickname,
        is_enabled=enabled,
        is_primary=primary,
        effective_capture_binning=binning,
        capture_shape=shape,
        active_config=config,
        camera_source=SimpleNamespace(name=f"Spinnaker {serial}", url=source_url),
    )


@pytest.mark.parametrize("count", [2, 4, 6])
def test_camera_rows_are_generic_for_two_to_six_cameras(count):
    cameras = [_camera(f"camera{index + 1}", f"2415{index:04d}", primary=index == 0)
               for index in range(count)]
    names = [inventory.camera_display_name(camera) for camera in cameras]
    assert names == [f"camera{index + 1}" for index in range(count)]
    details = [inventory.camera_details(camera) for camera in cameras]
    assert details[0].startswith("SN 24150000 · primary")
    assert all("secondary" in text for text in details[1:])
    assert inventory.configured_camera_serials(cameras)[-1] == (f"camera{count}", f"2415{count - 1:04d}")


def test_camera_details_name_the_preset_and_stim_mode():
    stim = _camera("camera1", "20142630", nickname="stimCam", binning=2, shape=(540, 720),
                   params={"stim_mode": "stimulation", "fps": 900})
    assert inventory.camera_display_name(stim) == "camera1 (stimCam)"
    assert inventory.camera_details(stim) == "SN 20142630 · secondary · bin2 720x540 · stim mode 900 fps"


def test_camera_details_without_a_serial_show_the_source():
    camera = _camera("camera5", None)
    assert inventory.camera_details(camera).startswith("Spinnaker None")
    assert inventory.camera_serial_of(camera) is None
    assert inventory.configured_camera_serials([camera]) == ()


def _hardware(**values):
    defaults = dict(
        firmware_compatibility={
            "reported_capabilities": ("stepper_motion_safety",),
            "wire_schema_version": 3,
            "qualification_status": "qualified",
            "hardware_release": "k2",
        },
        pellet_estop=None,
        last_position=Offset3DTuple(1.0, 2.5, math.nan),
        pellet_status_timeout_engaged=False,
        motor_configurations=SimpleNamespace(
            x_config=(None, SimpleNamespace(minimum_position=0.0, maximum_position=30.0)),
            y_config=(None, SimpleNamespace(minimum_position=None, maximum_position=25.0)),
            z_config=(None, SimpleNamespace()),
        ),
    )
    defaults.update(values)
    return SimpleNamespace(**defaults)


def _row(rows, device):
    return next(row for row in rows if row[0] == device)


def test_pellet_rows_cover_link_capabilities_estop_position_travel_and_scale():
    rows = inventory.pellet_rows(
        _hardware(), can_state={"state": "ready", "error": ""}, motor_scale=1.0123)
    assert _row(rows, "CAN link") == ("CAN link", "no error", "ready")
    assert _row(rows, "capabilities") == ("capabilities", "stepper_motion_safety", "wire schema 3")
    assert _row(rows, "qualification") == ("qualification", "k2", "qualified")
    assert _row(rows, "boot chain") == ("boot chain", "not reported by host", "unknown")
    assert _row(rows, "ESTOP") == ("ESTOP", "not active", "clear")
    assert _row(rows, "position") == ("position", "X 1.00 · Y 2.50 · Z — mm", "live")
    assert _row(rows, "travel")[1] == "X 0..30 · Y -∞..25 mm"
    assert _row(rows, "stage scale")[1].startswith("1.0123")


def test_pellet_rows_before_connect_and_with_an_estop():
    rows = inventory.pellet_rows(SimpleNamespace(
        pellet_estop={"event": {"reason": "operator STOP"}},
        pellet_status_timeout_engaged=True,
        last_position=Offset3DTuple(0, 0, 0),
    ))
    assert not any(row[0] == "CAN link" for row in rows)
    assert _row(rows, "capabilities")[1] == "not reported"
    assert _row(rows, "ESTOP") == ("ESTOP", "operator STOP", "ACTIVE · home to clear")
    assert _row(rows, "position")[2] == "stale"
    assert _row(rows, "travel") == ("travel", "not configured", "not connected")
    assert _row(rows, "stage scale") == ("stage scale", "not calibrated", "none")


def _boot_chain(**values):
    fields = dict(stage0_present=True, mcuboot_valid=True, descriptor_sequence=12,
                  mcuboot_sha256_prefix="deadbeef", running_build_number=0, read_error=False,
                  flags=0x07)
    fields.update(values)
    return PelletBootChain(**fields)


@pytest.mark.parametrize("chain, text, status", [
    (_boot_chain(), "stage 0 present · MCUboot valid seq 12 sha256 deadbeef · build +0 (release)",
     "reported"),
    (_boot_chain(running_build_number=1),
     "stage 0 present · MCUboot valid seq 12 sha256 deadbeef · build +1 (migration image)",
     "reported"),
    (_boot_chain(mcuboot_valid=False, descriptor_sequence=None, mcuboot_sha256_prefix=None,
                 running_build_number=None),
     "stage 0 present · MCUboot invalid", "reported"),
    (_boot_chain(stage0_present=False, read_error=True, running_build_number=7),
     "stage 0 absent · MCUboot valid seq 12 sha256 deadbeef · build +7", "read error: incomplete"),
])
def test_boot_chain_shows_what_the_model_reports(chain, text, status):
    rows = inventory.pellet_rows(SimpleNamespace(pellet_boot_chain=chain))
    assert _row(rows, "boot chain") == ("boot chain", text, status)


def test_boot_chain_none_or_missing_is_not_reported():
    for hardware in (SimpleNamespace(pellet_boot_chain=None), SimpleNamespace()):
        assert _row(inventory.pellet_rows(hardware), "boot chain") == (
            "boot chain", "not reported by host", "unknown")


@pytest.mark.parametrize("values, expected", [
    (dict(pellet_ready=True, pellet_version="2.4.0"), ("ready", "connect HOME acknowledged", "ready")),
    (dict(pellet_ready=False, pellet_version="2.4.0"), ("ready", "connecting / homing", "not ready")),
    (dict(pellet_ready=False, pellet_version=""), ("ready", "not connected", "not ready")),
])
def test_pellet_ready_row(values, expected):
    assert _row(inventory.pellet_rows(SimpleNamespace(**values)), "ready") == expected
    assert not any(row[0] == "ready" for row in inventory.pellet_rows(SimpleNamespace()))


def test_calibration_rows_name_the_calibration_cameras_and_stale_dcs():
    index = SimpleNamespace(
        id="758099ae", created=datetime(2026, 11, 25, 14, 3), format=3, verdict="accepted",
        motor_scale=0.998,
        cameras=[
            {"name": "camera1", "serial": "24152513", "calibrated": True},
            {"name": "camera2", "serial": "24152533", "calibrated": False, "reason": "board unseen"},
        ],
    )
    app_model = SimpleNamespace(
        active_calibration_index=index,
        active_calibration_dir=None,
        dcs_state=SimpleNamespace(value="stale"),
        live_3d_enabled=True,
        uncalibrated_reasons={"camera3": "not in the active calibration"},
    )
    rows, state = inventory.calibration_rows(app_model)
    assert state == "warning"  # the stale DCS; 2D-only cameras alone do not warn
    app_model.dcs_state = SimpleNamespace(value="valid")
    assert inventory.calibration_rows(app_model)[1] == "ok"
    app_model.dcs_state = SimpleNamespace(value="stale")
    assert ("calibration", "758099ae", "format 3") in rows
    assert ("created", "2026-11-25 14:03", "accepted") in rows
    assert ("  camera2", "SN 24152533", "not calibrated: board unseen") in rows
    assert ("camera3", "2D only", "not in the active calibration") in rows
    assert ("DCS", "coordinate system", "stale") in rows
    assert inventory.active_motor_scale(app_model) == pytest.approx(0.998)


def test_calibration_rows_with_none_active():
    rows, state = inventory.calibration_rows(SimpleNamespace())
    assert state == "idle"
    assert rows[0] == ("calibration", "none active", "no 3D")
    assert inventory.active_motor_scale(SimpleNamespace()) is None


def test_pose_rows_and_history_rows():
    model = SimpleNamespace(inference=SimpleNamespace(
        model_location="/models/K_full_s1", status=SimpleNamespace(name="RUNNING")))
    assert inventory.pose_rows(model) == [("pose model", "/models/K_full_s1", "running")]
    assert inventory.pose_rows(SimpleNamespace())[0][1] == "not configured"
    log = HardwareEventLog(wall_clock=lambda: 0.0, perf_clock=lambda: 0.0)
    for index in range(4):
        log.record(f"dev{index}", HardwareEventKind.FAULT, f"d{index}")
    rows = inventory.history_rows(log.events(), limit=2)
    assert [row[1] for row in rows] == ["dev3", "dev2"]  # newest first
    assert rows[0][2] == "fault: d3"
