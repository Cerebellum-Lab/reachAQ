"""Runtime data lives in the package, so a wheel install has it.

A release (wheel) install has no checkout: anything the app reads from the
repository root is missing there. These tests keep it that way.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "src" / "reachaq"
SIM_DATA = SOURCE / "simulation" / "data"

#: Modules allowed to look at the repository root, and why each is safe in a
#: wheel install.
REPO_ROOT_LOOKUPS = {
    # Prepends the checkout's sources only when pyproject.toml is beside them.
    "app/headless.py",
    # Asks git only when .git is there; says "release install" otherwise.
    "app/model/diagnostic_bundle.py",
    # cameras.txt is an optional, gitignored developer file in a checkout.
    "app/model/video_capture_model.py",
    # Bench and qualification tools run by engineers from a checkout. Their
    # sys.path additions and `git describe` find nothing in a wheel install,
    # and both are tolerated there.
    "hardware/laser_kill_victim.py",
    "hardware/qualify_laser_kill.py",
    "hardware/qualify_pellet_firmware.py",
    "hardware/validate_can_hardware.py",
    "hardware/validate_laser_hardware.py",
    # The app runs this one as a module, also from a wheel; it prepends a
    # checkout's sources only beside a pyproject.toml.
    "hardware/verify_nidaq_wiring.py",
    # Reads version.txt beside itself when there is no .git.
    "version.py",
}


def test_only_known_modules_look_above_the_package():
    found = set()
    for path in SOURCE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"parents\[[2-9]\]", text):
            found.add(path.relative_to(SOURCE).as_posix())
    assert found == REPO_ROOT_LOOKUPS


def test_the_firmware_policy_is_package_data():
    from reachaq.app.model.firmware_compatibility import FirmwareCompatibilityPolicy

    assert not (REPO_ROOT / "config" / "pellet-firmware-compatibility.yaml").exists()
    assert (SOURCE / "app" / "model" / "pellet-firmware-compatibility.yaml").is_file()
    assert not (REPO_ROOT / "config" / "io-module-firmware-compatibility.yaml").exists()
    assert (SOURCE / "app" / "model" / "io-module-firmware-compatibility.yaml").is_file()
    FirmwareCompatibilityPolicy.load()


def test_the_simulation_data_matches_the_test_fixtures():
    pairs = [(SIM_DATA / name, REPO_ROOT / "tests" / name)
             for name in ("motor_config.yaml", "move_config.yaml")]
    fixture = REPO_ROOT / "tests" / "inference" / "4mm_6r_8c_4x"
    packaged = SIM_DATA / "calibration" / "4mm_6r_8c_4x"
    pairs += [(packaged / name, fixture / name) for name in (
        "calibration_userset.yaml", "camera_matrix/stereo_params.pickle", "camera_offsets.pkl")]
    for copy, original in pairs:
        # Byte for byte: the same LFS object, so CI must check out both copies.
        assert copy.read_bytes() == original.read_bytes(), copy
    listed = (packaged / "source_videos.txt").read_text(encoding="utf-8").split()
    assert listed == sorted(path.name for path in (fixture / "source_videos").glob("*.mp4"))
