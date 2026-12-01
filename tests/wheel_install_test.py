"""The built wheel, installed into a fresh venv, starts without a checkout.

Functional (run with --functional): it builds the wheel with this
interpreter's setuptools and setuptools-scm, and installs it with --no-deps
into a venv layered on this interpreter's packages for the dependencies,
which downloads nothing. reachaq itself must come from the venv's
site-packages, never from this checkout; tests/wheel_smoke.py checks that and
then starts the app headless on the simulated rig. The release-mode rig
trial runs the same smoke in a conda environment built from nothing.
"""

import subprocess
import sys
import venv
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE = REPO_ROOT / "tests" / "wheel_smoke.py"
#: Runtime data the app reads; each must be inside the wheel.
PACKAGE_DATA = (
    "reachaq/app/model/pellet-firmware-compatibility.yaml",
    "reachaq/simulation/data/motor_config.yaml",
    "reachaq/simulation/data/move_config.yaml",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/calibration_userset.yaml",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/camera_matrix/stereo_params.pickle",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/camera_offsets.pkl",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/source_videos.txt",
)


@pytest.mark.functional
def test_the_wheel_starts_headless_from_a_fresh_venv(tmp_path):
    wheels = tmp_path / "wheels"
    built = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheels),
         str(REPO_ROOT)], capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout[-3000:] + built.stderr[-3000:]
    (wheel,) = wheels.glob("reachaq-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert not [name for name in PACKAGE_DATA if name not in names]

    environment = tmp_path / "venv"
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(environment)
    python = environment / "bin" / "python"
    installed = subprocess.run(
        [sys.executable, "-m", "pip", "--python", str(python), "install", "--no-deps",
         "--no-index", str(wheel)], capture_output=True, text=True, check=False)
    assert installed.returncode == 0, installed.stdout + installed.stderr

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    smoke = subprocess.run(
        [str(python), "-I", str(SMOKE), str(tmp_path / "sim-home")],
        cwd=elsewhere, capture_output=True, text=True, timeout=300, check=False)
    assert smoke.returncode == 0, smoke.stdout[-3000:] + smoke.stderr[-5000:]
    assert f"reachaq from {environment}" in smoke.stdout or str(environment) in smoke.stdout
    assert "WHEEL SMOKE OK" in smoke.stdout
