"""The built wheel, installed into a fresh venv, starts without a checkout.

Functional (run with --functional): it builds the wheel from a scratch copy of
the tracked files with this interpreter's setuptools and setuptools-scm (so no
stale build/ output can leak in, and the checkout is not written to), and
installs it with --no-deps into a venv of its own. The venv sees this
interpreter's site-packages for the dependencies through a plain path line,
which does not run that directory's .pth files, so an editable reachaq there
stays invisible; nothing is downloaded. tests/wheel_smoke.py then starts the
app headless on the simulated rig and checks every reachaq module came from
the venv. The release-mode rig trial runs the same smoke in a conda
environment built from nothing.
"""

import shutil
import subprocess
import sys
import sysconfig
import venv
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE = REPO_ROOT / "tests" / "wheel_smoke.py"
#: Runtime data the app reads; each must be inside the wheel.
PACKAGE_DATA = (
    "reachaq/app/model/pellet-firmware-compatibility.yaml",
    "reachaq/app/data/breakouts/bnc-2090a.yaml",
    "reachaq/app/data/breakouts/bnc-2110.yaml",
    "reachaq/simulation/data/motor_config.yaml",
    "reachaq/simulation/data/move_config.yaml",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/calibration_userset.yaml",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/camera_matrix/stereo_params.pickle",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/camera_offsets.pkl",
    "reachaq/simulation/data/calibration/4mm_6r_8c_4x/source_videos.txt",
)


def _scratch_copy(destination: Path) -> None:
    tracked = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
                             capture_output=True, check=True).stdout.decode().split("\0")
    for name in filter(None, tracked):
        source = REPO_ROOT / name
        if source.is_file():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


@pytest.mark.functional
def test_the_wheel_starts_headless_from_a_fresh_venv(tmp_path):
    source = tmp_path / "source"
    _scratch_copy(source)
    wheels = tmp_path / "wheels"
    built = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheels),
         str(source)], capture_output=True, text=True, check=False,
        env={**__import__("os").environ, "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"})
    assert built.returncode == 0, built.stdout[-3000:] + built.stderr[-3000:]
    (wheel,) = wheels.glob("reachaq-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        pointers = [name for name in names
                    if archive.read(name)[:23] == b"version https://git-lfs"]
    assert not [name for name in PACKAGE_DATA if name not in names]
    assert not pointers, "check out the LFS files first (git lfs checkout)"

    environment = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / "bin" / "python"
    purelib = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True, check=True).stdout.strip()
    Path(purelib, "base-dependencies.pth").write_text(sysconfig.get_paths()["purelib"] + "\n")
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
    assert f"reachaq from {purelib}" in smoke.stdout
    assert "WHEEL SMOKE OK" in smoke.stdout
