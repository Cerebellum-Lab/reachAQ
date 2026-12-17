"""The built wheel, installed into a fresh venv, starts without a checkout.

Functional (run with --functional): it builds the wheel from a detached git
worktree of HEAD with its LFS files checked out, as tools/release/build_release.py
does (git, because setuptools-scm's file finder is what puts the package data
in the wheel; a fresh tree, so no stale build/ output leaks in and the checkout
is not written to), with this interpreter's setuptools and setuptools-scm, and
installs it with --no-deps into a venv of its own. The venv sees this
interpreter's site-packages for the dependencies through a plain path line,
which does not run that directory's .pth files, so an editable reachaq there
stays invisible; nothing is downloaded. tests/wheel_smoke.py then starts the
app headless on the simulated rig and checks every reachaq module came from
the venv. The release-mode rig trial runs the same smoke in a conda
environment built from nothing.
"""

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
    "reachaq/app/model/io-module-firmware-compatibility.yaml",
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


def _git(*args):
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                          capture_output=True, text=True, check=True)


@pytest.mark.functional
def test_the_wheel_starts_headless_from_a_fresh_venv(tmp_path):
    source = tmp_path / "source"
    wheels = tmp_path / "wheels"
    _git("worktree", "add", "--detach", str(source), "HEAD")
    try:
        subprocess.run(["git", "-C", str(source), "lfs", "checkout"], check=True,
                       capture_output=True)
        built = subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir",
             str(wheels), str(source)], capture_output=True, text=True, check=False)
    finally:
        _git("worktree", "remove", "--force", str(source))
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
