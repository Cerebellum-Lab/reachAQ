"""The release build's checks, on synthetic wheels and archives.

The full build (a worktree of a tag, `python -m build`) is not run here; it
needs a tag and the build backends, and is exercised by building a scratch
tag (docs/linux-install/release-install.md).
"""

import importlib.util
import io
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD = REPO_ROOT / "tools" / "release" / "build_release.py"


def _module():
    spec = importlib.util.spec_from_file_location("build_release", BUILD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_release = _module()


def _wheel(folder, name="reachaq-9.1.0-py3-none-any.whl", version="9.1.0", files=None):
    path = folder / name
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("reachaq-9.1.0.dist-info/METADATA",
                         f"Metadata-Version: 2.1\nName: reachaq\nVersion: {version}\n")
        for member, data in (files or {}).items():
            archive.writestr(member, data)
    return path


def test_a_complete_wheel_passes(tmp_path):
    files = {name: b"real bytes" for name in build_release.INSTALLER_NEEDS}
    wheel = _wheel(tmp_path, files=files)

    assert build_release.wheel_problems(wheel, "reachaq", "9.1.0",
                                        build_release.INSTALLER_NEEDS) == []


def test_an_lfs_pointer_in_a_wheel_is_caught(tmp_path):
    pointer = (b"version https://git-lfs.github.com/spec/v1\n"
               b"oid sha256:0123\nsize 42\n")
    wheel = _wheel(tmp_path, files={"reachaq/app/view/icons/reachaq-16.png": pointer})

    problems = build_release.wheel_problems(wheel, "reachaq", "9.1.0")

    assert problems == [f"{wheel.name}: reachaq/app/view/icons/reachaq-16.png is a Git LFS "
                        "pointer, not the file"]


def test_a_wheel_version_other_than_the_tag_is_caught(tmp_path):
    wheel = _wheel(tmp_path, name="reachaq-9.1.0.dev3+g0123abcd-py3-none-any.whl",
                   version="9.1.0.dev3+g0123abcd")

    problems = build_release.wheel_problems(wheel, "reachaq", "9.1.0")

    assert any("the wheel's version is not the tag's" in problem for problem in problems)
    assert any("METADATA version 9.1.0.dev3+g0123abcd is not the tag's 9.1.0" in problem
               for problem in problems)


def test_a_file_the_installer_needs_must_be_in_the_wheel(tmp_path):
    wheel = _wheel(tmp_path)

    problems = build_release.wheel_problems(wheel, "reachaq", "9.1.0",
                                            ("reachaq/hardware/reachaq-cpu-governor.service",))

    assert problems == [f"{wheel.name}: missing reachaq/hardware/reachaq-cpu-governor.service, "
                        "which the installer needs"]


def test_the_installer_needs_list_names_tracked_files():
    for name in build_release.INSTALLER_NEEDS:
        if name != "reachaq/version.txt":  # written by setuptools_scm at build time
            assert (REPO_ROOT / "src" / name).is_file(), name


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="needs coreutils sha256sum")
def test_sha256sums_verifies_with_sha256sum(tmp_path):
    for name in ("a.whl", "b.tar.gz"):
        (tmp_path / name).write_bytes(name.encode() * 100)
    build_release.write_checksums(tmp_path, ["b.tar.gz", "a.whl"])

    completed = subprocess.run(["sha256sum", "--check", "--strict", "SHA256SUMS"],
                               cwd=tmp_path, capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert build_release.checksum_problems(tmp_path) == []
    (tmp_path / "a.whl").write_bytes(b"changed")
    assert build_release.checksum_problems(tmp_path) == ["SHA256SUMS does not match a.whl"]


def _git_archive_like(prefix):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        # git archive starts with the prefix directory itself.
        top = tarfile.TarInfo(prefix)
        top.type, top.mode, top.mtime = tarfile.DIRTYPE, 0o755, 1_700_000_000
        archive.addfile(top)
        for name, mode, data in (
                ("tools/install/reachaq-linux-install.sh", 0o755, b"#!/usr/bin/env bash\n"),
                ("tools/install/platform_check.py", 0o644, b"print()\n")):
            info = tarfile.TarInfo(f"{prefix}/{name}")
            info.size, info.mode, info.mtime = len(data), mode, 1_700_000_000
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_installer_tarball_carries_the_tag_and_the_committed_modes(tmp_path):
    archive = _git_archive_like("reachaq-installer-9.1.0")
    first, second = tmp_path / "one.tar.gz", tmp_path / "two.tar.gz"

    build_release.installer_tarball(archive, "v9.1.0", first)
    build_release.installer_tarball(archive, "v9.1.0", second)

    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first) as tarball:
        members = {member.name: member for member in tarball.getmembers()}
        version = tarball.extractfile("reachaq-installer-9.1.0/tools/install/RELEASE_VERSION")
        assert version.read() == b"v9.1.0\n"
    assert members["reachaq-installer-9.1.0/tools/install/reachaq-linux-install.sh"].mode == 0o755
    assert members["reachaq-installer-9.1.0/tools/install/platform_check.py"].mode == 0o644


def test_the_build_refuses_a_pretended_version(tmp_path, monkeypatch):
    monkeypatch.setenv("SETUPTOOLS_SCM_PRETEND_VERSION", "9.1.0")

    with pytest.raises(build_release.BuildError, match="must come from the tag"):
        build_release.build("v9.1.0", REPO_ROOT, tmp_path / "out", isolation=False)


def test_the_build_refuses_a_non_release_tag(tmp_path):
    completed = subprocess.run([sys.executable, str(BUILD), "main", "--out", str(tmp_path / "o")],
                               capture_output=True, text=True, check=False)

    assert completed.returncode == 1
    assert "main is not a release tag" in completed.stderr
