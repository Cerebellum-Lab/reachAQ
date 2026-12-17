"""Build the assets of a reachAQ GitHub release from a tag.

    python tools/release/build_release.py vX.Y.Z [--out DIR] [--no-isolation]

Builds, from a clean worktree of the tag with its Git LFS files checked out:

    reachaq-X.Y.Z-py3-none-any.whl                  the application
    reachaq_pose_deeplabcut-X.Y.Z-py3-none-any.whl  the pose plugins
    reachaq_pose_yolo-X.Y.Z-py3-none-any.whl
    reachaq-installer-X.Y.Z.tar.gz                  tools/install, docs/linux-install
                                                    and RELEASE_VERSION (the tag)
    SHA256SUMS                                      sha256sum lines for the four above

into DIR (default dist/release/vX.Y.Z), which must not exist or be empty. The
versions come from the tag through setuptools_scm. The build stops, writing
nothing to DIR, when a wheel's version is not the tag's, when any file in a
wheel is a Git LFS pointer, or when the application wheel lacks a file the
installer takes from it. SHA256SUMS is written last, over the final files, and
checked once written. Attaching the files to a GitHub release is left to a
person (docs/linux-install/release-install.md); this script does not publish.

--no-isolation builds with this Python's setuptools and setuptools-scm instead
of letting `build` download them into an isolated environment.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import HeaderParser
from pathlib import Path

LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"
TAG_PATTERN = re.compile(r"^v(?P<version>[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc|\.post|\.dev)[0-9]+)*)$")
# Project directory (relative to the checkout) and its wheel's distribution name.
PROJECTS = (
    (".", "reachaq"),
    ("plugins/deeplabcut", "reachaq_pose_deeplabcut"),
    ("plugins/yolo", "reachaq_pose_yolo"),
)
# Files the installer's release mode reads from the unpacked application
# wheel, and the runtime data the application itself reads.
INSTALLER_NEEDS = (
    "reachaq/version.txt",
    "reachaq/core/settings_migration.py",
    "reachaq/hardware/reachaq-cpu-governor.service",
    "reachaq/hardware/reachaq-usbfs-memory.service",
    "reachaq/softmouse_sync/systemd/reachaq-softmouse-publisher.service",
    "reachaq/softmouse_sync/systemd/reachaq-softmouse-publisher.timer",
    "reachaq/app/view/icons/reachaq.svg",
    *(f"reachaq/app/view/icons/reachaq-{size}.png"
      for size in (16, 22, 24, 32, 48, 64, 96, 128, 192, 256, 512)),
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
INSTALLER_PATHS = ("tools/install", "docs/linux-install")


class BuildError(Exception):
    pass


def run(command, **kwargs):
    print("+", " ".join(str(part) for part in command), flush=True)
    completed = subprocess.run(command, **kwargs)
    if completed.returncode != 0:
        raise BuildError(f"{command[0]} {command[1] if len(command) > 1 else ''} failed "
                         f"(exit {completed.returncode})")
    return completed


def git(repository: Path, *args, **kwargs):
    return run(["git", "-C", str(repository), *args], **kwargs)


# --- checks (no git, no build: unit-tested directly) -------------------------

def wheel_problems(wheel: Path, distribution: str, version: str,
                   required: tuple[str, ...] = ()) -> list[str]:
    problems = []
    expected = f"{distribution}-{version}-py3-none-any.whl"
    if wheel.name != expected:
        problems.append(f"{wheel.name}: expected {expected}; the wheel's version is not the tag's")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = [name for name in names if re.fullmatch(r"[^/]+\.dist-info/METADATA", name)]
        if len(metadata) != 1:
            problems.append(f"{wheel.name}: {len(metadata)} METADATA files")
        else:
            found = HeaderParser().parsestr(archive.read(metadata[0]).decode("utf-8")).get("Version")
            if found != version:
                problems.append(f"{wheel.name}: METADATA version {found} is not the tag's {version}")
        for name in names:
            with archive.open(name) as member:
                if member.read(len(LFS_POINTER)) == LFS_POINTER:
                    problems.append(f"{wheel.name}: {name} is a Git LFS pointer, not the file")
        for name in required:
            if name not in names:
                problems.append(f"{wheel.name}: missing {name}, which the installer needs")
    return problems


def write_checksums(directory: Path, names: list[str]) -> Path:
    lines = []
    for name in sorted(names):
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    path = directory / "SHA256SUMS"
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


def checksum_problems(directory: Path) -> list[str]:
    problems = []
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            problems.append(f"SHA256SUMS does not match {name}")
    return problems


def installer_tarball(archive_tar: bytes, tag: str, destination: Path) -> None:
    """Re-packs `git archive` output as a gzip tarball with RELEASE_VERSION added.

    `git archive` gives the committed bytes with their committed modes and the
    commit's time, whatever the checkout platform's line endings; the gzip
    header carries no time or name, so the same tag gives the same file.
    """
    version = TAG_PATTERN.match(tag)["version"]
    prefix = f"reachaq-installer-{version}"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive_tar), mode="r:") as source, \
            tarfile.open(fileobj=buffer, mode="w:", format=tarfile.PAX_FORMAT) as target:
        mtime = 0
        for member in source.getmembers():
            if member.type == tarfile.XGLTYPE or member.name == "pax_global_header":
                continue
            if member.name != prefix and not member.name.startswith(prefix + "/"):
                raise BuildError(f"unexpected path in git archive: {member.name}")
            mtime = max(mtime, member.mtime)
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            target.addfile(member, source.extractfile(member) if member.isfile() else None)
        data = (tag + "\n").encode()
        info = tarfile.TarInfo(f"{prefix}/tools/install/RELEASE_VERSION")
        info.size, info.mode, info.mtime = len(data), 0o644, mtime
        target.addfile(info, io.BytesIO(data))
    with open(destination, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        stream.write(buffer.getvalue())


# --- build -----------------------------------------------------------------

def build(tag: str, repository: Path, out: Path, isolation: bool) -> list[Path]:
    match = TAG_PATTERN.match(tag)
    if not match:
        raise BuildError(f"{tag} is not a release tag (vX.Y.Z)")
    version = match["version"]
    overrides = sorted(key for key in os.environ if key.startswith("SETUPTOOLS_SCM_PRETEND_VERSION"))
    if overrides:
        raise BuildError(f"{', '.join(overrides)} is set; the version must come from the tag")
    try:
        git(repository, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}",
            stdout=subprocess.DEVNULL)
    except BuildError:
        raise BuildError(f"tag {tag} does not exist in {repository}") from None
    if out.exists() and any(out.iterdir()):
        raise BuildError(f"{out} is not empty")

    with tempfile.TemporaryDirectory(prefix="reachaq-release-") as temporary:
        temporary = Path(temporary)
        worktree = temporary / "src"
        wheels = temporary / "wheels"
        git(repository, "worktree", "add", "--detach", str(worktree), tag)
        try:
            # LFS files (the icons among them) from the local LFS store; a
            # missing object leaves a pointer, which the wheel check catches.
            git(worktree, "lfs", "checkout")
            status = git(worktree, "status", "--porcelain", "--untracked-files=no",
                         capture_output=True, text=True).stdout
            if status.strip():
                raise BuildError(f"the worktree of {tag} is not clean:\n{status}")
            for project, _ in PROJECTS:
                command = [sys.executable, "-m", "build", "--wheel", "--outdir", str(wheels)]
                if not isolation:
                    command.append("--no-isolation")
                run(command + [str(worktree / project)], cwd=worktree)
            built = {path.name: path for path in wheels.glob("*.whl")}
            problems = []
            for project, distribution in PROJECTS:
                candidates = [path for name, path in built.items()
                              if name.startswith(distribution + "-")]
                if len(candidates) != 1:
                    problems.append(f"{project}: built {len(candidates)} wheels")
                    continue
                problems += wheel_problems(candidates[0], distribution, version,
                                           INSTALLER_NEEDS if distribution == "reachaq" else ())
            if problems:
                raise BuildError("the wheels are not releasable:\n  " + "\n  ".join(problems))
            # tar.umask 022: the committed 0755/0644, not git's default
            # group-writable 0775/0664.
            archive = git(repository, "-c", "core.autocrlf=false", "-c", "tar.umask=022",
                          "archive", "--format=tar",
                          f"--prefix=reachaq-installer-{version}/", tag, *INSTALLER_PATHS,
                          capture_output=True).stdout
            tarball = temporary / f"reachaq-installer-{version}.tar.gz"
            installer_tarball(archive, tag, tarball)
        finally:
            # A failed removal must not hide the error that got here.
            removed = subprocess.run(["git", "-C", str(repository), "worktree", "remove", "--force",
                                      str(worktree)], check=False)
            if removed.returncode != 0:
                print(f"build_release: could not remove the worktree {worktree}; "
                      "run `git worktree prune`", file=sys.stderr)

        out.mkdir(parents=True, exist_ok=True)
        names = []
        for path in [*sorted(wheels.glob("*.whl")), tarball]:
            shutil.copy2(path, out / path.name)
            names.append(path.name)
    write_checksums(out, names)
    problems = checksum_problems(out)
    if problems:
        raise BuildError("; ".join(problems))
    return [out / name for name in names] + [out / "SHA256SUMS"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tag")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repository", type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument("--no-isolation", action="store_true")
    args = parser.parse_args(argv)
    out = args.out or args.repository / "dist" / "release" / args.tag
    try:
        files = build(args.tag, args.repository, out.resolve(), not args.no_isolation)
    except BuildError as error:
        print(f"build_release: {error}", file=sys.stderr)
        return 1
    print(f"Release {args.tag} assets in {out}:")
    for path in files:
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
