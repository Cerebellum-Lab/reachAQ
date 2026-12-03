"""Download and verify a reachAQ release for the installer's release mode.

Run with the host's python3 before the conda environment exists, so it uses
the standard library only.

    release_fetch.py fetch --release <vX.Y.Z|latest> --dest DIR
                           [--python 3.10] [--installer-version vX.Y.Z]
    release_fetch.py extra --wheel WHEEL --extra NAME

`fetch` asks the GitHub API for the release, downloads SHA256SUMS and every
wheel of the release into DIR, and verifies each wheel against SHA256SUMS
before anything is installed. It then checks, as the ReachX updater does,
that each wheel's version is the tag's and that its Requires-Python fits the
environment's Python, unpacks the reachaq wheel into DIR/package (the
installer takes the settings migration, systemd units and icons from there)
and writes the resolved tag to DIR/TAG. Any failure exits nonzero naming the
file or the setting at fault.

The token is read from REACHAQ_UPDATER_GITHUB_TOKEN only and is never
printed, logged or put on a command line. It is sent only to the API host:
urllib does not carry an unredirected header across the redirect GitHub
answers an asset download with, so the storage host never sees it.

REACHAQ_RELEASE_REPOSITORY (default Cerebellum-Lab/reachAQ) and
REACHAQ_GITHUB_API_URL (default https://api.github.com) select another
repository or a stand-in API. The API must be HTTPS, except on the loopback
interface, where a test stand-in runs.

`extra` prints the requirements of one extra of a wheel, one per line, read
from its METADATA, as plugin-install-lib.sh's pyproject_extra does for a
checkout's pyproject.toml.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from email.parser import HeaderParser
from pathlib import Path, PurePosixPath

TOKEN_VARIABLE = "REACHAQ_UPDATER_GITHUB_TOKEN"
DEFAULT_REPOSITORY = "Cerebellum-Lab/reachAQ"
DEFAULT_API_URL = "https://api.github.com"
CHECKSUMS = "SHA256SUMS"
# The application and its two pose plugins, by wheel-filename distribution
# name. Every release carries all three.
WHEEL_DISTRIBUTIONS = ("reachaq", "reachaq_pose_deeplabcut", "reachaq_pose_yolo")
TAG_PATTERN = re.compile(r"^v(?P<version>[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc|\.post|\.dev)[0-9]+)*)$")
WHEEL_PATTERN = re.compile(r"^(?P<name>[A-Za-z0-9_.]+)-(?P<version>[^-]+)-py3-none-any\.whl$")
CHECKSUM_LINE = re.compile(r"^(?P<digest>[0-9a-f]{64}) [ *](?P<name>[^/\\]+)$")
TIMEOUT_SECONDS = 60


class ReleaseError(Exception):
    """A release that must not be installed; the message names the cause."""


# --- token and HTTP ---------------------------------------------------------

def read_token() -> str:
    token = os.environ.get(TOKEN_VARIABLE, "").strip()
    if token and not all(33 <= ord(character) < 127 for character in token):
        raise ReleaseError(f"{TOKEN_VARIABLE} holds characters a GitHub token cannot have "
                           "(spaces or control characters); set it again.")
    if not token:
        raise ReleaseError(
            f"{TOKEN_VARIABLE} is not set. Release mode downloads the release from the private "
            f"GitHub repository and needs a token that can read it: export {TOKEN_VARIABLE}=<token> "
            "in this shell (not on the installer's command line), then rerun.")
    return token


def api_base_url() -> str:
    url = os.environ.get("REACHAQ_GITHUB_API_URL", DEFAULT_API_URL).rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "https":
        return url
    if parsed.scheme == "http" and _is_loopback(parsed.hostname or ""):
        return url
    raise ReleaseError(
        f"REACHAQ_GITHUB_API_URL must be an https URL (or http on the loopback interface); "
        f"refusing to send the token to {parsed.scheme}://{parsed.hostname}")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _same_origin(url: str, base: str) -> bool:
    one, two = urllib.parse.urlsplit(url), urllib.parse.urlsplit(base)
    return (one.scheme, one.netloc) == (two.scheme, two.netloc)


class _SecureRedirects(urllib.request.HTTPRedirectHandler):
    """Follows only redirects to https (or loopback http, for the test stand-in).

    SHA256SUMS comes the same way as the wheels, so a redirect downgraded to
    http would let both be replaced together.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != "https" and not (
                target.scheme == "http" and _is_loopback(target.hostname or "")):
            raise ReleaseError(f"GitHub redirected a download to {target.scheme}://{target.hostname}; "
                               "only https is followed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(base: str):
    handlers = [_SecureRedirects()]
    if _is_loopback(urllib.parse.urlsplit(base).hostname or ""):
        # A test stand-in: keep its requests (and token) away from any proxy.
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def _request(url: str, token: str, accept: str) -> urllib.request.Request:
    request = urllib.request.Request(url)
    request.add_header("Accept", accept)
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    request.add_header("User-Agent", "reachaq-installer")
    # Unredirected: urllib drops it when it follows a redirect, so an asset
    # download's storage host never receives the token.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def _redact(text: str, token: str) -> str:
    return text.replace(token, "<token>") if token else text


def _http_failure(error: urllib.error.HTTPError, what: str, repository: str) -> ReleaseError:
    if error.code == 401:
        return ReleaseError(f"GitHub refused the token ({TOKEN_VARIABLE}) while fetching {what}: "
                            "it is invalid or expired.")
    if error.code in (403, 404):
        return ReleaseError(
            f"GitHub answered {error.code} for {what}: it does not exist in {repository}, or the "
            f"token in {TOKEN_VARIABLE} cannot read that repository.")
    return ReleaseError(f"GitHub answered {error.code} {error.reason} for {what}.")


def fetch_release_metadata(base: str, repository: str, release: str, token: str) -> dict:
    if release == "latest":
        path = f"/repos/{repository}/releases/latest"
        what = "the latest release"
    else:
        path = f"/repos/{repository}/releases/tags/{urllib.parse.quote(release)}"
        what = f"release {release}"
    try:
        with _opener(base).open(_request(base + path, token, "application/vnd.github+json"),
                                timeout=TIMEOUT_SECONDS) as response:
            metadata = json.load(response)
    except urllib.error.HTTPError as error:
        raise _http_failure(error, what, repository) from None
    except (urllib.error.URLError, OSError) as error:
        raise ReleaseError(f"Cannot reach the GitHub API at {base}: {error}") from None
    except (ValueError, http.client.HTTPException):
        raise ReleaseError(f"The GitHub API at {base} did not answer with JSON for {what}") from None
    if not isinstance(metadata, dict) or not isinstance(metadata.get("assets", []), list):
        raise ReleaseError(f"The GitHub API at {base} answered {what} with an unexpected document")
    return metadata


def download_asset(asset: dict, destination: Path, token: str, repository: str,
                   base: str) -> str:
    """Streams the asset to destination; returns its sha256 hex digest."""
    url = asset.get("url") if isinstance(asset, dict) else None
    if not isinstance(url, str) or not _same_origin(url, base):
        raise ReleaseError(f"Asset {asset.get('name') if isinstance(asset, dict) else asset!r} "
                           f"is not served by {base}; not sending the token elsewhere")
    digest = hashlib.sha256()
    size = 0
    try:
        with _opener(base).open(_request(url, token, "application/octet-stream"),
                                timeout=TIMEOUT_SECONDS) as response, \
                open(destination, "wb") as stream:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                digest.update(block)
                stream.write(block)
                size += len(block)
    except urllib.error.HTTPError as error:
        raise _http_failure(error, f"asset {asset['name']}", repository) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        raise ReleaseError(f"Downloading {asset['name']} failed: {error}") from None
    print(f"Downloaded {asset['name']} ({size} bytes)")
    return digest.hexdigest()


# --- checksums ----------------------------------------------------------------

def parse_checksums(text: str) -> dict[str, str]:
    """sha256sum lines, strictly: any other line stops the install."""
    sums: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = CHECKSUM_LINE.match(line)
        if not match:
            raise ReleaseError(f"{CHECKSUMS} line {number} is not a sha256sum line: {line[:80]!r}")
        name = match["name"]
        if name in sums:
            raise ReleaseError(f"{CHECKSUMS} lists {name} twice")
        sums[name] = match["digest"]
    if not sums:
        raise ReleaseError(f"{CHECKSUMS} is empty")
    return sums


def verify_checksum(name: str, digest: str, sums: dict[str, str]) -> None:
    expected = sums.get(name)
    if expected is None:
        raise ReleaseError(f"{name} is not listed in {CHECKSUMS}; not installing it")
    if digest != expected:
        raise ReleaseError(f"{name} does not match {CHECKSUMS} (sha256 {digest}, listed {expected}); "
                           "the download is corrupt or was altered. Not installing anything.")
    print(f"Verified {name} against {CHECKSUMS}")


# --- wheel checks -------------------------------------------------------------

def wheel_metadata(wheel: Path):
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist()
                 if re.fullmatch(r"[^/]+\.dist-info/METADATA", name)]
        if len(names) != 1:
            raise ReleaseError(f"{wheel.name} has {len(names)} METADATA files; expected one")
        text = archive.read(names[0]).decode("utf-8")
    return HeaderParser().parsestr(text)


def _version_tuple(text: str) -> tuple[int, ...]:
    match = re.match(r"^[0-9]+(?:\.[0-9]+)*", text.strip())
    if not match:
        raise ValueError(text)
    return tuple(int(part) for part in match.group(0).split("."))


def _pad(left: tuple[int, ...], right: tuple[int, ...]):
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)), right + (0,) * (width - len(right))


def python_satisfies(python: str, specifier: str) -> bool:
    """Evaluates a Requires-Python specifier set for a major.minor Python.

    Covers the operators Requires-Python uses in practice; anything else
    raises ReleaseError rather than guessing.
    """
    have = _version_tuple(python)
    for clause in (part.strip() for part in specifier.split(",")):
        if not clause:
            continue
        match = re.fullmatch(r"(~=|==|!=|<=|>=|<|>)\s*([0-9][0-9.]*)(\.\*)?", clause)
        if not match:
            raise ReleaseError(f"Cannot evaluate Requires-Python clause {clause!r}")
        operator, text, wildcard = match.groups()
        want = _version_tuple(text)
        if wildcard:
            prefix = have[:len(want)] + (0,) * max(0, len(want) - len(have))
            matched = prefix == want
            ok = matched if operator == "==" else (not matched if operator == "!=" else None)
            if ok is None:
                raise ReleaseError(f"Cannot evaluate Requires-Python clause {clause!r}")
        elif operator == "~=":
            low, value = _pad(want, have)
            ok = value >= low and have[:len(want) - 1] == want[:len(want) - 1]
        else:
            value, other = _pad(have, want)
            ok = {
                "==": value == other, "!=": value != other, "<=": value <= other,
                ">=": value >= other, "<": value < other, ">": value > other,
            }[operator]
        if not ok:
            return False
    return True


def check_wheel(wheel: Path, distribution: str, version: str, python: str | None) -> None:
    match = WHEEL_PATTERN.match(wheel.name)
    if not match or match["name"] != distribution or match["version"] != version:
        raise ReleaseError(f"{wheel.name} is not the {distribution} {version} wheel the tag names")
    metadata = wheel_metadata(wheel)
    if metadata.get("Version") != version:
        raise ReleaseError(f"{wheel.name} says it is version {metadata.get('Version')}, "
                           f"not the tag's {version}")
    requires = metadata.get("Requires-Python")
    if python and requires and not python_satisfies(python, requires):
        raise ReleaseError(f"{wheel.name} requires Python {requires}; the environment's Python "
                           f"is {python}")


def unpack_wheel(wheel: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ReleaseError(f"{wheel.name} holds an unsafe path: {member.filename}")
            target = (root / Path(*path.parts)).resolve()
            if root not in target.parents and target != root:
                raise ReleaseError(f"{wheel.name} holds an unsafe path: {member.filename}")
        archive.extractall(root)


def wheel_extra(wheel: Path, extra: str) -> list[str]:
    """Requirements of one extra, with the extra marker removed."""
    is_extra = re.compile(r"""extra\s*==\s*["']""" + re.escape(extra) + r"""["']""")
    found = []
    for line in wheel_metadata(wheel).get_all("Requires-Dist") or []:
        requirement, _, markers = line.partition(";")
        clauses = [clause.strip() for clause in re.split(r"\s+and\s+", markers.strip()) if clause.strip()]
        if not any(is_extra.fullmatch(clause) for clause in clauses):
            continue
        if re.search(r"\bor\b|[()]", markers):
            raise ReleaseError(f"Cannot read the {extra} extra of {wheel.name}: marker {markers.strip()!r}")
        rest = " and ".join(clause for clause in clauses if not is_extra.fullmatch(clause))
        found.append(requirement.strip() + (f"; {rest}" if rest else ""))
    return found


# --- commands -----------------------------------------------------------------

def fetch(release: str, dest: Path, python: str | None, installer_version: str | None) -> str:
    token = read_token()
    try:
        return _fetch(release, dest, python, installer_version, token)
    except ReleaseError as error:
        raise ReleaseError(_redact(str(error), token)) from None


def _fetch(release, dest, python, installer_version, token) -> str:
    base = api_base_url()
    repository = os.environ.get("REACHAQ_RELEASE_REPOSITORY", DEFAULT_REPOSITORY)
    if release != "latest" and not TAG_PATTERN.match(release):
        raise ReleaseError(f"REACHAQ_INSTALL_RELEASE must be a tag like v4.2.0, or latest; got {release!r}")
    if dest.exists() and any(dest.iterdir()):
        raise ReleaseError(f"Download directory {dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)

    metadata = fetch_release_metadata(base, repository, release, token)
    tag = metadata.get("tag_name", "")
    match = TAG_PATTERN.match(tag)
    if not match:
        raise ReleaseError(f"Release tag {tag!r} is not a reachAQ version tag (vX.Y.Z)")
    if release != "latest" and tag != release:
        raise ReleaseError(f"GitHub returned release {tag} for {release}")
    print(f"Release {tag} of {repository}")
    if installer_version and installer_version != tag:
        raise ReleaseError(
            f"This installer is from release {installer_version}, but the release to install is {tag}. "
            f"Install {tag} with its own installer (reachaq-installer-{tag[1:]}.tar.gz).")
    version = match["version"]

    assets = {asset["name"]: asset for asset in metadata.get("assets", [])
              if isinstance(asset, dict) and isinstance(asset.get("name"), str)}
    # ReachX's check: every wheel in the release carries the tag's version.
    for name in sorted(assets):
        wheel = WHEEL_PATTERN.match(name)
        if wheel and wheel["version"] != version:
            raise ReleaseError(f"Release {tag} carries {name}, whose version is not {version}")
    if CHECKSUMS not in assets:
        raise ReleaseError(f"Release {tag} has no {CHECKSUMS}; refusing to install unverified files")
    wanted = [f"{name}-{version}-py3-none-any.whl" for name in WHEEL_DISTRIBUTIONS]
    missing = [name for name in wanted if name not in assets]
    if missing:
        raise ReleaseError(f"Release {tag} is missing {', '.join(missing)}")

    download_asset(assets[CHECKSUMS], dest / CHECKSUMS, token, repository, base)
    try:
        sums = parse_checksums((dest / CHECKSUMS).read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        raise ReleaseError(f"{CHECKSUMS} is not text") from None
    # Every file is downloaded and verified before any is checked further or
    # unpacked; nothing from the release is used until all of them pass.
    for name in wanted:
        digest = download_asset(assets[name], dest / name, token, repository, base)
        try:
            verify_checksum(name, digest, sums)
        except ReleaseError:
            (dest / name).unlink(missing_ok=True)
            raise
    for distribution, name in zip(WHEEL_DISTRIBUTIONS, wanted):
        check_wheel(dest / name, distribution, version, python)
    print(f"Wheel versions match {tag}" + (f"; Requires-Python fits Python {python}" if python else ""))
    unpack_wheel(dest / wanted[0], dest / "package")
    (dest / "TAG").write_text(tag + "\n", encoding="utf-8")
    return tag


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--release", required=True)
    fetch_parser.add_argument("--dest", required=True, type=Path)
    fetch_parser.add_argument("--python")
    fetch_parser.add_argument("--installer-version")
    extra_parser = commands.add_parser("extra")
    extra_parser.add_argument("--wheel", required=True, type=Path)
    extra_parser.add_argument("--extra", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.release, args.dest, args.python, args.installer_version)
        else:
            requirements = wheel_extra(args.wheel, args.extra)
            if not requirements:
                raise ReleaseError(f"{args.wheel.name} declares no {args.extra} extra")
            print("\n".join(requirements))
    except (ReleaseError, zipfile.BadZipFile) as error:
        print(f"release_fetch: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
