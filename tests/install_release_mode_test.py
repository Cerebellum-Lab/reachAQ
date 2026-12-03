"""The installer's release mode, against a fake GitHub API and fake wheels.

Nothing here reaches GitHub or installs anything. The token is a made-up
value; every test that runs with it checks it never appears in any output.
"""

import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from fake_github_release import FakeGitHubRelease
from reachaq_plugin_install_test import (
    MAIN_SCRIPT, PLUGIN_LIB, PLUGIN_SCRIPT, REPO_ROOT, _fake_conda, _make_env, _source_lib)

INSTALL_DIR = REPO_ROOT / "tools" / "install"
FETCH = INSTALL_DIR / "release_fetch.py"
DESKTOP_INSTALL_SCRIPT = INSTALL_DIR / "install-reachaq-desktop.sh"
TOKEN = "ghp_TESTONLYnotarealtoken0123456789abcdef"
TAG = "v9.1.0"
VERSION = "9.1.0"
WHEELS = ("reachaq", "reachaq_pose_deeplabcut", "reachaq_pose_yolo")


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location("release_fetch", FETCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_wheel(folder, distribution, version, *, metadata_version=None,
                requires_python=">=3.10", requires_dist=(), files=None):
    wheel = folder / f"{distribution}-{version}-py3-none-any.whl"
    metadata = [
        "Metadata-Version: 2.1",
        f"Name: {distribution.replace('_', '-')}",
        f"Version: {metadata_version or version}",
        f"Requires-Python: {requires_python}",
        *(f"Requires-Dist: {line}" for line in requires_dist),
    ]
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{distribution}-{version}.dist-info/METADATA", "\n".join(metadata) + "\n")
        for name, data in (files or {}).items():
            archive.writestr(name, data)
    return wheel


def _write_sums(folder, skip=()):
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
             for path in sorted(folder.iterdir())
             if path.name != "SHA256SUMS" and path.name not in skip]
    (folder / "SHA256SUMS").write_text("".join(lines), newline="\n")


def _make_release(tmp_path, *, migration="print('fake migration ran')\n", **wheel_options):
    folder = tmp_path / "release"
    folder.mkdir()
    _make_wheel(folder, "reachaq", VERSION, files={
        "reachaq/core/settings_migration.py": migration,
        "reachaq/hardware/reachaq-cpu-governor.service": "[Unit]\n",
    }, requires_dist=['torch<2.8,>=2.7; extra == "torch"',
                      'pytest<9,>=8.2; extra == "test"',
                      "numpy<2,>=1.23.5"], **wheel_options)
    _make_wheel(folder, "reachaq_pose_deeplabcut", VERSION,
                requires_dist=['tensorflow<2.13,>=2.12; extra == "tensorflow"'])
    _make_wheel(folder, "reachaq_pose_yolo", VERSION)
    (folder / f"reachaq-installer-{VERSION}.tar.gz").write_bytes(b"not needed by the fetch")
    _write_sums(folder)
    return folder


@pytest.fixture
def github(tmp_path):
    servers = []

    def start(folder, tag=TAG, token=TOKEN):
        server = FakeGitHubRelease(folder, tag, token).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()


def _env(server=None, token=TOKEN, **extra):
    env = {key: value for key, value in os.environ.items() if not key.startswith("REACHAQ_")}
    if token is not None:
        env["REACHAQ_UPDATER_GITHUB_TOKEN"] = token
    if server is not None:
        env["REACHAQ_GITHUB_API_URL"] = server.url
    env.update(extra)
    return env


def _fetch(dest, env, *args):
    return subprocess.run(
        [sys.executable, str(FETCH), "fetch", "--release", TAG, "--dest", str(dest),
         "--python", "3.10", *args],
        env=env, capture_output=True, text=True, check=False)


def _assert_no_token(*texts):
    for text in texts:
        assert TOKEN not in text
        assert TOKEN[8:24] not in text


# --- release_fetch.py ----------------------------------------------------------

def test_fetch_verifies_every_wheel_and_unpacks_the_application(tmp_path, github):
    server = github(_make_release(tmp_path))
    dest = tmp_path / "download"

    completed = _fetch(dest, _env(server))

    assert completed.returncode == 0, completed.stderr
    _assert_no_token(completed.stdout, completed.stderr)
    for name in WHEELS:
        assert f"Verified {name}-{VERSION}-py3-none-any.whl against SHA256SUMS" in completed.stdout
        assert (dest / f"{name}-{VERSION}-py3-none-any.whl").is_file()
    assert (dest / "TAG").read_text() == TAG + "\n"
    assert (dest / "package/reachaq/core/settings_migration.py").is_file()
    # The installer tarball is not needed, so not fetched.
    assert not (dest / f"reachaq-installer-{VERSION}.tar.gz").exists()
    # The token went to the API only; the redirected storage downloads had none.
    storage = [request for request in server.requests if request["path"].startswith("/storage/")]
    api = [request for request in server.requests if not request["path"].startswith("/storage/")]
    assert len(storage) == 4 and len(api) == 5
    assert all(request["authorization"] is None for request in storage)
    assert all(request["authorization"] == f"Bearer {TOKEN}" for request in api)


def test_fetch_resolves_latest(tmp_path, github):
    server = github(_make_release(tmp_path))
    dest = tmp_path / "download"

    completed = subprocess.run(
        [sys.executable, str(FETCH), "fetch", "--release", "latest", "--dest", str(dest)],
        env=_env(server), capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    assert (dest / "TAG").read_text() == TAG + "\n"
    assert server.requests[0]["path"].endswith("/releases/latest")


@pytest.mark.parametrize("token", [None, "", "   "])
def test_a_missing_token_stops_before_any_request(tmp_path, github, token):
    server = github(_make_release(tmp_path))
    dest = tmp_path / "download"

    completed = _fetch(dest, _env(server, token=token))

    assert completed.returncode == 1
    assert "REACHAQ_UPDATER_GITHUB_TOKEN is not set" in completed.stderr
    assert server.requests == []
    assert not dest.exists()


def test_a_refused_token_is_reported_without_echoing_it(tmp_path, github):
    server = github(_make_release(tmp_path), token="a-different-token")

    completed = _fetch(tmp_path / "download", _env(server))

    assert completed.returncode == 1
    assert "refused the token" in completed.stderr
    _assert_no_token(completed.stdout, completed.stderr)


def test_a_checksum_mismatch_stops_naming_the_file(tmp_path, github):
    folder = _make_release(tmp_path)
    yolo = folder / f"reachaq_pose_yolo-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(yolo, "a") as archive:
        archive.writestr("extra.txt", "altered after SHA256SUMS was written")
    server = github(folder)
    dest = tmp_path / "download"

    completed = _fetch(dest, _env(server))

    assert completed.returncode == 1
    assert f"{yolo.name} does not match SHA256SUMS" in completed.stderr
    assert not (dest / yolo.name).exists()
    assert not (dest / "package").exists() and not (dest / "TAG").exists()
    _assert_no_token(completed.stdout, completed.stderr)


def test_a_file_missing_from_sha256sums_stops_naming_it(tmp_path, github):
    folder = _make_release(tmp_path)
    name = f"reachaq_pose_deeplabcut-{VERSION}-py3-none-any.whl"
    _write_sums(folder, skip=(name,))
    server = github(folder)

    completed = _fetch(tmp_path / "download", _env(server))

    assert completed.returncode == 1
    assert f"{name} is not listed in SHA256SUMS" in completed.stderr


def test_a_release_without_sha256sums_is_refused(tmp_path, github):
    folder = _make_release(tmp_path)
    (folder / "SHA256SUMS").unlink()
    server = github(folder)

    completed = _fetch(tmp_path / "download", _env(server))

    assert completed.returncode == 1
    assert "has no SHA256SUMS" in completed.stderr
    assert not [r for r in server.requests if "/assets/" in r["path"]]


def test_a_malformed_sha256sums_line_is_refused(tmp_path, github):
    folder = _make_release(tmp_path)
    with open(folder / "SHA256SUMS", "a") as stream:
        stream.write("not a checksum line\n")
    server = github(folder)

    completed = _fetch(tmp_path / "download", _env(server))

    assert completed.returncode == 1
    assert "is not a sha256sum line" in completed.stderr


def test_a_wheel_whose_filename_version_is_not_the_tag_stops(tmp_path, github):
    folder = _make_release(tmp_path)
    _make_wheel(folder, "reachaq_pose_yolo", "9.1.1")
    _write_sums(folder)
    server = github(folder)

    completed = _fetch(tmp_path / "download", _env(server))

    assert completed.returncode == 1
    assert "reachaq_pose_yolo-9.1.1-py3-none-any.whl, whose version is not 9.1.0" in completed.stderr


def test_a_wheel_whose_metadata_version_is_not_the_tag_stops(tmp_path, github):
    server = github(_make_release(tmp_path, metadata_version="9.0.0"))
    dest = tmp_path / "download"

    completed = _fetch(dest, _env(server))

    assert completed.returncode == 1
    assert "says it is version 9.0.0, not the tag's 9.1.0" in completed.stderr
    assert not (dest / "package").exists()


def test_an_installer_from_another_release_is_refused(tmp_path, github):
    server = github(_make_release(tmp_path))

    completed = _fetch(tmp_path / "download", _env(server), "--installer-version", "v9.0.0")

    assert completed.returncode == 1
    assert "This installer is from release v9.0.0, but the release to install is v9.1.0" in completed.stderr


def test_requires_python_must_fit_the_environment(tmp_path, github):
    server = github(_make_release(tmp_path, requires_python=">=3.11"))

    completed = _fetch(tmp_path / "download", _env(server))

    assert completed.returncode == 1
    assert "requires Python >=3.11; the environment's Python is 3.10" in completed.stderr


def test_the_token_is_never_sent_over_plain_http_off_loopback(tmp_path):
    completed = _fetch(tmp_path / "download",
                       _env(REACHAQ_GITHUB_API_URL="http://api.example.invalid"))

    assert completed.returncode == 1
    assert "must be an https URL" in completed.stderr


@pytest.mark.parametrize("python,specifier,expected", [
    ("3.10", ">=3.10", True),
    ("3.10", ">= 3.10, < 3.13", True),
    ("3.10", ">=3.11", False),
    ("3.10", "~=3.9", True),
    ("3.10", "==3.10.*", True),
    ("3.10", "!=3.10.*", False),
    ("3.10", "<3.10", False),
])
def test_requires_python_evaluation(python, specifier, expected):
    assert _load_fetch_module().python_satisfies(python, specifier) is expected


def test_extra_reads_the_requirements_of_a_wheel_extra(tmp_path):
    folder = _make_release(tmp_path)

    completed = subprocess.run(
        [sys.executable, str(FETCH), "extra", "--wheel",
         str(folder / f"reachaq-{VERSION}-py3-none-any.whl"), "--extra", "torch"],
        capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == ["torch<2.8,>=2.7"]


# --- the main installer in release mode ------------------------------------------

def _run_installer(tmp_path, env):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {**env, "HOME": str(home), "REACHAQ_INSTALL_RELEASE": TAG, "TMPDIR": str(tmp_path)}
    completed = subprocess.run([str(MAIN_SCRIPT)], env=env, capture_output=True, text=True,
                               check=False, stdin=subprocess.DEVNULL)
    return completed, home


def test_installer_stops_without_a_token_before_changing_anything(tmp_path):
    completed, home = _run_installer(tmp_path, _env(token=None))

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "STOPPED at step: Preflight | Check GitHub token" in completed.stdout
    assert "REACHAQ_UPDATER_GITHUB_TOKEN is not set" in completed.stderr
    assert f"Release: {TAG}, not downloaded (Cerebellum-Lab/reachAQ)" in completed.stdout
    assert not (home / "reachAQ").exists()
    assert "Migrate v3 settings" not in completed.stdout


def test_installer_stops_at_a_checksum_mismatch_before_changing_anything(tmp_path, github):
    folder = _make_release(tmp_path)
    wheel = folder / f"reachaq-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("reachaq/planted.py", "raise SystemExit('ran')\n")
    server = github(folder)

    completed, home = _run_installer(tmp_path, _env(server))

    output = completed.stdout + completed.stderr
    assert completed.returncode == 1, output
    assert f"STOPPED at step: Preflight | Download and verify release {TAG}" in completed.stdout
    assert f"{wheel.name} does not match SHA256SUMS" in completed.stderr
    assert not (home / "reachAQ").exists()
    assert not list(tmp_path.glob("reachaq-release.*"))
    _assert_no_token(output)


def test_installer_runs_the_migration_from_the_verified_wheel(tmp_path, github):
    # The release's settings migration stands in for the real one, and stops
    # the install so nothing after it runs.
    server = github(_make_release(
        tmp_path, migration="print('fake migration ran')\nraise SystemExit(3)\n"))

    completed, home = _run_installer(tmp_path, _env(server))

    output = completed.stdout + completed.stderr
    assert completed.returncode == 1, output
    assert f"Verified release {TAG}" in completed.stdout
    assert "fake migration ran" in completed.stdout
    assert "STOPPED at step: Preflight | Migrate v3 settings" in completed.stdout
    assert f"Release: {TAG} (Cerebellum-Lab/reachAQ)" in completed.stdout
    assert "Release mode: to update, run the installer of a newer release" in completed.stdout
    # The download was removed on the way out, and the token appears nowhere.
    removed = re.search(r"Removed the release download (\S+)", completed.stdout)
    assert removed and not Path(removed.group(1)).exists()
    assert not (home / "reachAQ").exists()
    _assert_no_token(output)


def test_release_mode_skips_the_git_only_steps_and_says_so():
    source = MAIN_SCRIPT.read_text()

    assert 'RELEASE_SKIPPED="release mode $RELEASE_TAG"' in source
    assert 'skip_step "Git LFS assets" "$RELEASE_SKIPPED: the wheel carries its LFS files; no checkout"' in source
    assert ('skip_step "Run focused non-hardware tests" "$RELEASE_SKIPPED: the tests do not ship '
            'in the wheel"') in source
    # Everything is verified before the first step that changes the host.
    flow = source[source.index('begin_category "Preflight"'):]
    assert flow.index("fetch_release") < flow.index('run_step "Migrate v3 settings"')
    assert flow.index("check_release_token") < flow.index("fetch_release")
    # The checkout install is unchanged when release mode is off.
    assert 'run_step "Install reachAQ editable package" install_editable_package' in source
    assert 'conda_run python -m pip install -e "$INSTALL_REPO[test]"' in source


# --- shared library functions -------------------------------------------------------

def test_release_wheels_replace_the_checkout_for_plugins_and_extras(tmp_path):
    conda, envs, env = _fake_conda(tmp_path)
    _make_env(envs, "reachaq")
    folder = _make_release(tmp_path)

    completed = _source_lib(
        f'SCRIPT_DIR="{INSTALL_DIR}"\n'
        f'RELEASE_DIR="{folder}"; RELEASE_VERSION={VERSION}\n'
        'install_pose_plugin yolo || exit 7\n'
        'pyproject_extra "$(release_wheel reachaq_pose_deeplabcut)" tensorflow\n',
        env, conda)

    assert completed.returncode == 0, completed.stderr
    log = (tmp_path / "conda.log").read_text()
    wheel = folder / f"reachaq_pose_yolo-{VERSION}-py3-none-any.whl"
    assert f"python -m pip install --upgrade {wheel}" in log
    assert f"python -m pip install --force-reinstall --no-deps {wheel}" in log
    assert "pip install -e" not in log
    assert "tensorflow<2.13,>=2.12" in completed.stdout


def test_check_release_token_never_prints_the_token(tmp_path):
    conda, envs, env = _fake_conda(tmp_path)
    env["REACHAQ_UPDATER_GITHUB_TOKEN"] = TOKEN

    completed = _source_lib("check_release_token\n", env, conda)

    assert completed.returncode == 0
    assert "REACHAQ_UPDATER_GITHUB_TOKEN is set." in completed.stdout
    _assert_no_token(completed.stdout, completed.stderr)


def test_plugin_installer_release_mode_needs_the_same_reachaq(tmp_path):
    source = PLUGIN_SCRIPT.read_text()

    assert 'run_step "Check GitHub token" check_release_token' in source
    flow = source[source.index('begin_category "Release"'):]
    assert flow.index("fetch_release") < flow.index("check_installed_release")
    assert flow.index("check_installed_release") < flow.index('begin_category "Pose plugins"')


# --- launchers ---------------------------------------------------------------------

def _desktop_env(tmp_path, **extra):
    home = tmp_path / "home"
    (home / "reachAQ").mkdir(parents=True)
    (home / "reachAQ" / "system_configuration.yaml").write_text("test: true\n")
    fake_conda = tmp_path / "conda"
    fake_conda.write_text('#!/bin/sh\nprintf "cwd=%s args=%s\\n" "$PWD" "$*"\n', newline="\n")
    fake_conda.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith("REACHAQ_")}
    env.update({
        "HOME": str(home),
        "REACHAQ_CONDA_BIN": str(fake_conda),
        "REACHAQ_INSTALL_CONFIG_DIR": str(home / "reachAQ"),
        "REACHAQ_DESKTOP_DIR": str(home / "Desktop"),
        **extra,
    })
    return home, env


def test_desktop_install_in_release_mode_needs_no_checkout(tmp_path):
    icons = tmp_path / "package/reachaq/app/view/icons"
    icons.mkdir(parents=True)
    (icons / "reachaq.svg").write_text("<svg/>")
    for size in (16, 22, 24, 32, 48, 64, 96, 128, 192, 256, 512):
        (icons / f"reachaq-{size}.png").write_bytes(b"png")
    home, env = _desktop_env(tmp_path, REACHAQ_INSTALL_MODE="release",
                             REACHAQ_INSTALL_RELEASE_TAG=TAG, REACHAQ_INSTALL_ICON_DIR=str(icons),
                             REACHAQ_INSTALL_REPO="")

    completed = subprocess.run([str(DESKTOP_INSTALL_SCRIPT)], env=env, cwd=tmp_path,
                               capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    config = (home / ".config/reachaq/launcher.conf").read_text().splitlines()
    assert "INSTALL_MODE=release" in config and f"RELEASE={TAG}" in config
    assert not any(line.startswith("REPOSITORY=") for line in config)
    assert (home / ".local/bin/reachaq").is_file()
    assert not (home / ".local/bin/reachaq-sync").exists()
    assert (home / ".local/share/icons/hicolor/48x48/apps/reachaq.png").read_bytes() == b"png"

    # The terminal command starts the installed package from HOME.
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    started = subprocess.run([str(home / ".local/bin/reachaq"), "--flag"],
                             env={**env, "XDG_RUNTIME_DIR": str(runtime)},
                             capture_output=True, text=True, check=False)
    assert started.returncode == 0, started.stderr
    assert f"cwd={home} " in started.stdout
    assert "python -m reachaq.app -c" in started.stdout and "--flag" in started.stdout


def test_checkout_launcher_config_is_unchanged(tmp_path):
    home, env = _desktop_env(tmp_path, REACHAQ_INSTALL_REPO=str(REPO_ROOT))

    completed = subprocess.run([str(DESKTOP_INSTALL_SCRIPT)], env=env, cwd=REPO_ROOT,
                               capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    keys = [line.split("=", 1)[0]
            for line in (home / ".config/reachaq/launcher.conf").read_text().splitlines()]
    assert keys == ["CONDA_BIN", "CONDA_ENV", "REPOSITORY", "SYSTEM_CONFIG", "RUNTIME_ENV"]
    assert (home / ".local/bin/reachaq-sync").is_file()


def test_reachaq_sync_explains_a_release_install(tmp_path):
    config = tmp_path / "launcher.conf"
    config.write_text(f"CONDA_BIN=/bin/true\nCONDA_ENV=reachaq\nINSTALL_MODE=release\n"
                      f"RELEASE={TAG}\nSYSTEM_CONFIG=/nonexistent\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("REACHAQ_")}

    completed = subprocess.run([str(INSTALL_DIR / "bin/reachaq-sync")],
                               env={**env, "REACHAQ_LAUNCHER_CONFIG": str(config)},
                               capture_output=True, text=True, check=False)

    assert completed.returncode == 2
    assert "installed from a release, not a checkout" in completed.stderr


# --- executed checks (review follow-up) ---------------------------------------------

def _cut(script, name):
    source = script.read_text()
    body = source[source.index(f"{name}() {{"):]
    return body[:body.index("\n}\n") + 3]


def _dist(env_root, name, version, editable=False):
    info = env_root / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    if editable:
        (info / "direct_url.json").write_text(
            '{"url": "file:///checkout", "dir_info": {"editable": true}}')


@pytest.mark.parametrize("dists,ok,message", [
    ([("reachaq", VERSION, False), ("reachaq-pose-yolo", VERSION, False)], True,
     f"reachaq-pose-yolo {VERSION} installed from the release"),
    ([("reachaq", "9.0.0", False), ("reachaq-pose-yolo", VERSION, False)], False,
     f"reachaq 9.0.0 is installed, not the release's {VERSION}"),
    ([("reachaq", VERSION, True), ("reachaq-pose-yolo", VERSION, False)], False,
     "reachaq is still an editable install of file:///checkout"),
])
def test_verify_installed_release_checks_version_and_editable(tmp_path, dists, ok, message):
    conda, envs, env = _fake_conda(tmp_path)
    root = _make_env(envs, "reachaq")
    for name, version, editable in dists:
        _dist(root, name, version, editable)

    completed = _source_lib(
        f'RELEASE_VERSION={VERSION}; PLUGINS_TO_RESTORE=(yolo)\n'
        + _cut(MAIN_SCRIPT, "verify_installed_release")
        + 'verify_installed_release; echo "status=$?"\n', env, conda)

    assert ("status=0" in completed.stdout) is ok, completed.stdout + completed.stderr
    assert message in completed.stdout + completed.stderr


@pytest.mark.parametrize("installed,ok", [(VERSION, True), ("9.0.0", False)])
def test_plugin_installer_refuses_another_reachaq_release(tmp_path, installed, ok):
    conda, envs, env = _fake_conda(tmp_path)
    _dist(_make_env(envs, "reachaq"), "reachaq", installed)

    completed = _source_lib(
        f'RELEASE_VERSION={VERSION}; RELEASE_TAG={TAG}\n'
        + _cut(PLUGIN_SCRIPT, "check_installed_release")
        + 'check_installed_release; echo "status=$?"\n', env, conda)

    assert ("status=0" in completed.stdout) is ok, completed.stdout + completed.stderr
    if not ok:
        assert f"The environment has reachaq 9.0.0, not {VERSION}" in completed.stderr


def test_fetch_release_leaves_no_token_for_later_steps(tmp_path, github):
    server = github(_make_release(tmp_path))
    conda, envs, env = _fake_conda(tmp_path)
    env.update(_env(server), TMPDIR=str(tmp_path))

    completed = _source_lib(
        f'SCRIPT_DIR="{INSTALL_DIR}"; INSTALL_RELEASE={TAG}; INSTALL_PYTHON=3.10\n'
        'fetch_release || exit 5\n'
        'echo "tag=$RELEASE_TAG package=$PACKAGE_DIR"\n'
        'env | grep -c "^REACHAQ_UPDATER_GITHUB_TOKEN=" || true\n'
        'remove_release_download\n', env, conda)

    assert completed.returncode == 0, completed.stderr
    assert f"tag={TAG} " in completed.stdout
    assert completed.stdout.splitlines()[-2] == "0"
    _assert_no_token(completed.stdout, completed.stderr)


def test_an_installer_release_version_file_must_match_the_release(tmp_path, github):
    server = github(_make_release(tmp_path))
    conda, envs, env = _fake_conda(tmp_path)
    env.update(_env(server), TMPDIR=str(tmp_path))

    completed = _source_lib(
        f'SCRIPT_DIR="{INSTALL_DIR}"; INSTALL_RELEASE=latest; INSTALLER_RELEASE=v9.0.0\n'
        'fetch_release; echo "status=$?"\n', env, conda)

    assert "status=1" in completed.stdout
    assert "This installer is from release v9.0.0" in completed.stderr


def test_an_asset_on_another_host_never_gets_the_token(tmp_path):
    module = _load_fetch_module()
    asset = {"name": "x.whl", "url": "https://elsewhere.example/x.whl"}

    with pytest.raises(module.ReleaseError, match="not sending the token elsewhere"):
        module.download_asset(asset, tmp_path / "x.whl", TOKEN, "o/r", "https://api.github.com")


def test_release_softmouse_units_start_from_home(tmp_path):
    package = tmp_path / "package/reachaq"
    units = package / "softmouse_sync/systemd"
    units.mkdir(parents=True)
    source = REPO_ROOT / "src/reachaq/softmouse_sync/systemd/reachaq-softmouse-publisher.service"
    (units / source.name).write_text(source.read_text())
    conda, envs, env = _fake_conda(tmp_path)

    completed = _source_lib(
        f'RELEASE_DIR="{tmp_path}"; PACKAGE_DIR="{package}"\n'
        + _cut(MAIN_SCRIPT, "release_softmouse_units") + "release_softmouse_units\n", env, conda)

    assert completed.returncode == 0, completed.stderr
    unit = (tmp_path / "systemd" / source.name).read_text()
    assert "WorkingDirectory=%h\n" in unit and "Documents/reachAQ" not in unit
    assert "WorkingDirectory=%h/Documents/reachAQ" in source.read_text()  # checkout unit unchanged
