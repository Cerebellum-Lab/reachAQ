import os
import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALL_SCRIPT = REPO_ROOT / "tools" / "install" / "reachaq-linux-install.sh"
PLUGIN_LIB = REPO_ROOT / "tools" / "install" / "plugin-install-lib.sh"
DESKTOP_INSTALL_SCRIPT = REPO_ROOT / "tools" / "install" / "install-reachaq-desktop.sh"
PROJECT = REPO_ROOT / "pyproject.toml"
SOFTMOUSE_SERVICE = (
    REPO_ROOT
    / "src"
    / "reachaq"
    / "softmouse_sync"
    / "systemd"
    / "reachaq-softmouse-publisher.service"
)


def _run_installer(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(INSTALL_SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_portable_installer_is_executable_and_rejects_options():
    assert os.access(INSTALL_SCRIPT, os.X_OK)

    completed = _run_installer("--help")

    assert completed.returncode == 2
    assert "does not accept arguments" in completed.stderr
    assert "Run it with no options" in completed.stderr


def test_portable_installer_runs_one_complete_workflow():
    source = INSTALL_SCRIPT.read_text()

    assert 'run_step "Install Miniconda" install_miniconda' in source
    assert 'begin_category "Pose engine GPU runtimes"' in source
    # The TensorFlow steps run only with the DeepLabCut plugin; they live in
    # the library both installers source.
    assert 'run_step "Verify TensorFlow GPU preflight"' in PLUGIN_LIB.read_text()
    assert 'run_step "Run focused non-hardware tests"' in source
    assert "[options]" not in source
    assert "--skip-" not in source
    assert "--install-tensorflow-gpu" not in source
    assert "grep -q 'git lfs pre-push'" in source


def test_portable_installer_builds_python_310_with_both_pose_engines():
    source = INSTALL_SCRIPT.read_text()
    library = PLUGIN_LIB.read_text()

    # Every subproject declares requires-python >= 3.10; a 3.8 default made the
    # editable install fail on a fresh host.
    assert "INSTALL_PYTHON=${REACHAQ_INSTALL_PYTHON:-3.10}" in source
    # torch first, so DeepLabCut's torch requirement is already met by the
    # CUDA 12.8 build instead of pip fetching the CUDA 13 one.
    torch_step = source.index('run_step "Install PyTorch pose engine" install_torch_engine')
    assert torch_step < source.index('run_step "Install Python requirements"')
    # TensorFlow arrives only with a restored DeepLabCut plugin, after torch.
    assert source.index('run_step "Restore $name pose plugin" install_pose_plugin "$name"') > torch_step
    assert 'run_step "Install TensorFlow pose engine" install_tensorflow_engine' in library
    assert "download.pytorch.org/whl/cu128" in source
    assert 'run_step "Verify PyTorch GPU preflight" verify_torch_gpu_runtime' in source
    assert 'run_step "Verify both engines in one process" verify_pose_engines_together' in library
    # TensorFlow's CUDA 11 libraries must not share site-packages/nvidia with
    # torch's, or the second install overwrites the first.
    assert '--target "$runtime_dir"' in library
    assert 'run_step "Verify Python dependencies" verify_python_dependencies' in source
    assert 'run_step "Install Spinnaker Python binding" install_spinnaker_binding' in source
    # One CUDA runtime: checked once the plugins are back, before the GPU runs.
    single = source.index('run_step "Verify one CUDA runtime per engine" verify_single_cuda_runtime')
    assert source.index('run_step "Restore $name pose plugin"') < single
    assert single < source.index('run_step "Verify PyTorch GPU preflight"')


def test_portable_installer_checks_the_platform_before_changing_anything():
    source = INSTALL_SCRIPT.read_text()
    flow = source[source.index('begin_category "Preflight"'):]

    first_step = flow.index("run_step ")
    assert flow[first_step:].startswith('run_step "Check supported platform" check_supported_platform')
    check = source[source.index("check_supported_platform() {"):]
    check = check[:check.index("\n}\n")]
    assert 'python3 "$SCRIPT_DIR/platform_check.py"' in check
    assert "warn_step" in check
    # Outside the list is a warning, not a stop: there is no override to set.
    assert "INSTALL_UNSUPPORTED" not in source


def test_portable_installer_ships_no_flir_software():
    source = INSTALL_SCRIPT.read_text()

    assert not (REPO_ROOT / "vendor" / "spinnaker").exists()
    assert "vendor/spinnaker" not in source
    assert "SPINNAKER_DOWNLOADS=${REACHAQ_SPINNAKER_DOWNLOADS:-$HOME/Downloads}" in source
    assert "INSTALL_SPINNAKER=${REACHAQ_INSTALL_SPINNAKER:-1}" in source
    # The SDK is found before the long conda build, the binding after it.
    sdk = source.index('run_step "Install Spinnaker SDK" install_spinnaker_sdk')
    assert sdk < source.index('run_step "Create conda environment"')
    assert source.index('run_step "Install Spinnaker Python binding"') > source.index(
        'run_step "Create conda environment"')
    for step in ("Install Spinnaker SDK", "Configure FLIR camera access",
                 "Install Spinnaker Python binding", "Verify Spinnaker cameras"):
        assert f'skip_step "{step}" "$SPINNAKER_SKIPPED"' in source, step


def test_spinnaker_sdk_licence_is_left_to_the_operator():
    source = INSTALL_SCRIPT.read_text()
    install = source[source.index("install_spinnaker_sdk() {"):]
    install = install[:install.index("\n}\n")]

    # An inherited DEBIAN_FRONTEND=noninteractive would answer the prompt, and
    # without a terminal it cannot be shown at all.
    assert 'run_as_root env -u DEBIAN_FRONTEND apt-get install -y "$deb_dir"/*.deb' in install
    assert "[ ! -t 0 ]" in install
    # The FLIR packages ask for their licence through debconf; a
    # noninteractive frontend would decline it, or a preseed accept it, on
    # the operator's behalf.
    assert "noninteractive" not in install.replace("Not DEBIAN_FRONTEND=noninteractive", "")
    assert "accepted-flir-eula" not in source
    assert "debconf-set-selections" not in source


def test_usbfs_memory_unit_is_tracked_and_reversible():
    unit = (REPO_ROOT / "src" / "reachaq" / "hardware" / "reachaq-usbfs-memory.service").read_text()

    assert "Type=oneshot" in unit and "RemainAfterExit=yes" in unit
    commands = [line for line in unit.splitlines() if line.startswith("Exec")]
    assert any(line.startswith("ExecStart") and "echo 1000 >" in line for line in commands)
    assert any(line.startswith("ExecStop") and "echo 16 >" in line for line in commands)
    assert "WantedBy=multi-user.target" in unit


def test_generic_import_check_names_only_modules_in_the_checkout():
    """After the 1.4 rename it still imported reachAQ and checked tools, which
    no longer exist, so every install stopped at Verify generic imports."""
    source = INSTALL_SCRIPT.read_text()
    block = source[source.index("verify_imports() {"):]
    block = block[:block.index("\nPY\n")]
    imported = re.findall(r"^import (reachaq(?:\.\w+)+)$", block, re.M)
    assert imported, "no reachaq imports found"
    for name in imported:
        package = REPO_ROOT / "src" / Path(*name.split("."))
        assert package.is_dir() or package.with_suffix(".py").is_file(), name
    assert not re.search(r"^import (reachAQ|tools)\b", block, re.M)
    checked = re.search(r"for module in \(([^)]*)\):", block).group(1)
    for name in (part.strip() for part in checked.split(",")):
        assert name == "*plugins" or name in imported, name


def test_portable_installer_upgrades_a_v3_install():
    source = INSTALL_SCRIPT.read_text()

    # Before the settings directory is created: an empty ~/reachAQ would block the move.
    migrate = source.index('run_step "Migrate v3 settings" migrate_v3_settings')
    assert migrate < source.index('run_step "Create runtime directories" make_runtime_directories')
    # From the checkout's source, or in release mode the verified wheel.
    assert 'PACKAGE_DIR="$INSTALL_REPO/src/reachaq"' in source
    assert 'python3 "$PACKAGE_DIR/core/settings_migration.py"' in source
    # Before anything is installed into the environment, so no old finder or script survives it.
    uninstall = source.index('run_step "Uninstall v3 auto-trainer distributions" uninstall_v3_distributions')
    assert uninstall < source.index('run_step "Install PyTorch pose engine" install_torch_engine')
    # Right after the package the units start: a later stop must not leave a
    # unit naming a v3 module.
    refresh = source.index('run_step "Refresh installed SoftMouse units" refresh_installed_user_units')
    editable = source.index('run_step "Install reachAQ editable package" install_editable_package')
    assert editable < refresh < source.index('run_step "Restore $name pose plugin"')


def test_portable_installer_archives_an_environment_on_another_python():
    source = INSTALL_SCRIPT.read_text()

    assert 'archive_conda_environment "$existing"' in source
    assert '"$CONDA_BIN" rename -n "$INSTALL_ENV" "$archive_name"' in source


def test_portable_installer_can_skip_root_steps_without_hiding_them():
    source = INSTALL_SCRIPT.read_text()

    assert "INSTALL_SYSTEM=${REACHAQ_INSTALL_SYSTEM:-1}" in source
    for step in (
        "Update apt metadata",
        "Install base packages",
        "Configure RFID serial permissions",
        "Grant real-time priority to the stim loop",
        "Install CPU governor unit",
    ):
        assert f'skip_step "{step}" "$SYSTEM_SKIPPED"' in source, step


def test_every_focused_test_the_installer_runs_exists():
    """One missing entry makes pytest refuse the whole list (exit 4).

    test_gpu_preflight_fails_before_cameras_and_hardware was renamed on
    2026-07-29 and the installer kept naming it, so from then on its focused
    tests did not run at all, on every host, and the report said only FAIL.
    """
    source = INSTALL_SCRIPT.read_text()
    block = source[source.index("run_focused_tests() {"):]
    block = block[:block.index("\n}\n")]
    entries = re.findall(r"(tests/[\w/]+\.py(?:::\w+)?)", block)
    assert entries, "no focused tests found"
    missing = []
    for entry in entries:
        path, _, test = entry.partition("::")
        file = REPO_ROOT / path
        if not file.is_file():
            missing.append(entry)
        elif test and not re.search(rf"^def {re.escape(test)}\b", file.read_text(), re.M):
            missing.append(entry)
    assert not missing, f"focused tests that no longer exist: {missing}"


def test_portable_installer_resolves_requirements_from_the_checkout():
    source = INSTALL_SCRIPT.read_text()

    assert '(cd "$INSTALL_REPO" && conda_run python -m pip install -r requirements.txt)' in source


def test_portable_installer_configures_closed_loop_latency():
    """Both settings have to reach every rig, not just the one they were tuned on.

    Measured at 900 Hz under CPU load: without the rtprio allowance the stim
    loop's worst case is 6.05 ms against a 5 ms budget; with SCHED_FIFO it is
    0.155 ms. The governor is worth p50 12.55 -> 10.79 ms on live pose
    inference, and a runtime setting does not survive a reboot.
    """
    source = INSTALL_SCRIPT.read_text()

    assert 'begin_category "Closed-loop latency tuning"' in source
    assert 'run_step "Grant real-time priority to the stim loop"' in source
    assert 'run_step "Install CPU governor unit"' in source
    assert "/etc/security/limits.d/90-reachaq-rtprio.conf" in source
    assert "rtprio   80" in source, "priority must stay below the kernel's own RT threads"


def test_latency_setup_script_is_tracked_and_reversible():
    """The two settings must be applicable without re-running the installer.

    A rig that is already installed should not have to run a full install to
    change a governor, and every action has to have a documented way back.
    """
    script = REPO_ROOT / "src" / "reachaq" / "hardware" / "reachaq-latency-setup.sh"
    assert script.is_file()
    text = script.read_text()

    for action in ("status", "governor", "rtprio-enable", "rtprio-disable"):
        assert action in text, action
    # Both directions, or an operator cannot undo what they applied.
    assert "powersave" in text and "performance" in text
    assert "/etc/security/limits.d/90-reachaq-rtprio.conf" in text
    # status must be readable without root, so it can be inspected first.
    assert 'action="${1:-status}"' in text


def test_cpu_governor_unit_is_tracked_and_installable():
    unit = REPO_ROOT / "src" / "reachaq" / "hardware" / "reachaq-cpu-governor.service"
    assert unit.is_file()
    text = unit.read_text()

    assert "performance" in text
    assert "WantedBy=multi-user.target" in text
    # oneshot + RemainAfterExit, or systemd treats the unit as dead immediately
    # and "systemctl status" reports inactive on a working machine.
    assert "Type=oneshot" in text
    assert "RemainAfterExit=yes" in text
    # Driven through sysfs so it does not depend on the versioned linux-tools
    # package matching the running kernel. Checked on the command lines rather
    # than the whole file, which explains that choice in a comment.
    commands = [line for line in text.splitlines() if line.startswith("Exec")]
    assert commands, "no Exec lines"
    assert all("scaling_governor" in line for line in commands)
    assert not any("cpupower" in line for line in commands)
    # Stopping the unit has to hand the machine back to the distro default.
    assert any(line.startswith("ExecStop") and "powersave" in line for line in commands)


def test_portable_installer_covers_softmouse_rfid_requirements():
    source = INSTALL_SCRIPT.read_text()

    for package in (
        "dbus-user-session",
        "gnome-keyring",
        "libsecret-1-0",
        "libxcb-icccm4",
        "libxcb-xinerama0",
    ):
        assert package in source

    assert 'run_step "Configure RFID serial permissions"' in source
    assert 'run_step "Verify SoftMouse runtime"' in source
    assert 'run_step "Verify RFID runtime"' in source
    assert 'run_step "Verify SoftMouse systemd units"' in source
    assert "tests/animal_metadata_cli_test.py" in source
    assert "tests/animal_sources_test.py" in source
    assert "tests/softmouse_https_source_test.py" in source
    assert "tests/device/rfid_reader_test.py" in source
    assert "resolves outside the current checkout" in source


def test_desktop_launcher_installer_creates_terminal_entry(tmp_path):
    home = tmp_path / "home"
    desktop = home / "Desktop"
    config_dir = home / "reachAQ"
    fake_conda = tmp_path / "conda"
    home.mkdir()
    desktop.mkdir()
    config_dir.mkdir()
    fake_conda.write_text("#!/bin/sh\nexit 0\n")
    fake_conda.chmod(0o755)
    (config_dir / "system_configuration.yaml").write_text("test: true\n")
    (desktop / "ReachAQ-startup").write_text("obsolete\n")
    # Inherited REACHAQ_* settings redirect where the installer writes, so a
    # caller's REACHAQ_USER_BIN_DIR sent the launcher outside this test's HOME.
    inherited = {key: value for key, value in os.environ.items()
                 if not key.startswith("REACHAQ_")}
    env = {
        **inherited,
        "HOME": str(home),
        "REACHAQ_CONDA_BIN": str(fake_conda),
        "REACHAQ_INSTALL_REPO": str(REPO_ROOT),
        "REACHAQ_INSTALL_CONFIG_DIR": str(config_dir),
        "REACHAQ_DESKTOP_DIR": str(desktop),
    }

    completed = subprocess.run(
        [str(DESKTOP_INSTALL_SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    entry = (desktop / "reachAQ.desktop").read_text()
    assert "Terminal=true" in entry
    assert "Icon=reachaq" in entry
    icons = home / ".local/share/icons/hicolor"
    assert (icons / "scalable/apps/reachaq.svg").is_file()
    for size in (16, 48, 192, 512):
        assert (icons / f"{size}x{size}/apps/reachaq.png").is_file()
    assert str(home / ".local/bin/reachaq-launcher") in entry
    assert not (desktop / "ReachAQ-startup").exists()
    assert os.access(home / ".local/bin/reachaq-launcher", os.X_OK)
    installed_launcher = (home / ".local/bin/reachaq-launcher").read_text()
    assert 'lock_dir="$runtime_root/reachaq"' in installed_launcher
    assert 'exec 9<"$lock_dir"' in installed_launcher
    assert 'exec 9>"$lock_file"' not in installed_launcher
    assert "stat -c '%u'" in installed_launcher
    assert "stat -c '%a'" in installed_launcher
    launcher_config = (home / ".config/reachaq/launcher.conf").read_text()
    assert f"CONDA_BIN={fake_conda}" in launcher_config
    assert f"SYSTEM_CONFIG={config_dir / 'system_configuration.yaml'}" in launcher_config


def test_desktop_launcher_installer_stops_at_a_failed_command(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    fake_conda = tmp_path / "conda"
    fake_conda.write_text("#!/bin/sh\nexit 0\n")
    fake_conda.chmod(0o755)
    # A file where an icon directory goes: the launcher and commands install,
    # then creating that directory fails partway through.
    blocked = home / ".local/share/icons/hicolor/16x16"
    blocked.parent.mkdir(parents=True)
    blocked.write_text("not a directory\n")
    inherited = {key: value for key, value in os.environ.items()
                 if not key.startswith("REACHAQ_")}
    env = {
        **inherited,
        "HOME": str(home),
        "REACHAQ_CONDA_BIN": str(fake_conda),
        "REACHAQ_INSTALL_REPO": str(REPO_ROOT),
        "REACHAQ_INSTALL_CONFIG_DIR": str(home / "reachAQ"),
        "REACHAQ_DESKTOP_DIR": str(home / "Desktop"),
    }

    completed = subprocess.run(
        [str(DESKTOP_INSTALL_SCRIPT)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, check=False)

    assert completed.returncode != 0
    assert "install-reachaq-desktop.sh: stopped at line" in completed.stderr
    assert "mkdir -p" in completed.stderr
    assert (home / ".local/bin/reachaq-launcher").exists()
    # Nothing after the failed command ran.
    assert not (home / ".config/reachaq/launcher.conf").exists()
    assert not (home / "Desktop/reachAQ.desktop").exists()


def test_softmouse_rfid_python_dependencies_are_packaged():
    project = PROJECT.read_text()

    for dependency in ("openpyxl", "requests", "keyring", "pyserial"):
        assert dependency in project


def test_softmouse_service_supports_installer_conda_locations():
    service = SOFTMOUSE_SERVICE.read_text()

    assert "%h/anaconda3/bin" in service
    assert "%h/miniconda3/bin" in service
    assert "%h/mambaforge/bin" in service
    assert "conda run --no-capture-output -n reachaq" in service
    assert "/home/christielab10/anaconda3" not in service


def test_documented_conda_application_launches_stream_terminal_output():
    launch_lines = []
    for document in REPO_ROOT.rglob("*.md"):
        for line_number, line in enumerate(document.read_text().splitlines(), start=1):
            if "conda run" in line and (
                "python -m reachaq.app" in line or "reachaq-headless" in line
            ):
                launch_lines.append((document, line_number, line))

    assert launch_lines
    missing_live_output = [
        f"{document.relative_to(REPO_ROOT)}:{line_number}: {line}"
        for document, line_number, line in launch_lines
        if "--no-capture-output" not in line
    ]
    assert not missing_live_output, (
        "Long-running conda launches must use --no-capture-output for live terminal logs:\n"
        + "\n".join(missing_live_output)
    )


def test_installers_keep_the_user_site_out_of_the_environment():
    # pip in the conda environment otherwise sees ~/.local and uninstalls the
    # operator's own --user packages when it replaces them.
    for script in (INSTALL_SCRIPT, REPO_ROOT / "tools" / "install" / "reachaq-plugin-install.sh"):
        source = script.read_text()
        assert "\nexport PYTHONNOUSERSITE=1\n" in source, script.name
        assert source.index("export PYTHONNOUSERSITE=1") < source.index("conda_run"), script.name
