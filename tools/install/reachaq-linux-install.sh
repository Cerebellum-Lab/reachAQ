#!/usr/bin/env bash

# reachAQ Linux host setup.
#
# It first checks the host against tools/install/supported-platforms.json
# (docs/linux-install/supported-platforms.md). A host that is not on the list
# is installed anyway, untested, with a WARN in the report naming what is
# outside it; only a check that cannot run stops the install.
#
# This script excludes the NI-DAQ/PXI and PEAK CAN drivers, NVIDIA kernel
# drivers and channel mappings. The single no-argument workflow installs every
# portable component into a Python 3.10 Conda environment: the application,
# PyTorch for the built-in keypoint backend (the environment's one CUDA
# runtime, CUDA 12.8), and all tracked verification. It installs the FLIR
# Spinnaker SDK and its Python binding from the operator's own download
# (REACHAQ_SPINNAKER_DOWNLOADS, default ~/Downloads; reachAQ ships no FLIR
# software); REACHAQ_INSTALL_SPINNAKER=0 leaves them out on a host without
# FLIR cameras. It installs no pose plugin:
# tools/install/reachaq-plugin-install.sh adds the DeepLabCut plugin (with its
# TensorFlow engine and that engine's CUDA 11.8 runtime, kept apart from
# PyTorch's) or the YOLO plugin on demand.
#
# Rerunning it is the update path. An existing environment on another Python
# version is kept, renamed <env>-py<version>-<date>, and a fresh one is built.
# Either way the pose plugins the environment had are reinstalled from this
# checkout; on the first update after the plugins existed, an environment with
# deeplabcut or ultralytics installed gets the matching plugin.
# REACHAQ_INSTALL_SYSTEM=0 skips the steps that need root (apt packages, groups,
# limits, systemd, installing the Spinnaker SDK and camera access), for
# rerunning on a host that already has them; an installed SDK is still checked.
#
# Release mode installs a GitHub release instead of this checkout
# (docs/linux-install/release-install.md). It is selected by the installer of a
# release, which carries tools/install/RELEASE_VERSION, or by
# REACHAQ_INSTALL_RELEASE=<tag>|latest. It needs REACHAQ_UPDATER_GITHUB_TOKEN
# in the environment, downloads the release's wheels and SHA256SUMS through the
# GitHub API, verifies every file before installing anything, installs the
# wheels with pip (no editable install, no test extra), and takes the systemd
# units, icons and settings migration from the verified reachaq wheel. The
# git-only steps (Git LFS, the focused tests, reachaq-sync) are SKIPs saying
# so. Without it, the checkout install is unchanged, and stays the one for
# lab rigs.
#
# The first failed step stops the install, and the report names it and its
# command (run_step in plugin-install-lib.sh). `set -e` is not used, so the
# report is always printed.

set -o pipefail
# Python in the conda environment otherwise also sees the operator's user
# site (~/.local/lib/pythonX.Y/site-packages): pip then counts packages
# installed there with `pip install --user` as already present, and
# uninstalls them from ~/.local when it replaces them, breaking whatever else
# uses them. Seen on a test host: torch's nvidia-*-cu12 wheels were removed
# from ~/.local. Every `conda run` below inherits this.
export PYTHONNOUSERSITE=1

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_REPO=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)
if [ -z "$DEFAULT_REPO" ]; then
    DEFAULT_REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
fi

INSTALL_REPO=${REACHAQ_INSTALL_REPO:-$DEFAULT_REPO}
INSTALL_ENV=${REACHAQ_INSTALL_ENV:-reachaq}
INSTALL_PYTHON=${REACHAQ_INSTALL_PYTHON:-3.10}
INSTALL_SYSTEM=${REACHAQ_INSTALL_SYSTEM:-1}
INSTALL_CONFIG_DIR=${REACHAQ_INSTALL_CONFIG_DIR:-${REACHAQ_CONFIG_DIR:-$HOME/reachAQ}}
INSTALL_DATA_DIR=${REACHAQ_INSTALL_DATA_DIR:-$HOME/Documents/rawdatalocal}
INSTALL_SPINNAKER=${REACHAQ_INSTALL_SPINNAKER:-1}
SPINNAKER_DOWNLOADS=${REACHAQ_SPINNAKER_DOWNLOADS:-$HOME/Downloads}
INSTALL_OPERATOR=${SUDO_USER:-${USER:-$(id -un)}}
REALTIME_GROUP=${REACHAQ_INSTALL_REALTIME_GROUP:-reachaq-rt}
REALTIME_LIMITS_FILE=/etc/security/limits.d/90-reachaq-rtprio.conf

# Release mode (see above). INSTALLER_RELEASE is the release this installer
# came from, when it came from one; the release it installs must be that one.
INSTALLER_RELEASE=""
if [ -f "$SCRIPT_DIR/RELEASE_VERSION" ]; then
    INSTALLER_RELEASE=$(tr -d '[:space:]' < "$SCRIPT_DIR/RELEASE_VERSION")
fi
INSTALL_RELEASE=${REACHAQ_INSTALL_RELEASE:-$INSTALLER_RELEASE}
RELEASE_DIR=""
RELEASE_TAG=""
RELEASE_VERSION=""
# The reachaq package the units, icons and settings migration are read from:
# the checkout's source, or in release mode the verified wheel, unpacked by
# fetch_release (which sets it).
PACKAGE_DIR="$INSTALL_REPO/src/reachaq"
if [ -n "$INSTALL_RELEASE" ]; then
    INSTALL_REPO=""
    PACKAGE_DIR=""
fi

CURRENT_CATEGORY="General"
RESULT_NAMES=()
RESULT_STATES=()
RESULT_DETAILS=()
PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
WARN_COUNT=0
REPORT_PRINTED=false
REPORT_TITLE="reachAQ install report"
REPORT_FOOTER="NI-DAQ, PEAK CAN and NVIDIA kernel drivers are not installed by this script."
if [ -n "$INSTALL_RELEASE" ]; then
    REPORT_FOOTER="$REPORT_FOOTER
Release mode: to update, run the installer of a newer release; reachaq-sync is for checkout installs."
fi
RERUN_HINT="tools/install/reachaq-linux-install.sh"
CONDA_BIN=""
# Pose plugins the environment had before this run, reinstalled after it.
PLUGINS_TO_RESTORE=()

if [ "$#" -ne 0 ]; then
    printf '%s\n' \
        'reachaq-linux-install.sh does not accept arguments.' \
        'Run it with no options; every install and verification category is attempted.' >&2
    exit 2
fi

# Run as the operator: it asks sudo for the steps that need root. Under sudo,
# HOME is /root, so conda, the environment, the launcher, the settings and the
# Spinnaker download folder would all be root's.
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
    printf '%s\n' \
        'Do not run reachaq-linux-install.sh with sudo. Run it as the operator' \
        "($SUDO_USER); it asks for sudo itself for the steps that need root." >&2
    exit 2
fi

# shellcheck source=plugin-install-lib.sh
if ! . "$SCRIPT_DIR/plugin-install-lib.sh"; then
    printf 'Cannot load %s; the checkout is incomplete.\n' "$SCRIPT_DIR/plugin-install-lib.sh" >&2
    exit 1
fi

trap on_exit EXIT
trap on_interrupt INT TERM

run_as_root() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    elif have_command sudo; then
        sudo "$@"
    else
        printf 'Root privileges are required, but sudo is unavailable.\n' >&2
        return 127
    fi
}

# The list is data (supported-platforms.json), read with the host's python3
# because nothing else is installed yet. Exit 1 from the check means the host
# is not on the list: a warning, not a stop, because the list records what has
# been tested rather than what cannot work. Anything else means the check
# itself broke, and that stops the install.
check_supported_platform() {
    if ! have_command python3; then
        printf 'python3 is required to check the platform (Ubuntu ships it: apt install python3).\n' >&2
        return 127
    fi
    local output result outside
    output=$(python3 "$SCRIPT_DIR/platform_check.py")
    result=$?
    [ -n "$output" ] && printf '%s\n' "$output"
    if [ "$result" -ne 1 ]; then
        return "$result"
    fi
    outside=$(printf '%s\n' "$output" \
        | awk 'sub(/^unsupported: /, "") { printf "%s%s", sep, $0; sep = " | " }')
    # Python also exits 1 on an uncaught error (a host python3 too old to even
    # import the check, for one). Exit 1 means "outside the list" only when
    # the check said what is outside it; otherwise the check broke.
    if [ -z "$outside" ]; then
        printf 'The platform check failed without reporting a result (exit 1); see its error above.\n' >&2
        return 2
    fi
    warn_step "Host is outside the supported platform list" "$outside"
    printf '%s\n' \
        'This host is not on the supported platform list (tools/install/supported-platforms.json,' \
        'explained in docs/linux-install/supported-platforms.md). Installing anyway, untested;' \
        'a later step may fail because of it (with no NVIDIA driver, the GPU checks will).' >&2
    return 0
}

apt_update() {
    run_as_root env DEBIAN_FRONTEND=noninteractive apt-get update
}

apt_install_base() {
    run_as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y \
        build-essential \
        can-utils \
        dbus-user-session \
        desktop-file-utils \
        dkms \
        expat \
        ffmpeg \
        git \
        git-lfs \
        gnome-keyring \
        iproute2 \
        libegl1 \
        libfontconfig1 \
        libgl1 \
        libopenal1 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xfixes0 \
        libxcb-xinerama0 \
        libxcb-xkb1 \
        libxkbcommon-x11-0 \
        libsecret-1-0 \
        pkg-config \
        v4l-utils \
        wget
}

check_repo() {
    test -f "$INSTALL_REPO/pyproject.toml" \
        && test -f "$INSTALL_REPO/requirements.txt" \
        && test -d "$INSTALL_REPO/src/reachaq/app"
}

# Release mode's check_repo: the files of the unpacked installer it runs.
check_installer() {
    local name missing=0
    for name in plugin-install-lib.sh platform_check.py supported-platforms.json \
            cuda_runtime_check.py spinnaker_download.py release_fetch.py \
            install-reachaq-desktop.sh bin/reachaq desktop/reachaq-launcher \
            desktop/reachaq.desktop.in; do
        if [ ! -f "$SCRIPT_DIR/$name" ]; then
            printf 'The installer is incomplete: %s is missing.\n' "$SCRIPT_DIR/$name" >&2
            missing=1
        fi
    done
    return "$missing"
}

# v3 kept its settings in ~/Autotrainer and ~/.config/Colorado. Moved before
# make_runtime_directories, which would otherwise create an empty ~/reachAQ the
# migration then refuses to move onto. It runs from the checkout (in release
# mode, the verified wheel) with the host's python3: the module needs only the
# standard library, and the reachaq environment may not exist yet. A settings directory named by
# REACHAQ_CONFIG_DIR or REACHAQ_INSTALL_CONFIG_DIR is the operator's choice
# and is left alone.
migrate_v3_settings() {
    if [ "$INSTALL_CONFIG_DIR" != "$HOME/reachAQ" ]; then
        printf 'Settings directory is %s; nothing to migrate.\n' "$INSTALL_CONFIG_DIR"
        return 0
    fi
    python3 "$PACKAGE_DIR/core/settings_migration.py"
}

make_runtime_directories() {
    mkdir -p "$INSTALL_CONFIG_DIR" "$INSTALL_DATA_DIR"
}

ensure_realtime_priority_limits() {
    # The 900 Hz stim loop asks for SCHED_FIFO so its wake-up latency is
    # bounded. Measured on a rig under CPU load, 60 s at 900 Hz: without this
    # the worst case is 6.05 ms with 0.026% of cycles past the 5 ms budget;
    # with it, 0.155 ms and no misses. A stock install grants no rtprio at all,
    # so without this file the loop silently runs at normal priority.
    if ! getent group "$REALTIME_GROUP" >/dev/null 2>&1; then
        run_as_root groupadd --system "$REALTIME_GROUP" || return
    fi
    if ! id -nG "$INSTALL_OPERATOR" | tr ' ' '\n' | grep -qx "$REALTIME_GROUP"; then
        run_as_root usermod --append --groups "$REALTIME_GROUP" "$INSTALL_OPERATOR" || return
        printf '%s\n' \
            "$INSTALL_OPERATOR was added to $REALTIME_GROUP. Log out and back in before the stim loop can use it."
    fi
    # Priority 80 stays below the kernel's own real-time threads, which run at
    # 99, so a runaway loop cannot lock the machine out.
    printf '%s\n' \
        "# reachAQ: allow the stim-camera capture thread to run SCHED_FIFO." \
        "# Installed by tools/install/reachaq-linux-install.sh." \
        "@${REALTIME_GROUP}   -   rtprio   80" \
        "@${REALTIME_GROUP}   -   memlock  524288" \
        | run_as_root tee "$REALTIME_LIMITS_FILE" >/dev/null || return
    printf 'Wrote %s\n' "$REALTIME_LIMITS_FILE"
}

install_cpu_governor_unit() {
    # intel_pstate defaults to powersave, which on the reference workstation
    # holds the P-cores near 2700 MHz under sustained load against a 5000 MHz
    # ceiling. Measured effect on live pose inference: p50 12.55 -> 10.79 ms,
    # p99 17.58 -> 11.53 ms. Runtime changes do not survive a reboot, hence a
    # unit rather than a one-off command.
    if ! have_command systemctl; then
        printf 'systemd is unavailable; set the governor manually.\n' >&2
        return 1
    fi
    run_as_root install -m 0644 \
        "$PACKAGE_DIR/hardware/reachaq-cpu-governor.service" \
        /etc/systemd/system/reachaq-cpu-governor.service || return
    run_as_root systemctl daemon-reload || return
    run_as_root systemctl enable --now reachaq-cpu-governor.service || return
    printf 'Governor is now %s\n' \
        "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
}

ensure_rfid_serial_group() {
    if ! getent group dialout >/dev/null 2>&1; then
        run_as_root groupadd --system dialout || return
    fi
    if id -nG "$INSTALL_OPERATOR" | tr ' ' '\n' | grep -qx dialout; then
        printf '%s already belongs to the dialout group.\n' "$INSTALL_OPERATOR"
        return 0
    fi
    run_as_root usermod --append --groups dialout "$INSTALL_OPERATOR" || return
    printf '%s\n' \
        "$INSTALL_OPERATOR was added to dialout. Log out and back in before using the RFID reader."
}

install_miniconda() {
    local machine
    machine=$(uname -m)
    local installer_arch
    case "$machine" in
        x86_64) installer_arch=x86_64 ;;
        *)
            printf 'Unsupported Miniconda architecture: %s\n' "$machine" >&2
            return 2
            ;;
    esac
    if [ -e "$HOME/miniconda3" ]; then
        printf '%s already exists; refusing to overwrite it.\n' "$HOME/miniconda3" >&2
        return 3
    fi
    local temporary_dir
    temporary_dir=$(mktemp -d) || return 4
    local installer="$temporary_dir/miniconda.sh"
    local url="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-${installer_arch}.sh"
    if have_command wget; then
        wget -O "$installer" "$url"
    elif have_command curl; then
        curl -fL -o "$installer" "$url"
    else
        printf 'wget or curl is required to install Miniconda.\n' >&2
        rmdir "$temporary_dir" 2>/dev/null || true
        return 5
    fi
    local download_result=$?
    if [ "$download_result" -eq 0 ]; then
        bash "$installer" -b -p "$HOME/miniconda3"
        download_result=$?
    fi
    rm -f "$installer"
    rmdir "$temporary_dir" 2>/dev/null || true
    return "$download_result"
}

ensure_conda_environment() {
    local wanted existing
    wanted=$(printf '%s' "$INSTALL_PYTHON" | cut -d. -f1-2)
    existing=$("$CONDA_BIN" run -n "$INSTALL_ENV" python -c \
        'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
    if [ -n "$existing" ] && [ "$existing" = "$wanted" ]; then
        printf 'Conda environment %s already exists with Python %s.\n' \
            "$INSTALL_ENV" "$existing"
        return 0
    fi
    if [ -n "$existing" ]; then
        archive_conda_environment "$existing" || return
    fi
    "$CONDA_BIN" create -y -n "$INSTALL_ENV" "python=$INSTALL_PYTHON"
}

# An environment on another Python cannot be upgraded in place - pip refuses a
# package whose requires-python it does not meet - so keep it, renamed, and
# build fresh. The last working environment stays one `conda run -n` away.
archive_conda_environment() {
    local old_python=$1
    local archive_name
    archive_name="${INSTALL_ENV}-py${old_python//./}-$(date +%Y%m%d)"
    if "$CONDA_BIN" env list | awk '{print $1}' | grep -qx "$archive_name"; then
        printf 'Cannot archive %s: %s already exists. Rename or remove it, then rerun.\n' \
            "$INSTALL_ENV" "$archive_name" >&2
        return 1
    fi
    printf 'Archiving the Python %s environment %s as %s.\n' \
        "$old_python" "$INSTALL_ENV" "$archive_name"
    "$CONDA_BIN" rename -n "$INSTALL_ENV" "$archive_name" || return
    # conda rewrites the paths inside files its own packages installed, but not
    # the first line of pip's console scripts, which still names the old
    # location - where the new environment is about to be built.
    local archive_prefix old_prefix script
    archive_prefix=$("$CONDA_BIN" run -n "$archive_name" python -c \
        'import sys; print(sys.prefix)') || return
    old_prefix="${archive_prefix%/*}/$INSTALL_ENV"
    for script in "$archive_prefix"/bin/*; do
        [ -f "$script" ] || continue
        if head -n 1 "$script" 2>/dev/null | grep -q "^#!$old_prefix/bin/"; then
            sed -i "1s|^#!$old_prefix/bin/|#!$archive_prefix/bin/|" "$script" || return
        fi
    done
    printf 'Run the archived environment with: conda run --no-capture-output -n %s python -m reachaq.app\n' \
        "$archive_name"
    # The new environment is built from nothing; it gets the plugins the one
    # it replaces had. A failed probe must not stop the new environment being
    # built: stopping here would leave no environment named $INSTALL_ENV, and
    # the rerun would then restore nothing. It is a WARN, and the list read
    # before archiving is kept.
    if ! find_plugins_to_restore "$archive_name"; then
        warn_step "Find pose plugins to restore from $archive_name" \
            "probe failed; kept: ${PLUGINS_TO_RESTORE[*]:-none}"
    fi
}

# find_plugins_to_restore <env>: sets PLUGINS_TO_RESTORE to the plugins <env>
# has registered, plus those inferred from engines installed before the
# plugins existed. An update never strips an engine, so a probe that fails on
# an existing environment fails this too and leaves PLUGINS_TO_RESTORE as it
# was; an environment that does not exist yet has none.
find_plugins_to_restore() {
    local env=$1
    local installed legacy found
    installed=$(installed_pose_plugins "$env") || return
    legacy=$(legacy_pose_engines "$env") || return
    found=$(printf '%s\n%s\n' "$installed" "$legacy" | known_plugins_in)
    PLUGINS_TO_RESTORE=()
    if [ -n "$found" ]; then
        mapfile -t PLUGINS_TO_RESTORE <<< "$found"
    fi
    printf 'Pose plugins to restore from %s: %s\n' \
        "$env" "${PLUGINS_TO_RESTORE[*]:-none}"
}

# requirements.txt holds `-e .`, which pip resolves against the working
# directory rather than the file, so run from the checkout: started from
# anywhere else, this step failed with "does not appear to be a Python project".
install_python_requirements() {
    (cd "$INSTALL_REPO" && conda_run python -m pip install -r requirements.txt)
}

# v3 installed reachAQ as auto-trainer* distributions (eight, plus the
# auto-trainer-pose-* plugins); some rigs also have upstream's
# auto-trainer-api and auto-trainer-training. reachaq replaces them all. Left
# installed, their editable finders would keep importing the old autotrainer.*
# tree and their console scripts would shadow the new ones.
uninstall_v3_distributions() {
    local names
    names=$(conda_run python - <<'PY'
from importlib.metadata import distributions

names = {dist.metadata["Name"] for dist in distributions() if dist.metadata["Name"]}
print("\n".join(sorted(n for n in names if n.lower().replace("_", "-").startswith("auto-trainer"))))
PY
) || return
    if [ -z "$names" ]; then
        printf 'No auto-trainer distributions installed.\n'
        return 0
    fi
    printf 'Uninstalling: %s\n' "$(printf '%s ' $names)"
    # shellcheck disable=SC2086 # one distribution name per word
    conda_run python -m pip uninstall -y $names
}

install_editable_package() {
    conda_run python -m pip install -e "$INSTALL_REPO[test]"
}

# Release mode's install_python_requirements and install_editable_package:
# the verified wheel, with its dependencies, and no test extra.
install_release_wheel() {
    pip_install_wheel "$(release_wheel reachaq)"
}

# The installed reachaq, and each restored plugin, is the release's version
# and a regular install, not an editable checkout left in place.
verify_installed_release() {
    conda_run python - "$RELEASE_VERSION" "${PLUGINS_TO_RESTORE[@]}" <<'PY'
import json
import sys
from importlib.metadata import distribution

wanted = sys.argv[1]
for name in ["reachaq", *(f"reachaq-pose-{plugin}" for plugin in sys.argv[2:])]:
    dist = distribution(name)
    if dist.version != wanted:
        raise SystemExit(f"{name} {dist.version} is installed, not the release's {wanted}")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct.get("dir_info", {}).get("editable"):
        raise SystemExit(f"{name} is still an editable install of {direct.get('url')}")
    print(f"{name} {dist.version} installed from the release")
PY
}

# The built-in keypoint backend runs on torch, and the DeepLabCut plugin
# requires it. Installed first, from the `torch` extra of
# reachaq: left to resolve it alone pip takes the newest build -
# CUDA 13, which TensorFlow cannot share a process with - only for this step to
# replace it, leaving the CUDA 13 libraries behind.
install_torch_engine() {
    local pyproject="$INSTALL_REPO/pyproject.toml"
    if [ -n "$INSTALL_RELEASE" ]; then
        pyproject=$(release_wheel reachaq)
    fi
    if [ "$(uname -m)" = x86_64 ]; then
        install_extra "$pyproject" torch --index-url https://download.pytorch.org/whl/cu128
    else
        install_extra "$pyproject" torch
    fi
}

# pip check, with exactly the two TensorFlow caps the installer overrides on
# purpose allowed through. Anything else is a real conflict and fails.
verify_python_dependencies() {
    local report
    report=$(conda_run python -m pip check 2>&1)
    local unexpected
    unexpected=$(printf '%s\n' "$report" \
        | grep -v -E '^tensorflow [0-9.]+ has requirement (numpy|typing-extensions)' \
        | grep -v -E '^No broken requirements found|^ERROR conda|^$')
    printf '%s\n' "$report"
    if [ -n "$unexpected" ]; then
        printf 'Unexpected dependency conflicts:\n%s\n' "$unexpected" >&2
        return 1
    fi
}

install_desktop_launcher() {
    local mode=checkout
    [ -n "$INSTALL_RELEASE" ] && mode=release
    REACHAQ_INSTALL_MODE="$mode" \
    REACHAQ_INSTALL_RELEASE_TAG="$RELEASE_TAG" \
    REACHAQ_INSTALL_ICON_DIR="$PACKAGE_DIR/app/view/icons" \
    REACHAQ_INSTALL_REPO="$INSTALL_REPO" \
    REACHAQ_INSTALL_ENV="$INSTALL_ENV" \
    REACHAQ_INSTALL_CONFIG_DIR="$INSTALL_CONFIG_DIR" \
    REACHAQ_CONDA_BIN="$CONDA_BIN" \
        "${INSTALL_REPO:-${SCRIPT_DIR%/tools/install}}/tools/install/install-reachaq-desktop.sh"
}

# install-reachaq-desktop.sh installs `reachaq` and `reachaq-sync` beside the
# desktop launcher (in release mode `reachaq` only). Check they landed and
# run, rather than trusting its exit.
verify_terminal_commands() {
    local bin_dir=${REACHAQ_USER_BIN_DIR:-$HOME/.local/bin}
    local command_name
    if [ -n "$INSTALL_RELEASE" ]; then
        if [ ! -x "$bin_dir/reachaq" ]; then
            printf 'Missing terminal command: %s\n' "$bin_dir/reachaq" >&2
            return 1
        fi
        bash -n "$bin_dir/reachaq"
        return
    fi
    for command_name in reachaq reachaq-sync; do
        if [ ! -x "$bin_dir/$command_name" ]; then
            printf 'Missing terminal command: %s\n' "$bin_dir/$command_name" >&2
            return 1
        fi
    done
    "$bin_dir/reachaq-sync" --help >/dev/null
}

# A convolution rather than a matmul, because cuDNN is what the two frameworks
# fought over, and a matmul never touches it.
verify_torch_gpu_runtime() {
    conda_run python - <<'PY'
import torch
from reachaq.inference import detect_gpu_runtime

status = detect_gpu_runtime(required_backend="torch")
print(status)
if not status.is_available:
    raise SystemExit(status.error)

image = torch.ones((1, 3, 32, 32), device="cuda")
result = torch.nn.functional.conv2d(image, torch.ones((4, 3, 3, 3), device="cuda"))
torch.cuda.synchronize()
print("PyTorch GPU convolution device:", result.device,
      "cuDNN", torch.backends.cudnn.version())
PY
}

# Exactly one CUDA runtime per engine: torch's CUDA 12.8 for the base install,
# plus the DeepLabCut plugin's isolated CUDA 11.8 only when that plugin is in.
verify_single_cuda_runtime() {
    conda_run python "$SCRIPT_DIR/cuda_runtime_check.py"
}

# reachAQ ships no FLIR software. The SDK and its Python binding come from the
# operator's own download from Teledyne FLIR (docs/linux-install/flir-spinnaker.md),
# found in $SPINNAKER_DOWNLOADS by spinnaker_download.py.

# The installed libspinnaker version as FLIR numbers it (3.2.0.57), or
# nothing. A Debian epoch ("1:") or revision ("-1") is dropped.
spinnaker_sdk_version() {
    local version
    version=$(dpkg-query -W -f='${Status} ${Version}\n' libspinnaker 2>/dev/null \
        | sed -n 's/^install ok installed //p')
    version=${version#*:}
    printf '%s' "${version%%-*}"
}

install_spinnaker_sdk() {
    local installed
    installed=$(spinnaker_sdk_version)
    if [ -n "$installed" ]; then
        python3 "$SCRIPT_DIR/spinnaker_download.py" supported "$installed"
        local supported=$?
        if [ "$supported" -eq 1 ]; then
            printf '%s\n' \
                "Remove Spinnaker $installed with the remove_spinnaker.sh of its own download," \
                'then rerun, and the installer installs a supported release from the download.' >&2
            return 1
        elif [ "$supported" -ne 0 ]; then
            printf 'The Spinnaker version check itself failed (exit %d); see above.\n' "$supported" >&2
            return "$supported"
        fi
        printf 'Spinnaker SDK %s is already installed.\n' "$installed"
        return 0
    fi
    if [ "$INSTALL_SYSTEM" = "0" ]; then
        printf '%s\n' \
            'The Spinnaker SDK is not installed, and installing it needs root, which' \
            'REACHAQ_INSTALL_SYSTEM=0 rules out. Rerun without REACHAQ_INSTALL_SYSTEM=0, or with' \
            'REACHAQ_INSTALL_SPINNAKER=0 on a host without FLIR cameras.' >&2
        return 1
    fi
    if ! have_command apt-get || ! have_command dpkg; then
        printf 'apt-get and dpkg are required to install the Spinnaker SDK packages.\n' >&2
        return 127
    fi
    local ubuntu arch work deb_dir result
    ubuntu=$(. /etc/os-release && printf '%s' "$VERSION_ID")
    arch=$(dpkg --print-architecture)
    work=$(mktemp -d) || return
    deb_dir=$(python3 "$SCRIPT_DIR/spinnaker_download.py" extract-sdk \
        --dir "$SPINNAKER_DOWNLOADS" --dest "$work" --ubuntu "$ubuntu" --arch "$arch")
    result=$?
    # stdin only: `... 2>&1 | tee install.log` still answers from the terminal.
    if [ "$result" -eq 0 ] && [ ! -t 0 ]; then
        printf '%s\n' \
            'Installing the Spinnaker SDK shows the FLIR licence agreement, which the operator' \
            'must read and accept, so it needs input from a terminal. Run the installer from a' \
            'terminal, without redirecting its input.' >&2
        result=1
    fi
    if [ "$result" -eq 0 ]; then
        # Not DEBIAN_FRONTEND=noninteractive, and not one inherited either: the
        # FLIR packages ask, through debconf, for the FLIR Spinnaker SDK licence
        # to be accepted, and that is the operator's decision. Declining it
        # fails this step (the licence question defaults to decline).
        printf '%s\n' \
            '' \
            'The FLIR packages now show the FLIR Spinnaker SDK licence agreement.' \
            'Read it and accept it to continue; declining stops the install.' \
            'Note: the libspinnaker package reports the install to FLIR (Google Analytics).' \
            ''
        run_as_root env -u DEBIAN_FRONTEND apt-get install -y "$deb_dir"/*.deb
        result=$?
        if [ "$result" -ne 0 ]; then
            printf '%s\n' \
                'Installing the Spinnaker packages failed. If the licence agreement was declined, or' \
                'could not be shown because the installer is not running in a terminal, rerun it from' \
                'a terminal and accept it.' >&2
        fi
    fi
    rm -rf "$work"
    return "$result"
}

# What FLIR's interactive install_spinnaker.sh offers, done without its
# prompts: camera access through the flirimaging group (and plugdev), and
# 1000 MB of USB-FS buffer memory (the kernel's 16 MB starves USB3 cameras).
# The udev rule is rewritten rather than appended to, so reruns do not repeat
# its lines. FLIR's GenTL and example PATH settings are not needed by PySpin
# and are left out.
configure_flir_camera_access() {
    run_as_root groupadd -f flirimaging || return
    local group added=0
    for group in flirimaging plugdev; do
        getent group "$group" >/dev/null 2>&1 || continue
        if ! id -nG "$INSTALL_OPERATOR" | tr ' ' '\n' | grep -qx "$group"; then
            run_as_root usermod --append --groups "$group" "$INSTALL_OPERATOR" || return
            added=1
        fi
    done
    printf '%s\n' \
        'SUBSYSTEM=="usb", ATTRS{idVendor}=="1e10", GROUP="flirimaging"' \
        'SUBSYSTEM=="usb", ATTRS{idVendor}=="1724", GROUP="flirimaging"' \
        | run_as_root tee /etc/udev/rules.d/40-flir-spinnaker.rules >/dev/null || return
    run_as_root udevadm control --reload-rules || return
    run_as_root udevadm trigger --subsystem-match=usb || return
    if ! have_command systemctl; then
        printf 'systemd is unavailable; set /sys/module/usbcore/parameters/usbfs_memory_mb to 1000 at boot.\n' >&2
        return 1
    fi
    run_as_root install -m 0644 \
        "$PACKAGE_DIR/hardware/reachaq-usbfs-memory.service" \
        /etc/systemd/system/reachaq-usbfs-memory.service || return
    run_as_root systemctl daemon-reload || return
    run_as_root systemctl enable --now reachaq-usbfs-memory.service || return
    printf 'USB-FS memory is now %s MB\n' \
        "$(cat /sys/module/usbcore/parameters/usbfs_memory_mb 2>/dev/null || echo unknown)"
    if [ "$added" = 1 ]; then
        printf '%s\n' \
            "$INSTALL_OPERATOR was added to flirimaging/plugdev. Log out and back in before using the cameras."
    fi
}

# The binding must match the SDK's major.minor; one the environment already
# has is kept, so a rerun needs no download.
installed_spinnaker_binding_matches() {
    local sdk=$1 have
    [ -n "$CONDA_BIN" ] || return 1
    conda_env_exists "$INSTALL_ENV" || return 1
    have=$(conda_run python -c \
        'from importlib.metadata import version; print(version("spinnaker-python"))' \
        2>/dev/null | tail -n 1)
    if [ -z "$have" ] || [ "${have%.*.*}" != "${sdk%.*.*}" ]; then
        return 1
    fi
    printf 'Spinnaker Python binding %s is installed for SDK %s.\n' "$have" "$sdk"
}

spinnaker_python_tag() {
    printf 'cp%s' "$(printf '%s' "$INSTALL_PYTHON" | cut -d. -f1-2 | tr -d .)"
}

# extract_spinnaker_binding <sdk version> <dest>: prints the wheel's path.
extract_spinnaker_binding() {
    python3 "$SCRIPT_DIR/spinnaker_download.py" extract-python \
        --dir "$SPINNAKER_DOWNLOADS" --dest "$2" --sdk-version "$1" \
        --python "$(spinnaker_python_tag)" --machine "$(uname -m)"
}

# Before the long conda build, where a missing download is cheap to report:
# an environment on the wanted Python that already has a matching binding
# needs nothing; otherwise the download must hold one.
check_spinnaker_binding_available() {
    local sdk existing work result
    sdk=$(spinnaker_sdk_version)
    if [ -z "$sdk" ]; then
        printf 'The Spinnaker SDK is not installed; see the Install Spinnaker SDK step.\n' >&2
        return 1
    fi
    local conda_bin
    conda_bin=$(find_conda)
    if [ -n "$conda_bin" ]; then
        CONDA_BIN=$conda_bin
        if conda_env_exists "$INSTALL_ENV"; then
            existing=$(conda_run python -c 'import sys; print("%d.%d" % sys.version_info[:2])' \
                2>/dev/null | tail -n 1)
            if [ "$existing" = "$(printf '%s' "$INSTALL_PYTHON" | cut -d. -f1-2)" ] \
                    && installed_spinnaker_binding_matches "$sdk"; then
                return 0
            fi
        fi
    fi
    work=$(mktemp -d) || return
    extract_spinnaker_binding "$sdk" "$work" >/dev/null
    result=$?
    rm -rf "$work"
    return "$result"
}

install_spinnaker_binding() {
    local sdk
    sdk=$(spinnaker_sdk_version)
    if [ -z "$sdk" ]; then
        printf 'The Spinnaker SDK is not installed; see the Install Spinnaker SDK step.\n' >&2
        return 1
    fi
    if installed_spinnaker_binding_matches "$sdk"; then
        return 0
    fi
    local work wheel result
    work=$(mktemp -d) || return
    wheel=$(extract_spinnaker_binding "$sdk" "$work")
    result=$?
    if [ "$result" -eq 0 ]; then
        conda_run python -m pip install "$wheel"
        result=$?
    fi
    rm -rf "$work"
    return "$result"
}

# camera_users [proc root]: "PID command" for each other process that has the
# Spinnaker library loaded or is a running reachAQ app. Enumerating cameras
# under one can disturb its acquisition, so the camera check is not run then.
# Nothing is stopped; processes this user cannot read are not seen.
camera_users() {
    local root=${1:-/proc} dir pid command
    for dir in "$root"/[0-9]*; do
        pid=${dir##*/}
        [ "$pid" = "$$" ] && continue
        command=$(tr '\0' ' ' < "$dir/cmdline" 2>/dev/null)
        if grep -q 'libSpinnaker[^/]*\.so' "$dir/maps" 2>/dev/null \
                || [[ "$command" =~ -m\ reachaq\.app( |$)|/reachaq-headless( |$) ]]; then
            printf '%s %s\n' "$pid" "${command:0:120}"
        fi
    done
}

verify_spinnaker_binding() {
    conda_run python - <<'PY'
import PySpin

system = PySpin.System.GetInstance()
try:
    library = system.GetLibraryVersion()
    cameras = system.GetCameras()
    serials = [camera.TLDevice.DeviceSerialNumber.GetValue() for camera in cameras]
    cameras.Clear()
finally:
    system.ReleaseInstance()
print("PySpin uses Spinnaker %d.%d.%d.%d; cameras: %s" % (
    library.major, library.minor, library.type, library.build, serials or "none attached"))
PY
}

git_lfs_install() {
    # Ask git where the hook lives rather than assuming .git/hooks: in a
    # worktree .git is a file and the hooks are in the shared git directory, so
    # the check never matched there and `git lfs install --local` then refused
    # to overwrite the LFS hook already in place (exit 2).
    local pre_push_hook
    pre_push_hook=$(git -C "$INSTALL_REPO" rev-parse --path-format=absolute \
        --git-path hooks/pre-push) || return
    if [ -f "$pre_push_hook" ] && grep -q 'git lfs pre-push' "$pre_push_hook"; then
        printf 'Compatible Git LFS pre-push hook is already installed.\n'
        return 0
    fi
    git -C "$INSTALL_REPO" lfs install --local
}

git_lfs_pull() {
    git -C "$INSTALL_REPO" lfs pull
}

# torch for the built-in keypoint backend, plus the entry-point module of each
# pose plugin this run restored; those resolve from the checkout too. In
# release mode they must resolve from site-packages instead.
verify_imports() {
    local root=$INSTALL_REPO
    [ -n "$INSTALL_RELEASE" ] && root=--site-packages
    conda_run python - "$root" "${PLUGINS_TO_RESTORE[@]}" <<'PY'
import importlib
import sys
import sysconfig
from pathlib import Path

import PySide6
import can
import cv2
import keyring
import nidaqmx
import openpyxl
import requests
import serial
import torch
import reachaq.core
import reachaq.device
import reachaq.video
import reachaq.app

plugins = [importlib.import_module(f"reachaq.pose_plugins.{name}.plugin")
           for name in sys.argv[2:]]

release = sys.argv[1] == "--site-packages"
if release:
    repository = Path(sysconfig.get_paths()["purelib"]).resolve()
else:
    repository = Path(sys.argv[1]).resolve()
for module in (reachaq.core, reachaq.device, reachaq.video, reachaq.app, *plugins):
    module_file = getattr(module, "__file__", None)
    locations = [Path(module_file).resolve()] if module_file else [
        Path(value).resolve() for value in module.__path__ if Path(value).exists()
    ]
    resolves_from_checkout = False
    for location in locations:
        try:
            location.relative_to(repository)
        except ValueError:
            continue
        resolves_from_checkout = True
        break
    if not resolves_from_checkout and release:
        raise SystemExit(f"{module.__name__} resolves outside site-packages: {locations}")
    if not resolves_from_checkout:
        raise SystemExit(
            f"{module.__name__} resolves outside the current checkout: {locations}"
        )
print(f"generic imports resolve from {'site-packages' if release else 'current checkout'}: {repository}")
PY
}

verify_softmouse_runtime() {
    conda_run python - <<'PY'
import keyring
import openpyxl
import requests

from reachaq.app.model.animal_sources import available_source_kinds
from reachaq.app.model.animal_sources.credentials import CredentialStore
from reachaq.softmouse_sync.https_source import SoftMouseHttpsSource

kinds = ", ".join(available_source_kinds())
store = CredentialStore()
if store.uses_keyring:
    secrets = f"OS keyring {keyring.get_keyring()}"
else:
    # Not fatal: sources fall back to a user-only file. Say so.
    secrets = f"no usable OS keyring; secrets go to {store.fallback_path} (mode 600)"
print(f"Animal metadata sources ok ({kinds}); {secrets}")
PY
}

verify_rfid_runtime() {
    conda_run python - <<'PY'
import os
from pathlib import Path

import serial
from reachaq.device.rfid_reader import RfidReaderService

devices = sorted(Path("/dev/serial/by-id").glob("*"))
if not devices:
    print("RFID runtime ok; no /dev/serial/by-id device is currently attached")
else:
    inaccessible = [path for path in devices if not os.access(path, os.R_OK | os.W_OK)]
    if inaccessible:
        raise SystemExit(
            "RFID serial device is not readable/writable in this login session: "
            + ", ".join(map(str, inaccessible))
            + ". Log out and back in after joining dialout."
        )
    print("RFID runtime and serial permissions ok: " + ", ".join(map(str, devices)))
PY
}

# The SoftMouse units are installed by hand (docs/acquisition/animal-metadata-sources.md)
# as copies, which keep running whatever module they name. Those already
# installed are replaced with the checkout's (in release mode, the release's),
# the old ones kept as .bak, so an
# update cannot leave a unit starting a module that no longer exists (v3's ran
# python -m tools.acquisition...). Drop-ins (*.service.d) are the operator's
# and are kept. Units not installed stay uninstalled.
refresh_installed_user_units() {
    local unit_dir=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
    local units_dir="$PACKAGE_DIR/softmouse_sync/systemd"
    local source name replaced=0
    if [ -n "$INSTALL_RELEASE" ]; then
        release_softmouse_units || return
        units_dir="$RELEASE_DIR/systemd"
    fi
    for source in "$units_dir"/*.service "$units_dir"/*.timer; do
        [ -f "$source" ] || continue
        name=${source##*/}
        [ -f "$unit_dir/$name" ] || continue
        if ! cmp -s "$source" "$unit_dir/$name"; then
            cp -p "$unit_dir/$name" "$unit_dir/$name.bak" || return
            cp "$source" "$unit_dir/$name" || return
            printf 'Replaced %s (old one kept as %s.bak)\n' "$unit_dir/$name" "$name"
            replaced=1
        fi
    done
    # A failed reload does not stop the install - the new files are in place -
    # but systemd keeps running the old definitions until it reloads, so say so.
    if [ "$replaced" = 1 ] && have_command systemctl \
            && ! systemctl --user daemon-reload; then
        warn_step "Reload the SoftMouse units" \
            "systemctl --user daemon-reload failed; run it from the operator's desktop session"
    fi
    return 0
}

verify_softmouse_systemd_units() {
    local units_dir="$PACKAGE_DIR/softmouse_sync/systemd"
    if [ -n "$INSTALL_RELEASE" ]; then
        release_softmouse_units || return
        units_dir="$RELEASE_DIR/systemd"
    fi
    systemd-analyze --user verify \
        "$units_dir/reachaq-softmouse-publisher.service" \
        "$units_dir/reachaq-softmouse-publisher.timer"
}

# The release's SoftMouse units, in RELEASE_DIR/systemd, with the checkout
# working directory (%h/Documents/reachAQ) replaced by the home directory: a
# release host has no checkout, and `python -m` needs none.
release_softmouse_units() {
    local target="$RELEASE_DIR/systemd" source
    mkdir -p "$target" || return
    for source in "$PACKAGE_DIR"/softmouse_sync/systemd/*.service \
                  "$PACKAGE_DIR"/softmouse_sync/systemd/*.timer; do
        [ -f "$source" ] || continue
        sed 's|^WorkingDirectory=%h/Documents/reachAQ$|WorkingDirectory=%h|' \
            "$source" > "$target/${source##*/}" || return
    done
}

# The runtime data the application reads is package data (the pellet firmware
# policy, which the hardware model loads at start, and the simulation's
# seed files); a release install has no checkout to fall back on, so check
# the installed package has it rather than learn at the first start.
verify_release_runtime_data() {
    conda_run python - <<'PY'
import importlib.resources

from reachaq.app.model.firmware_compatibility import FirmwareCompatibilityPolicy

try:
    FirmwareCompatibilityPolicy.load()
except FileNotFoundError as error:
    raise SystemExit(
        f"The installed package cannot find its runtime data: {error.filename}. "
        "This release's wheel does not carry it; the application cannot build its hardware model."
    )
data = importlib.resources.files("reachaq.simulation") / "data"
calibration = "calibration/4mm_6r_8c_4x/"
missing = [name for name in ("motor_config.yaml", "move_config.yaml",
                             calibration + "calibration_userset.yaml",
                             calibration + "camera_matrix/stereo_params.pickle",
                             calibration + "camera_offsets.pkl",
                             calibration + "source_videos.txt")
           if not (data / name).is_file()
           or (data / name).read_bytes().startswith(b"version https://git-lfs")]
if missing:
    raise SystemExit(f"The installed package lacks the simulation's data: {missing}")
print("Firmware policy and simulation data load from the installed package")
PY
}

run_focused_tests() {
    (
        cd "$INSTALL_REPO" || return
        conda_run python -m pytest \
            tests/core/logging_test.py \
            tests/core/external_metadata_test.py \
            tests/device/can_transport_test.py \
            tests/device/laser_test.py \
            tests/device/rfid_reader_test.py \
            tests/inference/gpu_runtime_test.py \
            tests/acquisition_args_test.py \
            tests/animal_metadata_sync_test.py \
            tests/animal_metadata_cli_test.py \
            tests/animal_source_setup_dialog_test.py \
            tests/animal_sources_test.py \
            tests/animal_sources_publication_test.py \
            tests/animal_sources_softmouse_test.py \
            tests/reachaq_headless_test.py::test_cli_help \
            tests/reachaq_headless_test.py::test_load_config \
            tests/reachaq_headless_test.py::test_gpu_preflight_failure_does_not_block_cameras_and_hardware \
            tests/reachaq_headless_test.py::test_live_inference_override_is_not_persisted_with_other_configuration_changes \
            tests/reachaq_headless_test.py::test_load_config_extra_reach_camera_slot \
            tests/reachaq_headless_test.py::test_load_config_random_camera_override \
            tests/reachaq_headless_test.py::test_load_config_random_camera_override_adds_default_reach_cameras \
            tests/hardware_status_content_test.py \
            tests/inference_dependencies_test.py \
            tests/install_preflight_test.py \
            tests/instance_lock_test.py \
            tests/nidaq_port_configuration_dialog_test.py \
            tests/reachaq_install_steps_test.py \
            tests/reachaq_linux_install_test.py \
            tests/reachaq_plugin_install_test.py \
            tests/rfid_app_model_test.py \
            tests/signal_stream_ui_test.py \
            tests/softmouse_https_source_test.py \
            tests/softmouse_registry_test.py \
            tests/user_preferences_softmouse_test.py \
            -q
    )
}

begin_category "Preflight"
run_step "Check supported platform" check_supported_platform
if [ -n "$INSTALL_RELEASE" ]; then
    # Nothing is changed before the release is downloaded and verified.
    run_step "Check GitHub token" check_release_token
    run_step "Validate installer files" check_installer
    run_step "Download and verify release $INSTALL_RELEASE" fetch_release
else
    run_step "Validate repository checkout" check_repo
fi
run_step "Migrate v3 settings" migrate_v3_settings
run_step "Create runtime directories" make_runtime_directories

SYSTEM_SKIPPED="REACHAQ_INSTALL_SYSTEM=0; needs root, assumed already in place"
RELEASE_SKIPPED="release mode $RELEASE_TAG"
SPINNAKER_SKIPPED="REACHAQ_INSTALL_SPINNAKER=0; host without FLIR cameras"

begin_category "Portable Ubuntu packages"
if [ "$INSTALL_SYSTEM" = "0" ]; then
    skip_step "Update apt metadata" "$SYSTEM_SKIPPED"
    skip_step "Install base packages" "$SYSTEM_SKIPPED"
    skip_step "Configure RFID serial permissions" "$SYSTEM_SKIPPED"
else
    if ! have_command apt-get; then
        record_result FAIL "Locate apt-get" "apt-get is unavailable"
        printf '\n[FAIL] Locate apt-get: the supported platforms are Ubuntu, which has it\n' >&2
        stop_install "Locate apt-get"
    fi
    run_step "Update apt metadata" apt_update
    run_step "Install base packages" apt_install_base
    run_step "Configure RFID serial permissions" ensure_rfid_serial_group
fi

begin_category "Closed-loop latency tuning"
if [ "$INSTALL_SYSTEM" = "0" ]; then
    skip_step "Grant real-time priority to the stim loop" "$SYSTEM_SKIPPED"
    skip_step "Install CPU governor unit" "$SYSTEM_SKIPPED"
else
    run_step "Grant real-time priority to the stim loop" ensure_realtime_priority_limits
    run_step "Install CPU governor unit" install_cpu_governor_unit
fi

# Before the conda environment, so a missing download (SDK or binding) stops
# the install before the long environment build rather than after it.
begin_category "FLIR Spinnaker SDK"
if [ "$INSTALL_SPINNAKER" = "0" ]; then
    skip_step "Install Spinnaker SDK" "$SPINNAKER_SKIPPED"
    skip_step "Configure FLIR camera access" "$SPINNAKER_SKIPPED"
    skip_step "Find Spinnaker Python binding" "$SPINNAKER_SKIPPED"
else
    run_step "Install Spinnaker SDK" install_spinnaker_sdk
    if [ "$INSTALL_SYSTEM" = "0" ]; then
        skip_step "Configure FLIR camera access" "$SYSTEM_SKIPPED"
    else
        run_step "Configure FLIR camera access" configure_flir_camera_access
    fi
    run_step "Find Spinnaker Python binding" check_spinnaker_binding_available
fi

begin_category "Conda runtime"
CONDA_BIN=$(find_conda)
if [ -z "$CONDA_BIN" ]; then
    run_step "Install Miniconda" install_miniconda
    CONDA_BIN=$(find_conda)
fi
if [ -z "$CONDA_BIN" ]; then
    record_result FAIL "Locate conda" "not found after automatic Miniconda installation attempt"
    printf '\n[FAIL] Locate conda: not found after installing Miniconda in %s\n' "$HOME/miniconda3" >&2
    stop_install "Locate conda"
fi
record_result PASS "Locate conda" "$CONDA_BIN"
printf '\n[PASS] Locate conda: %s\n' "$CONDA_BIN"
# Before the environment can be rebuilt or archived; archiving reads the
# archive again, which is where the plugins then are.
run_step "Find pose plugins to restore" find_plugins_to_restore "$INSTALL_ENV"
run_step "Create conda environment" ensure_conda_environment
# tomli explicitly: pyproject_extra reads pyproject.toml with it,
# Python 3.10 has no tomllib, and relying on build to pull it in would break
# silently the day build stops needing it.
run_step "Upgrade Python packaging tools" conda_run python -m pip install --upgrade pip setuptools wheel build tomli
run_step "Uninstall v3 auto-trainer distributions" uninstall_v3_distributions
run_step "Install PyTorch pose engine" install_torch_engine
if [ -n "$INSTALL_RELEASE" ]; then
    run_step "Install reachAQ $RELEASE_TAG wheel" install_release_wheel
else
    run_step "Install Python requirements" install_python_requirements
    run_step "Install reachAQ editable package" install_editable_package
fi
# Right after the package that the units start, not at the end: any later
# stop would otherwise leave an installed unit naming a v3 module that no
# longer exists, and the nightly publish failing until a rerun got that far.
run_step "Refresh installed SoftMouse units" refresh_installed_user_units
# No plugin is installed by default; only those the environment had. The
# DeepLabCut plugin brings the TensorFlow engine, its CUDA runtime and the
# both-engines check as steps of their own.
for name in "${PLUGINS_TO_RESTORE[@]}"; do
    run_step "Restore $name pose plugin" install_pose_plugin "$name"
done
if [ -n "$INSTALL_RELEASE" ]; then
    run_step "Verify installed release versions" verify_installed_release
fi
run_step "Install reachAQ desktop launcher and terminal commands" install_desktop_launcher
if [ -n "$INSTALL_RELEASE" ]; then
    run_step "Verify reachaq command" verify_terminal_commands
    skip_step "Verify reachaq-sync command" \
        "$RELEASE_SKIPPED: not installed; a release install is updated by a newer release's installer"
else
    run_step "Verify reachaq and reachaq-sync commands" verify_terminal_commands
fi

begin_category "Pose engine GPU runtimes"
run_step "Verify one CUDA runtime per engine" verify_single_cuda_runtime
run_step "Verify PyTorch GPU preflight" verify_torch_gpu_runtime

begin_category "Git LFS"
if [ -n "$INSTALL_RELEASE" ]; then
    skip_step "Git LFS assets" "$RELEASE_SKIPPED: the wheel carries its LFS files; no checkout"
elif ! have_command git; then
    record_result FAIL "Locate git" "git executable not found"
    printf '\n[FAIL] Locate git: install git and rerun\n' >&2
    stop_install "Locate git"
elif ! git lfs version >/dev/null 2>&1; then
    record_result FAIL "Locate Git LFS" "git-lfs executable not found"
    printf '\n[FAIL] Locate Git LFS: install git-lfs and rerun\n' >&2
    stop_install "Locate Git LFS"
else
    record_result PASS "Locate Git LFS" "$(git lfs version 2>/dev/null)"
    run_step "Initialize Git LFS" git_lfs_install
    run_step "Pull Git LFS assets" git_lfs_pull
fi

begin_category "FLIR Spinnaker Python binding"
if [ "$INSTALL_SPINNAKER" = "0" ]; then
    skip_step "Install Spinnaker Python binding" "$SPINNAKER_SKIPPED"
    skip_step "Verify Spinnaker cameras" "$SPINNAKER_SKIPPED"
else
    run_step "Install Spinnaker Python binding" install_spinnaker_binding
    # Checked right before the cameras are enumerated, not at the start.
    CAMERA_USERS=$(camera_users)
    if [ -n "$CAMERA_USERS" ]; then
        printf 'Cameras in use; not enumerating them under:\n%s\n' "$CAMERA_USERS" >&2
        warn_step "Verify Spinnaker cameras" \
            "not run: cameras in use by PID $(printf '%s\n' "$CAMERA_USERS" | awk '{print $1}' | paste -sd, -); rerun when they have stopped"
    else
        run_step "Verify Spinnaker cameras" verify_spinnaker_binding
    fi
fi

begin_category "Portable verification"
run_step "Verify Python version" conda_run python --version
run_step "Verify Python dependencies" verify_python_dependencies
run_step "Verify generic imports" verify_imports
run_step "Verify SoftMouse runtime" verify_softmouse_runtime
run_step "Verify RFID runtime" verify_rfid_runtime
run_step "Verify GUI CLI" conda_run python -m reachaq.app -h
run_step "Verify headless CLI" conda_run reachaq-headless -h
run_step "Verify SoftMouse systemd units" verify_softmouse_systemd_units
if [ -n "$INSTALL_RELEASE" ]; then
    skip_step "Run focused non-hardware tests" "$RELEASE_SKIPPED: the tests do not ship in the wheel"
    run_step "Verify release runtime data" verify_release_runtime_data
    run_step "Remove release download" remove_release_download
else
    run_step "Run focused non-hardware tests" run_focused_tests
fi

print_report
exit 0
