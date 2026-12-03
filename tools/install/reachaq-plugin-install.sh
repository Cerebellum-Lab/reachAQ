#!/usr/bin/env bash

# Install reachAQ pose backend plugins into an existing environment.
#
#   tools/install/reachaq-plugin-install.sh <plugin>...
#
# Plugins: deeplabcut (DeepLabCut 3, with its TensorFlow engine and that
# engine's CUDA runtime) and yolo (YOLO-pose through ultralytics, AGPL-3.0).
# Nothing else in the environment is rebuilt. The environment must already
# exist; tools/install/reachaq-linux-install.sh builds it, and reinstalls the
# plugins found here whenever it is rerun.
#
# REACHAQ_INSTALL_ENV (default reachaq) and REACHAQ_INSTALL_REPO select the
# environment and checkout, as for the main installer.
#
# Release mode, as in the main installer: the installer of a release (or
# REACHAQ_INSTALL_RELEASE) downloads that release's plugin wheels with
# REACHAQ_UPDATER_GITHUB_TOKEN, verifies them against its SHA256SUMS, and
# installs them only into an environment that has that release's reachaq.
#
# A failed step stops the script and the report names it (run_step in
# plugin-install-lib.sh); it does not use `set -e`, so the report is always
# printed.

set -o pipefail
# Keep the operator's ~/.local packages out of the environment's pip, as in
# reachaq-linux-install.sh.
export PYTHONNOUSERSITE=1

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_REPO=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)
if [ -z "$DEFAULT_REPO" ]; then
    DEFAULT_REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
fi

INSTALL_REPO=${REACHAQ_INSTALL_REPO:-$DEFAULT_REPO}
INSTALL_ENV=${REACHAQ_INSTALL_ENV:-reachaq}
INSTALLER_RELEASE=""
if [ -f "$SCRIPT_DIR/RELEASE_VERSION" ]; then
    INSTALLER_RELEASE=$(tr -d '[:space:]' < "$SCRIPT_DIR/RELEASE_VERSION")
fi
INSTALL_RELEASE=${REACHAQ_INSTALL_RELEASE:-$INSTALLER_RELEASE}
RELEASE_DIR=""
RELEASE_TAG=""
RELEASE_VERSION=""
if [ -n "$INSTALL_RELEASE" ]; then
    INSTALL_REPO=""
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
REPORT_TITLE="reachAQ pose plugin install report"
RERUN_HINT="tools/install/reachaq-plugin-install.sh $*"
CONDA_BIN=""

# shellcheck source=plugin-install-lib.sh
if ! . "$SCRIPT_DIR/plugin-install-lib.sh"; then
    printf 'Cannot load %s; the checkout is incomplete.\n' "$SCRIPT_DIR/plugin-install-lib.sh" >&2
    exit 1
fi

usage() {
    printf '%s\n' \
        'Usage: reachaq-plugin-install.sh <plugin>...' \
        "Installs pose plugins into the existing conda environment $INSTALL_ENV." \
        "Plugins: ${KNOWN_PLUGINS[*]}" >&2
}

if [ "$#" -eq 0 ]; then
    usage
    exit 2
fi
for name in "$@"; do
    if ! is_known_plugin "$name"; then
        printf 'Unknown pose plugin: %s\n' "$name" >&2
        usage
        exit 2
    fi
done

trap on_exit EXIT
trap on_interrupt INT TERM

begin_category "Conda runtime"
CONDA_BIN=$(find_conda)
if [ -z "$CONDA_BIN" ]; then
    record_result FAIL "Locate conda" "conda not found"
    printf '%s\n' \
        'conda was not found. Build the environment first with tools/install/reachaq-linux-install.sh.' >&2
    stop_install "Locate conda"
fi
record_result PASS "Locate conda" "$CONDA_BIN"
if ! conda_env_exists "$INSTALL_ENV"; then
    record_result FAIL "Locate conda environment" "$INSTALL_ENV does not exist"
    printf '%s\n' \
        "Conda environment $INSTALL_ENV does not exist. This script installs plugins into an existing environment only;" \
        'build it first with tools/install/reachaq-linux-install.sh.' >&2
    stop_install "Locate conda environment"
fi
record_result PASS "Locate conda environment" "$INSTALL_ENV"

# A plugin wheel names reachaq without a version, so the release's plugins go
# only into an environment that has the same release of reachaq.
check_installed_release() {
    local installed
    installed=$(conda_run python -c \
        'from importlib.metadata import version; print(version("reachaq"))' | tail -n 1) || return
    if [ "$installed" != "$RELEASE_VERSION" ]; then
        printf 'The environment has reachaq %s, not %s. Run the main installer of %s first.\n' \
            "${installed:-(none)}" "$RELEASE_VERSION" "$RELEASE_TAG" >&2
        return 1
    fi
    printf 'reachaq %s is installed.\n' "$installed"
}

if [ -n "$INSTALL_RELEASE" ]; then
    begin_category "Release"
    run_step "Check GitHub token" check_release_token
    INSTALL_PYTHON=$(env -u REACHAQ_UPDATER_GITHUB_TOKEN "$CONDA_BIN" run -n "$INSTALL_ENV" \
        python -c 'import sys; print("%d.%d" % sys.version_info[:2])' \
        | tail -n 1)
    run_step "Download and verify release $INSTALL_RELEASE" fetch_release
    run_step "Check installed reachaq is $RELEASE_TAG" check_installed_release
fi

begin_category "Pose plugins"
for name in "$@"; do
    run_step "Install $name pose plugin" install_pose_plugin "$name"
done
run_step "Verify one CUDA runtime per engine" conda_run python "$SCRIPT_DIR/cuda_runtime_check.py"
if [ -n "$INSTALL_RELEASE" ]; then
    run_step "Remove release download" remove_release_download
fi

print_report
exit 0
