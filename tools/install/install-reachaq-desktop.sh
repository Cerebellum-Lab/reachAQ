#!/usr/bin/env bash

# Install the reachAQ desktop launcher, icon and the reachaq / reachaq-sync
# terminal commands for the operator. Run by reachaq-linux-install.sh, or on
# its own.
#
# REACHAQ_INSTALL_MODE=release (set by the installer's release mode) writes a
# launcher configuration without a repository, which the launchers then start
# from the installed package, and installs no reachaq-sync: a release install
# is updated by running a newer release's installer. REACHAQ_INSTALL_ICON_DIR
# names where the icons are; by default the checkout's.
#
# Any failed command stops it, naming the line and the command; it exits with
# that command's status. Before this, only `set -u` was set, so a failed copy
# was passed over and the script still exited 0. The commands that may fail
# without harm say so with `|| true`. A desktop entry that
# desktop-file-validate rejects stops it too.

set -euo pipefail
trap 'status=$?; printf "install-reachaq-desktop.sh: stopped at line %d (exit %d): %s\n" "$LINENO" "$status" "$BASH_COMMAND" >&2' ERR

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Outside a git checkout, the folder this script sits two levels inside, as
# reachaq-linux-install.sh does.
REPO_DEFAULT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null) \
    || REPO_DEFAULT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
INSTALL_REPO=${REACHAQ_INSTALL_REPO:-$REPO_DEFAULT}
INSTALL_ENV=${REACHAQ_INSTALL_ENV:-reachaq}
INSTALL_CONFIG_DIR=${REACHAQ_INSTALL_CONFIG_DIR:-${REACHAQ_CONFIG_DIR:-$HOME/reachAQ}}
SYSTEM_CONFIG=${REACHAQ_SYSTEM_CONFIG:-$INSTALL_CONFIG_DIR/system_configuration.yaml}
USER_CONFIG_DIR=${REACHAQ_USER_CONFIG_DIR:-$HOME/.config/reachaq}
USER_DATA_DIR=${REACHAQ_USER_DATA_DIR:-$HOME/.local/share}
USER_BIN_DIR=${REACHAQ_USER_BIN_DIR:-$HOME/.local/bin}
DESKTOP_DIR=${REACHAQ_DESKTOP_DIR:-}
RUNTIME_ENV=${REACHAQ_RUNTIME_ENV:-$USER_CONFIG_DIR/runtime.env}
INSTALL_MODE=${REACHAQ_INSTALL_MODE:-checkout}
RELEASE_TAG=${REACHAQ_INSTALL_RELEASE_TAG:-}
ICON_DIR=${REACHAQ_INSTALL_ICON_DIR:-$INSTALL_REPO/src/reachaq/app/view/icons}

if [ "$#" -ne 0 ]; then
    printf 'install-reachaq-desktop.sh does not accept arguments.\n' >&2
    exit 2
fi
case "$INSTALL_MODE" in
    checkout|release) ;;
    *)
        printf 'REACHAQ_INSTALL_MODE must be checkout or release, not %s.\n' "$INSTALL_MODE" >&2
        exit 2
        ;;
esac

find_conda() {
    if [ -n "${REACHAQ_CONDA_BIN:-}" ] && [ -x "$REACHAQ_CONDA_BIN" ]; then
        printf '%s\n' "$REACHAQ_CONDA_BIN"
        return
    fi
    if command -v conda >/dev/null 2>&1; then
        command -v conda
        return
    fi
    local candidate
    for candidate in \
        "$HOME/anaconda3/bin/conda" \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/mambaforge/bin/conda"; do
        if [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    return 1
}

if [ -z "$DESKTOP_DIR" ]; then
    DESKTOP_DIR=$(xdg-user-dir DESKTOP 2>/dev/null || true)
    DESKTOP_DIR=${DESKTOP_DIR:-$HOME/Desktop}
fi
CONDA_BIN=$(find_conda) || {
    printf 'Unable to locate a Conda executable for the reachAQ launcher.\n' >&2
    exit 3
}

for path_value in "$CONDA_BIN" "$INSTALL_REPO" "$SYSTEM_CONFIG" "$RUNTIME_ENV" "$RELEASE_TAG"; do
    case "$path_value" in
        *$'\n'*|*$'\r'*)
            printf 'Launcher paths cannot contain newlines.\n' >&2
            exit 4
            ;;
    esac
done

mkdir -p \
    "$USER_BIN_DIR" \
    "$USER_CONFIG_DIR" \
    "$USER_DATA_DIR/applications" \
    "$USER_DATA_DIR/icons/hicolor/scalable/apps" \
    "$DESKTOP_DIR"

install -m 0755 "$SCRIPT_DIR/desktop/reachaq-launcher" \
    "$USER_BIN_DIR/reachaq-launcher"
# Terminal commands. Both read the launcher.conf written below, so they start
# and update the same checkout the desktop icon runs. A release install has
# no checkout to update.
install -m 0755 "$SCRIPT_DIR/bin/reachaq" "$USER_BIN_DIR/reachaq"
if [ "$INSTALL_MODE" = checkout ]; then
    install -m 0755 "$SCRIPT_DIR/bin/reachaq-sync" "$USER_BIN_DIR/reachaq-sync"
fi
# The icon as a scalable SVG, plus PNGs rendered from it so small sizes get
# exact pixels.
icon_dir=$ICON_DIR
install -m 0644 "$icon_dir/reachaq.svg" \
    "$USER_DATA_DIR/icons/hicolor/scalable/apps/reachaq.svg"
for icon_size in 16 22 24 32 48 64 96 128 192 256 512; do
    mkdir -p "$USER_DATA_DIR/icons/hicolor/${icon_size}x${icon_size}/apps"
    install -m 0644 "$icon_dir/reachaq-$icon_size.png" \
        "$USER_DATA_DIR/icons/hicolor/${icon_size}x${icon_size}/apps/reachaq.png"
done

config_tmp=$(mktemp "$USER_CONFIG_DIR/launcher.conf.XXXXXX") || exit 5
desktop_tmp=$(mktemp "$USER_CONFIG_DIR/reachaq.desktop.XXXXXX") || {
    rm -f "$config_tmp"
    exit 5
}
trap 'rm -f "$config_tmp" "$desktop_tmp"' EXIT
# A checkout install's file is exactly what it was before release mode
# existed; INSTALL_MODE is written only for a release.
if [ "$INSTALL_MODE" = release ]; then
    printf '%s\n' \
        "CONDA_BIN=$CONDA_BIN" \
        "CONDA_ENV=$INSTALL_ENV" \
        "INSTALL_MODE=release" \
        "RELEASE=$RELEASE_TAG" \
        "SYSTEM_CONFIG=$SYSTEM_CONFIG" \
        "RUNTIME_ENV=$RUNTIME_ENV" > "$config_tmp"
else
    printf '%s\n' \
        "CONDA_BIN=$CONDA_BIN" \
        "CONDA_ENV=$INSTALL_ENV" \
        "REPOSITORY=$INSTALL_REPO" \
        "SYSTEM_CONFIG=$SYSTEM_CONFIG" \
        "RUNTIME_ENV=$RUNTIME_ENV" > "$config_tmp"
fi
chmod 0600 "$config_tmp"
mv -f "$config_tmp" "$USER_CONFIG_DIR/launcher.conf"

escaped_exec=$(printf '%s' "$USER_BIN_DIR/reachaq-launcher" | sed 's/[&|]/\\&/g')
sed "s|@EXEC@|$escaped_exec|g" \
    "$SCRIPT_DIR/desktop/reachaq.desktop.in" > "$desktop_tmp"
install -m 0755 "$desktop_tmp" "$USER_DATA_DIR/applications/reachaq.desktop"
install -m 0755 "$desktop_tmp" "$DESKTOP_DIR/reachAQ.desktop"

# Replace the obsolete non-executable shell fragment from older installations.
if [ -f "$DESKTOP_DIR/ReachAQ-startup" ] || [ -L "$DESKTOP_DIR/ReachAQ-startup" ]; then
    rm -f "$DESKTOP_DIR/ReachAQ-startup"
fi

if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "$USER_DATA_DIR/applications/reachaq.desktop"
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$USER_DATA_DIR/applications" >/dev/null 2>&1 || true
fi
if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_DIR/reachAQ.desktop" metadata::trusted true >/dev/null 2>&1 || true
fi

printf 'Installed terminal-visible reachAQ launcher: %s\n' \
    "$DESKTOP_DIR/reachAQ.desktop"
if [ "$INSTALL_MODE" = checkout ]; then
    printf 'Installed terminal commands: %s, %s\n' \
        "$USER_BIN_DIR/reachaq" "$USER_BIN_DIR/reachaq-sync"
else
    printf 'Installed terminal command: %s (release %s)\n' "$USER_BIN_DIR/reachaq" "$RELEASE_TAG"
fi
case ":$PATH:" in
    *":$USER_BIN_DIR:"*) ;;
    *)
        # Ubuntu's ~/.profile adds ~/.local/bin only when it existed at login,
        # so a first install needs a new login before the commands resolve.
        printf 'Note: %s is not on PATH in this shell; log out and back in,\n' \
            "$USER_BIN_DIR"
        printf 'or add it to PATH, before running reachaq or reachaq-sync.\n'
        ;;
esac
