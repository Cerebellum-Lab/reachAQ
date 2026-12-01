# Installer release mode (design, 2026-12-01)

Status: implemented on `feat/installer-release-mode` (2026-12-01). How to use
it: [docs/linux-install/release-install.md](../linux-install/release-install.md).
Where the build differs from this design: the CPU governor and USB-FS units are
installed before the environment exists, so the units, icons and settings
migration all come from the verified wheel unpacked beside the download (the
same bytes pip installs) rather than from the installed package; and the
checksums are checked in Python rather than with `sha256sum`, with the same
strictness.

## 1. Decisions (Ben, 2026-12-01)

1. reachAQ ships the way ReachX does, so the two can later ship as one bundle.
2. The installer downloads the release from GitHub with a token, as the ReachX
   updater does, read from `REACHAQ_UPDATER_GITHUB_TOKEN`.
3. Every release carries a `SHA256SUMS`, and the installer verifies every
   downloaded artifact against it before installing anything. No signing for
   now (it would need a decision on who holds the key).
4. The git-checkout install stays, and stays the default for lab rigs
   (christielab10 installs from its checkout and updates with `reachaq-sync`).

## 2. How ReachX ships (read 2026-12-01, for reference)

- One pure-Python wheel per release, `reachx-X.Y.Z-py3-none-any.whl`, built by
  hand with `python -m build` and attached by hand to a GitHub Release of the
  private `Cerebellum-Lab/ReachX` (`gh release create vX.Y.Z <wheel>
  --verify-tag`). There is no CI build. The version is set by hand in
  `setup.cfg`, and the tag must match it.
- The installer is a separate repository, `Cerebellum-Lab/reachx-installer`
  (Windows batch and PowerShell). Its updater asks the GitHub API for
  `releases/latest` (or a named tag), using a token from
  `REACHXUPDATER_GITHUB_TOKEN`. It downloads the `.whl` asset to `%TEMP%` and
  stops when the version in the filename does not match the tag, or when the
  wheel's `Requires-Python` does not fit the environment. It then runs
  `pip install --upgrade` into the conda environment `reachx` (which the user
  creates), checks the installed version, and deletes the download.
- No checksums or signatures. It cannot install from a file the user
  downloaded.
- Names: environment `reachx`, `%LOCALAPPDATA%\ReachX\tools`, shortcuts
  `ReachX.lnk` and `ReachX Updater.lnk`, settings `~/.ReachX`. None of them
  clash with reachAQ's (environment `reachaq`, settings `~/reachAQ`, commands
  `reachaq` and `reachaq-sync`, desktop entry `reachaq.desktop`).

## 3. reachAQ release shape

Assets on a GitHub Release `vX.Y.Z` of `Cerebellum-Lab/reachAQ`:

| Asset | Contents |
|---|---|
| `reachaq-X.Y.Z-py3-none-any.whl` | The application. The version comes from the tag (setuptools_scm). |
| `reachaq_pose_deeplabcut-X.Y.Z-py3-none-any.whl`, `reachaq_pose_yolo-X.Y.Z-py3-none-any.whl` | The optional pose plugins. |
| `reachaq-installer-X.Y.Z.tar.gz` | `tools/install` and what it reads, playing the part reachx-installer plays for ReachX. |
| `SHA256SUMS` | `sha256sum` lines for every other asset. |

The release build (a script, so it is the same every time) must:

- build from a clean checkout of the tag, with the Git LFS files present: the
  icons under `src/reachaq/app/view/icons` are LFS files and ship in the
  wheel;
- fail if the wheel version is not the tag, or if any file in the wheel is an
  LFS pointer (it starts `version https://git-lfs.github.com/spec/v1`);
- write `SHA256SUMS` last, over the final files.

## 4. Installer release mode

Selected explicitly (for example `REACHAQ_INSTALL_RELEASE=vX.Y.Z` or
`latest`); without it, the git-checkout install is unchanged.

1. Read the token from `REACHAQ_UPDATER_GITHUB_TOKEN` in the environment only:
   never from a file or an argument. When it is missing or empty, stop before
   changing anything and say which variable to set. Never print the token or
   any part of it: not in step output, the `Command:` lines `run_step`
   prints, the report, or an error message. Pass it to `curl` through a
   header read from stdin or a file descriptor, not on the command line,
   because command lines are visible to other users in `ps`.
2. Resolve the release through the GitHub API (`releases/latest` or
   `releases/tags/<tag>`), download `SHA256SUMS` and the assets it needs into
   a fresh temporary directory, and verify each one with
   `sha256sum --check --strict` before anything is installed. A missing
   `SHA256SUMS`, a missing line or a mismatch stops the install, naming the
   file. Remove the downloads afterwards.
3. Check as ReachX does: the version in each filename matches the tag, and
   the wheel's `Requires-Python` fits the environment's Python (3.10). After
   installing, check the installed `reachaq` version.
4. Install with `pip install <wheel>` (plugin wheels the same way) into the
   environment `reachaq`, with `PYTHONNOUSERSITE=1` as now.
5. Replace each place that reads the checkout. These are the places as of
   `feat/installer-hardware-neutral`:
   - `check_repo`: check the unpacked installer instead.
   - `migrate_v3_settings`: it runs `src/reachaq/core/settings_migration.py`
     with the host's python3 before the environment exists. In release mode,
     run it from the wheel (the module uses only the standard library, so
     `PYTHONPATH=<wheel>` with zipimport works), still before
     `make_runtime_directories`.
   - The systemd units (`reachaq-cpu-governor.service`,
     `reachaq-usbfs-memory.service`, the SoftMouse units) and the desktop
     icons: take them from the installed package directory.
   - `install_python_requirements` and `install_editable_package` become the
     wheel install. The `test` extra is not installed.
   - `install_pose_plugin`: the plugin wheel instead of `plugins/<name>`. The
     DeepLabCut `tensorflow` extra comes from the plugin wheel's metadata.
   - The `Git LFS` category: a SKIP, because the wheel carries its files.
   - `verify_imports`: check that the modules resolve from site-packages, not
     the checkout.
   - `run_focused_tests` (the tests do not ship) and
     `verify_softmouse_systemd_units`: a SKIP with that reason, or run the
     latter against the installed units.
   - `launcher.conf` `REPOSITORY=` and `reachaq-sync`: the launcher must not
     need a checkout. Updating becomes rerunning the installer with a newer
     release, as with the ReachX updater; `reachaq-sync` stays for checkout
     installs.
6. Every SKIP says it is release mode, so the report shows what was not
   verified.

## 5. Tests the follow-up needs

- Unit tests with a fake GitHub API and a fake release directory: the token
  is never in any output (check stdout, stderr and the report for the test
  token value); a missing token stops before any change; a checksum mismatch
  and a missing `SHA256SUMS` line stop, naming the file; a filename or tag
  mismatch stops.
- The release build script on a scratch tag: no LFS pointers in the wheel,
  `SHA256SUMS` verifies.
- A rig trial in release mode, done as on 2026-12-01: scratch environment,
  scratch `REACHAQ_USER_*` folders, the rig lock, and the operator's launcher
  checked unchanged afterwards.
