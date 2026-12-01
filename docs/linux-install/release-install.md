# Installing a reachAQ release

A release install puts reachAQ on a host from the files of a GitHub release
of the private `Cerebellum-Lab/reachAQ` repository, without a git checkout.
It is the way reachAQ ships to sites outside the lab, as ReachX does. Lab rigs
keep the checkout install ([linux-install-instructions.md](../../linux-install-instructions.md)),
and update with `reachaq-sync`; nothing here changes that.

The design and the decisions behind it are in
[docs/design/release-mode.md](../design/release-mode.md).

## What a release carries

| Asset | Contents |
|---|---|
| `reachaq-X.Y.Z-py3-none-any.whl` | The application. |
| `reachaq_pose_deeplabcut-X.Y.Z-py3-none-any.whl`, `reachaq_pose_yolo-X.Y.Z-py3-none-any.whl` | The optional pose plugins. |
| `reachaq-installer-X.Y.Z.tar.gz` | `tools/install`, `docs/linux-install` and `tools/install/RELEASE_VERSION` (the tag). |
| `SHA256SUMS` | `sha256sum` lines for the four files above. |

## Install

You need a GitHub token that can read `Cerebellum-Lab/reachAQ` (a
fine-grained token with read access to its contents is enough).

1. Download `reachaq-installer-X.Y.Z.tar.gz` and `SHA256SUMS` from the
   release page, check the tarball, and unpack it:

   ```bash
   sha256sum --check --strict --ignore-missing SHA256SUMS
   tar -xzf reachaq-installer-X.Y.Z.tar.gz
   ```

2. Put the token in the environment of this shell. Typing it with `read -s`
   keeps it out of the shell history and off every command line:

   ```bash
   read -rs REACHAQ_UPDATER_GITHUB_TOKEN && export REACHAQ_UPDATER_GITHUB_TOKEN
   ```

3. Download the [FLIR Spinnaker SDK](flir-spinnaker.md) into `~/Downloads` as
   for any install, then run the installer, as the operator, from a terminal:

   ```bash
   reachaq-installer-X.Y.Z/tools/install/reachaq-linux-install.sh
   ```

The installer of a release installs that release and no other. It:

- stops before changing anything when `REACHAQ_UPDATER_GITHUB_TOKEN` is not
  set;
- asks the GitHub API for the release, downloads `SHA256SUMS` and the three
  wheels into a new temporary folder, and checks every wheel against
  `SHA256SUMS`. A missing `SHA256SUMS`, a wheel it does not list, or a
  mismatch stops the install, naming the file, before anything is installed;
- checks that each wheel's version is the tag's and that its
  `Requires-Python` fits the environment's Python (3.10);
- does everything the checkout install does, except that the wheels are
  installed with pip (not as an editable checkout, and without the test
  extra), and the settings migration, the systemd units and the icons come
  from the verified wheel;
- reports Git LFS, the focused tests and `reachaq-sync` as SKIPs naming
  release mode: they need a checkout. The report names the release instead of
  a repository;
- installs the SoftMouse units (when already installed) with the home
  directory as their working directory, since there is no checkout;
- checks the installed package can load the data it reads at start
  (`Verify release runtime data`). Until that data ships inside the wheel
  (the pellet firmware compatibility list is read from the repository's
  `config/`), this step fails: a release install cannot yet start the app;
- removes the downloads when it finishes or stops.

The token is used only to talk to `api.github.com`. It is never printed, in
the step output, the report or an error message, and the steps after the
download do not inherit it. GitHub answers each download with a redirect to
its file storage; the token is not sent there.

Pose plugins the environment already had are reinstalled from the release,
as with a checkout. To add one later, with the same token set:

```bash
reachaq-installer-X.Y.Z/tools/install/reachaq-plugin-install.sh deeplabcut
```

It installs the plugin only into an environment that has the same release of
reachAQ.

## Update

Run the installer of the newer release the same way. `reachaq-sync` updates
checkout installs only, and says so when run on a release install.

## Run

`reachaq`, and the desktop icon, start the installed package (from the home
directory). The launcher configuration (`~/.config/reachaq/launcher.conf`)
records `INSTALL_MODE=release` and the release, and no repository.

## Settings for testing

| Variable | Default | Use |
|---|---|---|
| `REACHAQ_INSTALL_RELEASE` | the installer's own release | A tag (`v4.2.0`) or `latest`. Set on a checkout's installer, it selects release mode there too (for testing the release itself). |
| `REACHAQ_RELEASE_REPOSITORY` | `Cerebellum-Lab/reachAQ` | Another repository. |
| `REACHAQ_GITHUB_API_URL` | `https://api.github.com` | A stand-in API. Plain `http` is refused except on the loopback interface, where `tests/fake_github_release.py` serves a folder as a release. |

The host's `python3` must be 3.8 or newer (both supported Ubuntu releases ship
newer); release mode needs nothing else beyond what the checkout install does.

## Building a release

From a checkout with the tag and its Git LFS objects present:

```bash
python tools/release/build_release.py vX.Y.Z      # into dist/release/vX.Y.Z
```

It builds from a clean worktree of the tag, so the version comes from the tag
(setuptools_scm), and it stops when a wheel's version is not the tag's, when a
wheel holds a Git LFS pointer instead of the file, or when the application
wheel lacks a file the installer reads from it. `SHA256SUMS` is written last
and checked. `--no-isolation` builds with this Python's setuptools and
setuptools-scm instead of downloading them.

The script publishes nothing. Attach the five files to the GitHub release by
hand, as ReachX does:

```bash
gh release create vX.Y.Z dist/release/vX.Y.Z/* --verify-tag
```

## Names

The names leave room for one reachAQ and ReachX bundle: the environment is
`reachaq` (ReachX's is `reachx`), the token variable
`REACHAQ_UPDATER_GITHUB_TOKEN` (ReachX's updater reads
`REACHXUPDATER_GITHUB_TOKEN`), the installer asset
`reachaq-installer-X.Y.Z.tar.gz`, and the settings `~/reachAQ`. None of them
clash with ReachX's.
