# Supported platforms

`tools/install/reachaq-linux-install.sh` checks the host against
[`tools/install/supported-platforms.json`](../../tools/install/supported-platforms.json)
before it changes anything. On a host that is not on the list it prints what
it found and what is supported, and installs anyway: that is untested, and the
report carries a WARN naming each item outside the list. It is a warning
rather than a stop because the list records what has been tested, not what
cannot work. Only a check that cannot run (an unreadable list, a crash) stops
the install.

Being outside the list can still make a later step fail, and that step then
stops the install with its own reason. With no NVIDIA driver, for example, the
GPU verification steps fail; on an Ubuntu release FLIR has no Spinnaker
package for, the Spinnaker step does.

The list is data: supporting another platform means adding it to that file,
not editing the installer. A release can be listed before any rig has run it,
with an `unvalidated` note naming what still needs confirming; the check
prints that note with the `ok` line, and it is not a warning.

| Item | Supported | Why |
|---|---|---|
| Operating system | Ubuntu 22.04 LTS and Ubuntu 24.04 LTS | 22.04 is the reference rig's (christielab10, Ubuntu 22.04.5, kernel 6.8). 24.04 is supported for the pilot (decided 2026-12-01) but no rig has run it yet; see [Ubuntu 24.04](#ubuntu-2404). The Spinnaker SDK package is chosen by the host's release. |
| Architecture | x86_64 | The PyTorch CUDA build, the NI-DAQmx and Spinnaker packages used are x86_64. Jetson/aarch64 is not supported. |
| NVIDIA driver | 570.26 or newer | PyTorch 2.7 on CUDA 12.8 needs it. The installer does not install the driver; see the [NVIDIA guide](nvidia-inference.md). |
| NVIDIA GPU | compute capability 7.5 to 12.0 | The kernels the CUDA 12.8 PyTorch build carries: T1000 (7.5), RTX A2000 (8.6), RTX 5060 Ti (12.0) are known to work. Every GPU in the host is checked. |
| FLIR Spinnaker SDK | 3.2 | The release the reference rig runs (3.2.0.57). The Python binding must have the SDK's major.minor. See the [FLIR guide](flir-spinnaker.md). |

Checked by `tools/install/platform_check.py` (operating system from
`/etc/os-release`, `uname -m`, and `nvidia-smi`), and for Spinnaker by
`tools/install/spinnaker_download.py`. Both run with the host's `python3`,
before the reachAQ environment exists, so it must be 3.7 or newer (both
supported releases ship newer).

Not covered by the check, and documented in their own guides: NI-DAQmx and
PXI/MXI hardware, PEAK CAN adapters, and camera models.

## Ubuntu 24.04

Supported, not yet validated: no rig has run the installer on it. Before the
first 24.04 install, confirm each vendor component for it. What the vendors
publish, checked 2026-12-01:

| Component | 24.04 status | Source |
|---|---|---|
| FLIR Spinnaker SDK | **Blocks it today.** Spinnaker 3.2.0.57, the only supported release, ships SDK packages for Ubuntu 20.04 and 22.04 only (the contents of `Spinnaker-3.2.0.57-Linux.zip`), so on 24.04 the installer stops at `Install Spinnaker SDK` naming the missing `spinnaker-3.2.*-amd64-pkg-24.04.tar.gz`. A 24.04 host needs a Spinnaker 4.x release, which reachAQ has not been tested with; it stays off `spinnaker.versions` until it is validated (decided 2026-12-01). Teledyne publishes a rule, not a table: it builds "the last two major versions" against "the latest two LTS versions of Ubuntu", and actively tests only the latest LTS. | [Spinnaker maintenance policy](https://softwareservices.flir.com/Spinnaker/4.4/guides/maintenance.html) |
| NI-DAQmx (NI Linux Device Drivers) | The 2026 Q3 compatibility table (NI-DAQmx 2026 Q3; the reference rig runs 26.3) has Ubuntu 22.04 and Ubuntu 24.04 columns. Read the minimum kernel for 24.04 from the live table (it reads as 6.11, against 6.5 for 22.04) and check the PXI/MXI packages the rig uses. | [NI Linux Device Drivers 2026 Q3 compatibility](https://www.ni.com/en/support/documentation/compatibility/26/ni-linux-device-drivers-2026-q3-compatibility.html) |
| CUDA 12.8 (PyTorch's runtime) | Natively supported: Ubuntu 24.04.z for z <= 1 (kernel 6.8.0-41, GCC 13.2.0, glibc 2.39), and 22.04.z for z <= 5. PyTorch's wheels bring the CUDA user-space libraries; the host needs only the NVIDIA driver (570.26 or newer), which Ubuntu's `ubuntu-drivers` provides for 24.04. | [CUDA 12.8 Update 1 installation guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/) |
| PEAK CAN | Not checked here; see the [PEAK guide](peak-socketcan.md). | |

Also check on 24.04: the apt package names in `apt_install_base`
(`reachaq-linux-install.sh`) and that its kernel builds the NVIDIA driver.
Once a rig has run the installer on 24.04 end to end, drop its `unvalidated`
note.

## Distribution path

Decided 2026-12-01: the same mechanism as ReachX, so the two can later ship
together: a wheel on a GitHub Release, downloaded with a token and verified
against the release's `SHA256SUMS`. The design is in
[docs/design/release-mode.md](../design/release-mode.md); until it is built,
the installer installs from a git checkout (`REACHAQ_INSTALL_REPO`, default:
the checkout it sits in). These are the points that assume git and that the
release mode has to replace:

- the package version comes from `setuptools_scm`, which needs git metadata;
- the `Git LFS` category pulls the LFS assets with git;
- `reachaq-sync` updates by fast-forwarding the checkout;
- `check_repo` checks for `pyproject.toml`, `requirements.txt` and
  `src/reachaq/app`;
- the focused tests and the import check run from the checkout.
