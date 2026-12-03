# Reference rig: christielab10

Comments and docs in shared code that say "the reference rig" mean
`christielab10`. It is the Christie lab acquisition computer, where the timings,
DAQmx error codes and wiring quirks they cite were measured. Its hardware is
listed under "Current workstation reference" in
[the runtime guide](../linux-install/runtime-configuration.md). Its NI wiring and
laser blocks are kept as test fixtures (`tests/christielab10_nidaq_blocks.yaml`,
`tests/christielab10_laser_block.yaml`).

Until 2026-11-18, shared code had some of this rig's values built in. They are
now configuration, and a fresh install has none of them. The rig keeps its
behaviour by setting them itself, as below.
`tests/christielab10_rig_profile_test.py` checks that these settings resolve to
the values that used to be built in.

## Settings directory

There is nothing to do. `REACHAQ_CONFIG_DIR` is unset on the rig, so it keeps
`~/reachAQ`.

## SoftMouse publication

The publication on the lab's Isilon share used to be built in. It is now the
`[softmouse]` preferences, in `~/.config/reachAQ/reachAQ.conf`:

```ini
[softmouse]
manifest_path=/mnt/isilon/Data/ReachingData/SoftMouse/SoftMouse-AnimalList-current.manifest.json
publication_mount=/mnt/isilon
```

Add the section to the file with reachAQ closed; the same values are in
`tests/christielab10_preferences.ini`. With pluggable animal metadata sources
(see [Animal metadata sources](../acquisition/animal-metadata-sources.md)) the
app reads this publication as a "Shared publication" source with no further
setup. Without the section the app reports "Not configured".

The nightly publisher no longer knows the colony. On the computer that runs the
publisher timer, set up the SoftMouse source once as the operator, choosing
the lab's colony, with **Publish to**
`/mnt/isilon/Data/ReachingData/SoftMouse` and **Only if mounted**
`/mnt/isilon`:

```bash
cd ~/Documents/reachAQ
conda activate reachaq
reachaq-animal-metadata setup --kind softmouse
```

The password stored by the old publisher is still found, so it can be left
empty. Until this is done the timer's run stops with "This computer reads a
shared publication, so it has nothing to publish".

The nightly publisher unit no longer waits for `/mnt/isilon` by itself. Restore
that with a drop-in:

```bash
mkdir -p ~/.config/systemd/user/reachaq-softmouse-publisher.service.d
printf '[Unit]\nRequiresMountsFor=/mnt/isilon\n' \
  > ~/.config/systemd/user/reachaq-softmouse-publisher.service.d/isilon.conf
cp src/reachaq/softmouse_sync/systemd/reachaq-softmouse-publisher.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user cat reachaq-softmouse-publisher.service | grep RequiresMountsFor
```

## Real-time priority

`sudo bash src/reachaq/hardware/reachaq-latency-setup.sh rtprio-enable` used to fall
back to the user `christielab10` when `SUDO_USER` was unset. It now refuses to
run without `SUDO_USER`, so run it with `sudo` from the operator account.

## NI-DAQ

The rig boots with `intel_iommu=off`. The
[NI-DAQ guide](../linux-install/ni-daq-pxi.md#iommu-and-dma-boot-with-intel_iommuoff)
explains why and how to check it.

## Pellet z: offsets measured in calibration captures (disputed, under review)

In two z moves, the board's position measured in the 3D calibration cameras
differed from the commanded position. The offsets were measured model-free, from
the board's position in the cameras, and a second analysis of the raw captures
gave the same offsets. They have not been confirmed by watching the stage. The
matter stays open until the z tuning tests or a direct measurement of the stage
settle it.

- **session004.** A 30 to 1 mm descent measured about 7 mm short of the
  commanded travel. Mid-descent, at about 85 mm/s, the board measured about 1 mm
  back up before it continued. The offset persisted until the top stop.
- **session006.** A 5 to 2 mm move measured -0.08 mm against -3 mm commanded,
  and the motor buzzed during the command. The +3 mm offset persisted.

The same moves measured correctly most of the time.

The host cannot see such an offset. The board reports its commanded position,
so `waypoints_unreached` stays 0. christielab10 has a v1.2 board, which has no
DIAG line.

The calibration report's stage-accuracy block (`stage_slack_rms_mm`,
`stage_repeat_mm`) shows the measured offsets.

The z speed and acceleration are being retuned. The chosen values will be
recorded here.

## Stage scale (calibration 758099ae)

758099ae's similarity fit gives one `motor_scale` of 0.98537 for all three axes. The
stage is not uniform, though. A direct ChArUco measurement on 2026-11-30 (headless,
14 verified waypoints, per-camera board pose) gave these true mm per commanded mm:

| axis | 30 mm raw | 30 mm corrected | scale used |
|---|---|---|---|
| x | 0.9858 | 0.9848 | 0.9853 |
| y | 1.0006 | 0.9966 | 0.9986 |
| z (29 mm) | 0.9874 | 0.9872 | 0.9873 |

x and z match a 48/20 lead against the host's 48/19.7 mm per turn (0.9850), and y is
true. With 758099ae's single scale, y would be over-driven by about 1.3 % (0.9986 / 0.98537). The rig
therefore sets the measured per-axis scale in `calibrations/settings.yaml`, which
replaces the calibration's. Notes: side-session note `stage-scale-rig-check-20261130.md`.

The current DCS file has no `calibration_id`, so it is already out of date against
758099ae.

Deploy steps:
1. Deploy the code.
2. Add `stage_axis_scale: [0.9853, 0.9986, 0.9873]` to `~/reachAQ/calibrations/settings.yaml`.
   Older code ignores the key.
3. Redo Tools → Calibrate Coordinate System.
4. Check that `diamond_triangle_offset.yaml` holds `stage_scale: [0.9853, 0.9986, 0.9873]`
   and, under a format-3 calibration, `frame: motor`.

Step 2 must come before the DCS redo of the camera-ids migration
(`docs/rigs/christielab10-camera-ids-migration.md`), so that one redo records both. An ordered
protocol cannot record while the DCS is out of date or live 3D is off.

The app reads `stage_axis_scale` when it loads the calibration, so restart it after an
edit, before redoing DCS: a DCS measured before the restart records the old value and goes
out of date at once. A changed value makes the DCS out of date until it is redone.

Animal pellet positions saved in DCS are not migrated, and neither are the animal's
shift y-limits (`target_y_limit`). After the redo each one on x or z lands about 1.5 % of its
distance from the DCS reference away from before, which is about 0.15 mm at 10 mm, and
is re-tuned in normal use.

**Rollback:** code from before the correction (v4.1.0 or earlier) cannot read a DCS file
that holds `stage_scale`. Loading the configuration fails with a TypeError. Before
rolling back, restore the DCS backup taken before the redo, or delete the `stage_scale`
line and redo DCS after the rollback. Manual Set/Send in motor coordinates,
the travel limits and the arm sequences stay in commanded mm.
