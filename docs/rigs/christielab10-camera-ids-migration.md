# christielab10: camera ids, motor-frame 3D and the DCS redo (deploy note)

For the deploy of `feat/camera-independence` on christielab10. The rig runs v4.1.0, system
configuration version 59, with 3D calibration 758099ae active (session003, left, right and camera4).

## 1. Camera names change: old name → new id

Cameras are now `camera1..N`, left to right as seen from behind the camera mount. During the
mount fix on 2026-11-30 Ben moved the cameras and rewired the sync; the order is now
"stim, 24152513, 24152533, 26040425". The old names become nicknames, shown beside the id.

| old name | slot (`id`) | serial (camera key) | new id | shown as | primary |
|---|---|---|---|---|---|
| stimCam | 3 | none yet (random source) → `slot3` | **camera1** | camera1 · stimCam | no |
| right | 1 | 24152513 | **camera2** | camera2 · right | **yes (was no)** |
| left | 0 | 24152533 | **camera3** | camera3 · left | **no (was yes)** |
| camera4 | 4 | 26040425 | **camera4** | camera4 · camera4 | no |

**Watch the overlap:** the old `right` is now `camera2`, and the old `camera4` is also the new
`camera4` only because it now sits rightmost (before the move it would have been `camera2`). New session files are `<prefix>camera1.mp4`
… `<prefix>camera4.mp4`, timing columns `frame_present_camera1…4`, metadata keys `camera1…4`.
Sessions recorded before keep their old names, and every reader reads both.

**The primary changed.** 24152513 (old `right`) is now the primary: its strobe output triggers the
other cameras. 24152533 (old `left`) is now a secondary. The configuration must say so
(`primary: 'yes'` on 24152513, `primary: 'no'` on 24152533; step 3 below). Everything that depends
on the primary reads that flag, not a serial or a slot: the live queue order (enabled reach cameras,
primary first, so now camera2, camera3, camera4), the recording boundary and the timestamp merge
(the primary's frame ids), the stop order, and "Capture reference images now". Live and offline 3D
bind cameras by name, so the new queue order does not change them.

Unchanged: the slots (old `left` is still slot 0, old `right` slot 1), so the legacy left-right
pair (if a legacy calibration is ever activated again) is still the cameras in slots 0 and 1, now
camera3 and camera2. Calibrations match cameras by serial; 758099ae no longer fits anyway (section 2).

**NI delivery calibration.** The latch band (D 0.277 / 0.029 ms, `nidaqStream.deliveryCalibration`)
was measured with 24152533 as the primary; the loopback tool measures on the configured primary and
records its serial (`cameraSerials`), which nothing checks. After the rewire, rerun the loopback
tool with `--write` once the new primary is configured, and confirm that the NI frame-pulse input is
now wired from 24152513's strobe.

## 2. Deploy steps

**First, a calibration that fits.** On 2026-11-30, 758099ae no longer fitted christielab10: the
stage-scale capture triangulated the ChArUco board through it at about 16 px RMS (0.42 px when it
was made on 2026-11-25). A static check found that the cameras moved (every pair by 0.25-0.65° and
0.5-1.4 mm, likely a common ~1° turn of the camera assembly against the stage) while the intrinsics
held. Order: tighten the camera mounts and stage base; recapture a 3-camera calibration and
activate it; then this deploy. Do steps 5 and later (the DCS redo) only on that calibration; a DCS
measured on 758099ae would go stale anyway when the new one is activated.

**Before any stage motion** (the recapture and the DCS redo both move the stage): home every axis.
The pellet board was migrated to its new boot chain on 2026-11-30 (pellet 2.4.0, capability bit 9,
stepper motion safety), which wiped its stored settings once; reachAQ rewrites the motor
configuration at connect. Its FIXED_XYZ (the send position) was not re-saved and reads about
2.46 / 2.26 / 2.87, not the old operator X 0, Y 20, Z 0, so do not rely on Send landing at the old
spot until it is set again. A STOP or timeout leaves the stopped axes needing a home; a FIXED_XYZ
with an unhomed axis is refused whole. Travel caps are x 35, y 35, z 30 mm.

1. With the app closed, back up the configuration:
   `cp ~/reachAQ/system_configuration.yaml ~/reachAQ/system_configuration.yaml.bak-before-v60`
2. Pull and install as for any release.
3. Set the confirmed order in the configuration before the first start, so the ids are right from
   the first load (otherwise the app warns and numbers by slot until it is confirmed in
   Preferences → Cameras, which would briefly name `left` camera1):
   - change `version: 59` to `version: 60`;
   - add at the top level: `cameraOrder: [slot3, '24152513', '24152533', '26040425']`
   (or start the app, open **Preferences → Cameras**, order stimCam, right, left, camera4 and
   **Confirm order**; do not use **Suggest from calibration** here, since 758099ae holds the old
   positions);
   - flip the primary: in the camera with `host: '24152513'` set `primary: 'yes'`, and in the camera
   with `host: '24152533'` set `primary: 'no'` (Preferences → Cameras does not set the primary).
   Exactly one enabled reach camera may be primary, or capture refuses to start.
4. Start the app. No "Camera order" warning should appear; the camera panels read
   "camera1 · stimCam", "camera2 · right", "camera3 · left", "camera4 · camera4". Capture should
   start with all three reach cameras delivering frames (the secondaries wait for 24152513's strobe;
   a secondary that never reports a first frame means the trigger wiring is wrong).
   Then rerun the NI delivery calibration (section 1).
5. **Switch live 3D on and redo the coordinate system.** christielab10 has `live3d: false` in
   `~/reachAQ/calibrations/settings.yaml` today. Switch it on (Preferences → Behavior → Live 3D),
   then run Tools → Calibrate Coordinate System. The current `diamond_triangle_offset.yaml` records
   no calibration id and no frame, so under 758099ae it is out of date: while live 3D is on, Record
   stays blocked until the redo (with live 3D off a stale DCS does not block Record, but the drift
   monitor and DCS moves stay unavailable). The redo writes `frame: motor` into the DCS
   configuration and the offsets file
   (`~/reachAQ/calibrations/.offsets/758099ae…/camera_offsets-<UTC>.pkl`), and records the
   calibration id.
6. If a stimulation camera with a serial is attached to slot 3 later, its key changes from `slot3`
   to the serial: the app then warns that the order changed; confirm it again in Preferences.

## 3. What behaves differently

- **Live 3D uses all three calibrated cameras** (camera2, camera3, camera4) by default, not left
  and right only. `live3dCameras` in `~/reachAQ/calibrations/settings.yaml` can limit it.
- **3D is in the motor frame.** Oriented values (reach thresholds, the shift, drift) are the same
  displacements as before; raw 3D values and offsets are new numbers, hence the DCS redo.
- **Seen flags.** With `liveSeen: all` (default) pellet, mouse, star, diamond and triangle count as
  seen only when every live camera sees them; before, star/diamond/triangle needed either of the
  first two cameras. If the diamond/triangle checks get too strict, set `liveSeen: any` or
  `liveSeen: majority`. (The pellet state machine's own any-camera/all-camera checks are unchanged.)
- **Reach detection** after a session uses every calibrated recorded camera (min3dCameras = 2).
- **ReachX v1.1.0 does not recognise sessions recorded after this deploy** (it looks for
  `<prefix>left.mp4`/`right.mp4`): see `docs/design/reachx-handoff.md`. Earlier sessions are fine.
- Stage moves still use the nominal mm per turn; the measured 0.9854 (about 1.5 % short) is
  corrected on a separate branch (feat/stage-scale), not here.

## 4. Rollback

v4.1.0 refuses a version-60 configuration. To roll back: restore
`system_configuration.yaml.bak-before-v60` (version 59), then the code. That backup has the old
primary (24152533 `primary: 'yes'`, 24152513 `primary: 'no'`), which no longer matches the sync
wiring: in the restored file set `primary: 'yes'` on 24152513 and `primary: 'no'` on 24152533
before starting v4.1.0, or the secondaries wait for a trigger that never comes. A DCS redone after the deploy
(`frame: motor`) is read by v4.1.0 as an ordinary DCS for 758099ae, but its raw coordinates are in
the motor frame, not the left-right frame v4.1.0 uses: **redo the DCS after a rollback.** Sessions
recorded meanwhile keep their camera1..4 names; v4.1.0's offline analysis does not read them.
