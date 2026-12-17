# christielab10: camera ids, motor-frame 3D and the DCS redo (deploy note)

For the deploy of `feat/camera-independence` on christielab10. The rig runs v4.1.0 (04cf182d), system
configuration version 59, with 3D calibration 64ad82d7 active (2026-12-02, left, right and camera4;
stimCam was not connected) and live 3D on.

## 1. Camera names change: old name → new id

Cameras are now `camera1..N`, left to right as seen from behind the camera mount (Ben,
2026-11-30: "stim, camera4, left, right"). The old names become nicknames, shown beside the id.

| old name | slot (`id`) | serial (camera key) | new id | shown as |
|---|---|---|---|---|
| stimCam | 3 | none yet (random source) → `slot3` | **camera1** | camera1 · stimCam |
| camera4 | 4 | 26040425 | **camera2** | camera2 · camera4 |
| left | 0 | 24152533 | **camera3** | camera3 · left |
| right | 1 | 24152513 | **camera4** | camera4 · right |

**Watch the overlap:** the camera that was called `camera4` is now `camera2`, and the new `camera4`
is the old `right`. New session files are `<prefix>camera1.mp4` … `<prefix>camera4.mp4`, timing
columns `frame_present_camera1…4`, metadata keys `camera1…4`. Sessions recorded before keep their
old names, and every reader reads both.

Unchanged: the primary camera is still the old `left` (now `camera3`); calibration 64ad82d7 matches
every camera by serial, so it stays valid; the legacy left-right pair (if a legacy calibration is
ever activated again) is still the cameras in slots 0 and 1, now camera3 and camera4.

## 2. Deploy steps

**The calibration is done.** On 2026-11-30 the previous calibration, 758099ae, no longer fitted
christielab10 (the cameras had moved, about 16 px RMS on the ChArUco board). The camera mount was
replaced (v18) and the stage put on rigid spacers, and 64ad82d7 was captured and activated on
2026-12-02 (quality WARN only for the stage scale, motor_scale_dev 0.0169); 758099ae stays in the
library for rollback, and the state before activation is in
`~/deploy-backups/20261202-calib-activate-64ad82d7/`. The diamond and triangle markers were
installed the same day, and a DCS was run on v4.1.0 against 64ad82d7 (through an offscreen driver,
not from the GUI) with the stage parked at (0.47, 19.0, 5.98). **That DCS is unusable:** the live
pose model `N_full_p36` misplaces the new markers, so it measured the wrong points (step 5). It also
records no frame, so after this deploy the app reports it out of date as well.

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
   - add at the top level: `cameraOrder: [slot3, '26040425', '24152533', '24152513']`
   (or start the app, open **Preferences → Cameras**, order stimCam, camera4, left, right — **Suggest
   from calibration** gives camera4, left, right; put stimCam first by hand — and **Confirm order**).
4. Start the app. No "Camera order" warning should appear; the camera panels read
   "camera1 · stimCam", "camera2 · camera4", "camera3 · left", "camera4 · right".
5. **Live 3D off; the coordinate-system redo is deferred to its own step.** On 2026-12-02
   the live pose model (`N_full_p36`) did not land on the newly installed diamond, star and
   triangle markers in any camera: its detections sit beside them, tens of preset px off, while
   64ad82d7 itself fits to 0.2 px. Any DCS measured with it, including the one v4.1.0 wrote that day,
   measures the wrong points: treat the existing DCS as unusable, not only out of date. So, with the
   app closed, back up
   `~/reachAQ/calibrations/settings.yaml` and set `live3d: false` in it (Ben, 2026-12-02); Record
   then runs on 2D pose. With live 3D off, the stale DCS does not block Record, except for an
   ordered protocol, but the drift monitor and DCS moves stay unavailable.

   Since feature-dev 9f3879aa the redo no longer needs the pose model: DCS measures the markers
   in the camera frames with a classical locator, gated on view agreement, marker size and
   shape (`docs/acquisition/remote-control.md`, "How DCS finds the markers", which also gives
   the rollout order: drift actions off, live 3D on, a Send, then the DCS). It is done as a step
   of its own: switch live 3D on, Send, and run Tools → Calibrate Coordinate System or
   `reachaq-ctl calib dcs --confirm-motion`. (A "z homing fault" reported on 2026-12-02 was a misreading: the
   Triangle it was measured by rides the spoon and moves with the servo angle, so it is no
   gauge of stage z. Four Load Z-limit trips between 2026-12-02 and 12-03 remain unexplained;
   none in 43 Loads since.) A redo on v4.3.0 (2026-12-03) refused with `MissingData`, because
   camera2 sees the Triangle edge-on after a Send; it needs the Triangle confirmation described
   in "How DCS finds the markers". The current `diamond_triangle_offset.yaml` (written by v4.1.0 on 2026-12-02) records
   calibration id 64ad82d7 but no frame, and its raw 3D is in v4.1.0's left-right frame, so under
   64ad82d7 it is out of date ("measured by an earlier version, in a different 3D frame"); while
   live 3D is on, Record stays blocked until the redo. With the stage-scale correction deployed, add
   `stage_axis_scale` to the same settings file and restart first (`docs/rigs/christielab10.md`), so
   that the redo also records `stage_scale`. The redo writes `frame: motor` into the DCS
   configuration and the offsets file
   (`~/reachAQ/calibrations/.offsets/64ad82d7…/camera_offsets-<UTC>.pkl`), and records the
   calibration id.
   - **Stage motion, Ben's go required:** the redo itself only samples `hardware.last_position`
     and the live diamond and commands no move, but opening the app with the pellet board
     connected (and every hardware refresh) homes the stage to (0, 0, 0), and getting it back to
     the park position needs move_x/y/z (set_x/y/z only store the send position). Both are stage
     motion: ask Ben before starting the app for the redo and before the move.
   - **Gate:** since feature-dev cc270168 DCS judges the saved averages by their standard error
     and refuses on view disagreement, a moved stage, drift, or a capture not presented by a
     Send (NotPresented); the old 0.2 mm per-frame limit is gone.

   **Done 2026-12-04** on v4.3.1 against 64ad82d7, with the stage parked at (0.47, 19.0, 5.98):
   offset [20.865, 29.097, -1.393] mm (standard error 0.016 / 0.032 / 0.005 mm), view agreement
   median 1.10 px, p95 1.64 px (limit 2.0), detection rate 1.0, all gates passed. The Triangle took
   the strict 3-view path in every camera. `settings.yaml` now has `live3d: true` and
   `stage_axis_scale: [0.9853, 0.9986, 0.9873]`. Drift actions are still off. Backups are in
   `~/deploy-backups/20261204-dcs-redo-v431`; to roll back, close the app and copy the backed-up
   `settings.yaml` and `diamond_triangle_offset.yaml` back into place.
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
- Stage moves in DCS are corrected for the measured stage scale (about 1.5 % short on x and z)
  by the stage-scale change: `docs/design/stage-scale.md`.

## 4. Rollback

v4.1.0 refuses a version-60 configuration. To roll back: restore
`system_configuration.yaml.bak-before-v60` (version 59), then the code. A DCS redone after the deploy
(`frame: motor`) is read by v4.1.0 as an ordinary DCS for 64ad82d7, but its raw coordinates are in
the motor frame, not the left-right frame v4.1.0 uses: **redo the DCS after a rollback.** Sessions
recorded meanwhile keep their camera1..4 names; v4.1.0's offline analysis does not read them.
