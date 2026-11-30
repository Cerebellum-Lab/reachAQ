# Camera, 3D and calibration independence (design, 2026-11-30)

Base: feature-dev dc1634be (v4.1.0). Branch: `feat/camera-independence`.

This design condenses the two 2026-11-23 design notes (camera-name independence, and
camera/calibration independence P0-P7) onto the renamed tree. It records the decisions Ben made
on 2026-11-23 and corrects two points from those notes against the code.

## 1. Two corrections to the 2026-11-23 notes

1. **`pellet_seen` and `mouse_seen` are "seen by every live camera", not "the last camera".**
   `PoseResponse.parts_flags` is the per-camera flags *followed by* one "all cameras in the same
   frame" entry (`pose_algorithm.py`, `process_frames`: `parts_flags_by_cam + [parts_flag_all]`).
   So `parts_flags[-1]` is the conjunction over all queue cameras. With left, right and camera4
   posed live on christielab10, the pellet counts as seen only when all three see it.
   `star/diamond/triangle_seen` read slots 0 or 1, which are the first two queue cameras.
2. **The motor frame and today's oriented frame are the same frame exactly, not approximately.**
   For a format-3 calibration, `products.frame_transform` builds `M = Q diag(s)` with
   `Q = (R1 R_left)^T`, so

       oriented = (raw - off_raw) @ M = diag(s) (X_motor - off_motor)
       raw      = R1 (R_left X_motor + t_left)
       off_motor = R_left^T (R1^T off_raw - t_left)

   The planned "P4 frame-equivalence gate" on recorded sessions is therefore an algebraic
   identity, testable on synthetic data to 1e-9. The only real difference between the pair path
   and an N-camera path is the triangulation method (two-view rectified DLT against N-view
   normalised DLT), which agree exactly on noiseless points.

## 2. The frame rule (Ben, 2026-11-30: no logic keyed on camera names)

Every format-3 3D path triangulates every involved camera by masked N-view DLT in the
calibration's motor frame, which is the raw 3D: raw = X_motor, oriented =
diag(signs)·(X_motor − X_offset). No camera is special. The motor frame is the stage's axes
as the calibration observed them (the per_view fit's similarity s·R·m + t of the commanded
waypoints), in true mm from the board's squares; its origin is a gauge that the DCS replaces.

- The oriented displacements equal the left-right pair path's (tested), so reach thresholds
  and the shift do not change. Raw coordinates and offsets do.
- A redone DCS writes `frame: motor` into its configuration and offsets. Under a format-3
  calibration an unmarked DCS is STALE (Record blocked) and unmarked offsets are not applied.
  christielab10 has no offsets and its DCS records no calibration id, so its DCS is redone for
  758099ae anyway.
- Legacy and format-2 calibrations keep their left-right pair frame.
- The stage's own mm (`_MM_PER_TURN`, the measured motor_scale 0.9854 on christielab10) are out
  of scope here: feat/stage-scale.

## 2b. Camera ids (Ben, 2026-11-30)

Cameras are `camera1..N`, left to right as seen from behind the mount, from the serial-keyed
`SystemConfiguration.camera_order` (v60) that the operator confirms in Preferences → Cameras; the
old label is a display-only nickname. Files, metadata (schema 4) and logic use the id. An
unconfirmed or changed order warns, never blocks Record; removal renumbers 1..N; the stimulation
camera is numbered by position, its role from its slot. Calibrations match by serial (serial-less
ones by the slot's old label); the legacy and format-2 pair is the cameras in slots Left and Right.
Implementation: `core/configuration/camera_order.py`, `AppModel._apply_camera_order`,
`app/view/camera_order_widget.py`. ReachX: `docs/design/reachx-handoff.md`. christielab10:
`docs/rigs/christielab10-camera-ids-migration.md`.

## 3. Live 3D for N cameras (with the live-pair binding fix)

- **Live set.** The live inference queue's cameras (enabled reach cameras, primary first, no
  stimCam in stimulation mode), kept when the active calibration calibrated them (serial match)
  and has or can derive their configured live geometry (`load_preset_set`). Capped at the first
  `live3dCameras` in queue order (setting, 2-6). At least 2 are needed, else live 3D is off with
  the reason.
- **Binding by name.** `PoseAlgorithm` receives the queue's camera names and, per live camera
  name, its intrinsics and motor-frame pose at its live geometry. Slot *i* of a batch is queue
  camera *i*, matched to calibration data by name. Nothing assumes slot 0 is left. This is the
  live-pair binding fix: a queue `[right, left]` or `[left, camera4, right]` gives correct 3D.
- **Maths.** Per part, the views at or above the confidence gate are triangulated by masked
  N-view DLT; a part needs ≥ 2 views (at N = 2 this is today's rule). Unweighted, as offline.
- **Legacy and format 2** keep today's pair path, with the binding fix as a guard: live 3D is
  refused with a reason unless queue slots 0 and 1 are the stereo key's cameras.
- **Camera count setting** `live3dCameras` in `<library>/settings.yaml`: an optional limit,
  2..6; by default every calibrated live camera (Ben, 2026-11-30), so christielab10 uses all
  three. More than 3 in use logs a warning (latency measured only up to 3 posed cameras on the T1000). It limits triangulation
  only: every enabled reach camera is posed, as before. No Preferences control yet.
- **Any geometry.** Each live camera is read at its own configured geometry; one the calibration
  has no preset for is derived from the sensor fit (`load_preset_set`), as offline 3D already
  does. Left and right at different geometries, or a moved ROI, no longer turn live 3D off.

## 4. Live seen policy (`pellet_seen`, `mouse_seen`)

Per-rig setting `liveSeen` in `<library>/settings.yaml`:

| value | pellet/mouse counts as seen when |
|---|---|
| `all` (default) | every live camera saw it in one frame: **today's behaviour exactly** |
| `any` | at least one live camera saw it |
| `majority` | more than half of the live cameras saw it |
| `camera:<name>` | the named camera saw it; an unknown name falls back to `all` with a warning |

`PoseResponse` carries the queue's camera names and the policy, so the properties need no
global state. `star/diamond/triangle_seen` follow the same setting (Ben, 2026-11-30). The pellet
state machine's any-camera and all-camera presence contexts are separate and unchanged.

## 5. Offline and intersession 3D for N cameras (reach detection, shift)

For a format-3 calibration, `process_raw_data`'s left/right pair steps are replaced:

- **Cameras.** Every recorded camera the calibration calibrated, matched by serial
  (`offline_3d.select_session_cameras`), at the primary's frame rate. ≥ 2 needed.
- **2D input.** `_raw2D.h5` per camera (the offline pellet-model pass); `intersession_inference`
  writes it for every posed recording camera, not the first two.
- **Dropped frames.** Per camera, from its own `frame_present_<field>` timing column, as
  `identify_dropped_frames` already selects by header.
- **3D.** Same per-camera filtering and interpolation as `extract_tracking_data`, then masked
  N-view DLT; a frame's part is confident when ≥ 2 cameras pass `p_thresh`, then `min_cluster`
  as today. Mapped to the reference frame (§2), centred with the recorded offsets, oriented.
- **Reach events h5.** `pellet`/`trajectory` get one column group per camera name plus `3d`.
  The main_content reader takes old (`left/right/3d`) and new files. ReachX reads only `reach`.
- `_session_preset`/`_LIVE_PAIR` leave the format-3 path. Legacy and format 2 are unchanged.
- The motor shift, drift and DCS are camera-free already and are untouched.

## 6. ReachX

**Now: pair-pickle export** (`reachaq-export-reachx`, `src/reachaq/inference/reachx_export.py`).
For two calibrated cameras of any reachAQ calibration, writes a ReachX v1.1.0 calibration folder
whose stereo pickle makes ReachX's own `undistortPoints` + `triangulatePoints` + `(-x,-z,-y)`
return reachAQ's oriented frame in mm (the exact construction in the 2026-11-23 plan §5.4:
`R_i = A R_ci^T`, `P_i = [K_i | K_i A R_ci^T t_ci]`, `A = F^-1 diag(s)`, folder `1mm_1r_1c`,
zero camera angles, `rot_cor = 0`). Also writes `camera_offsets.pkl` in that frame and a
provenance `reachaq_export.json` with the calibration ID. Pair: the primary plus the next
calibrated camera at the primary's frame rate, overridable with `--cameras A B`; the stimCam is
never chosen. Pickle protocol 5, contiguous float64, checked against ReachX's restricted reader.

The rig-day layout, video hard-link view tree and conflict rule of plan §5.4 are only needed
while ReachX picks by date. Since R1 follows, the export writes the ID-keyed bundle
`<root>/_reachaq/<calibration_id>/<camA>-<camB>/<geometry>/` and, with `--dated`, the
v1.1.0 date layout for the unchanged ReachX.

**Next: R1 in the ReachX repo** (separate branch there): ReachX reads
`hardware.configured.calibration3d.id` and looks up the ID bundle before its date rule.
**Later: R2**, N cameras in ReachX. Out of scope here.

## 7. Commits on this branch

1. `inference/triangulation.py`: N-view DLT (moved from offline_3d, unchanged), reference frame,
   offsets conversion. Tests: DLT at N=2 equals `cv2.triangulatePoints`; the §1.2 identity.
2. Live N-camera 3D, binding by name, `live3dCameras`. Tests: N=2 equals today's live path;
   swapped and interleaved queues; N=3; legacy guard.
3. `liveSeen` policy. Tests: every mode; default equals today.
4. Intersession N-camera. Tests: 3-camera synthetic session with right uncalibrated gives
   reaches; 2-camera equals the pair path; legacy unchanged; reach-event reader both shapes.
5. ReachX export. Tests: ReachX's arithmetic re-implemented returns reachAQ's oriented points
   within 1e-6 mm; restricted-unpickler rules; improper-R case.

Not in this branch: a hard-link video view tree for ReachX v1.1.0 when the exported pair is not
named left and right (ReachX finds trials by `<prefix>left.mp4`/`right.mp4`), the R1/R2 ReachX changes, a motor-frame switch for left-right rigs, a
`role: stim` field, a rig latency run with 4-6 posed cameras.

## 8. Risks

- **Live latency.** DLT over N ≤ 6 is about 0.05 ms; posing dominates and is unchanged by this
  work (all enabled reach cameras are posed today).
- **2-camera numbers change slightly** where N-view DLT replaces rectified two-view DLT on noisy
  points (sub-0.1 mm expected). Measured in the tests and stated.
- **Old sessions.** Legacy and format-2 paths unchanged; no session file is modified.
