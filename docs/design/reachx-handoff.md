# ReachX hand-off: what changed in reachAQ, and what ReachX needs (2026-11-30)

For a ReachX session. reachAQ branch `feat/camera-independence` (v4.1.0 + this work). ReachX
reference: v1.1.0 (`master` 9cbd359). Nothing here changes ReachX; it says what ReachX must change.

## 1. Breaking change: new sessions are not found by ReachX v1.1.0

reachAQ now names every camera by its id, `camera1`, `camera2`, ... numbered **left to right as
seen from behind the camera mount**. Ids are positions, not roles: a "left" camera does not exist
any more. New sessions write:

| artifact | before | now |
|---|---|---|
| videos | `<prefix>left.mp4`, `<prefix>right.mp4` | `<prefix>camera1.mp4` … `<prefix>cameraN.mp4` |
| 2D pose | `<prefix>left_raw2D[_live].h5` | `<prefix>camera3_raw2D[_live].h5` |
| timing CSV | `frame_present_primary/secondary` + `frame_present_left/right/…` | the role columns + `frame_present_camera1…N` |
| metadata | `hardware.configured.cameras.left` … | `hardware.configured.cameras.camera1` … |

ReachX v1.1.0 finds a trial only through `<prefix>left.mp4` and `<prefix>right.mp4`
(`reachx/common.py:893`), and keeps only cameras named left/right from the metadata
(`reachx/autotrainer/metadata.py:33`, `:230-238`). **It will not recognise any session recorded
after this change** until it looks cameras up by id. Sessions recorded before keep their old names
and still work.

christielab10's mapping (for reading its old and new sessions side by side):

| old name | serial | slot (`id`) | new id |
|---|---|---|---|
| stimCam | (its own) | 3 | camera1 |
| right | 24152513 | 1 | camera2 |
| left | 24152533 | 0 | camera3 |
| camera4 | 26040425 | 4 | camera4 |

The order is as of the 2026-11-30 mount fix, when the cameras were moved. Note the overlap: the old
`right` is now `camera2`, while the old `camera4` keeps the name `camera4` at a different position.

## 2. Reading reachAQ metadata (schema 4)

`metadataSchemaVersion` is 4 for new sessions (3 before). Per camera, under
`hardware.configured.cameras.<id>`:

- `serial`: the physical camera, the identity to match calibrations by;
- `nickname`: free text for display only (christielab10's are its old names). Never use it for logic;
- `cameraId`: the configuration slot (0 = Left, 1 = Right, 3 = the stimulation slot, 4-6);
- `role`: `"stimulation"` for the stimulation camera, else `"reach"`;
- `inCalibration`, `uncalibratedReason`: as in schema 3.

`hardware.configured.cameraOrder`: `{confirmed, leftToRight: [ids], keys: [serials or slot<n>]}`.
`configuration.cameras[]` holds each camera's full configuration, with `name` = id and `nickname`.
The primary camera (clock reference) is the one with `params.primary` true; it need not be camera1.

Rule for ReachX: take the camera set and their ids from `hardware.configured.cameras` (schema 4)
or the old names (schema ≤ 3); never assume left/right.

## 3. Picking the calibration by id (R1)

Every session names its 3D calibration: `hardware.configured.calibration3d.id` (32 hex). The
calibration library on the rig is `<config>/calibrations/<id>/`; the export below is what ReachX
should read instead of the rig library.

`reachaq-export-reachx <unit> <YYYYMMDD> <session> --data-dir <data> --out <root> [--cameras A B]
[--dated --rig <rig>]` writes, for two cameras of the session's format-3 calibration:

```
<root>/_reachaq/<calibration id>/<idA>-<idB>/<geometryA>_<geometryB>/1mm_1r_1c/
    camera_matrix/stereo_params.pickle   one pair: cameraMatrix1/2, distCoeffs1/2 (1x5), R1/R2, P1/P2,
                                         float64, contiguous, rot_cor = 0.0, protocol 5
    calibration_userset.yaml             camera_pos: all four angles 0
    camera_offsets.pkl                   {x_off, y_off, z_off} plain floats, in the export frame W
                                         (absent when the session's DCS offsets are not motor-frame)
    reachaq_export.json                  calibrationId, calibrationCreated, cameras [{recorded,
                                         calibration, geometry, reachxCamera}], signs, offsetsFile
```

With `--dated` the same files also go to `<root>/<rig>/<YYYYMMDD>/1mm_1r_1c/` for v1.1.0's date
rule. An existing export is never overwritten; one with other content is refused.

What R1 needs in ReachX:
1. Read `calibration3d.id` from the trial's metadata.
2. Look for `<calib_root>/_reachaq/<id>/<camA>-<camB>/<geomA>_<geomB>/1mm_1r_1c/` before the date rule
   (`reachx/autotrainer/calibration.py: choose_calibration`), with the pair and geometries from the
   metadata (geometry = each camera's recorded `binning`/`width`/`height`/`offset` in its
   `configuration.cameras[].params`; names as in reachAQ's `PresetGeometry.name`, e.g. `256x256_bin4`
   at the base ROI).
3. Record `calibration_id` in `calibration_used.json`.
4. Take the scale from the export (1 mm), not from a folder name, once the id path is used.

## 4. The frame convention

All format-3 3D in reachAQ is in the calibration's **motor frame**: the stage's axes as the
calibration observed them, in true mm from the board's squares (the stage's own commanded mm are
off by its measured motor_scale, 0.9854 on christielab10; reachAQ does not correct commands for it
yet). reachAQ's oriented frame is

    oriented = diag(signs) · (X_motor − offsets),     signs = products.motor_to_inference_signs()

The export makes ReachX's own arithmetic land in that frame exactly: ReachX computes
`out = F (W − off_W)` with `F: (x, y, z) → (−x, −z, −y)` (AXIS_RIG, camera angles 0, rot_cor 0,
scale 1), and the export writes `R_i = A R_ci^T`, `P_i = [K_i | K_i A R_ci^T t_ci]`,
`off_W = A · offsets`, `A = F · diag(signs)`, so `out = diag(signs)(X_motor − offsets)`. Exact
for any board and any two calibrated cameras (tested to 1e-3 mm through ReachX's float32 path).
No camera name or position chooses the frame.

## 5. N cameras in ReachX (R2, later)

`calibrations/<id>/calibration.toml` (and each preset set's) is an aniposelib `CameraGroup` file:
`cam_0..` tables with `name` (the camera's name at calibration time; ids for calibrations made
after this change, old names before), `size`, `matrix`, `distortions`, `rotation` (Rodrigues,
motor frame → camera), `translation` (mm), and `[metadata]` `calibration_id`, `cameras`
[{name, serial}], `units = "mm"`, `frame = "motor"`. Match a session's cameras to it **by serial**.
reachAQ triangulates by masked N-view DLT (`reachaq.inference.triangulation.triangulate_dlt`), a
point needing `min3dCameras` views (default 2).

## 6. Not changed

Legacy calibration folders (`<S>mm_<R>r_<C>c[_<N>x]`) are untouched and are already ReachX format.
The reach-event h5 `reach` key is unchanged; its `pellet`/`trajectory` keys now have one column
group per camera id plus `3d` (ReachX does not read them).
