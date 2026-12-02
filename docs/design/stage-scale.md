# Stage scale: moving the stage in true mm

Status: implemented, 2026-12-01. Branch `feat/stage-scale-finish`, level with feature-dev
78d30fa8 (camera independence: format-3 3D in the motor frame).

## Problem

`stepper_motor._MM_PER_TURN = 48 / 19.7` turns a commanded mm into motor turns on every
axis. Calling that unit "mm" is only nominal. The format-2 and format-3 calibrations
measure what it really is: `motor_scale` is the number of true mm the stage moves per
commanded mm. On christielab10, calibration 758099ae is a per_view similarity fit with
s = 0.98537 on all three axes, axes 90.00° apart and placement RMS 0.19 mm.

The live 3D frame is in true mm, because the board's squares set the scale. Its oriented
axes are the stage's own axes as the cameras observed them:
`oriented = diag(signs) · s · Δm`. Every value that goes from 3D to the motor currently
divides by 1 where it should divide by s, so the stage moves about 1.5 % short:

| Path | Where | 3D → motor today |
|---|---|---|
| DCS → motor (animal base position, protocol lanes, UI DCS sets, pellet-delivery app) | `DiamondTriangleOffsetConfig.diamond_to_motor` | flips only |
| motor → DCS (displayed DCS position, stored animal DCS, `dcs_send_position`, scout plan) | `motor_to_diamond` | flips only |
| Intersession shift (DCS/oriented mm) → relative SETs, and its travel pre-check | `system_machine._apply_processed_shift_xyz` | `flips_motor_diamond` only |
| Drift monitor: oriented triangle−diamond offset → motor | `behavior_algorithm.handle_diamond_triangle_offset` → `diamond_to_motor` | flips only |
| Misplaced-pellet monitor: oriented → DCS | `inference_to_diamond` = `motor_to_diamond ∘ inference_to_motor` | 3D → 3D, no scale either way |

## Spaces

- **Commanded mm (motor space).** These are the controller's units: `mm_to_turns`, the
  travel limits in motor_config, the move_config sequences (load and cover arm, send to
  limits), the operator's manual Set/Send and Move in motor coordinates, the stored
  `used_position`, `send_position`, and calibration waypoints (`m_v`). Nothing here changes.
- **True mm (3D and DCS space).** These are live and offline 3D (raw and oriented), DCS
  values (`measured_offset`, animal `is_pellet_dcs` positions, lane offsets, shift limits),
  intersession shifts and the drift offset.

There is one crossing point: `DiamondTriangleOffsetConfig`. The shift's relative SET is the
only conversion outside it, and it moves onto the same per-axis factor.

## Design

1. `DiamondTriangleOffsetConfig` gains `stage_scale: (sx, sy, sz)`, the true mm per
   commanded mm along each motor axis. It defaults to (1, 1, 1), which is exactly today's
   behaviour.
   - `motor_to_diamond(m) = flips · k · (m − used) + offset`
   - `diamond_to_motor(d) = used + flips · (d − offset) / k`
   - `inference_to_motor` and `motor_to_inference` are scaled the same way, so
     `inference_to_diamond` stays scale-free.
   - The map stays per axis (diagonal), so `set_dcs_x/y/z` and `_dcs_axis_to_motor`
     still convert one axis at a time.
   - A helper, `motor_delta(dcs_delta) = flips · dcs_delta / k`, converts relative moves.
2. **Source and storage.** The DCS file records `stage_scale` when DCS is measured
   (`main_window`), taken from the active calibration index. The DCS is then
   self-contained: the pellet-delivery app and offline readers get the same numbers, and
   for as long as that DCS is in use, a stored animal DCS position reads back through the
   scale it was saved under.
   - A file without the key loads as (1, 1, 1) and is saved back without it.
   - DCS staleness already ties a DCS to its calibration's fit (same id or the same fit
     lineage, so the same s). On top of that, a DCS whose recorded scale differs from
     `stage_scale_of(active index)` is STALE. Without this rule, a DCS saved before the
     scale was recorded would stay VALID and still move 1.5 % short.
   - `stage_scale_of` refuses a scale more than 0.1 from 1 on any axis
     (`STAGE_SCALE_BOUND`), a degenerate fit. It warns when an affine calibration has
     no per-axis scale. DCS measurement checks the scale before reporting success.
3. **Per-axis (affine) placement.** An affine fit's per-axis scales are not stored today:
   calibration.yaml holds only `motor_scale` = ∛det A.
   - New calibrations write `stage_axis_scale: [sx, sy, sz]` (`placement.axis_scale`, the
     column norms of A) to calibration.yaml. It is an optional key, so older readers
     ignore it, and a similarity fit writes [s, s, s].
   - DCS measurement uses `stage_axis_scale` when present, otherwise `motor_scale` on all
     three axes. A legacy calibration (no index) gives (1, 1, 1).
   - Shear (axis angles ≠ 90°) is not corrected, because a per-axis DCS cannot represent
     it. The quality report already warns about it. christielab10 measures 90.00°.
4. **Shift.** `_apply_processed_shift_xyz` computes the per-axis delta with
   `cfg.motor_delta(shift)` and uses it for both `refuse_shift_outside_travel` and the
   relative `set_x/y/z`. With no DCS the shift is refused. This can happen when the
   DCS is held off (stale, or live 3D off) after the session's DCS send position was
   taken.
5. **Calibration capture** (`plan_waypoints`, `scout_plan`) keeps converting through the
   DCS. With a scaled DCS the hand-written DCS move list lands 1/s further from
   `used_position`, which is correct in true mm. The recorded waypoints stay commanded
   positions, so the fit is unaffected.

## Effects on a rig

- christielab10's DCS file has no calibration_id, so it is already STALE against 758099ae
  and must be redone. The redo writes `stage_scale: [0.98537, 0.98537, 0.98537]`
  and, under a format-3 calibration, `frame: motor`. The motor frame is rigid (the board's
  squares set its scale), so it is in true mm and the stage scale converts it exactly as it
  does the pair frame. A DCS is VALID only when both the frame and the scale match.
- Rollback: older code raises TypeError on a DCS file that holds `stage_scale`, so a
  rollback restores the pre-redo DCS backup (docs/rigs/christielab10.md).
- Per-axis factor: `axis_scale` is the column norm of A, and the exact diagonal is
  diag(RᵀA). The two agree for orthogonal axes and differ by about (δθ/2)² under shear,
  about 8e-5 at 1°, which is ignored.
- Animal DCS positions (and shift y-limits) saved under the old, unscaled DCS are read through the new one
  after the redo. A position Δ commanded mm from `used_position` moves by Δ·(1/s − 1),
  about 0.15 mm at 10 mm. The DCS redo already re-homes those positions, so this adds a
  small term and no new rule. No migration is proposed.
- The drift monitor's numbers grow by 1/s (now correct), and its 3.5 mm and 5 mm log
  thresholds are unchanged.

## Guards

- **Bound at load.** `DiamondTriangleOffsetConfig` refuses a `stage_scale` more than
  `STAGE_SCALE_BOUND` from 1, so a hand-edited file cannot be loaded. The 3D-calibration
  capture reads the file without a staleness check; the pellet-delivery tool takes the
  acquisition app's decision (see Pellet-delivery tool).
- **Legacy calibration.** A DCS without a calibration id is VALID under a legacy
  calibration only if it records scale 1, which is what a legacy calibration measures.
- **Settings.** `stage_axis_scale` must be a list of three plain numbers within the bound.
  A null, a string or booleans are refused. An unreadable `settings.yaml` holds the DCS
  stale and is never written over.
- **Ordered protocols.** Their trial targets (animal base, lanes, training and automatic
  offsets) are DCS values. While the DCS is held off (stale, or live 3D off), Record is
  blocked for an ordered protocol, and a trial compile refuses. Before this guard, a held-off
  DCS meant the identity map, which sent DCS values to the motor unconverted. The compile
  reads the state and the configuration once, under the DCS state lock, and also refuses a
  configuration that is loaded but held off.
- **No DCS file** (Ben, 2026-12-01). Only motor positions can be sent. A center-lane trial
  at a motor base runs. A trial that uses a left or right lane offset, automatic
  positioning, a manual pellet shift, a training-plan pellet offset or an animal position
  in DCS is refused, and Record is blocked naming the trial (or the training-plan phase)
  and the part. Before, these DCS values went to the motor by the identity map: no flips,
  so a y or z lane offset went the wrong way, no DCS reference and no stage scale. An
  animal position in DCS is kept, not zeroed and saved, and not sent; presentation is
  blocked until X, Y and Z are SET (as while the DCS is held off), which blocks Record
  while it lasts, and a manual move does not rewrite it. It is not re-sent by itself when
  the DCS becomes usable (that would move the stage on a live-3D toggle): the operator
  selects the animal again. An animal position in motor coordinates is used as it is; it was reset
  to 0 before. Calibrate Coordinate System needs a loaded DCS file, so a rig with none
  gets one by restoring or copying it.
- **Reload.** In the acquisition app a reloaded DCS file is held off its consumers until
  `refresh_dcs_state` decides it is usable (`hold_dcs_on_reload`), so a stale file never
  reaches the hardware, even briefly. The library settings' stage scale is assigned once,
  under the same lock.
- **Unusable file.** A DCS file that exists but cannot be used (a `stage_scale` out of
  bounds or null, a bad value, YAML that does not parse or is not a mapping, a file that
  cannot be read, or one that loads but is not fully valid: an old version or a value that
  is not finite) no longer fails the configuration load, and is not taken as no DCS. It is held off like a stale DCS,
  with the file and the error as the reason (notice, Record blocker while live 3D is on,
  refused DCS moves, refused ordered-protocol trials in both live-3D states, also between
  the reload and its refresh), and animal DCS
  positions are kept. Calibrate Coordinate System needs a loaded DCS, so the operator fixes
  the file or restores its backup and reloads the configuration.
- **Pellet-delivery tool** (Ben, 2026-12-01: gate it like the app). It loads the DCS file
  on its own, so it takes the same decision: `dcs_state.library_dcs_gate` reads the active
  calibration and `settings.yaml` from reachAQ's library (the configuration location in
  reachAQ's preferences), without importing or activating anything, and applies
  `dcs_usability`, the function `refresh_dcs_state` uses (calibration id and fit lineage,
  frame, stage scale, unusable or not fully valid file). It checks at start, at every
  connect and before every move given in DCS, so a calibration made or DCS redone while it
  stays connected is taken at the next move. A DCS the app would not use converts nothing: its DCS readouts are NaN, and a
  move given in DCS is refused with the app's reason (also when there is no DCS file or no
  readable active calibration). Motor moves are unaffected. Live 3D is the acquisition
  app's own hold and does not apply to the tool, which has no 3D.

## Not changed

- `_MM_PER_TURN`, the CAN conversions, the travel limits and the move_config sequences.
  Correcting the constant itself would turn every limit and tuned arm position into a
  1.5 % different physical place, and would change what the commanded waypoints of
  existing calibrations mean.
- The calibration fit and its motor_scale_dev report line.

## Verification

- Unit tests: the DCS round trips with k ≠ 1; `inference_to_diamond` is independent of k;
  a DCS file round trip with and without the key; the shift delta and its travel check
  use 1/k; drift is zero for a stage that moves s·Δ true mm; DCS measurement records
  `stage_axis_scale` or `motor_scale`; the store writes and reads `stage_axis_scale`.
- Rig, on Ben's go: redo DCS on 758099ae, command 30 mm DCS moves per axis, and measure
  the true displacement with the cameras (ChArUco or triangle) or calipers. The expected
  residual falls from about 1.5 % (0.44 mm) to the noise (about 0.1 mm slack RMS).
