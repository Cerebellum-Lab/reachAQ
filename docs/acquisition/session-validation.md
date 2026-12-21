# Session validation

`reachaq-validate-session` is a read-only audit of a successfully stopped,
published first-release session. It never connects hardware, repairs files,
changes canonical metadata, or validates aborted/deleted pre-release sessions.

```bash
reachaq-validate-session /path/to/sessionNNN --fast
reachaq-validate-session /path/to/sessionNNN --full --json
reachaq-validate-session /path/to/sessionNNN --rule events.tones
```

Profiles:

- `--quick`: publication identity, critical parsing, required enabled sources,
  stored counts, manifest values, and the camera/NI frame anchor; automatically
  queued after successful Stop and atomically written to `validation/quick.json`.
  If a manual validation is still running then, the automatic quick waits and
  starts when that one ends or is cancelled (only the newest waits).
- `--fast` (CLI default): schemas, merged frame ledger, summarized NI coverage,
  event/frame associations, board time, tone/laser/stim evidence, and trial/
  protocol lifecycle without decoding every frame or scanning every NI sample.
- `--full`: additionally rehashes every declared artifact, decodes every MP4,
  and scans all NI/stim sample indices and timelines.

The UI offers Fast and Full validation of the last retained stopped session.
Workers run outside Qt, expose progress/cancel, use reduced priority during
preview, and are disabled during recording/finalization/analysis. Cancel affects
only validation. Derived reports live under `validation/` and are excluded from
the canonical manifest to avoid circular hashes.

Exit codes are 0 for no failures, 1 for validation failure (or warning with
`--strict-warnings`), and 2 for a tool error that prevented a trustworthy rule.
Each result is Pass, Warning, Fail, Not applicable, or Tool error.

Current stable rule IDs:

| Area | Rules |
|---|---|
| Publication | `session.layout`, `session.schema`, `session.generation`, `session.manifest`, `metadata.mirror`, `session.provenance` |
| Sources/media | `sources.contract`, `camera.frames`, `camera.ledger` |
| NI | `nidaq.continuity`, `nidaq.timing_graph`, `alignment.frames` |
| Events | `events.alignment`, `events.frames`, `events.tones`, `events.laser`, `events.board_time`, `stim.evidence` |
| IO module | `io_module.streams` |
| Trials | `trials.lifecycle`, `trials.protocol` |

`session.provenance` warns "simulated session: no hardware was recorded" when the
session metadata carries a `simulation` block with `enabled` true, and passes
("recorded on hardware backends") when it has none. Only a simulation run
(`REACHAQ_SIMULATION=1`) writes the block, so a warning here means the data is not
from hardware.

`camera.ledger` reads each camera's `frame_present_` column by the name the merge
writes it under: lowercased, with other characters as `_` (`frame_present_stimcam`
for `stimCam`). Validator versions before 2026-11-18 looked the name up as
given and failed every session that recorded a mixed-case camera.

Each camera's present count is checked against `presentFrames` in
`streams/camera_alignment.json`, the frames the camera delivered. A dropped frame
is written to the video as a blank, so `sampleCount` counts it but the ledger
marks it absent; the rule warns with the number of blanks instead of failing.
Sessions without `presentFrames` are checked against `sampleCount`. Validator
versions before 2026-11-19 failed every session with a real dropped frame.

`sources.contract` checks each file a source lists. Pose is recorded as one
`raw2D_live.h5` per camera, and each missing one is named. Validator versions
before 2026-09-24 reported `pose: artifact missing` for every session that
recorded pose, even with the files present; validate such a session again.
Sessions recorded before 2026-09-24 can also fail `events.alignment` and
`events.frames` with `nonmonotonic performance timestamp`, because their
`device.csv` rows were not written in time order. That is a fault in the
recording, not in the validator.

`io_module.streams` reads `io_digital.csv` and `io_analog.h5` and is not applicable
to a session that has neither. It fails an analog file whose board time does not
advance in whole 2000 us blocks within a boot, and a stream that ended more than
a second before the session with no stop recorded, and a read of `io_digital.csv`
on the clock chain whose NI seconds are not finite or whose event time is not
`niToHost` of them; it warns on a recorded stop, a gap of whole blocks and a
restated digital input edge (a TTL output changing is not one). See the IO module sections of
[session-recording-and-synchronization.md](session-recording-and-synchronization.md).

`alignment.frames` warns on every session that saved NI samples before the
drift-corrected frame alignment (`alignment.json` schemaVersion below 3, written
by builds older than the 2026-10-08 frame-alignment change), because its frame
IDs can be one frame off. It never fails a session.

The rule-to-checklist proof boundary is maintained in
[session-validation-coverage.md](session-validation-coverage.md). In particular,
a validator Pass does not promote a physical wiring, stimulus, UI, recovery, or
endurance checklist item to complete.

Automated validation cannot prove cable polarity/voltage, physical laser onset,
motor/cover behavior, UI usability, sustained 900 Hz throughput, or topology
qualification. Those remain explicit items in the tracked acceptance TODO.
