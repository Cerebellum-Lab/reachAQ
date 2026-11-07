# Session-validator acceptance coverage

This map connects the stable `reachaq-validate-session` rule IDs to the tracked
acceptance checklist. The rule ID is the durable automation identifier; checklist
wording may be clarified without changing report consumers. A Pass proves only
the persisted-data claim in the **Automated evidence** column. It never certifies
the manual or physical remainder.

| Stable rule ID | Acceptance topics covered | Automated evidence | Classification / remaining observation |
|---|---|---|---|
| `session.layout` | stopped-session retention; required session artifacts | published session root, manifest, and authoritative metadata exist | Fully automated for retained sessions; Abort deletion is UI/lifecycle testing |
| `session.schema` | first-release schema; rejection of disposable pre-release sessions | manifest and metadata schema versions are supported | Fully automated |
| `session.generation` | one atomic metadata generation | metadata, manifest, alignment, source manifest, and trial summary share an identity | Fully automated |
| `session.manifest` | artifact existence, containment, size, and hashes | declared paths remain inside the session; files, sizes, uniqueness, and Full-profile hashes agree; every enabled source's file and every stream file the recorder lists (device, events, trials, trial summary, laser, pressure, session log, alignment, camera alignment, frame timing, tracking, NI, latency) is listed when on disk; raw latency streams (`streams/latency/*.h5`) are deliberately not required, since one is left out of the list when it could not be read; camera, pose, and stim-evidence files are not listed by the recorder, so `camera.frames` checks the video and `stim.evidence` the evidence by content, and pose gets only the `sources.contract` checks of status, existence, and stored sample count | Fully automated; power-loss injection remains manual |
| `metadata.mirror` | JSON/YAML equivalence and finite boundaries | authoritative JSON/YAML content agrees and canonical boundary values are finite | Fully automated |
| `session.provenance` | simulated data is never mistaken for a recording | session metadata has no `simulation` block (Pass, "recorded on hardware backends"); a block with `enabled` true gives a Warning that no hardware was recorded | Fully automated |
| `sources.contract` | all enabled sources recorded independently of plot visibility; completeness | enabled required sources have artifacts, terminal status, and appropriate coverage; disabled/optional sources are classified separately | Partially automated: plot visibility and intentional enable/disable actions are UI checks |
| `camera.frames` | MP4 closure and recorded counts | Fast checks stored writer/timestamp/decoded summaries; Full decodes every MP4 and reconciles counts | Fully automated after Stop; deliberate writer-timeout behavior is fault injection |
| `camera.ledger` | actual frame identity and event/video indexing | frame IDs are unique/monotonic, missing frames are explicit, and video index mapping is coherent | Fully automated for persisted evidence; physical exposure synchronization requires a shared-pulse test |
| `nidaq.continuity` | NI sample continuity, duration, coverage, gaps, overruns | datasets, channel order, sample indices, reconstructed time, counts, and source health agree | Fully automated for persisted samples; card/wiring qualification is hardware-required |
| `nidaq.timing_graph` | selected NI topology and synchronization claim | task graph, exact preflight result, strategy, routes, device count, and timing quality are internally consistent | Partially automated: DAQmx resource behavior and shared-pulse skew require the configured rig |
| `alignment.frames` | the camera/NI anchor every event's frame ID depends on | `cameraNidaqAlignment` in `alignment.json` (schemaVersion 4, or 3 as before) passes only at `hardware_edge` with no `anchorsAgree: false`, by `camera_latch`, `host_arrival` or `first_frame_stamp` (`expected_lag` in schema 3) through a valid NI-to-host fit, and says the implied and exposure-to-arrival lags; it warns, quoting the recorder's reason, on an epoch fallback, an invalid fit, an unrecognised method, a degraded anchor (one measured match alone, or the camera-clock and arrival anchors disagreeing), an unmatched or host-estimated anchor, tone times that fell back to the epoch, and an `alignment.json` older than schema 3; a perf-only fit and an unknown exposure are recorded in `observed` without a warning, which also carries `arrivalStatus`, `arrivalReason`, `arrivalMedianLagSeconds` and `arrivalSampleIndex`; it never fails, because the recording is intact and only frame IDs can be one frame off; it runs in the automatic quick check | Fully automated for the persisted anchor; whether the anchor is physically right needs the shared-pulse or latch evidence of a rig recording |
| `events.alignment` | canonical slicing and general event timing | event timestamps/offsets fall inside the saved boundary and preserve method/confidence | Fully automated |
| `events.frames` | all-event association with acquired/recorded frames | wall time, recording offset, actual frame ID, video index, relation, method, and confidence reconcile with the ledger | Fully automated for persisted associations |
| `events.tones` | Tone 1/2 CAN, NI TTL, artifacts, and frame alignment | decoded commands/status, valid NI confirmations, in-boundary unmatched edges, artifact classification, and recorded-frame references agree | Partially automated: audible tone and electrical polarity/voltage are physical checks |
| `events.laser` | laser operation/event persistence | rows have typed events and recorded-frame associations; the result counts the manual Run Pulse events (`manual-` operation ids) by outcome, which `trials.protocol` never takes as a trial's laser evidence | Partially automated: AO/command-copy/diode onset and safe output require wired hardware tests |
| `stim.evidence` | 900 Hz evidence completeness and one-shot detection | evidence schema, contiguous acquired IDs, gaps, ownership, arming, bounded clips, and manifest counts agree | Partially automated: sustained effective rate, ROI suitability, and shared-pulse uncertainty are physical/endurance checks |
| `events.board_time` | board timestamp/clock model/sequence evidence | raw host and board time remain distinct; boot, sequence, monotonicity, fit, uncertainty, transport delay, and selected confidence are coherent | Partially automated: firmware flash/version and NI comparison require the board |
| `io_module.streams` | IO module digital and analog stream integrity | analog datasets agree in length; board time advances in whole 2000 us blocks within a boot; a stream that ends early has a recorded stop; gaps, stops and sampled digital reads that restate a lost edge are reported; the files are listed and hashed by `session.manifest` and the sources are non-empty in `sources.contract` | Partially automated: that a recorded input or voltage is what is wired to the module needs the module and its wiring |
| `trials.lifecycle` | attempts, retry identity, terminal outcome, and four counts | identities, labels, SEND/ack/final order, terminal outcomes, and recomputed summaries agree | Fully automated for recorded attempts; inducing each failure mode is manual/fault injection |
| `trials.protocol` | immutable row, compiled actions, automatic shift, and laser lifecycle | protocol/row/attempt identity, action ordering, absolute targets, policy/recommendation snapshots, and laser terminal evidence agree | Partially automated: actual motor/cover/tone/laser behavior must be observed or independently wired |

## Checklist areas that intentionally remain manual

The validator deliberately does not claim coverage for application-window/menu
behavior, control enablement, desktop launching, subject/notes editing, operator
workflow, visible plots, camera discovery/recovery, CAN ownership/reconnect,
privileged reset behavior, SoftMouse publication, protocol-editor usability, or
automatic Stop interaction. Those are UI, lifecycle, service, or fault-injection
tests.

The following require retained physical evidence and cannot be promoted to a
software-only Pass: camera exposure synchronization; NI topology skew; PFI/RTSI/
PXI wiring and voltage compatibility; audible tones; pellet movement, cover,
presence, and misplacement; 900 Hz sustained stim-camera throughput; STIM3 and
Direct-NI end-to-end latency; laser AO/command-copy/diode response and safe-state
cleanup; firmware flash/rollback; and multi-hour endurance.

The tracked checklist remains the release gate. Validator reports automate its
persisted-data portions and attach stable evidence IDs; they do not replace the
unchecked operator and hardware items.
