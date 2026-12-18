# Session recording, synchronization, and hardware isolation

This document defines the reachAQ recording contract implemented by the
acquisition application. It is the operator and developer reference for manual
session control, recording readiness, persisted streams, timing metadata,
NI-DAQ synchronization, and degraded hardware operation.

## Implemented change inventory

- Replaced load-cell and automatic recording triggers with explicit Record,
  Stop, and Abort controls.
- Replaced Behavior System-state and day/total count UI with four compact
  session counts.
- Moved Hardware Refresh to the Hardware Status title bar and made it retry only
  failed domains while acquisition is running.
- Separated camera, reach synchronization, inference, CAN/pellet, NI-DAQ, laser,
  session-log, and intertrial-analysis lifecycle state and failure propagation.
- Preserved independent camera preview while requiring all enabled reach cameras
  to form a valid synchronization topology before Record.
- Made every enabled persistence source part of the recording-readiness and
  writer-finalization contract, independent of plot visibility.
- Replaced block-arrival NI timestamps with a continuous sample-index timeline
  and added camera-edge and tone-confirmation correlation.
- Added portable NI device identity, capability and terminal discovery,
  validated timing-master selection, multi-device route planning, and
  slave-before-master startup.
- Added continuous decoded device/CAN event capture and exact event-buffer
  overrun reporting.
- Added session-scoped NI-DAQ, device, laser, and log files plus a finalized
  source manifest.
- Unified camera, stream, JSON, YAML, and API metadata around one canonical
  session boundary and rejected incomplete finalization.
- Added scoped watchdog/runtime-loss handling and stale-worker-generation
  rejection so old callbacks cannot revive failed or aborted state.
- Preserved live inference computation and frame-queue behavior while making
  its startup and failure state explicit.
- Added explicit acquisition, recording-session, pellet-cycle, pellet
  automation, presence, shift-recommendation, and coordinate-validation
  controllers while retaining the proven camera writer, inference, pellet
  state-machine, calibration, and transform implementations.

## Acquisition and recording are separate

Selecting System Mode **Running** starts enabled camera acquisition and preview,
the configured live-inference pipeline, CAN/pellet communication, the NI-DAQ
input stream, laser control, and session-output validation. It does not create a
session directory or write session video frames.

The Behavior panel owns the session controls:

| Control | Available state | Result |
|---|---|---|
| **Record** | System Mode is Running, recording state is Ready, and every required source is Ready | Creates a session and begins the existing camera/video-writing path |
| **Stop** | Recording | Selects the final synchronized camera boundary, closes all writers, retains the session, and drains already-closed pellet-trial analyses |
| **Abort** | Arming, Recording, Stopping, or Analyzing | Cancels the intertrial-analysis generation, waits for writers to close, deletes the entire session directory, and resets session counts |

Only Abort deletes a session. Closing the window while a session is arming or
recording asks first: **Stop, save and close** stops the recording normally and
waits for it to be saved, **Abort (delete session) and close** aborts it, and
**Cancel** keeps the window open. While a stopped session is still being saved,
closing asks whether to close once saving finishes. Stopping acquisition, from
closing or from the headless shutdown, waits up to 120 s for the session to be
saved; past that it closes with an error and leaves the session's files on disk,
unfinalized, NI-DAQ spool included. The local API's `STOP_ACQUISITION` is refused
while a session runs.

The recording state progresses through `Ready`, `Arming`, `Recording`,
`Stopping`, and `Analyzing`. Record stays disabled until all already-closed
pellet windows and stopped-session finalization finish. Intertrial analysis uses
the existing live inference outputs while Recording; it does not switch the
shared pipeline to offline video inference. Abort invalidates the session
generation, so queued/running results cannot publish after deletion.

The four Behavior counters are session-scoped: Presented, Reaches, Success, and
Consumed. They reset when Record is pressed, remain visible after Stop and
analysis, and return to zero after Abort. The previous System state controls and
day/total pellet counters are not part of the UI or current persistence model.
Animal v4, v5, and v6 JSON is accepted only for one-way migration to v7. Each
migration archives the original bytes. V4 migration preserves identity, pellet
coordinates, limits, and selected protocol, resets non-convertible
recording-based protocol progress, and removes day/lifetime count fields.

Subject and protocol selection are locked from Arming through analysis, while
Notes remains editable. Stop writes the current Notes value; later edits update
the stopped session's JSON/YAML metadata atomically until the next Record clears
the field. The ordered Trial Protocol authoring, row locking, execution, and
evidence contracts are defined in
[Recording sessions, pellet trials, protocols, and schema migration](session-trials-protocols.md).

The load-cell acquisition, tare, configuration, UI, and automatic recording
triggers have been removed. System configuration v59 rejects obsolete schemas
and fields rather than creating a compatibility runtime. Alarm, emergency,
tunnel, head-fix, magnet, and webcam/top-camera behavior is removed. Pellet
presence, pellet misplacement, watchdog liveness, structured errors, and safe
hardware shutdown remain.

## Required sources and failure domains

Each runtime domain has an independent state, generation, initialization,
cleanup, and retry path. A failure does not stop unrelated healthy hardware.

| Domain | Required for Record when | Important dependency |
|---|---|---|
| Camera | Preview is enabled and the camera is record-enabled, or it participates in a multi-camera reach synchronization topology | Enabled reach secondaries depend on the reach primary trigger |
| Reach synchronization | A record-enabled reach camera exists, or multiple reach cameras are enabled | All enabled reach cameras must form one valid primary-to-secondary topology |
| Live inference and pose | Live inference is configured | Requires ready synchronized reach cameras |
| CAN/pellet device | The configured hardware requires the connection | Independent of cameras and NI-DAQ |
| CAN IO module | An IO module is enabled in the hardware configuration | SocketCAN only; enabled on another transport it is Failed with that reason |
| NI-DAQ stream | NI-DAQ hardware and the input stream are enabled | Its timing plan must be valid for aligned recording |
| Laser | The laser backend is enabled | Feedback inputs may share the NI-DAQ acquisition task |
| Session logs | Always | The session output location must be writable |

With one enabled reach camera, reachAQ temporarily uses a standalone/free-run
role for preview. With multiple enabled reach cameras, exactly one effective
primary drives the trigger-dependent secondaries. A secondary failure leaves a
healthy primary previewing, but blocks reach synchronization, inference, and
Record. A primary failure marks its dependent secondaries Blocked while
unrelated cameras and hardware continue.

The refresh icon is at the far right of the **Hardware Status** title bar. While
idle it performs discovery and refreshes bindings. While System Mode is Running
and the session state is Ready, it retries failed domains without restarting
healthy domains, with one exception: the synchronized reach cameras and live
inference restart together when any of them has failed, so their previews stop
for several seconds. A camera's frame IDs start again at 0 when it restarts, and
poses, videos and timing pair the cameras by frame ID; live inference needs a
new queue, which a camera takes only when it starts. The independent stimCam is
not part of this. If live inference cannot start (no GPU, no usable model), the
cameras are not interrupted for it. The refresh is disabled during recording, stopping, abort cleanup, and
analysis. Stale callbacks from an older worker generation cannot overwrite the
state of a newer retry.

Hardware Status lists every configured camera by its id (nickname beside it),
with its serial, sync role (primary or secondary), capture preset and stim mode;
the pellet board's CAN link, readiness (connecting / homing until the connect
HOME is acknowledged), capabilities, boot chain (when the board reports one), ESTOP, positions, travel limits and stage scale; the active 3D calibration
(id, date, its cameras, the cameras that are 2D only and why, and whether the DCS
is stale); and the GPU and pose model. Nothing in the panel polls a device:
values follow the models' own events, positions are redrawn at most four times
a second, and the GPU and device discovery change only on a refresh, because
every `nvidia-smi` call stalls inference.

**Connection History**, the panel's last section, is a timestamped log of every
connect, disconnect, fault and recovery: camera, NI-DAQ, laser, RFID and live
inference states, the CAN link, the pellet board (firmware, ready, stale status frames,
ESTOP, driver and stepper faults), devices a refresh found missing or back, and
calibration and DCS changes. The app keeps the last 500 events; each session's
metadata records the events from Record onward as `hardware.events` (`wallTime`,
`perfTime`, `source`, `kind`, `detail`; `kind` is `connect`, `disconnect`,
`fault`, `recover` or `info`). See `docs/design/hardware-section.md`.

If a required source is unavailable, Record is disabled and its tooltip lists
the exact blockers. Subsystem-specific policy applies if a source is lost
during Recording. NI or secondary-camera loss preserves the remaining streams
and marks the session incomplete. Primary-camera/writer loss requests normal
Stop and preserves partial data. CAN loss fails the in-flight operation, pauses
new pellet cycles, and attempts bounded recovery while other writers continue.
No source-loss path automatically deletes a retained session.

CAN teardown follows the same isolation rule. Ordinary Stop, Close, or
application exit closes only the process-owned device worker and socket; a
generic fatal callback from another domain cannot reset the shared kernel
interface. A confirmed CAN reader/acknowledgement failure marks CAN Failed,
marks an active session's CAN stream incomplete, and runs a bounded recovery
sequence without stopping camera, NI-DAQ, laser, or log acquisition. Recovery
closes the failed socket, reopens the transport,
rediscovers the pellet board, requests firmware, reloads motor/move
configuration, and restarts status streaming before publishing Ready. An
in-flight motor operation is finalized as unknown and is never replayed across
the reconnect boundary. Recovery stops when the board refuses its home (the
log says `CAN recovery stopped`) or when every attempt fails (`CAN recovery
exhausted`). It then closes the transport it opened and leaves CAN Failed.
Refresh Hardware, which retries failed hardware while System Mode runs, then
makes a full connection, home included.

Explicit System Mode stop still attempts to stop every domain even when one cleanup
operation fails.

**System Mode Stop does not stop the pellet stage.** The pellet board stays
connected in Idle, so a move, home or pellet sequence still running when you
press Stop finishes under its acknowledgement deadline. To halt the stage, press
**STOP** (see below), then Home before continuing. Hardware Control commands are
available in Idle once the board has finished connecting and homing. If you edit
`motor_config.yaml` or `move_config.yaml` in Idle, the next System Mode start
writes them to the board and **homes the stage** before anything else moves.

## STOP

There are two STOP buttons, and they do the same thing: the red button in the
small **reachAQ STOP** window, and STOP in Hardware Control.

- **One press makes the stage and the laser safe.**
  - Every pellet axis stops at once (ESTOP).
  - The laser is put out the way System Mode's Stop puts it out. The shutters
    close, any Run Pulse, stim test, protocol stimulus or calibration ramp is
    cancelled, and the analog output goes to 0 V. It goes through the laser
    process and takes up to a few seconds.
- **Afterwards.**
  - Home the stage before continuing (Hardware Control ▸ Home).
  - LASER reads Failed, *laser closed by STOP; Refresh Hardware reopens it*.
    Refresh Hardware, or the next Run, reopens the laser.
  - A recording in progress is told the laser is gone, as for any other loss
    of the laser.
- **The STOP window is always there.**
  - It stays on top of every reachAQ window, the expanded Laser and Protocol
    panel included.
  - It takes clicks while a dialog is open, even when one dialog opens another.
    The STOP in Hardware Control cannot be pressed while a dialog is open.
  - It has no close button, and Alt+F4 does nothing. It closes with reachAQ.
  - It first opens in the bottom-right corner of the main window's screen. Drag
    it by its title bar; it reopens where you left it. The position is saved
    once you move it, as `ui/stop_window_position` in the preferences.
  - It never takes the keyboard focus, so Space or Enter typed elsewhere cannot
    press it.
- **Hardware Control stays on screen.**
  - With a training plan selected, Hardware Control and Hardware Status sit
    beside the plan's panels.
  - The expanded Laser and Protocol panel ends above the hardware row.
- **When the manual commands are disabled.** Home, Set, Load, Send, Retract,
  Release and Cover are disabled during 3D calibration or DCS, and while a
  session arms, stops or aborts. Each of these moves the stage or runs the
  pellet sequence itself, and hovering a button says which one is running.
  - During a recording the commands stay enabled: Send runs the protocol's
    trial.
  - After a click, the commands stay disabled until the command shows as in
    progress, or for 1 s if it was refused. A double-click sends once.
- **`reachaq-ctl stage stop` stops the stage only.** It does not touch the
  laser.

## Canonical session boundary

Record reuses the existing camera acquisition and video-writing implementation.
The trigger changed; frame acquisition, synchronized-frame selection, the
depth-one live-inference queue, inference computation, and video encoding did
not.

The first frame actually recorded by the effective primary reach camera defines
one immutable `SessionBoundary`:

- primary camera and frame ID;
- `time.perf_counter()` start time;
- wall-clock start time;
- camera-provided time;
- final primary-camera performance and wall times after Stop;
- matched NI-DAQ sample index when a `cam_frames` input is available.

Synchronized reach cameras retain the shared camera frame-index behavior. Pose
data follows recorded frame-index categories. An unsynchronized record-enabled
camera uses its first written frame at or after the canonical start and reports
its boundary offset; it cannot claim the same physical exposure edge without a
hardware trigger.

Non-camera sources run continuously into timestamped rolling buffers. Once the
primary camera commits the boundary, each writer keeps its first datum at or
after the start and its last datum at or before the stop boundary. This avoids
losing early auxiliary samples while the application waits for the camera's
first recorded-frame notification.

The same finite boundary is required in:

- `streams/alignment.json`;
- final JSON and YAML `boundary`;
- stream slicing and camera-timing merge;
- the API/session metadata path.

Small critical outputs use a session-local `.staging/<generation>/` area,
file/directory `fsync` where supported, and atomic replacement. JSON and YAML
are serialized from the same in-memory object, and metadata, alignment, trial
files, and the manifest share one generation ID. The authoritative metadata
reference is published last. Large video and pose stores are not duplicated in
staging. A missing alignment file, non-finite boundary,
boundary mismatch, primary timing mismatch, missing enabled source, writer
failure, acquisition gap, or buffer overrun prevents the session from being
reported as fully saved.

The recorder retains both its immutable finalization snapshot and the associated
project identity until publication succeeds. A later Record attempt first retries
that exact generation and republishes its authoritative metadata; it cannot start a
new session while the previous one remains incomplete. Successful generations remove
only now-empty staging directories. Failed staged files are never recursively cleaned
and remain available for diagnosis and retry. Closing the application while a
finalization is still retained, or before a session was saved within the bound,
keeps its NI-DAQ spool, `.staging/<generation>/streams/nidaq_capture.h5`, and logs
its path.

The HDF5 files the application's own process writes (the NI-DAQ spool, `nidaq.h5`,
`events.h5` and `latency.h5`) are marked close-on-exec as they are opened. HDF5 opens
files without it, and NI-DAQmx's CEIP client starts ni-wine helpers from the process
that uses it, at its first task create and its first task close. Those helpers live
about 4 s and inherited every such descriptor. In v3.0.1 they held the open spool's
HDF5 lock while Stop read it, so the session got no `nidaq.h5` or `alignment.json`.

### Camera frame and closed-video validation

Camera timing rows are keyed by the vendor's actual integer frame ID, not row
position. Finalization checks uniqueness and strict monotonicity, merges enabled
synchronized cameras onto the primary frame-ID timeline, and explicitly records
missing, duplicate, out-of-order, early, and late IDs. These synchronization
diagnostics never delete a stopped session.

After all enabled writers acknowledge closure, ReachAQ validates camera videos in
parallel. Each `ffprobe` count has a 30-second deadline; a timeout becomes a retained
source failure rather than entering an unbounded decoder fallback. ReachAQ compares
the decoded frame count with both the writer-reported count and timestamp rows. A
count mismatch is a source failure naming all three counts: frame N of the video
no longer matches timestamp row N, so the camera and the session are incomplete
and the operator gets the **Camera recording incomplete** alert. The first writer
exception and total writer-error count are preserved; writer errors with matching
counts stay a warning. An unreadable or zero-frame video also marks the source
and session incomplete. Every file and diagnostic is retained.

Stop also starts a 30-second writer-acknowledgement watchdog. Expiry reports a
persistent lifecycle/data diagnostic but does not delete files, disconnect hardware,
or issue movement. The session remains in Stopping and can still complete when a late
acknowledgement arrives. Abort remains available; deletion waits until the recorder
and camera writers have actually closed.

## Persisted session files

Every session-owned file is below the `sessionNNN` directory. Exact
camera, pose, and metadata names continue to follow the existing project naming
conventions.

```text
sessionNNN/
├── <camera videos and camera timing files>
├── <live/offline pose and analysis files>
├── <session metadata>.json
├── <session metadata>.yaml
├── streams/
│   ├── nidaq.h5
│   ├── device.csv
│   ├── io_digital.csv
│   ├── io_analog.h5
│   ├── events.csv
│   ├── laser.csv
│   ├── tracking/
│   │   └── trial_<id>_attempt_<id>.json
│   ├── trials.jsonl
│   ├── trial_summary.json
│   └── alignment.json
└── logs/
    └── session.log
```

Files for disabled sources are not required. A camera with `isEnabled: true`
and `isRecordEnabled: false` previews but does not create session video.

### `nidaq.h5`

The HDF5 file contains all configured acquisition channels, sample indices,
sample-index-derived performance timestamps, wall-time anchoring, channel
definitions, and timing-plan metadata. Display selection never removes a
channel from acquisition or persistence. At 10 kHz, the nominal timestamp
resolution is 0.1 ms.

The primary datasets are `sample_index`, `perf_time`, `offset_seconds`,
`wall_time`, `epoch`, `values`, `block_observation_perf_time`,
`block_observation_wall_time`, `block_observation_raw_time` and
`block_newest_read_start_index`. `values` is
channel-by-sample and follows the `channel_names` attribute. File attributes
include the recording boundaries, sample rate, epoch, gap/overrun counts,
source clock, and serialized timing plan. `perf_time` is derived from the
sample-index epoch and carries the epoch's offset and the NI clock's drift.
The block-observation times are the stamps taken before each NI read:
`block_observation_perf_time` on `time.perf_counter` and
`block_observation_raw_time` on `CLOCK_MONOTONIC_RAW` (NaN where the host has
no such clock, or the file predates it). The recorder copies the NI sample ring
every 10 ms, and each copy carries the stamps of its newest read;
`block_newest_read_start_index` is that read's first sample index (-1 where
unknown, or the file predates it). A copy holds two reads or more whenever the
reads are under half the copy interval (display refresh of 200 Hz or more), and
the stamps then bound the sample before the newest read, not the previous copy's
last one: the fit pairs them so, and without the column it maps NI times a whole
read late (4.4-5.2 ms on christielab10 at 200-240 Hz, against 0.19-0.20 ms with
it). The NI-to-host fit (NI sample time to host `perf_counter`) is built from
these columns, not from `perf_time`; it is what `alignment.json` stores as
`cameraNidaqAlignment.niToHost`, and the host times that file derives from NI
samples go through it.

The NI-DAQ epoch is anchored once. Later block delivery time does not reconstruct
each block independently, so host scheduling jitter cannot create backward
timestamp corrections. Sample indices must be continuous and timestamps must be
strictly increasing. Gaps and overruns are recorded explicitly.

Session NI data is appended incrementally to HDF5 through a bounded writer; the
live polling path reuses a preallocated scratch buffer rather than retaining an
unbounded list of chunks. Diagnostics preserve the first/last collection
exception, exception count, gaps, overruns, epochs, sample/time range, and
expected session boundary. Recovered gaps and isolated copy errors are warnings.
Zero samples, worker/persistence failure, or an effectively absent stream is
critical when NI is enabled. Start/end coverage shortfall up to five seconds is
a warning; more than five seconds marks the NI source incomplete while
preserving partial samples.

### `device.csv`

This is a general decoded device/CAN ledger, not a pressure-only measurement
file. It contains timestamped inbound messages, outbound commands, command
acknowledgements, decoded target/kind/payload data, context identifiers, device
timestamps, and device indices. Events buffer continuously before Record and
are sliced at the canonical boundary. Raw byte-for-byte CAN frame capture is not
part of this format.

Rows are in `perf_time` order. For an inbound row `perf_time` is the event time:
the host receive time, or, for a board-timed row with a usable clock model, the
board's time aligned to the host clock; `host_receive_perf_time` always keeps
the receive time. Rows at the same time keep their arrival order. Sessions
recorded before 2026-09-24 can have
rows out of order, and fail `events.alignment` and `events.frames` with
`nonmonotonic performance timestamp`.

`event_perf_time` is the row's best event time, and `event_timestamp_method` with
`event_timing_confidence` says which it is: `board_clock_chain` with `nidaq_chain`
where the clock chain covers the row, `board_clock_affine` with `board_timestamp`
for a board-aligned row, else `host_receive_perf_time` with `host_timestamp` (see
Event-time tiers, under Board clock chain). Only a session with IO modules uses the
chain's tier or has the `board_ni_seconds` column, which comes last: the row's NI
time on the chain, blank otherwise. `perf_time` stays as it was
captured, so the file's order does not depend on the chain, and a moved
`event_perf_time` can be out of order by the difference between the tiers.

Every row also records the first actual written primary-camera frame beginning
at or after the event, its zero-based video index, frame-start performance/wall/
relative times, event-to-frame delay, relation, alignment method, and confidence.
Device/CAN association uses `event_perf_time` and carries its confidence. A row
labeled `host_timestamp` or `board_timestamp` is not hardware timing unless a
separately wired NI confirmation exists; one labeled `nidaq_chain` is on the NI
timeline, through the clock chain. That label stays in `event_timing_confidence`,
but the association's `alignment_confidence` on such a row is the frame side's, as
for tone confirmations: `writer_timestamp` while the frames it is looked up in are
the writer's ledger, and the camera alignment's confidence (`hardware_edge`) when
that timeline is NI-verified. An event on the NI timeline placed in a timeline
that is not is only as sure of its frame as that timeline.

Pellet-board tone events are stored here. Electrical tone confirmations wired to
NI-DAQ are separate signals in `nidaq.h5`; `alignment.json` correlates the two.
An embedded tone step inside a compound pellet sequence is also written as an
outbound `PLAY_TONE` row with the parent operation context. The pellet board's
immediate `TONE_STATUS` report is retained separately from the older, periodic
`STIMULUS_INPUTS` GPIO report. Their raw receipt times are preserved; post-hoc
alignment never overwrites transport timing.

### `io_digital.csv`

Written by a session with IO modules only: one whose hardware model has an IO
channel map, which needs a SocketCAN connection with the IO module enabled. A
pellet-only session has no such file. It holds the modules' `GPIO_READ`
messages: the periodic read every 100 ms and one read for each digital input
change, up to the board's cap of 2,000 a second. At that cap they would fill the
200,000-row device ring in under two minutes, so they have a numeric ring of
their own, 3,000,000 rows, and are not rows of `device.csv`. Commands, results, pulse status and
`IO_ANALOG_STOPPED` stay in `device.csv`. An IO session always has the file; with
nothing read it is the header alone, so an empty stream is told from a missing
one. Rows are in `perf_time` order and are cut to the canonical boundary.

`state` is the module's pins as a bitmask: bit n is GPIO index n.
`board_timestamp_kind` is `observed` for the read an input change caused and
`sampled` for the periodic one; `coalesced` is 1 where the board merged several
changes into that read under its rate cap. `changed` is the read's `state` xor
the previous read of the same module in the same boot, worked out over every
read the recorder kept before the boundary cut, so the first read inside the
session is compared with the last one before it. It is blank for the first read
of a boot, or a read with no boot id. `board_boot_id`, `board_sequence` and
`board_time_us` are the board's envelope; `board_aligned_perf_time` is the
board's time on the host clock when the board's clock timed the read, and
`event_perf_time` with `event_timestamp_method` (`board_clock_chain`, else
`board_clock_affine`, else `host_receive_perf_time`) says which time is the read's
best. `board_ni_seconds` is the read's NI time on the clock chain, and is blank
where the chain does not cover it. `perf_time` stays as it was captured. The frame
columns are those of `device.csv`, go by `event_perf_time`, and are filled for
`observed` reads only, since a periodic read restates a level and is not an event.

If the ring rolls, the newest reads are kept and the loss is reported under
`retentionLimited` (`io_digital`), not as an incomplete session. A module reads its pins
every 100 ms, so a span of more than 1 s with no read from a module, from the start,
between reads or to the end, is data lost: it joins the source's `failure` as
`board 8 sent no digital reads from +2.000 s to +4.500 s`, and the session is
incomplete. A module with no read at all is `sources.contract`'s. The source is
`io_module.digital` (kind `io_digital_events`); a session that read nothing is an
error in `sources.contract`.

A module that is failed during the session makes it incomplete. The recorder reads
each `IO_MODULE_STATE` from arm on: one whose `detail` is not empty or whose `silent`
is set says a fault, and a later one without it clears that. Each fault standing at
the start or seen inside the session joins the `failure` of `io_module.digital`, once
per board and detail, at the first time it was seen in the session, `+0.000 s` for one
standing at the start: `board 8 failed at +1.000 s: module silent`.
`persistenceStatus` is then `failed`, `incompleteReasons` names it, `sources.contract`
reports it, and the reads recorded
stay in the file. With no `io_module.digital` in the manifest (the module was enabled
after the manifest was made), the text goes in `incompleteReasons` directly. The states
keep their rows in `device.csv` either way.

- A silence that recovers counts: data was lost while it lasted.
- A reset with outputs off has no `detail`, and an ESTOP is the operator's: neither
  counts. A board fault, outputs that may be off, a reset with outputs on and a reset
  storm all do.
- What stands at the start is what the board's last state before the start said. It
  counts with no state posted inside the session, since a state is posted only on a
  change, and it counts if it then recovers. A fault cleared before the start does not
  count, and one whose detail changed before the start is named by the detail it had
  at the start.
- Record needs the IO module Ready, which a fault standing at that moment blocks. A
  state posted between that check and arm reaches the recorder before it can note it,
  so at arm it also reads what the hardware model holds of each module. A fault there
  goes in at arm's time, so it stands at the start, unless a state of that module has
  been read since arm. A model that has gone or cannot answer adds nothing.
- A state past the end is not this session's.

`io_module.streams` warns on a `sampled` read whose `changed` has a digital input's
bit set (the inputs of `alignment.json` `ioModule.channelMap.di`). The module's
input differs from the last state recorded for that boot, so the change message
that said so was lost: an edge restated by the periodic read. The bits of the TTL
outputs do not count: a host TTL pulse is followed by two `sampled` reads, after
the output is asserted and after it returns low, and a `GPIO_WRITE` is restated by
the next periodic read, so the state of each carries the output's new level. With
no channel map the check is skipped, and says so in `observed`. Past the
firmware's 2000 a second cap on change messages, a periodic read (to which the
cap does not apply) can show a change whose `coalesced` read has not been sent
yet; the check reads that as a lost edge too.

### `io_analog.h5`

Written by a session with IO modules only, as `io_digital.csv` is. Each module
scans its eight analog inputs 1000 times a second from boot and sends two scans
in each `ANALOG_BLOCK`, 500 blocks a second, 1000 us apart within a block. The
file holds the blocks as the board sent them, in arrival order: nothing is
padded or interpolated, and a pair of scans the board skipped is a missing row
and a 4,000 us step in `board_time_us`, not a repeated value.

There is one group per board and instance, `board_{address}/instance_{instance}`.
Its datasets, one row per block, are:

- `samples`, blocks by scans times channels, `uint16`: the raw 12-bit counts,
  scan-major (scan 0 of channels 0 to n-1, then scan 1);
- `board_time_us`, the board time of the block's first scan;
- `board_boot_id` and `board_sequence`, the board's envelope. All three board
  values are -1 where the board gave none;
- `host_perf_time`, when the host received the block, and `event_perf_time`, the
  clock chain's time of its first scan where the chain covers it, else the
  board-aligned time when the board's clock timed it, else the receive time;
- `captured_event_perf_time`: the board-aligned time of the block's first scan when
  the board's clock timed it, else the receive time, as captured before the chain
  moves `event_perf_time`. A block is kept by it, the source's first and last
  offsets are its, and where the chain moved a block it is the only copy of the
  board-aligned (TIME_SYNC) time;
- `board_ni_seconds`: the NI time of the block's first scan on the clock chain, and
  NaN where the chain does not cover it.

The group's attributes are `channel_count`, `scan_count`, `scan_period_us`,
`channel_names` (by position, from `alignment.json` `ioModule`), `divider_ratio`,
`modes` and `volts_formula = "count / 4095 * 3.3 / divider_ratio"`. The ratio and
the modes (`volts` or `fsr`, per input) come from the hardware configuration; the
NUCLEO board has no divider, so its ratio is 1. A block is kept when its
`captured_event_perf_time` is inside the canonical boundary, both ends included.

The message handler's thread (not the CAN decode thread) only queues each
block. A writer thread of its own writes the queue to a capture file under the
session's `.staging` directory every half second, never under the recorder's
lock; at Stop the capture is cut to the boundary, published as `io_analog.h5`
and deleted. If the disk stalls, up to
30,000 blocks (60 s) wait in memory. Beyond that the oldest are dropped and
counted as `overrunBlocks`.

The source is `io_module.analog` (kind `io_analog`); `sampleCount` is the blocks
in the file, and `diagnostics` holds `blocks`, `gapBlocks`, `rejectedBlocks`,
`overrunBlocks`, `lateBlocks` and `stops` (`boardAddress`, `bootId`, `boardTimeUs`,
`reason`, `detectedBy`, `offsetSeconds`). `lateBlocks` counts the blocks that
reached the spool after Stop closed it. They are past the end of the session and
no warning follows: the module streams every 2 ms while Stop closes the spool, so
a healthy session has some. What the rest do to the session:

- A **stop** the stream did not come back from fails the source, naming the
  board, the time, the reason and whether the board's flag or the host's silence
  found it. `persistenceStatus` is `failed`, the session is incomplete, and the
  blocks recorded stay in the file. The board restarts a stopped stream only
  when it resets.
- A stop found by silence that blocks of the same boot then followed was a gap,
  not a stop. The module's analog monitor says so, and the recorder asks it at Stop
  (a stop whose module is gone from the connection by then is reported as a stop).
  It is a warning, and it keeps its `IO_ANALOG_STOPPED` row in `device.csv`. The
  blocks it lost are judged as any gap's.
- A **gap**, a step in `board_time_us` of a whole number of blocks over one, is
  counted in `gapBlocks` and the source's `gapCount`. A run of 50 blocks (0.1 s) or
  more missing, such as a CAN loss and its recovery, is data lost mid-session: it
  fails the source and the session is incomplete. A shorter one is the board skipping
  a pair of scans under a late interrupt, and warns.
- Blocks the spool dropped because the disk fell behind (`overrunBlocks`) are lost
  data too, and fail the source. Blocks that did not fit their group's shape
  (`rejectedBlocks`) warn.
- A spool that fails (a disk error) leaves no `io_analog.h5`. The source fails
  with the error, and the rest of the session is finalized. So does an
  `io_analog.h5` or `io_digital.csv` that cannot be written: that fails its own
  source, never the finalization of the session. The capture is open for the whole
  recording and is not inherited by the processes NI-DAQmx starts.

`io_module.streams` reads the file: its datasets must agree in length; board time
must advance in steps of 2000 us within a boot (a step that is not a multiple of
2000 us, or does not advance, fails); a gap or a recorded stop warns; and a stream
whose last block is more than a second before the session ended, with no stop
recorded for its board at or after that block, fails. A stop is recorded when
`diagnostics.stops` or `device.csv` holds it. Both files are listed in
`stream_manifest.json` with their sizes and hashes.

### `events.csv`

Every accepted structured application/API event is copied into the session at
post time, before the existing dispatcher can delay or coalesce repeats. This
includes mode, property, detector, pellet lifecycle, protocol, and session
events. Each occurrence remains a separate row with its event name/ID, original
performance index, context, real and recording-relative timestamps, timestamp
method, and the same recorded-frame association columns as `device.csv`.

The capture hook only performs a bounded, nonblocking in-memory queue insertion.
Conversion, frame association, and file I/O occur during stopped-session
finalization, so they do not run in camera acquisition, preview, or
video-writing paths. Queue overruns make the session incomplete rather than
silently dropping data. The legacy hourly event file and API/plugin delivery
remain unchanged.

### `trials.jsonl` and `trial_summary.json`

`trials.jsonl` is the authoritative pellet-delivery attempt ledger for the
session. It separates logical trial ID, physical attempt ID, operation/context
ID, send request, successful presentation acknowledgement, terminal outcome,
retry policy, and explicit hardware errors. Hardware, command, transport, and
acknowledgement failures remain visible but never count toward trial or protocol
progress. `trial_summary.json` stores derived counts for the configured trial
count basis. See
[Recording sessions, pellet trials, protocols, and schema migration](session-trials-protocols.md)
for the full accounting contract.

Each `streams/tracking/` JSON preserves one immutable tone-2-to-cycle-completion
live tracking slice, source frame identities, coverage/missing-frame
diagnostics, synchronous pellet-state evidence, and resulting analysis metrics.
It supports stopped-session verification/repair without reopening video or
performing novel inference.
Finalization adds the same wall/relative/frame/method contract to both tracking
window boundaries. Individual pose samples already contain their source frame
IDs and frame performance times and are not duplicated as synthetic events.

### `laser.csv`

The laser event ledger records commands, output/state changes, source, channel,
command voltage, measured diode/command-copy values when available, and generic
named output values. Physical diode and command-copy inputs are also persisted
continuously in `nidaq.h5` when configured.
Every discrete laser row receives the same recorded-frame association columns as
`device.csv`. Continuous NI samples retain native sample indices and timestamps
instead of being expanded into duplicate event rows.

Rows are in `perf_time` order; rows at the same time keep the order they were
told. Sessions recorded before 2026-09-30 have them in the order told.
`nidaq_sample_index` names the NI-DAQ sample each row's `perf_time` landed
within, looked up in the NI timeline as for `pressure.csv`. It is empty for a
row before the first NI sample, or more than one sample period after the last,
as at the end of a session or after an NI stream that stopped early. It maps a
host time onto the NI clock; it is not an NI-timed event.

A **Run Pulse** fired while a session records is kept as a manual laser event:
two rows with source `manual pulse` and one `operation_id` starting `manual-`,
which no protocol operation's does. Nothing is kept of one fired while no
session records, and a pulse that spans Record or Stop can keep only one row.

- `requested`, timed just before the laser controller is called. The output
  starts at or after it: the controller has still to write and start the
  train, and an external trigger starts it later still (`timing_confidence`
  `before_output_start`).
- How it ended: `completed` once the waited-for train has returned
  (`after_output_end`); `failed` (`operation_failure`); `cancelled`
  (`operation_cancelled`), stopped as it ran by System Mode's Stop or another
  close of the laser controller; or `refused` (`operation_refused`), which
  drove nothing. Only a completed pulse has waveform rows.

Both have `timestamp_method` `manual_pulse_call_perf_counter`, and a
`context_json` holding `manual: true`, `laser_channel_id`, `profile_id` (the
saved id, or `builder draft`), `profile_revision` (null for the draft),
`amplitude_volts`, `trigger_mode` (`internal` or `external`) and `route`:
`trigger_terminal` and `trigger_edge` for an external trigger, empty and null
for an internal one, and `stim_line` null, since Run Pulse never pulses a board
STIM line. The outcome row adds `last_command_volts`, what the laser model
keeps as the laser's last command: its minimum once completed, the amplitude
its output may still hold once failed or cancelled, the command before once
refused. A failed, cancelled or refused row also has `error_class` and
`error`. An internal Run Pulse is armed while its button is held and started
on the click (2026-10-05), so its `requested` row also has `fallback` and
`click_perf_time`: `fallback` false when the click started an output already
armed, true when the click came before the arm finished and the arming thread
started it once armed; `click_perf_time` is the click's own time, which on a
fallback is earlier than the row's `perf_time`.

A completed pulse's waveform rows (`internal pulse` or `external pulse`, with
no operation id) start at its `requested` row's `perf_time`, so the two join on
it. They are drawn from that time, so each point was output at or after its
row's time: `timestamp_method` `manual_pulse_call_perf_counter`,
`timing_confidence` `before_output`. Before 2026-09-30 a Run Pulse was kept only
as those rows, unmarked, and timed from after the train had ended. The event's
time is host time only: the `requested` row's `nidaq_sample_index` is the NI
sample during which the host called the controller, not the one the output
started on; that onset is in `nidaq.h5` where the command-copy or diode input is
recorded. `events.laser` reports how many manual Run Pulse events it found and
how each ended, such as *2 manual Run Pulse event(s) (1 completed, 1 refused)*;
one with no outcome row is counted *with no outcome*, and not warned of.
`trials.protocol` never takes one as a trial's laser evidence.

### `session.log`

The session log contains only messages within the canonical session boundary,
with offsets from the start. The acquisition-wide diagnostic log remains
outside the session and is retained after Abort so hardware failures can still be
diagnosed. Low-level `can.bus` frame dumps below Warning are excluded from the
session log because the decoded events are already persisted in `device.csv`;
CAN warnings and errors remain in both logs.

### `alignment.json` and final metadata

`alignment.json` contains:

- `canonicalBoundary`;
- first/last offsets for auxiliary streams;
- the requested and resolved `nidaqTiming` topology;
- `cameraNidaqAlignment` (schemaVersion 4), including matched edge/sample,
  signed offset, resolution, confidence, and ambiguity, plus how the anchor
  was chosen (`anchorMethod`: `camera_latch` from the primary camera's clock
  latches, `host_arrival` from when its frames reached the host,
  `first_frame_stamp` from the first frame's own host stamp,
  `epoch_nearest_edge` when no NI-to-host fit could be made), the fit itself
  (`niToHost`: a knot table from NI seconds to `time.perf_counter`, built from
  the NI read stamps, `piecewise_envelope` or `raw_bridged` through
  `CLOCK_MONOTONIC_RAW`), the exposure, the implied lag, and the evidence of
  both measured matches (`latch`, `arrival`, `arrivalSampleIndex`,
  `anchorsAgree`); every host time derived from an NI sample (frame edges,
  tone onsets, NI sample indices of host events) goes through that fit, and
  the post-analysis trial ledger reuses the stored table;
- `toneConfirmation`, including canonical NI pulse onsets, grouped outbound
  command/immediate status/periodic GPIO observations, unmatched valid events
  and pulses, and separately classified short-pulse artifacts;
- `boardClockChain`: pellet board time linked to NI-DAQ time through the IO
  module's clap and barcode, or why that is unavailable, and under `applied` what
  that did to the session's event times (see Board clock chain, below);
- `ioModule`, for a session with IO modules only: `channelMap`, the names the
  hardware configuration gave the modules' channels (`name`, and under `di`,
  `ttl`, `power` and `analog` each channel name with its GPIO index, PWM channel
  or sample position). The
  `streams.io_digital` entry gives `io_digital.csv`'s extent; the extent of
  `io_analog.h5` is in its source under `enabledSources`;
- `enabledSources`, including source role/binding, runtime state, actual paths,
  sample/frame count, first/last offsets, gap and overrun counts, failure, and
  `persistenceStatus`;
- `boardSequenceGaps`: for each board boot seen during the session, the messages
  the host's sequence tracker found missing (see the end of Board clock chain,
  below);
- `deviceEventOverruns`, `sessionComplete`, and `incompleteReasons`.

How schemaVersion 4 chooses the first recorded frame's transition on the
fitted timeline. No lag value is an input; both matches are measured over
the primary camera's latency stream:

- `latch` pairs each frame's camera timestamp, placed on a host clock by the
  clock latches, with the nearest transition on that clock; the shift most
  frames agree on wins (transition number = frame ID - `shift`). `arrival`
  pairs each frame with the latest transition at or before its host arrival
  (`perf_counter`), by the same majority.
  Each records `status` (`unavailable`, `paired`, `ambiguous`, `outside` when
  the first frame's transition lies outside the spool, or `failed`), `shift`,
  `agreement`, `ambiguous`, `reason`, `frames`, `limitSeconds` and `slip`;
  `latch` adds `medianResidualSeconds`, `expectedResidualSeconds`, `latches`,
  `usableLatches`, `clock`, `uncertaintySeconds` and `dropped`, and `arrival`
  adds `medianLagSeconds`,
  the median time from the paired transition to the frame's arrival; evidence
  of a match that could not run is `unavailable` or `failed` and carries little
  more than `status` and `reason`. `limitSeconds`, `slip`, `clock`,
  `uncertaintySeconds`, `dropped`, `latch.expectedResidualSeconds` and the
  top-level `deliveryCalibration` were added within schemaVersion 4, so
  earlier schema-4 files lack them; read them with a default.
  `arrivalSampleIndex` is the NI sample the arrival match names for the first
  recorded frame (null without one). `latch.frames` and `arrival.frames` count
  only the latency frames that arrived while the spool held transitions; the
  camera runs on before the NI task starts and after it stops, and those frames
  are left out of both pairings.
- `latch.clock` is `raw` when both sides carry `CLOCK_MONOTONIC_RAW`: the NI fit
  is `raw_bridged`, whose RAW view places the transitions, and every latch
  usable on perf has a usable RAW bracket too (`raw_before`, `raw_after`), the
  rule `clocks.latch_clock` holds for the recorder and the latency finalizer
  alike. RAW is never slewed, so one straight latch map holds for the whole
  session. Otherwise it is `perf`: the map is a straight line over
  `perf_counter`, which timesyncd slews, and it ignores the slews (simulated,
  one line misses by 1.9-4.3 ms p95 after an hour). `usableLatches` counts on
  that clock.
- The latch map is a straight line through every latch's bracket (the host
  times before and after the camera clock was read, widened by the clock's
  resolution). Latches no such line passes through together with the rest are
  left out, the largest consistent set kept; `dropped` lists their latch row
  numbers and `reason` names them. Kept latches spanning no more than 10 s
  give an offset at drift 1 instead. `uncertaintySeconds` is how far any map
  of the same kind through the kept brackets can sit from the one used, over
  the latched span.
- The limits are measured, with one constant: `FALSE_ALARM_PROBABILITY`
  (1e-6, per check and per session, in `src/reachaq/latency/clocks.py`), which gives
  k = 4.89 standard errors (the two-sided Gaussian quantile; on a robust
  spread, 1.4826 × MAD, an approximation). σ_NI is `niToHost.residual_rms`,
  P is `framePeriodSeconds`, and D̄ and σ_D are the rig's NI delivery
  calibration (below).
  - The latch match is trusted only while `uncertaintySeconds + k·σ_NI` is
    under P/4. Otherwise it is `ambiguous`, its shift still recorded, and
    `reason` reads *latch mapping uncertainty X ms plus 4.89 NI residuals (Y ms)
    exceeds a quarter frame period (Z ms)*.
  - The latch residual is judged against a band. A Blackfly S stamps a frame
    at the end of its exposure and the NI edge marks its start, so a correct
    pairing's `medianResidualSeconds` sits at D̄ − `exposureSeconds`, where D̄
    is the NI-to-host fit's delivery floor plus the camera's own stamp offset.
    `latch.expectedResidualSeconds` is that centre and `latch.limitSeconds`
    the half-width, min(t·σ_D + `uncertaintySeconds`, P/4), where t is
    Student's t at `FALSE_ALARM_PROBABILITY` for the calibration's session
    count, widened by √(1 + 1/n) (10.1 at 12 sessions); a residual outside
    it is `ambiguous`, *median residual X ms is Y ms from the expected Z ms,
    over the band's W ms*. A mapping a whole NI read or frame off moves the
    residual by milliseconds, which a quarter-period test alone can miss
    (on christielab10 at 200 Hz display refresh and 150 fps, −1.58 ms).
  - Without a delivery calibration, or without an exposure, the band cannot be
    judged: the latch match is `ambiguous` with *no NI delivery calibration
    for this rig* or *the exposure is unknown*, and the arrival match anchors,
    so the session is at most `ambiguous_hardware_edge`. The latency
    finalizer pairs such a session by host arrival (`mixed`).
  - An offset-only latch map (latches within 10 s) carries the camera's drift
    within its 30 s window outside `uncertaintySeconds`; 20 ppm moves the
    residual about 0.3 ms, so such a match can read `ambiguous` and the
    arrival match anchors.
  - `arrival.limitSeconds` is the margin k·√(σ_NI² + (1.2533·MAD_lag/√n)²),
    MAD_lag the robust spread of the per-frame lags and n the frames counted:
    a `medianLagSeconds` within it of 0 or of P is `ambiguous`.
  - `slip` is null, or where the votes change shift: `frameId`, `frames` (the
    run's length), `fromShift`, `toShift` and `reverts`. In frame-ID order the
    stray rate is p̂ = (votes off the majority + 1) / (n + 2), and a run of L
    frames voting one other shift is a slip when n·p̂^L is under
    `FALSE_ALARM_PROBABILITY`. `frameId` is the run's first frame, or, for a
    run that opens the session, the frame after it. `reverts` is true only for
    a run that looks like a delivery backlog (frames a host stall held and
    delivered late): it is interior, the votes on both sides of it are the
    majority, and it votes below the majority (late delivery can only move a
    frame's candidate transition later, so its vote only falls). Every other
    run that passes is tried first and the longest of those is reported; only
    if none passes, the longest run with `reverts` true, so a long backlog
    cannot hide a real slip. A lost or spurious NI transition puts every later
    frame on the next shift, so its run reaches an end of the session or leads
    to another shift, and does not revert. A run with `reverts` true does not
    make the arrival pairing ambiguous; the camera-clock pairing flags any
    slip. The rule has three limits. A spurious transition later cancelled by
    a lost one votes below the majority and reads as a backlog to the arrival
    pairing (the camera-clock pairing still flags it; a session with no
    latches does not). A stall holding the first or last frames reaches a
    session end and reads as a lost transition, which errs on the side of
    flagging. A backlog that grows past one period (votes s, s−1, s−2, s−1, s)
    is not flanked by the majority, so it is flagged, which errs on the side
    of flagging too. `agreement` stays as a diagnostic.
  - These replace the fixed 0.95 agreement, 0.1 ms arrival margin, 2 ms
    latch bracket cap and 2 ms latch residual cap.
- `deliveryCalibration` is the rig's `nidaqStream.deliveryCalibration` the band
  was centred on, or null without one: `offsetSeconds` (D̄) and
  `spreadSeconds` (σ_D), and what the calibration covered, for provenance
  (`sessions`, `measured`, `readChunkSamples`, `frameRatesHz`,
  `exposuresSeconds`, `cameraSerials`, `deliveryFloorMinSeconds`,
  `deliveryFloorMaxSeconds`). `python -m reachaq.latency.rebuild` judges the
  latch pairing by this and `exposureSeconds`, as the session did.
  `src/reachaq/hardware/calibrate_ni_delivery.py` measures it with an AO-to-AI
  loopback (see "NI delivery calibration" below).
- `anchorMethod` is the first that yields a transition: `camera_latch` when the
  latch match is `paired`, else `host_arrival` when the arrival match is, else
  `first_frame_stamp`, the latest transition at or before the first recorded
  frame's host stamp (`cameraPerfTime`), which counts only within one frame
  period of that transition (when the period is known). With none of them the
  alignment is `unmatched` at `none` confidence, and `reason` gives each
  method's reason.
- `confidence` is `hardware_edge` only when both measured matches exist and
  name the same transition, which is what `anchorsAgree` compares (null when
  either match is missing). Every other matched anchor is
  `ambiguous_hardware_edge`: one method alone, or the two disagreeing. A
  disagreement keeps the camera-clock anchor and names both sample indices in
  `reason`; a missing match is noted there as *camera-clock match not
  available* or *arrival match not available*, with its status and reason.
- The arrival match makes one assumption: a frame reaches the host within one
  frame period of its exposure edge. A longer lag pairs every frame with a
  later transition, and shows as a disagreement with the camera clock rather
  than as an agreement. `impliedLagSeconds` (the first frame's host stamp
  less the anchor transition) and `arrival.medianLagSeconds` are measurements,
  never compared with an expected value.
- `exposureSeconds` is the exposure the app was given (null when unknown or
  not a finite number). It moves no anchor directly; it centres the latch
  residual band, so an exposure the camera did not use refuses the latch
  match and leaves the anchor to arrival.
- schemaVersion 3 files differ here. They carry `expectedLagSeconds`,
  `lagGateSeconds` and `expectedLagSampleIndex`, which schema 4 drops; their
  `anchorMethod` is `camera_latch` or `expected_lag`, the transition nearest
  the first frame's stamp less the exposure and a fixed 1.1 ms, with the
  implied lag gated to within 1 ms of that expectation; they have no
  `arrival` or `arrivalSampleIndex`; and their `latch.frames` counts every
  frame of the latency stream. They are not rewritten.

Three things to know when reading `cameraNidaqAlignment`:

- `niToHost.valid` says whether the fit was used; readers key on it, never on
  `reason`. A valid fit can carry a non-empty `reason`, which then names what was
  left out of it and is not a failure: *RAW on 40 stamps, need 100*, *RAW covers
  62% of the 90 s of stamps, need 90%* or *RAW stamps unusable (…)* mean the fit
  is `piecewise_envelope` on the perf stamps alone.
- `ambiguitySeconds` depends on the anchor method. On the fitted timeline
  (`camera_latch`, `host_arrival`, `first_frame_stamp`) it is
  `min(arrival.medianLagSeconds, framePeriodSeconds - arrival.medianLagSeconds)`:
  how far the arrival match's median lag is from the nearest transition
  boundary, so how much margin it has before it would name a neighbouring
  transition. It describes the arrival match whichever method anchored, and is
  only meaningful when `arrival.status` is `paired`; it is null without a
  median lag, and `latch.medianResidualSeconds` against `latch.limitSeconds`,
  with `latch.uncertaintySeconds`, is the latch's own margin. The epoch
  fallback (`epoch_nearest_edge`) records how much
  nearer the chosen transition is than the runner-up, both measured to
  `start_perf`. schemaVersion 3 measured the runner-up distance to the expected
  edge (`start_perf` less the expected lag) on the fitted path.
- `latency.h5` (`clock/ni_to_host`) and `alignment.json` (`niToHost`) are
  separate fits of the same stamps: the first from the published, boundary-trimmed
  `nidaq.h5`, the second from the spool's stamps up to the last frame: the spool
  runs on through Stop, and a copy delayed there can cost a long session its whole
  fit. `nidaq.h5` is cut on the epoch timeline, so their `knotCount`, `x_min` and
  `x_max` can differ, and neither is derived from the other.

The latency finalizer's own `cameraToNi` record (`latency.h5`
`clock/camera_to_ni`, and `clocks.cameraToNi` in its status) carries the
pairing it used under `pairing`, and, when latches paired the frames, the
host-arrival cross-check under `arrivalPairing`; each holds the `slip` above,
`reverts` included. `latchDropped` lists the latch row numbers the latch map
left out (an empty list when none), and those latches are named in `reason`,
which on a valid record is a note and not a failure: read `valid`.

Final session JSON/YAML uses `metadataSchemaVersion: 4` (since v4.2.0, 2026-12-02: cameras
are camera1..N left to right, with nicknames; see `docs/design/reachx-handoff.md`). Schema 3
(2026-11-20) only added the calibration fields below to schema 2. Readers, the session
validator included, accept 2, 3 and 4; v4.2.0 to v4.4.0 refused 4. It records the animal
snapshot, `counts`, recording completion, stop policy/result, compact hardware
state at Record, and only hardware entries that changed by finalization. The
`artifacts` section references the authoritative `alignment.json`,
and `trial_summary.json` by path and SHA-256 instead of embedding those records
again. The complete `system_configuration.yaml` key/value snapshot remains
embedded under `configuration` so each recording is independently reproducible.
`boundary.durationSeconds` is the final camera-bounded duration. Non-finite
values are normalized to JSON/YAML null; finalized metadata is never written
with non-standard `NaN` tokens.

`hardware.configured.cameras[<name>]` gains, at schema 3:

- `serial`: the camera's serial, its `host` for a Spinnaker camera, null for any
  other scheme.
- `cameraId`: its camera id (0 left, 1 right, 3 to 6 the others).
- `inCalibration`: true when the active calibration calibrated this camera,
  matched by serial (by name when either side has no serial), so 3D can use it.
- `uncalibratedReason`: null when `inCalibration`, else why the camera is 2D
  only: `not in the active calibration`, `swapped: calibrated serial X, now Y`,
  the calibration's own reason (for example `too few board views: 4 of 12
  needed`), or `no active 3D calibration`.

`hardware.configured.calibration3d` names the active 3D calibration and what live
3D did with it. It sits beside `hardware.configured.cameras` and is written in
both the session and the acquisition metadata:

- `id`: the calibration's id (`calibration.yaml`), or null for a legacy
  calibration or none. Offline reprocessing finds the calibration by this id, in
  the calibration library first, then the old folders. No copy of the
  calibration is stored; the id is the reference, and library entries never
  change.
- `path`: the calibration folder relative to the configuration location
  (`calibrations/<id>` for a library entry), or null for a folder outside it.
- `format`: 3, 2, `legacy`, or null when none was loaded.
- `cameras`: the calibration's cameras, `[{name, serial, cameraId}]` (left and
  right with null serials for format 2 and legacy), or null when there is none.
- `matchesRecording`: false when the cameras recording differ from the
  calibration's, and when the active calibration could not be read; null
  without a calibration.
- `offsetsFile`: `{name, sha256}` of the DCS camera offsets file live 3D loaded
  with the calibration (for a library entry, the newest
  `calibrations/.offsets/<key>/camera_offsets-<UTC time>.pkl`), or null while it
  has none and live 3D uses zero offsets.
- `mismatch`: `{added, removed, swapped}`: recording cameras the calibration
  does not have, calibrated cameras no configured camera is any more, and
  recording cameras whose name the calibration has with another serial, as
  `[{name, calibratedSerial, recordedSerial}]`. A calibrated camera that is
  simply not recording is not a mismatch. Null without a calibration.
- `mismatchAcknowledged`: true when the operator chose to record anyway with
  exactly these added, removed and swapped cameras
  (`AppModel.acknowledge_setup_difference`, the GUI's "Record anyway?"). Calibrated
  cameras turned off do not change it. An acknowledgement covers the one recording
  start it was given for; headless and API starts never ask, so they record any
  mismatch with false. The independent stimCam is never `added`: it is never
  3D-posed.
- `created`: when the calibration was made, local ISO time to the second. A
  legacy folder records no date, so its `camera_matrix/stereo_params.pickle`
  modification time stands in.
- `preset`: the preset live 3D loaded, such as `256x256_bin4`; null for a legacy
  calibration and whenever live 3D was off.
- `folder`: the calibration folder's absolute path when the session ran.
  Readers use `id`, not `folder`.
- `override`: the operator's recorded override of a failed quality report (the
  latest `override` decision for the id in the library's `decisions.jsonl`, else
  one stored in an older calibration's index), or null.
- `live3dDisabledReason`: present only when live 3D was off (no stereo
  parameters loaded). It holds the message the operator was shown, for example
  a camera geometry that matches no preset, a swapped left or right camera, or
  "no active 3D calibration: …" when the library has no usable active entry.
  The calibration is still named when it could be read.

Offline 3D (`python -m reachaq.inference.analysis`, and the app's own
intersession analysis) uses `--calib-dir` as given. Without it, it resolves the
session's calibration under `--calib-root` (default the settings directory, `~/reachAQ` unless
`REACHAQ_CONFIG_DIR` moves it; the app's
configuration location in the app): by `calibration3d.id` when the session has
one, otherwise as the calibration active at the session's start. The start is
the record start the app sets, else the metadata's `boundary.startWallTime`,
the schema-1 `sessionBoundary.startWallTime` or `start_record_timestamp`, or
`createdUtc`, else the session date. When only the date is known, the
calibration must not have changed that day. An id not found, an ambiguous
match, or no match refuses with "pass --calib-dir". A session older than every
kept calibration uses the oldest one, with a warning. A format-2 calibration is
read at the session's `preset`. A session whose `calibration3d` has a
`live3dDisabledReason` (live 3D was off) is refused with "pass --calib-dir",
since the pixels of its 2D points are not known to match any preset. A session
with no `calibration3d` at all, or whose live 3D ran on a legacy calibration
(`id` and `preset` null, no `live3dDisabledReason`), is read at the base preset
(largest binning) of a format-2 calibration; the legacy case logs a warning
naming the folder, since it reaches a format-2 folder only through
`--calib-dir` or a deleted legacy backup. A format-3 calibration is read at the
session's `preset`, else at its live preset set, and a session that names no
preset under a format-3 calibration without a live set is refused: the largest
binning would be a guess at the pixels. Offline 3D never writes
`camera_offsets.pkl` into a format-2 calibration folder: only DCS does, and for
a library entry it writes beside it, in `calibrations/.offsets/<key>/`, keyed by
the entry's fit.

How the calibration is made, stored and graded: [Multi-resolution stereo calibration](stereo-calibration.md).

The [local API](local-api.md) publishes explicit session and pellet-attempt
events. ReachAQ's status schema contains no alarm, emergency,
tunnel, head-fix, or magnet placeholders. Session events identify the continuous
recording boundary; trial events identify pellet attempts, never recordings.
Session metadata, analysis outputs, and the pellet-trial ledger remain the
authoritative persisted records.

## Controller ownership

The acquisition application uses explicit responsibility boundaries:

- `AcquisitionController` owns acquisition start/stop flags, independent
  subsystem states, blockers, retries, and derived reach-synchronization
  readiness.
- `RecordingSessionController` owns Ready/Arming/Recording/Stopping/Analyzing/
  Aborting state, generation/session identity, canonical boundary, writer
  completeness, enabled-source results, and analysis timing. Delayed callbacks
  must match both generation and session ID. Record, Stop, and Abort enter through
  one re-entrant command boundary, so simultaneous UI/API commands cannot allocate
  or close the same session twice. Abort atomically invalidates its generation and
  returns to Ready before observers may start another session.
- `PelletCycleController` owns the session ledger, send/acknowledgement/error
  mutation paths, attempt closure, per-trial result application, protocol outcomes,
  lifecycle publication, persistence updates, and the authoritative count
  projection.
- `IntertrialAnalysisCoordinator` owns the bounded worker queue, cancellation
  generation, immutable requests/results, and measured throughput estimate.
- `PelletAutomationController` owns the established load/send/retract/cover/
  release state machine; `TrialProtocolRunner` owns protocol progress.
- `PelletPresenceTracker`, `ShiftRecommendationController`, and
  `CoordinateModel` own presence history, shift recommendation/application
  state, and live diamond-coordinate validation respectively.
- `PelletMisplacedDetector`, `WatchdogMonitor`, and core diamond/triangle
  calibration/transform objects retain their existing focused ownership.

`AppModel` routes UI, process, hardware, and analysis events between these
owners. It does not implement camera acquisition, video encoding, inference
calculation, or the mutable state owned by those controllers.

Physical pellet attempt IDs and their protocol settings are immutable after SEND.
Late analysis may attach diagnostics and results, but cannot reorder attempts or
change a row already used by a subsequent SEND. Analysis-dependent retry/protocol
effects are applied only when the result can still control the next physical trial.
The future-row edit check and SEND snapshot share one lock, and composite ledger,
public-event, protocol, and persistence mutations are serialized by the pellet-cycle
controller.

Camera/NI matching puts every `cam_frames` transition on the host clock through
the NI-to-host fit built from the NI read stamps, then takes the first recorded
frame's transition from two measured matches over the primary camera's latency
stream, the camera's clock latches and the frames' host arrival, with no lag
value as an input. The latch match anchors, and `hardware_edge` needs the arrival match to
name the same transition; with one match the anchor is that one, and with
neither it is the transition at or before the first frame's own host stamp, at
`ambiguous_hardware_edge` confidence. The alignment records whether the
transition was rising or falling. Without a fit the transition nearest the stamp
on the epoch timeline is used, also at `ambiguous_hardware_edge` confidence. The
current camera output is a square wave whose alternating peaks and troughs each
identify one frame. Alignment reports `host_estimated` when the line is not configured,
and `unmatched` when no plausible transition exists. For configured Tone 1 and
Tone 2 inputs, the NI pulse onset is the canonical physical time. Pulses shorter
than 2 ms are classified as electrical artifacts and do not become tone events.
Both valid pulses and artifacts are clipped to the camera Record/Stop boundary,
so rolling-buffer activity outside the saved session is not reported as an
unmatched session edge.

Tone matching groups the embedded outbound `PLAY_TONE`, immediate pellet-board
`TONE_STATUS`, and legacy periodic `STIMULUS_INPUTS` observation for the same
valid NI pulse within 250 ms. `eventPerfTime` and per-observation latency retain
the raw host/CAN timing, while `alignedEventPerfTime` is the physical NI onset
used to compare the event with camera frames. A command whose frequency does
not identify Tone 1 or Tone 2 remains explicitly unmatched.

Alignment schema version 3 materializes that comparison for every valid matched
tone. Each entry records the physical NI performance timestamp, Unix/UTC wall
timestamp, offset from Record, and the first recorded primary-camera frame whose
exposure-counter transition occurs at or after the tone onset. The frame record
also contains its zero-based video index, frame-start timestamps, event-to-frame
delay, nearest frame, confidence, NI resolution, and the explicit method
`nidaq_same_task_tone_edge_to_primary_camera_exposure_counter_transition`.
Individual CAN observations retain their own raw wall and recording-relative
timestamps. This annotation is vectorized stopped-session finalization; it does
not run in the camera capture, preview, video writer, or live-analysis path.

This contract applies to all discrete structured session events, not only
tones. API/application events are stored in `events.csv`; device/CAN and laser
CSV rows carry flattened association columns; each
trial record contains `event_alignment` for send, acknowledgement, capture end,
finalization, and analysis-window boundaries; and tracking files contain
`eventAlignment` for window start/end. `eventAlignmentContract` declares this
scope. Hardware-confirmed NI events and host-timestamped events use different
method/confidence values so CAN receipt time cannot be mistaken for a physical
edge. Free-form diagnostic logs remain logs, while continuous NI and pose
samples keep their native sample/frame timelines.

During recording, a validated NI Tone 2 pulse opens the live tracking window at
that exact sampled onset. This removes CAN polling latency from the behavioral
boundary. If the configured NI tone stream is unavailable, the immediate CAN
`TONE_STATUS` is the fallback; the periodic GPIO status is used only for legacy
firmware that supplies neither source. NI pulse validation and the live callback
carry state across acquisition blocks so a pulse is emitted once, only after its
duration is known to be at least 2 ms.

The pellet board supplies the first two decoded confirmation lines: physical
`STIM0` is `tone1` and physical `STIM1` is `tone2`. `STIM2` and `STIM3` remain
unassigned.

## NI-DAQ acquisition and synchronization

`nidaqPorts` assigns physical inputs to semantic roles: camera frames, barcode,
and tone lines. Configured laser diode and command-copy feedback inputs, and a
laser's board-trigger readback (`triggerMonitorInput`), are added to the same
acquisition plan as `laserN_diode`, `laserN_command_copy` and `laserN_trigger`.
The trigger readbacks come last, after every other input. Adding one moves no
channel already acquired in the scan when it takes nothing over, or when what
it takes over came last, as christielab10's two `*_trigger_readback` custom
channels did; a channel taken over from the middle moves the ones after it up
by one. `displayChannels` controls only which curves are plotted.

Existing `nidaqStream.channels` not claimed by a named role remain custom
acquired inputs. A stored channel on an input that a role now names is taken
over by the role, under the role's name. What the new channel keeps from the
stored one depends on the role:

| Role | Kind and unit | Scale | Offset | Minimum, maximum |
|---|---|---|---|---|
| Camera frames, barcode, tones | digital, `logic` | kept | kept | dropped |
| `laserN_diode`, `laserN_command_copy` | analog, unit kept | from the laser's `feedbackScale` or `commandCopyScale` | kept | kept |
| `laserN_trigger` | analog for `aiN`, digital for `port0/lineN`; unit kept | kept | kept | kept |

The readback keeps these only from a custom channel, or from its own
`laserN_trigger` entry; from another role's entry left on its input, an old
command copy's for one, it takes the defaults. With nothing it may keep, the
unit is `V` for an analog input and `logic` for a digital line, the scale is 1
(or the laser's scale), and the offset is 0. A stored channel under a role's
name but on another input is that role's previous input, left there when the
role was moved; it is dropped rather than kept as a custom input, and the log
says so. A role claims its name whether or not it is set, so clearing one -
a port role such as tone1 or camFrames, or a laser's trigger readback with
*(none)* - stops its channel being acquired and recorded, and drops it from
`displayChannels`. Every port role claims its name always. A laser's
`laserN_diode`, `laserN_command_copy` and `laserN_trigger` are claimed for
every laser, configured or not, while the laser backend is enabled. With it
disabled the plan adds no laser role, and the names of every laser that is
not configured are claimed: a cleared laser's stored channels are dropped,
and the log says so, while a configured laser's stay custom inputs, which its
laser tab still shows. Channels whose names no role owns are never touched.

The DAQ Ports dialog discovers device identity and capabilities, including
model, serial, bus/chassis, AI/AO/DI/DO channels, counters, terminals, maximum
rates, timed AO support, and digital-trigger support. It rejects unavailable or
duplicate channels, incompatible sample rates, invalid timing terminals, and a
manual master that cannot drive the active topology before starting tasks.
Configuration cannot be edited while acquisition is active.

Saved `deviceIdentities` let a logical device resolve by product and serial when
NI-DAQmx changes its runtime alias. An absent, replaced, ambiguous, or
serial-mismatched device is never silently rebound.

`nidaqPorts.timing.syncMode` has four modes:

| Mode | Behavior |
|---|---|
| `auto` | Uses one device when possible, otherwise a discovered common PXI backplane, otherwise requires explicit external routes |
| `backplane` | Requires active devices on a discoverable common PXI chassis |
| `external` | Requires explicit start-trigger and sample-clock terminal sources |
| `independent` | Uses independent clocks; diagnostic-only when hardware synchronization is required |

The optional timing master is a device/task role, not a channel flag. Automatic
selection prefers the device owning the canonical sampled inputs, including
`cam_frames` and analog inputs. With one sampled device, no slave topology is
created. With multiple synchronized devices, slave tasks are armed before the
master and the resolved topology is written to session metadata. One or two
active NI devices are supported in the first release; an AO laser card counts.
Three or more fail preflight with an actionable error.

For compatible PXI cards, the plan uses `PXI_CLK10` as the shared reference, a
shared backplane start trigger, and a routed master sample clock. A finite
hardware-timed laser AO task can be prepared as a synchronized slave: common
reference when available, verified sample/start route, prewritten waveform, and
future trial-local trigger. Nonblocking handles own Prepared/Armed/Triggered/
Completed/Failed/Cancelled state, resource exclusion, timeout, safe-voltage
reset, and PMT pulse-train lead/lag. Calibration ramps still reject nonzero PMT
delay.

When the inputs themselves span two PXI boards, the slave board's tasks do not
name the master's clock and start trigger terminals, a cross-board route DAQmx
refuses on an unidentified chassis (-89125). The master exports them onto the
PXI_Trig lines in `nidaqPorts.timing.sampleClockExportTerminal` and, when it has
an analog input, `startTriggerExportTerminal`, required then and with no
default, and the slave names each line on its own board. The persisted task
graph records those names in the slave's task specifications, so its
`graph_id` differs from an earlier build's only for a backplane configuration
with an input task on a slave board and the export fields set; every plan
without them, christielab10's included, is byte-identical. The plan's
`sample_clock_source` and `start_trigger_source` keep the master's terminals,
which the laser reads.
See [NI-DAQ PXI](../linux-install/ni-daq-pxi.md) for the fields and the lines
they must not share. This is not yet verified on hardware: christielab10 has
no stream input on its second board.

No card model, PXI slot, alias, or route is a universal default. The current rig
uses a PXI-6221 input device as the natural acquisition master and a PXI-6713
for laser analog output, but every rig must resolve and validate its own devices
and routes through discovery.

Digital-only multi-device plans use a routed counter sample clock and never
claim an AI start trigger when no AI task exists. The resolved descriptor names
the actual clock producer, consumers, start/reference/sample routes, and output
tasks. Hardware-timed finite laser output is synchronized only when its task
applies that descriptor and is armed before the master. On-demand laser pulses
remain explicitly independent.

`taskStrategy` defaults to auditable per-device tasks. `auto_multidevice` first
constructs and Verify/Commits the exact combined disposable task. Success uses
that expanded task; rejection constructs and Verify/Commits the per-device graph
and records `fallback_per_device`. `forced_multidevice` fails instead of falling
back. Long-lived tasks independently recreate the selected verified graph.

Input reads use preallocated NI stream-reader buffers. An all-task availability
barrier requires the common chunk before copying, then verifies equal counts and
publishes one shared sample-index block. Wait/read durations, short reads, gaps,
overruns, and the exact task graph are persisted for diagnosis.

The stim camera has one frozen mode per session. Any selected row requiring
First Reach uses cropped 900 Hz detection/evidence mode: no continuous stim
video, batched HDF5 evidence for every acquired frame, decimated bounded preview,
and 0.5 s pre/post clips around emitted triggers. Otherwise it is a full-frame
150 Hz synchronized camera recorded continuously with the behavioral group.
The frozen runtime mode is derived from, but never written back over, the
operator's saved camera configuration. Interrupted arming/session boundaries
retain a truncated clip with an explicit completeness warning instead of
silently discarding its pre-trigger evidence.

### Board clock chain (`alignment.json` `boardClockChain`)

The IO module, the timekeeper, ties pellet board time to the NI-DAQ. It sends a
clap on CAN every second and plays the same tick as a barcode on the NI
`barcode` line. A barcode frame is a 1 ms high start pulse, the 32-bit tick least
significant bit first at 1 ms per bit (high is 1), then low: 33 ms in all. Every
board stamps the end of a clap frame on its own clock and reports it as
`SYNC_CLAP_OBSERVED`; the timekeeper reports its own claps the same way, and the
board time of each barcode's start edge as `SYNC_BARCODE`. reachAQ records them
in `device.csv` as `SYNC_CLAP_OBSERVATION` and `SYNC_BARCODE_REPORT` rows, with
the usual `board_boot_id`, `board_sequence`, `board_time_us` and
`board_timestamp_kind` columns. They are the only frame types it records from a
board it has no driver for; everything else such a board sends is ignored.

After the session, finalization links three clocks. NI time is the NI sample
index divided by the sample rate. The chain reads every device row captured and
the whole NI spool, including pre-roll and post-roll outside the session window:
those rows are as good evidence as any inside it. Rows of earlier sessions are
not: the device-row ring holds 100 000 rows and is not cleared between
sessions. On a normal Stop the NI copies end about 1 s after the last frame
(`_NIDAQ_TAIL_SECONDS`), so the post-roll the chain sees is about a second.
If the recording's end never arrives they run on until Stop.

The chain also needs a host reference for the NI recording, to tie a barcode
frame to the timekeeper boot that played it: the session's NI-to-host fit (the
one `cameraNidaqAlignment` uses) when it is valid, else the line through the
host times of the first and the last NI samples that have a finite host stamp.
That line is a reference only if both points are finite, the second is later,
and its slope is within 1 % of 1; a failed gate is no reference. `pairing` says
which was used, `host_time` or `host_endpoints`, and is `null` when neither was.
With neither the chain is `unavailable`: a tick alone does not say which
timekeeper boot reported it. Only rows the host received
(`host_receive_perf_time`) within the recording's host span, widened by 5 s each
side, are used, and `rowsOutsideNiSpan` counts the rest. Those are not only
earlier sessions' rows. Device rows run on until Stop, so this session's rows
received later than 5 s after the spool's end are counted too, as are rows
from the arming period, more than 5 s before the spool's first sample. With
`host_time`, the session's fit runs from the spool's first stamp to the last
frame, and the rest of the recording is the fit's end segments carried on. At
the start that is what the spool's first copy holds from before that stamp, up
to the NI ring's window (10 s by default). At the end it is the post-roll frames
and the recording's last host time. The error is milliseconds at most, against
the 0.5 s pairing window and the 5 s span margin. `host_endpoints` carries
nothing on; its error is the drift described next.

The `host_endpoints` line has a slope of exactly 1. The host time the spool
stores for a sample is the epoch's anchor plus the sample index over the nominal
rate, so the line through two of them carries no NI-versus-host drift, which the
session's fit measures. Without a valid fit, then, barcode frames stop pairing
with their reports once that drift has moved the line by the 0.5 s pairing
window: after about 0.5 s divided by the drift, 1.4 hours at 100 ppm. This fails
safe. Frames that no longer pair are lost, and a record that cannot pair enough
of them is `unavailable`; none is ever paired to the wrong boot.

A session with no `SYNC_BARCODE_REPORT` row, as most sessions are, does not read
the NI spool for the chain at all. Only a barcode report stamped `physical_start`
and a clap stamped `observed` are used; rows with another stamp kind are counted
in `rowsRejectedForStampKind` and left out.

Each link is a continuous piecewise-linear fit, one segment per 120 s, not one
straight line. A crystal's rate moves with temperature, and one line per link
would lose the whole chain to a drift that wanders by a fraction of a part per
million over an hour. The fit is least squares, repeated once without points
beyond five robust sigmas, and a link is valid only when it has enough points
over enough time, its residual is small, and every segment runs forward. Each
link is recorded with its knot table (`knots` and `knotHost`, the mapped-to
time at each knot), so any time can be mapped through it.

- **Timekeeper to NI.** Barcode frames are decoded from the `barcode` line by
  position from the start edge, and a frame is kept only if every edge its tick
  implies is where it should be, which rejects glitches and frames the recording
  cut. A timekeeper reset restarts the tick numbering, and an NI frame carries
  only a tick, so a tick never pairs alone: host time ties a frame to the boot
  whose report it is paired with. The timekeeper reports a barcode 0.5 s after
  its start edge, so a decoded frame is paired with a `SYNC_BARCODE` report of
  its tick that the host received between the frame's host time and a second
  after it (`host_receive_perf_time`; the frame's host time is its NI time
  through the host reference above). Of one boot's pairs, only the largest group
  that agree on NI time minus board time is kept, in every mode (pairs chain into
  a group while neighbours are within 0.5 s, which hours of drift do not break).
  The boot with the largest group of pairs is the timekeeper, and a tie never
  decides: if two boots, or two runs inside one boot, pair the same number of
  frames, the record is `unavailable` with a reason that names the tie, and
  report counts do not break it. Every boot not used is listed under
  `ignoredTimekeeperBoots` with its `address`, `bootId`, `reports` and
  `framesPaired`, so a reset is visible. If no boot paired a frame, none is known
  to be the timekeeper: `timekeeper` is `null` and every boot that reported is in
  `ignoredTimekeeperBoots`. Every edge of every kept frame is a fit
  point: the report's
  start-edge board time plus the edge's offset in the frame, against the NI time
  of the sample where that edge was seen. Ten frames spanning ten seconds are the
  least a link is fitted from. This needs the `barcode` role on the NI-DAQ at
  5 kHz or more.
- **Board to timekeeper.** For each board and boot, the board's
  `SYNC_CLAP_OBSERVATION` of a tick is paired with the timekeeper's own clap of
  that tick, from the timekeeper boot in use, only if the host received the two
  (`host_receive_perf_time`, not the row's `perf_time`, which for a time-synced
  board is its aligned event time) within 0.5 s of each other. A tick the
  timekeeper repeats after a reset cannot
  pair with the wrong clap. The timekeeper's own claps are never listed as a
  board, from any of its boots. Ten claps spanning ten seconds are the least a
  link is fitted from; a board whose claps could not be paired is still listed,
  with `clapsMatched` 0 and an invalid link.
- **Board to NI.** The two links are composed exactly for each board, under
  `boards[].toNi`: a table whose knots are the board link's knots and the board
  times at which the board link, carried on past its ends by its end segments,
  reaches each of the timekeeper link's knots, so every bend of either link is
  a knot. It is valid only when both links are. Its `x_min` and `x_max` can run
  past the evidence for the board: `boards[].toTimekeeper.x_min` and `x_max` are
  the span the claps cover, and `toNi` beyond that is extrapolation. Host
  `perf_counter`
  follows through `cameraNidaqAlignment.niToHost`, as for every other time
  derived from an NI sample.

`boards[].toneCrossCheck` is the accuracy evidence. The links' own residuals say
only how well their points agree, and the tones are used in none of them. Each
pellet tone start (a `TONE_STATUS` row stamped `physical_start`, for the 5 kHz
`tone1` or 6 kHz `tone2` line) is mapped through the board-to-NI table and
compared with the nearest rising edge the NI-DAQ sampled on that line, within
5 ms. A tone inside the NI recording with no edge that close is a failure of the
chain, not a tone to leave out: its error counts as infinite. A tone outside the
recording, or on a tone line the NI-DAQ did not record, cannot be judged and is
counted apart (`outsideRecording`; `tonesWithoutChannel` and `channelsMissing`).
`tonesConsidered` is the tones judged, `matched` plus `unmatched`. The target is
the spec's: the 95th percentile of the absolute error under 0.1 ms, which is one
sample at 10 kHz, over at least 100 tones. `meetsTarget` is true or false over
the tones judged, and `null` only when none were; `enoughTonesForAcceptance` says
whether there were 100, so a handful of tones that all land is not a pass of the
acceptance. `p95AbsResidualSeconds` is `null` when the 95th percentile is itself
a failure. The mean, median and maximum residuals are over the tones that matched.

**Event-time tiers.** In a session with IO modules, where a board's link is valid and
covers a row, the row's event time moves to the chain. In any other session no event
time is rewritten: `boardClockChain` is still recorded when a timekeeper is on the bus,
without `applied`, and `device.csv` and `pressure.csv` have none of the columns below.
The tiers, best first:

1. An NI physical edge, for a tone wired to the NI-DAQ: `toneConfirmation`, as it
   always was, read before anything moves.
2. `board_clock_chain`, with confidence `nidaq_chain`: the row's `board_time_us`
   through the link whose `bootId` equals its `board_boot_id` gives
   `board_ni_seconds`, and `cameraNidaqAlignment.niToHost` of that gives
   `event_perf_time`. `frame_id` and the other frame columns go by that time.
3. `board_clock_affine`, with confidence `board_timestamp`: the board's TIME_SYNC
   model.
4. `host_receive_perf_time`, with confidence `host_timestamp`.

`perf_time`, `offset_seconds`, `host_receive_*`, `board_time_us` and `board_aligned_*`
are never overwritten, so the raw evidence stays beside the moved time. Which rows
a session holds, and their order, go by the captured `perf_time`, so a row moved to
just outside the boundary stays. `device.csv`, `io_digital.csv`, `pressure.csv` and
`io_analog.h5` all work this way. `pressure.csv` has `event_perf_time` and
`board_ni_seconds` and no method column: a filled `board_ni_seconds` says the sample
is on the chain. Its last column, `board_boot_id` (blank where the board gave none),
names the boot the sample's `board_time_us` is of, so the chain time can be worked
out again from the file and `alignment.json`. Its `nidaq_sample_index` still names the NI sample of `perf_time`.

The chain never extrapolates. A row keeps its tier unless all of these hold:

- It has a board time. A pellet on firmware v2.3.0 sends no timing trailers, so
  its rows and pressure samples have none, are left as they were, and are not
  counted.
- Its boot has a link: the timekeeper boot in use, or a board with a valid `toNi`.
  One timekeeper boot is used, so after a mid-session timekeeper reset the rows of
  the other boot keep their tier. A boot id two boards report has no link, since a
  row names only its boot.
- It is inside the evidence. For the timekeeper that is `timekeeper.toNi`'s span.
  For a board it is the `toTimekeeper` span, the claps, cut to the board times the
  timekeeper's span covers: a clap after the last barcode is evidence for the
  board's link and none for the timekeeper's. `toNi`'s own table runs past both.

Nothing moves when `status` is not `fitted`, when the session has no valid NI-to-host
fit, or when any board's `toneCrossCheck.meetsTarget` is false. A `meetsTarget` of
`null`, no tone judged, does not stop it, and `crossChecked` says so.

`boardClockChain.applied` is `{applied, reason, rows, skippedNoLink,
skippedOutsideSpan, crossChecked}`. `reason` says why nothing moved, and is empty
when `applied` is true. `rows` is the `device.csv` rows moved; `skippedNoLink` and
`skippedOutsideSpan` are its rows with a board time that stayed, for those two
reasons. All three are 0 when nothing was applied, and none counts the IO or pressure
streams, whose own `board_ni_seconds` columns show row by row what happened.
`crossChecked` is true when at least one board's tones were judged and met the
target; `enoughTonesForAcceptance` on that board says whether there were enough. 

`alignment.json` has `schemaVersion` 5 in a session with IO modules and 4 in any other.
Schema 5 is schema 4 with `applied`, `ioModule` and `streams.io_digital`, and it tells a
reader that `event_perf_time` can be the chain's.

`status` is `fitted` when the timekeeper-to-NI link was made, and `unavailable`
with a `reason` when it was not. It says nothing about a board: a board is usable
only when its own `toNi` is valid, and `boards` is empty when no board reported
the timekeeper's claps. Every record has the same top-level keys whatever its
status; `niTime` and `timekeeper` are `null` when no timekeeper could be
identified, and `pairing` is `null` until the pairing rule is known. The
reasons:

- `no SYNC_BARCODE reports: no timekeeper was on the bus`, or `N SYNC_BARCODE
  reports, none stamped physical_start: no usable timekeeper`.
- `SYNC_BARCODE reports carry no tick`, or `no SYNC_BARCODE report was received
  within the NI recording's host span`.
- `the NI-DAQ recorded no barcode channel`, `the NI-DAQ sample rate is unknown`,
  `NI-DAQ rate N Hz is below the 5000 Hz a barcode needs`, or `NI-DAQ sample
  index (N samples) and barcode line (M) differ in length`.
- `ticks cannot be tied to a timekeeper boot without host time (spec section 9)`:
  the session has no valid NI-to-host fit and no usable host times of the first
  and last NI samples.
- `timekeeper to NI-DAQ: ...`: no barcode frames decoded (is the barcode line
  wired?), or none of the decoded frames matches a report (of the same tick and
  host time); a tie between timekeeper boots (or inside one) that pair the same
  number of frames. Those three name no timekeeper. Or, with a boot that paired
  frames, fewer than ten matched, or the fit's own reason (too few points, too
  short a span, too large a residual, a segment running backward); the
  timekeeper entry then keeps its decoded, rejected, matched and inconsistent
  frame counts.
- `board clock chain failed: <exception>`: the chain raised.

Finalization never fails because of the chain. If the chain raises, or its record
cannot be written as JSON (the writer rejects NaN and infinity and sorts keys),
the single `boardClockChain` record is replaced by an `unavailable` record whose
reason is `board clock chain failed: <exception>`; the exception is logged and
the session is written as usual. If the chain's record cannot be turned into event
times, or the mapper fails while the rows are moved, no row moves and
`applied.reason` is `board clock chain not applied: <exception>`; a failure on
the `io_analog.h5` blocks alone leaves those blocks at their tier, with a blank
`board_ni_seconds`, and is logged. Only synthetic captures have exercised the chain so far; end-to-end
validation needs an IO module on the bus.

`events.board_time` fails a row on the chain's tier unless `board_ni_seconds` is
finite, its confidence is `nidaq_chain`, it has a board time, and `event_perf_time`
is within 1 us of `cameraNidaqAlignment.niToHost(board_ni_seconds)`. The rule fails
those rows if `alignment.json` has no usable `niToHost`. It also fails a chain row
whose `event_perf_time` is more than 1 ms after its `host_receive_perf_time`: a
frame is not received before the event it reports, as the affine tier's transport
delay check says of that tier, and this needs no tone to be present. The 1 ms is the
NI-to-host fit's lateness and a board's link error; a wrong tick or boot is a second
out. On a chain row `estimated_transport_delay_seconds` is `host_receive_perf_time`
minus its `event_perf_time`, with or without a TIME_SYNC model, so a negative one is
this check's to judge and not the affine tier's, whose bound is the TIME_SYNC model's
uncertainty. `io_module.streams` makes the first two of these checks (finite NI seconds, and
the `niToHost` agreement) on the chain rows of `io_digital.csv`, which has no receive
time or confidence column of its own.

`events.board_time` judges each board boot's rows in that boot's sequence order,
not in `device.csv` order. Rows are in `perf_time` order, where an aligned
board-timed row sits at its event time, and an `observed` or `physical_start`
event precedes the frame that reports it, so a healthy board's rows are not in
its sequence order. The rule used to read them in file order and could report a
sequence or clock moving backward that never did. It now groups rows by
`board_boot_id` and sorts each group by `board_sequence`. A repeated sequence is
an error. *Board clock moved backward* is an error only among `tx_queue` rows,
with 1 ms of tolerance, because only queue stamps are taken in queue order. A
sequence can no longer be seen to move backward, so that error is no longer
reported.

Loss is not read from the sequence numbers of the rows, because `device.csv`
holds only some of the frames a board numbers. The pellet board's pressure
readings go to `pressure.csv`, and a no-op frame (the timekeeper's own
`SYNC_CLAP`, a door sensor or a temperature and humidity reading) is never a
row, yet each used a sequence number, so the rows of a healthy board skip
numbers. The rule once counted those skips as lost messages: 59 warnings over 60
healthy timekeeper ticks. The host's sequence tracker, one per board, sees every
frame that carries a timing trailer, and its verdict on each recorded frame is
the `board_sequence_status_json` column. A row whose `gap` there is above zero is
a warning (*row N: K board message(s) missing*) that names the row of the frame
that revealed the loss. A file without the column, or a cell that cannot be read,
counts no loss.

A row can only show a loss that surfaced on a frame the recorder wrote as a row.
A loss is shown by whichever frame follows it, which is often a pressure reading
(about 166 a second) or a no-op frame, and neither is a row. So the recorder also
keeps, for each board boot, the tracker's running total of missing messages
(`gap_total` in the same JSON) from the first frame it saw after the session
began to the last, over every frame whether or not it was recorded, and writes it
as `alignment.json` `boardSequenceGaps`, `[{"bootId": N, "missing": K}, ...]`,
one entry per boot seen. `schemaVersion` stays 4; the field is additive, and
older sessions, earlier schema-4 ones included, do not have it.
`events.board_time` warns for each boot whose
`missing` is above zero (*board boot N: the live tracker counted K missing
message(s) this session*), ahead of the per-row warnings. That is the same loss
counted over the whole session, not an addition to the per-row ones. A loss shown
on the first frame the recorder saw of a boot is not counted, because it may have
come before the session; and a loss on the last frames before the recorder stops
may be missed.

### NI delivery calibration (`nidaqStream.deliveryCalibration`)

The camera-latch pairing is rated against where its residual should sit on this
rig: the NI-to-host fit's delivery floor (how late the fit maps the sample
clock, which nothing in a session measures) plus the camera's own stamp offset,
minus the exposure. `nidaqStream.deliveryCalibration` holds that offset
(`offsetSeconds`) and its spread between sessions (`spreadSeconds`), with what
the calibration covered. Without it the latch match is refused on every session
and the anchor falls to the arrival match (`ambiguous_hardware_edge`; the
latency record pairs by host arrival, `mixed`). See `alignment.json` above.

`src/reachaq/hardware/calibrate_ni_delivery.py` measures it with a loopback:

1. With reachAQ and SpinView closed, connect a BNC cable from an unused analog
   output to an unused analog input of the NI stream's board (christielab10:
   the 6221's AO 0 to AI 6 on the BNC-2090A, with the AI 6 / AI 14 switch at SE).
   Nothing else may be connected to either.
2. Run, as the operator, from the repository root:

   ```bash
   conda run --no-capture-output -n reachaq python -m reachaq.hardware.calibrate_ni_delivery \
       --ao PXI1Slot5/ao0 --ai PXI1Slot5/ai6
   ```

   It refuses to start while reachAQ or SpinView is running, or when the input does
   not follow the output (a missing cable, or the input's switch at DIFF). It
   then records 18 isolated sessions of 120 s, about 50 minutes: display
   refresh 60, 120, 144, 165, 200 and 240 Hz (the NI read size) at 50, 100 and
   150 fps, at the live exposure. Each runs from a scratch copy of the configuration with
   CAN, the pellet controller and the laser off, under `--out`, while the output
   steps at random times. `--refresh`, `--fps`, `--exposure-us`, `--passes` and
   `--seconds` change the plan.
3. It prints a table per session: the fit's delivery floor L, the residual, and
   residual + exposure (D). A session whose fit is half an NI read late or more,
   whose latch pairing is not where the NI edges are, slips or rests on a latch
   map too uncertain to choose transitions by, is left out and named, and so is
   one the other sessions' prediction band cannot hold. The mean and standard
   deviation of D over the rest, with the number of sessions, are the
   calibration (at least two sessions); the gate scales the spread by Student's
   t for that number.
4. Add `--write` to put it into `~/reachAQ/system_configuration.yaml`. The file
   is copied to `system_configuration_before_delivery_calibration_<time>.yaml`
   first and only changed after every session has finished; without `--write`
   nothing outside `--out` is changed. Then remove the cable.

Calibrate again after changing the NI board, the reach cameras, their USB
attachment or the host, since any of them moves the floor or the stamp offset.
christielab10, 2026-11-13: L 0.19-0.28 ms at NI reads of 42-167 samples (display
refresh 60-240 Hz), D 0.277 ms with 0.029 ms between 18 sessions. A `nidaq.h5`
from before `block_newest_read_start_index` fits a whole NI read late at display
refresh of 200 Hz or more, and its latch pairing is then refused by the band.

## Storage, discovery, and safe hardware boundaries

Record preflight performs a real write, flush, `fsync`, and removal probe on the
target session filesystem. It reports free bytes and projected maximum recording
minutes from configured camera/NI demand; configured duration is capped at two
hours. Recording monitors free space and observed write rate at low cadence,
warns once below 30 and 10 projected minutes, and requests normal Stop below one
minute. Low space never invokes Abort.

Camera discovery runs in a disposable process with a deadline. SDK/import/load
failure is reported separately from a successful discovery that found zero
cameras and includes the first exception, backend/stage, and elapsed time.
Discovery failure affects only camera state. Animal JSON loading is likewise
isolated per file: valid animals remain available, malformed/unsupported files
are listed as skipped without modification, and duplicate UUIDs remain a hard
conflict.

Pellet-board connection and CAN recovery apply acknowledged motor configuration,
home X/Y/Z, then detach both pellet servos. Connection never attaches/releases
the cover or pellet mechanism. Normal LOAD/COVER/RELEASE operations retain their
on-demand servo behavior. Stop, automatic Stop, and Abort request home after the
stream boundary when the board is Ready; failure is logged but cannot prevent
save/deletion.

CAN recovery retains the first diagnostic failure, but only transport and
acknowledgement domains own recovery. Every run has a generation; a stale run
cannot publish Ready or replace a reader still alive. Recovery never replays a
non-idempotent in-flight motor command. Each command retains an explicit pending,
acknowledged, failed, unknown, cancelled, or timed-out outcome; transport loss marks
an in-flight non-idempotent operation unknown rather than treating disappearance from
the pending map as success. Generic unhandled exceptions do not
reset CAN, command motion, stop an active recording, or disconnect unrelated
hardware.

Preferences/configuration is locked outside session `Ready`, including an
already-open dialog. SoftMouse/RFID cache refreshes share one model-owned,
debounced background path; refresh requested during a session is deferred once,
and all widget updates return through the Qt thread. The event manager preserves
its public plugin/API contract while bounding its queue, producer wait, and
shutdown, and reports pending/failed delivery instead of hanging indefinitely.
Configuration mutations and subject/protocol selection also share the lifecycle
command boundary, preventing a Record preflight/allocation race while the public
state is still Ready. Future inactive protocol rows remain independently editable.

The desktop launcher locks through a user-owned mode-0700 runtime directory and
does not truncate a predictable file under `/tmp`. Calibration cleanup accepts
only resolved, non-symlink generated child directories under the selected
calibration root. Repeated Ctrl-C targets only reachAQ and explicitly registered
child processes; it never signals a presumed process group.

Event saturation retains exact-once session/trial lifecycle events in a bounded
publisher outbox. If shutdown times out inside a plugin, the existing manager remains
the singleton until its worker actually exits; reachAQ never creates a second manager
that could reorder delivery against the live worker.

### IO module outputs: what stops the heartbeat

An IO module's firmware switches every power output off 2 s after the last
`HEARTBEAT` it saw. reachAQ never sends those from a Python thread: the
transport holds a lease on a SocketCAN BCM task, and the kernel sends one
`HEARTBEAT` every 0.5 s (`HEARTBEAT_PERIOD_S`) for 3.0 s (`HEARTBEAT_LEASE_S`)
after each renewal. The supervisor thread renews the lease every 1.0 s
(`HEARTBEAT_RENEW_S`), and only while the module and both CAN threads are alive,
so anything that stops it stops the frames, and the board then turns the outputs
off by itself.

"Off within" counts from the event and excludes the firmware's up-to-6.5 ms wait for TIM1's next update. Any row can take up to 1.09 s longer if the board itself hangs at that moment (README, Fault safety).

| Event | Noticed by | Host action | Off within |
|---|---|---|---|
| Per-call deadline passes (protocol hung, UI wedged) | Supervisor | Send duty 0, up to 3 tries at 0.25 s; if none is acked, stop the lease, go FAILED, and refuse non-zero (`no_echo`, no lease started) until an off is acked or the boot changes | At the ack; else 0.75 s of tries, then the lease stops, then 2 s: 2.75 s |
| Caller turns everything to 0 | Ack | Stop the lease after 30 s idle | At the ack |
| `estop()` from any thread | Caller | Latch, stop the lease, send `ESTOP(1)` 3 times to the module's own address, refuse arming and read FAILED "IO module in ESTOP" until `release_estop()` | About 30 ms if a frame lands; else 2 s |
| CAN failure, safety shutdown | `HardwareModel._on_can_failure` | `all_power_off`, stop the lease, on a thread of its own. The teardown that stops a moving stage waits at most 0.1 s for it | 2 s |
| System Mode stops | `AppModel.capture_stop` | `all_power_off`, stop the lease. The CAN connection stays open in Idle | At the ack; else 2 s |
| `disconnect()` or `close()` | `CanDevice` | `all_power_off`, stop the lease, read every duty as 0, then close. Commands end as `disconnected` until the next connect; duty 0 still goes | 2 s |
| Reader or command thread stale 2 s | Supervisor, 2 on-time ticks | Stop the lease, FAILED | About 4.2 s |
| No frame from the module for 1 s | Supervisor, 2 on-time ticks | Stop the lease, FAILED "module silent" | Board state unknown; 2 s after its last heartbeat |
| Board says `-ETIMEDOUT`, or heartbeat echoes more than 1.9 s apart in board time | Reader | Mark every duty 0, stop the lease, FAILED "outputs may be off". Never re-assert | At most 2 s |
| New `boot_id` | Reader | Mark every duty 0, stop the lease, report. Never re-assert | Off at boot |
| `-EIO` | Result | Latch `board_fault`, stop the lease, refuse non-zero until the boot changes | Already refused |
| Python stuck (GIL, deadlock), supervisor stuck | Kernel | Renewals stop, count runs out | 3 s + 2 s = 5 s |
| Process death | Kernel | Socket closes, cyclic op removed | 2 s |
| Bus off | Firmware | Frames cannot arrive | 2 s |

A UI stall or a slow recorder appears nowhere above: neither is in the control path. A whole-process Python stall under about 5 s changes nothing on the board. A longer one switches the outputs off, and when Python resumes, the echo gap reports it.

**ESTOP on a shared bus.** Every board obeys a broadcast `ESTOP`: the pellet stops and
latches its steppers, and an IO module switches its power outputs off and refuses new
ones. Pellet 2.4.0's `STEPPER_STOP` reaches the pellet only. The stops work like this:

- **Every pellet stop also stops the IO modules.** That covers the operator's STOP, the
  app's own stops (a missed or refused move, a fault, a command loop that failed), the
  stop of a disconnect during a move, and the stop written on reconnect for one the dead
  bus did not take. Right after the pellet's frame, or its failed write, the host latches
  every module, reads its duties as 0, stops its lease, and sends each module its own
  `ESTOP` three times, 20 ms apart, on a thread of its own. With no module heard from yet,
  addresses 8 to 11 each get one. None of it waits for the bus or for an ack, and none of
  it comes before the pellet's frame. A module first heard from later, or on the new
  connection of a CAN recovery, starts stopped. The quiet `STEPPER_STOP` of every teardown
  with nothing moving is not a stop: the disconnect turns the outputs off anyway.

- An IO module's `ESTOP` and its release go to that module's address, or to each of
  addresses 8 to 11 when no module has been heard from. They never reach the pellet, so
  they cannot stop its stage or release one the host has stopped.
- The pellet's `ESTOP` and its release stay broadcasts.
- The pellet's release, `ESTOP(0)`, is written before the operator's Home and before the
  home of a connect or recovery, so when the pellet's stop is cleared. It takes every
  module out of its ESTOP too. A release that is dropped because the stage was stopped
  again is never written, and the modules stay stopped. Nothing comes back on: the firmware
  keeps every duty at 0, and the host starts no lease and drops what was asked for
  before. An output needs a new command.
- A module stopped with the host's own `io_estop` stays stopped through a pellet
  release. The host keeps its latch and sends the module its `ESTOP` again. Only
  `io_release_estop` releases it.

Four details behind the table:

- The lease's last frame goes out 2.5 s after the last renewal, so the board
  reaches its 2 s timeout 4.5 s after it. The 5 s for a whole-process stall
  (3 s of lease and 2 s of timeout) has a margin of 0.5 s.
- `renew` restarts the task with `CyclicSendTask.start()`. `modify_data` does not
  extend the count in python-can 4.6.1, so a lease renewed that way would still
  run out.
- The rows "Reader or command thread stale 2 s" and "No frame from the module for
  1 s" are decided on two supervisor ticks in a row, each no more than 0.5 s after
  the one before (`ON_TIME_TICK_S`). If the supervisor's ticks stay more than 0.5 s
  apart, the thread gates do not decide, and the bound falls back to the per-call
  deadlines of the first row.
- A failure stays until a caller starts a new lease or the board resets. A tick posts
  a state carrying it before it clears it, however soon the caller went on, so the
  operator's row and the session's record both see it.

## Operator verification

1. Start with the PXI chassis powered and select System Mode Running.
2. Confirm all enabled domains are Ready and both reach previews are live.
3. Record for 30–60 seconds while generating several tone, laser, and CAN events.
   Plot only one NI-DAQ signal during this test.
4. Stop and wait for analysis. Confirm every enabled source exists in the source
   manifest, all configured NI-DAQ channels are present, and the session is
   complete.
5. Confirm reach cameras share the committed frame boundaries; NI sample indices
   are continuous; NI timestamps are strictly increasing; and camera/NI and
   tone/NI correlations are present and unambiguous where the corresponding
   physical lines are wired.
6. Confirm JSON, YAML, and `alignment.json` contain the same finite start
   boundary. Repeat three times and compare camera/NI offset stability.
7. Start a session and Abort. Confirm the session directory is removed, counts are
   zero, analysis does not run, and healthy previews remain active.
8. Stop System Mode, power off only the PXI chassis, and start again. Cameras
   should report their own results and continue preview if their physical
   trigger path is available; NI-DAQ/laser should fail independently and block
   Record. Power the chassis on and use the Hardware Status refresh/retry button;
   healthy cameras must not restart.

If cameras do not receive frames only while the chassis is off, inspect and
document the actual trigger, power, and ground wiring. NI-DAQ software
initialization does not itself trigger a camera. Camera timeout diagnostics
preserve the first PySpin exception, incomplete-image status, configured role,
serial, and effective trigger-node values; a later watchdog timeout must not be
treated as the root cause.

## Software verification

From the repository root:

```bash
conda run -n reachaq python -m pytest -q \
  tests/nidaq_channel_plan_test.py \
  tests/nidaq_sample_timeline_test.py \
  tests/nidaq_timing_test.py \
  tests/nidaq_port_configuration_dialog_test.py \
  tests/session_data_recorder_test.py \
  tests/subsystem_status_test.py \
  tests/test_app_model.py

conda run -n reachaq python -m pytest -q
```

Software tests validate the state machine, persistence and metadata schemas,
synthetic timing topologies, failure isolation, and queue behavior. They do not
replace the physical wiring and chassis acceptance steps above.
