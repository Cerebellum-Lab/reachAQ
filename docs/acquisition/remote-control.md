# Remote control: reachaq-ctl

`reachaq-ctl` runs the operator's features on a running reachAQ from a shell: capture, Record,
live 3D, the calibration library, Calibrate Coordinate System (DCS), Make 3D calibration,
Refresh Hardware, and the pellet stage. It needs no display, so it works over
`ssh christielab10`, for agents and for remote testing.

It is a client of the app's [local API](local-api.md). Each command runs inside the app, on the
same model code and guards as the GUI's button or menu item, so the result is the same whether
the operator GUI or a headless host is running:

- **The GUI is open:** `reachaq-ctl` drives it. The GUI follows the change: its status,
  calibration and stage panels update.
- **No app is running:** start a display-less host first. It takes the instance lock like the
  GUI and stays idle until `capture start`.

  ```bash
  reachaq-headless --start-mode idle -c ~/reachAQ/system_configuration.yaml &
  ```

Stop a headless host with Ctrl-C or `kill <pid>` (SIGTERM). A hang-up (SIGHUP) stops it the
same way, unless it was started with `nohup`. All three stop its camera, pose and NI-DAQ
processes. Never `kill -9` it: the spawned processes would stay behind holding the cameras and
`/dev/nipalk`.

If that happened, find them by `multiprocessing.spawn` in `ps`, not by `reachaq`, and kill them
by PID.

The client finds the instance through the local API's discovery record. When a `--simulate`
instance runs beside the rig's, pass `--instance rig` or `--instance simulated`. `--port`
skips discovery.

## Output and exit codes

Every command prints one JSON object on stdout:

```json
{"ok": true, "command": "stage.home", "result": "success", "data": {"sent": true, "token": "..."}, "error": null, "rigLock": "taken"}
```

On a refusal, `ok` is `false`, `result` is `failed`, and `error` has the reason, in the same
words the GUI uses. `watch` prints one event per line, in the local API's event format.

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | refused or failed |
| 2 | usage error, including a missing confirmation |
| 3 | no running instance, or several, or the app closed the connection during a long job |
| 4 | rig lock busy, or `--lock-held` with nothing holding it |
| 5 | no result within the timeout (the app may still be running the job; check `status`) |

## Safety

- **Confirmations.** Every command that can move the pellet stage needs `--confirm-motion`.
  - Capture start, Refresh Hardware and Record count as motion: connecting the pellet board
    homes the stage, and a session sends pellets.
  - Record and `pellet send` also need `--confirm-laser` when the selected protocol has a row
    with a stimulus: in a session, Send runs the row's trial, stimulus included.
  - The app checks the confirmations itself. A client that writes to the socket directly
    cannot skip them.
- **`stage stop` needs no confirmation.** It is the operator STOP (ESTOP), and only an
  operator Home releases it: Hardware Control ▸ Home, or `stage home`. With the pellet board
  disconnected it fails (exit 1, `"sent": false`), because a stage that was moving may still be,
  but `"recorded": true` says that the stop holds: the app does not home the stage until
  Refresh Hardware.
- **The app's own guards apply unchanged.** These include ESTOP, travel limits, axes needing
  a home, the presentation block, and a Ready session. Calibration and Record also refuse
  while another calibration or a session is running.
  - Home, Set and the pellet buttons follow Hardware Control's rule. They need the board
    connected, its connect finished, a firmware that accepts commands, and no command still
    in flight. They are also refused while 3D calibration or DCS runs, and while a session
    arms, stops or aborts.
  - `stage stop` stops the stage only. The GUI's STOP also puts the laser out.
  - Capture start and stop follow System Mode's rule: a Ready session, Idle or Running, and
    no hardware refresh running. The app's own capture start refuses during a refresh too,
    whoever asks.
  - One long job runs at a time (capture, refresh, DCS, 3D calibration). A second one is
    refused while the first runs.
  - `stage set` checks all three axes against the travel before it sends anything. If the
    board refuses a later axis, for example after a STOP, the reply names the axes already
    sent: set again.
- **The rig lock.** Commands that change anything take the rig exclusive lock
  `/tmp/reachaq-rig-exclusive.lock` (`flock -n`) for as long as they run, and exit 4 when
  something else holds it.
  - In a sequence already wrapped in `flock`, pass `--lock-held`. The lock is then checked
    to be held, not taken.
  - Read-only commands never take the lock: `instances`, `status`, `watch` and `calib list`.
  - Neither do the stops, `stage stop` and `record stop`. A `calib make3d` holds the lock for
    as long as the stage moves, and its ESTOP must still go through.
  - The lock lasts as long as `reachaq-ctl` runs, so it waits for a long job (capture,
    refresh, DCS, 3D calibration) until the job ends.
    - The first Ctrl-C only says the job is still running; a second one leaves.
    - `--timeout` gives up after that many seconds (exit 5).
    - Either way out releases the lock while the app may still be running the job. Check
      with `status`; `stage stop` halts motion.

  ```bash
  flock -n /tmp/reachaq-rig-exclusive.lock sh -c '
    reachaq-ctl capture start --confirm-motion --lock-held &&
    reachaq-ctl pellet send --confirm-motion --lock-held &&
    reachaq-ctl calib dcs --overwrite --confirm-motion --lock-held'
  ```

- **The flags say the caller confirmed.** They do not replace a person at the rig checking
  that the stage is clear before it moves.

## Commands

| Command | Confirmation | Does |
|---|---|---|
| `instances` | - | The running instances with a local API (pid, port, simulated). |
| `status` | - | Status, plus: active calibration, live 3D, DCS state and stale reason, stage position and SET position, ESTOP, axes needing home, pending commands, recording blockers. |
| `watch [--kind NAME]... [--until NAME] [--count N] [--timeout S]` | - | The app's events as JSON lines. `--until` exits 0 on that event, or 5 if `--timeout` passes first. |
| `capture start` / `capture stop` | start: motion | System Mode Running / Idle. Stop is refused while a session is not Ready. |
| `hardware refresh` | motion | Refresh Hardware: retries the failed subsystems while running, rebinds everything while idle. One refresh at a time, whether the GUI or the API asked. The GUI disables Run and its hardware actions while it runs. It is refused during Edit DAQ Ports' NI-DAQ discovery, and Edit DAQ Ports waits for it. |
| `record start [--accept-setup-difference]` / `record stop` | start: motion (+ laser) | Record. When the recording cameras differ from the active calibration, or the reference-image check finds one moved, it is refused with the details unless `--accept-setup-difference` is given (the GUI asks "Record anyway?"). The check uses each camera's newest frame, so it works without the GUI. |
| `live3d on` / `live3d off` | - | As Preferences. |
| `calib list` | - | The calibration library's entries. |
| `calib activate ID` | - | Sets a library entry active (recorded as by `reachaq-ctl:<user>`). |
| `calib dcs [--duration S] [--output PATH] [--overwrite] [--dry-run]` | motion | Sets the spoon arm and the cap, runs Calibrate Coordinate System, then saves and applies it. See below. `--dry-run` sets the arms, captures and checks only: it saves and posts nothing and prints the numbers. |
| `calib make3d [--cameras a,b,c] [--move-list handwritten\|scout] [--rescout] [--accept-scout-advice] [--activate never\|if-pass\|always]` | motion | Make 3D calibration. See below. |
| `stage stop` | none | ESTOP every axis now. |
| `stage home` | motion | Hardware Control ▸ Home. After a STOP it releases the latch. |
| `stage set X Y Z [--dcs]` | motion | Sets the send position, as Hardware Control's Set buttons do. Values are in motor mm, 0 to 35. With `--dcs` they are DCS mm, which needs a valid, current coordinate system. It only stores the position: nothing moves until `pellet send`. The board's acknowledgement is not arrival either; `status` shows `position` once the stage stops. |
| `pellet load\|send\|retract\|release\|cover` | motion | The Compound Move buttons. |

`--timeout S` sets how long a command waits for its result. By default a command waits 30 s,
and a long job (capture, refresh, `calib dcs`, `calib make3d`) waits until it ends.

### Calibrate Coordinate System

`calib dcs` does what Tools → Calibrate Coordinate System does:

1. Sets the spoon arm and the cap (see "The arms" below).
2. Captures the diamond-to-triangle offset for `--duration` seconds (3 by default, at most
   60). The 30 s timeout ends it early when too few offsets come. With a format-3 calibration
   the markers are measured in the camera frames, not by the pose model (see "How DCS finds
   the markers" below); older calibrations use live pose.
3. Checks the capture (see "The DCS checks" below). A refusal names the check that failed,
   and the JSON's `data.stats` gives the capture's numbers. A result has them too.
4. Saves the configuration beside the active 3D calibration.
5. Reloads that calibration, so the DCS applies at once.

It needs:

- acquisition running;
- live inference on, for the live-pose path only (a legacy or format-2 calibration; start the host with `--live-inference` if the configuration has it off). With a format-3 calibration the markers are measured in the camera frames and live inference is not needed;
- live 3D on;
- an active 3D calibration;
- a valid DCS configuration loaded (a stale one is fine; this is how one is redone);
- the pellet presented, so the triangle is visible: run `pellet send` first.

The GUI first says that the arms will move and asks to go on; here `--confirm-motion` does that.
It also asks before replacing the DCS file and lets the operator pick another path. Here,
`--overwrite` replaces it and `--output` saves elsewhere. Without either, an existing file
is a refusal.

DCS moves the two arm servos and no stage axis. The code is
`src/reachaq/app/model/dcs_calibration.py`, which the GUI calls too.

#### The arms

The Triangle rides the spoon, so the offset is only right with the spoon arm where a delivery
has it. The servos are detached after the connect home, and a hand can push them: on
christielab10 (2026-12-17) a pushed spoon arm saved a Z offset of -5.64 mm instead of -1.71 mm,
and every check below passed. So each run, a dry run too, first:

1. moves the spoon arm to the last `load_arm` step of `load_pellet`;
2. opens the cap to the last `barrier_arm` step of `release_pellet`;
3. waits for each acknowledgement (10 s at most), then 1.5 s for the spoon to settle.

The angles come from the `move_config.yaml` loaded when the board connected (104 and 105 degrees
on christielab10), and the result gives them in `arms`. Automatic delivery is off meanwhile.
The cap stays open afterwards, until a Cover or a Load moves it or automatic delivery covers it.

The run is refused and nothing is saved, with the reason `ArmsNotSet`, when:

- the stage is stopped, also by a STOP pressed while the arms move or settle;
- the board is not connected and ready;
- `move_config.yaml` gives no usable angle, for example because the sequence ends with a
  `predefined` step for that arm, or there is no file;
- a move is refused or not acknowledged.

When the pellet is not presented by a Send the run is refused before the arms move. An
acknowledgement is the board's word, as for every servo move: the servos report no measured
angle, so an arm that is blocked is not detected.

#### How DCS finds the markers

On 2026-12-02 the live pose model put the Diamond and Triangle in empty background on
christielab10's views, 30-50 px from the markers. The markers are bright retro-reflective
shapes, so with a format-3 calibration DCS measures them directly in each live camera's
frames (`src/reachaq/inference/marker_locator.py`, `marker_triangulation.py`):

1. Each frame's bright blobs are cut at half their own peak above the local background, so
   the LED ring dimming or the rig opening does not move them. Each gets a sub-pixel centroid
   and the marker shapes it could be (diamond, triangle, star).
2. For each marker, the candidates of every live camera are triangulated together and
   reprojected. A combination passes when it reprojects within 3 px (1 px for two cameras).
   Of those, the brightest is the marker: the markers are the brightest objects in view.
   A combination must also have the marker's physical size (blob area at its depth): Diamond
   8-16 mm², Triangle 2.5-6.5 mm² (measured 11.2-12.6 and 3.8-5.4 on christielab10). A pellet
   on the spoon measures 4-6 mm², inside the Triangle's range, so shape is what keeps it out:
   a square fits a 4-gon and a triangle a 3-gon at about 1.0 of its area, a disc at 1.23 and
   1.53 or more. The 3-gon fit can collapse on a round blob (0.03-0.08 of its area, which let
   the pellet pass as the Triangle on christielab10); a fit below 1 is replaced by the smallest
   enclosing triangle's, about 1.65 for a disc.
3. Every live camera must agree. With one view unusable the marker is absent for that frame,
   because two views alone can agree on the wrong blobs.

   One exception, for the Triangle only: it rides the spoon, and at the delivery angle a camera
   can see its face edge-on. On christielab10 camera2 sees it as a sliver (aspect 3.0, solidity
   0.52) that no triangle rule accepts, so DCS got no Triangle in any frame after a Send. When
   every camera cannot agree, the Triangle is still found if two cameras see its face (within
   1 px, at its size) and each other camera shows an edge-on-looking blob (aspect at least 1.8
   or solidity at most 0.7) within 6 px of where that point projects. The confirming camera only
   says the Triangle is there: the point, residual and size come from the face-on cameras,
   because the sliver's centroid is not the face's (triangulating it moved the Triangle 0.34 mm).
   A round blob never confirms: the pellet passed the triangle rules in two views and was
   rejected only by this. After a Send on christielab10 the Triangle is then found in every
   frame, from camera3 and camera4 at 0.58 px, confirmed by camera2.

   Between the face-on and edge-on angles a camera can see the Triangle obliquely and still
   pass the shape test; its centroid is then off the face's and pulls the point. So a Triangle
   seen by three or more cameras must reproject within 1.3 px, not 3 px. Above that, the same
   blobs are kept, the two cameras that agree best give the point and the third confirms it.
   On christielab10 (calibration 64ad82d7) face-on 3-camera Triangles reproject at 0.81-1.13 px
   (the Diamond at 0.45-1.05 px) and oblique ones at 1.42-1.93 px.

On christielab10 (calibration 64ad82d7) both markers are found in all three cameras at
0.45/0.77 px residual and 2-8 µm frame to frame; dimming the frames to a third moves them by
less than 0.05 mm. At four times the live exposure the triangle saturates and blooms into
the pellet arm in two views, and it is reported missing (so DCS refuses with `LowDetection`)
rather than measured wrong; the diamond shifts by 0.08 mm. Run DCS at the live exposure.

The pose model plays no part in this DCS. The live 3D drift monitor still uses it, so until
the live model finds the markers, its diamond-to-triangle offsets will not match this DCS.

**Keep the drift actions off until the live model is retrained on the rig's markers.** The
drift monitor moves the stage only through home-on-excessive-drift, and both drift actions
have their own switch in the system configuration's behavior section:

| Key | Default | Set it to | What it does when on |
|---|---|---|---|
| `homeOnExcessiveDriftDistance.enabled` (Preferences toggle) | false | false | homes the stage when the measured drift passes `excessiveDistanceThreshold` |
| `pelletDelivery.autoCorrectMotorsDrift` | false | false | live motor drift correction (no GUI toggle; disabled in code) |

With both off and live 3D on, an untrained model only adds log noise. While the stage is at
the delivery position, `motor drift` errors are logged every 2 s, and so are diamond-coordinate
errors. Nothing moves.

#### Rollout on christielab10 (2026-12-02)

Do these in order, so that nothing runs on a bad drift signal:

1. Deploy v4.2.0 with `live3d: false`.
2. Merge feat/remote-ctl, then feat/dcs-marker-locator. Release and deploy.
3. Check that the drift actions are off: both keys above are `false` in
   `~/reachAQ/system_configuration.yaml`.
4. Switch live 3D on.
5. Run Calibrate Coordinate System with the marker locator, only on Ben's direct go for stage
   motion. Connecting homes the stage.
6. Record.

Switch the drift actions back on only once a model retrained on the v18 views tracks the
Diamond and the Triangle in every camera.

#### The DCS checks

With live pose, keypoint jitter is steady and unbiased. On christielab10 (2026-12-02, 1501 frames with the
stage still) it was 1-3.6 px in the 256 px model input, or 0.2-0.7 mm per frame in 3D, with
no outliers, while the mean was good to about 0.03 mm.

So the saved averages are judged by their standard error (per-frame stdev / sqrt(n)). The
per-frame spread is not the test: the gate before 2026-12-02, every per-frame stdev under
0.2 mm, refused every capture. The checks, in order, with their reason in the
`calibrationDcsFailed` event:

| Reason | Refused when |
|---|---|
| `CameraUnavailable` | the markers cannot be measured: fewer than two enabled, calibrated cameras, or a live camera handed over no frames (the reason names it) |
| `CaptureFailed` | measuring the markers failed during the capture (the reason says how; the app log has the traceback) |
| `MissingData` | fewer than 3 offsets or 10 diamond locations |
| `NotPresented` | the pellet machine was not presenting (after Send) when the capture started or ended. Deliveries go through Send, so DCS is measured in that state. The board reports the commanded position, not a measured one, so it cannot show where the stage really is: on christielab10 (2026-12-02) z sat more than 7 mm apart after different homes while reporting the same position |
| `LowDetection` | the markers were seen in less than half of the capture's pose frames |
| `ViewDisagreement` | the cameras do not agree on where the Diamond or the Triangle is: the median per-frame reprojection residual is above 2 px, more than half the frames are above 5 px, or a marker is in fewer than 2 cameras |
| `StageMoved` | the reported stage position spread more than 0.05 mm |
| `NoisyData` | a per-frame stdev above 2 mm (mis-detection, not jitter) |
| `Drift` | the offset or the diamond moved more than 0.2 mm between the capture's two halves, and by more than 3 times that shift's standard error |
| `NoisyData` | the standard error of the offset or of the diamond is above 0.05 mm; a longer `--duration` lowers it |

The limits are `DCS_*` in `dcs_calibration.py`.

The view check exists because the standard error cannot see a detection that is precise but
in the wrong place. On 2026-12-02 the live model put the Diamond and Triangle 30-50 px off the
markers at 0.98 confidence, and that capture's standard error was 0.023 mm. The check works
like this:

1. In each frame, each marker seen by 2 or more cameras is triangulated by the live 3D's
   N-view DLT and reprojected into those cameras.
2. The frame's residual is the largest distance, in live pixels (the 256 px live frames), over
   the views and both markers.
3. The capture passes when the median frame residual is at most 2 px. A frame above 5 px does
   not count as a detection, and more than half such frames is a refusal.

DLT spreads one camera's error over all three, so the residual is about a third of it: the
2 px limit refuses a single-camera error from about 6.5 px. With two cameras, an error along
the epipolar line does not show at all; a third camera catches it.

The limits were agreed with the marker-locator work. `data.stats.viewAgreement.frames` gives
the median, p95, max and the share above 5 px. `viewAgreement.markers` gives, for diagnosis,
each camera's residual from the point its median 2D points triangulate to.

Real markers reproject at 0.4-0.85 px over three views and 0.01-0.02 px over left and right;
those phantoms reprojected at 14-78 px and 5-8 px.

With only two views, an error along the epipolar line triangulates to another point and
reprojects exactly; a third camera sees it.

The check runs on any 2D marker source that fills `DcsSamples.points_2d`, one entry per frame
of `{camera: {"Diamond": (x, y), "Triangle": (x, y)}}`. A source that computes the per-frame
residuals itself (the marker locator) can give them in `DcsSamples.reprojection_px` instead. It is skipped, and says so in the
stats, when live 3D has no N-camera calibration (legacy or format 2) or no 2D points were
recorded.

### Make 3D calibration

`calib make3d` needs System Mode Idle (`capture stop`). It moves the stage through the
waypoints.

- **Cameras.** `--cameras` takes the names; the default is every camera that can be
  calibrated. They are ordered as in the GUI: the configured primary first.
- **Scout advice.** The scout's advice (a camera saw too little of the board) cancels the run
  unless `--accept-scout-advice` is given.
- **Reference images** are never captured remotely, because someone has to remove the board.
- **Install.** A calibration that passes or warns is installed in the library:
  - `--activate never` (the default) keeps it there, not active. Review it, then
    `calib activate ID`.
  - `if-pass` activates it on a pass.
  - `always` activates it on a pass or a warn.
- **A failed calibration** is never installed from here. The GUI's "Install anyway" override
  stays an operator decision.
- **An activated calibration that cannot be loaded** is reported as a failure that asks for a
  restart, though it is installed and active. The GUI says the same.

The result includes the id, the verdict and the quality report text. The code is
`src/reachaq/app/model/calibration_3d_run.py`.

## Wire format

Each command is a `USER_DEFINED` request (local API command id 100):

- `customCommand` is the command's name (`stage.home`, `calib.dcs`, ...).
- `data` is a JSON object, with the confirmations in `data.confirm`:

```json
{"type": "request", "nonce": "h1", "command": "USER_DEFINED", "customCommand": "stage.home", "data": {"confirm": ["motion"]}}
```

Long jobs answer `pending_with_notification` first, then a second response with the same
nonce and the result in `data`. They are capture start and stop, hardware refresh, `calib dcs`
and `calib make3d`.

The commands, their confirmations and their handlers are in
`src/reachaq/app/model/remote_commands.py` (`COMMANDS`), and the client is
`src/reachaq/app/ctl.py`.

The older `START_ACQUISITION` command needs the same motion confirmation
(`"data": {"confirm": ["motion"]}`). `STOP_ACQUISITION` needs none. `reachaq-ctl` uses
`capture.start` and `capture.stop`.
