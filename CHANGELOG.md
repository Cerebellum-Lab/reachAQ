# Changelog

All notable changes to reachAQ are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Releases before 3.0.0 are not listed.

## [Unreleased]

### Fixed

- **A camera process that fails before its capture loop starts now reports FAILED.** When the
  recorder thread died early, the command thread set FAILED, the capture loop's start then wrote
  RUNNING over it, and the shutdown that followed wrote TERMINATED, so the parent saw a clean stop
  and the failure was only in the error text. FAILED is now final for that process: no later
  RUNNING, RECORDING or TERMINATED replaces it. A new camera process still starts INITIALIZED.

## [4.5.1] - 2026-12-21

### Fixed

- **An IO module digital ring that rolls over is reported once, as retention.** When a session
  outlived the IO module digital ring, the dropped older reads were counted under
  `retentionLimited` and also reported as a span with no reads from the session start ("board 8
  sent no digital reads from +0.000 s to ..."), which failed the session with a false cause. The
  spans with no reads are now measured from the oldest read kept when the ring has rolled; a real
  gap after it still fails the session. (Audit B13-03.)
- **Every stop writes the IO modules' TTL outputs low.** A TTL output set high stayed high
  through a pellet STOP, the IO modules' own ESTOP, the all-outputs-off of a session end or
  System Mode stop, and a disconnect, CAN failure or app exit: the firmware leaves TTL lines alone
  on ESTOP and on a lost heartbeat, and the host never wrote them. Each of these now writes every
  TTL output low, after the power outputs' ESTOP or offs. No app code drives a TTL line yet, and
  IO modules stay off by default. (Audit B13-02.)
- **Releasing the IO modules' own ESTOP no longer lifts a pellet stop's hold on them.**
  `HardwareModel.io_release_estop` sent `ESTOP(0)` to every module and cleared the pellet stop's
  latch while the pellet was still stopped, so the next power request turned an output on and a
  module first seen afterwards started unlatched. The release now ends only the host's own ESTOP:
  a module the pellet stop latched stays latched, refuses non-zero duties (`estop_latched`) and is
  sent no release frame, and a module first seen while the pellet is stopped starts latched, until
  the pellet's own release. Bench check 8 now also checks that the next request is refused.
  IO modules stay off by default. (Audit B13-01.)

## [4.5.0] - 2026-12-21

### Added

- **An always-on-top STOP window.** The small **reachAQ STOP** window stays on top of every
  reachAQ window, and its STOP takes clicks while any dialog is open, even when one dialog opens
  another. Before, an open prompt silently dropped STOP clicks: Qt blocks every window behind an
  application-modal dialog. The window cannot be closed while reachAQ runs. It reopens where it
  was left, saved as `ui/stop_window_position` once it is moved. (Audit B7-02.)
- **Stop laser in Laser Control.** It shows while a laser operation runs. A Run Pulse fired from
  its press is cancelled on its own, and the laser stays connected. An external-mode Run Pulse,
  a stim test or a calibration ramp is stopped as STOP stops the laser. (Audit B7-06.)

### Changed

- **STOP also puts the laser out.** Either STOP button now ESTOPs the pellet stage and then
  closes the laser controller the way System Mode's Stop closes it: shutters closed, any pulse,
  stim test or ramp cancelled, output at 0 V. LASER then reads Failed until Refresh Hardware or
  the next Run reopens it. A recording in progress is told the laser is gone. `reachaq-ctl stage
  stop` still stops the stage only. (Audit B7-06.)
- **Manual pellet commands follow the app's state.** Home, Set, Load, Send, Retract, Release and
  Cover are disabled, and refused by the local API, during 3D calibration and DCS, and while a
  session arms, stops or aborts. They stay available during a recording. (Audit B7-04.)
- **After STOP, or while an axis needs a home, the hardware panel's motion buttons are
  disabled.** Set, Load, Send, Retract, Release and Cover say why in their tooltip; Home, STOP
  and the position readout stay available. (Audit B7-07.)
- **The unused Start/Stop action is gone.** It was never on a toolbar or menu, so its Ctrl+R
  did nothing; System Mode is started from its combo box as before. (Audit B7-11.)
- **Offline 3D centres on the DCS or recorded camera offsets.** The session's own Diamond
  median replaced them; it is now used only for a session with no offsets recorded. Reach
  counts are unchanged, as reach detection is translation-invariant; `_centered3D.h5`
  coordinates move to the frame live 3D used. (Audit B9-03.)
- **A simulation and the live app refuse each other.** A `--simulate` run takes the rig's
  instance lock as well as its sim home's, and either one started while the other runs exits
  with status 3. (Audit B10-10.)
- **Starting System Mode closes the DAQ monitor**, releasing its lines and the paused NI input
  stream before the acquisition opens them. (Audit B11-15.)
- **Pulse trains.** A pulse as wide as its period, which made the whole train one continuous
  level, is refused by the Pulse Builder, Run Pulse and Test stim. A train that pulses for more
  than 5 s asks before it is saved, and before Run Pulse or Test stim first fires it; protocol
  trials do not ask. (Audit B12-02.)
- **An unknown delay preset in a cue interval profile is refused, naming it**, instead of
  running the published 4 s preset. (Audit B6-13.)

### Fixed

- **Motor Configuration Save in the pellet delivery tool keeps the motor's settings.** Save
  built a new configuration from the form, so it dropped the axis's travel limit and ack
  timeout (the host's travel clamp fell back to 36.5 mm until the next connect), and a Save made
  before the selected motor's settings were read back wrote the previous motor's values, or
  zeros. Save now starts from the configuration read back for that motor and changes only the
  fields edited in the form. It stays disabled until the read-back arrives, a late read-back for
  another motor is ignored, and a zero velocity, acceleration, homing velocity, micro step or
  steps/revolution value, or a servo minimum position not below its maximum, is refused with a
  message instead of being sent. A micro step value the list does not offer, such as 128, is
  shown and kept instead of making Save fail.
  (Audit B12-01.)
- **A refresh after animal metadata setup applies the new column mapping.** Running setup again
  (to fix the RFID, tag or name column, or to toggle skipping animals without an RFID) and then
  refreshing before the source file changed reported the cache as unchanged and kept the old
  mapping's RFIDs. The refresh now compares the records it read with the cached ones, so a new
  mapping replaces the cache; an unchanged file read through the same mapping is still skipped.
  The cache format is unchanged. (Audit B8-01.)
- **The pellet delivery tool updates its position and servo readouts on the GUI thread.** Board
  status arrives on the CAN message thread, and the Pellet Control spin boxes and the Pellet
  Status labels were set from there, which Qt does not allow and which can crash the tool or
  overwrite a value being typed. They are now handed to the GUI thread, as the main app does.
  (Audit B8-02.)
- **Pose training holds out whole recordings again for cameras named camera1..N.** The
  held-out split grouped frames by recording only for cameras named left, right or `…Cam`, so
  with `camera1`/`camera2` one camera of a recording could be held out while the other trained.
  The held-out median and detection rate were then optimistic. Frames are now grouped by
  recording for numbered cameras too. A dataset saved with one session per camera is regrouped
  when it is opened, and a held-out camera holds out its whole recording. Held-out scores of
  new runs can therefore differ from earlier runs, and a paused run on such a dataset cannot be
  resumed. Stored frames do not move, and the dataset files stay readable by earlier versions.
  (Audit B9-02.)
- **Reach segmentation reports when each pellet was really placed.** A pellet's `placed` frame
  was 0 for the first pellet and the previous pellet's loss frame for every later one. It is now
  the first frame of the placement. This changes `placed` in the session's `_pelletHistory.pickle`,
  plus `init` and `delay_since_presented` of the pellet events that are not reaches (the
  intersession `other_events`). The reach search and the drop check still use the windows they
  used before, so counts and reach events are unchanged. The one exception: the first pellet's
  reach search no longer starts at frame -20, which read the session's last frames. On 31
  recorded sessions this added reaches in 2 sessions and changed 1 consumed pellet. Earlier
  sessions can be re-segmented to get the corrected frames. (Audit B9-01.)
- **Session validation no longer fails a session with a retried trial.** `trials.lifecycle`
  counted one pellet presented per acknowledged attempt, while the recorded trial summary counts
  each trial once and leaves out attempts that ended in a hardware error. A session with a
  pellet-missing retry, or a hardware error after a pellet was presented, failed FAST and FULL
  validation although it was recorded correctly. The rule now counts as the summary does, and a
  summary that disagrees still fails. Re-validating such a session clears it. (Audit B10-01.)
- **Preferences applies a typed path when you finish editing it.** The data location, alternate
  device id, animal location, inference model and log location were applied on every keystroke:
  typing a data location made a project folder and a log file for every partial path, moved the
  app log each time and saved the configuration each time. They now apply on Return, when the
  field loses focus, or when a folder is picked with Select..., and only if the value changed.
  (Audit B11-01.)
- **Closing the detached Laser Control and Protocol window docks the panel.** Its close button
  only hid the window, and with it the Expand and Detach buttons, so the laser controls and the
  protocol editor were out of reach until a restart, which reopened the window detached. Closing
  the window now puts the panel back in the main window and remembers it as docked. (Audit
  B11-02.)
- **One camera late to a Stop no longer ends live inference's view of later recordings.** A
  live-inference camera reaching the end-of-recording hand-off more than 5 s after the others
  left the hand-off broken for the rest of the System Mode run: no later recording told live
  inference it had ended, so its live pose files were left open and those sessions saved
  incomplete. The other cameras now give up on the late one, log which camera it was
  (`camera N late to the end-of-recording hand-off`) and end the recording for live inference;
  the late camera hands off as soon as it arrives, and the next Stop works as before. A full
  recorder queue at Stop (a slow data disk) no longer skips that camera's hand-off.
- **Every watchdog timeout is handled.** With one watchdog already timed out, a second one -
  another camera, or the CAN reader or writer - was never handled: the camera was not stopped
  or marked failed, and no CAN recovery started. Each timeout is now handled when it happens.
- **The system configuration can no longer be left cut off by a failed save.** A full disk, a
  crash or a power cut during a save emptied `system_configuration.yaml`, and the next start ran
  unconfigured. Saves now write a temporary file, check it loads and then replace the file, so
  a failed save leaves the previous file. Each start also keeps a copy of the file it loaded as
  `system_configuration.yaml.bak`. The file's content is unchanged, so v4.4.0 and v4.3.2 still
  read it.
- **A bad pellet message no longer stops all later ones, and closing the app no longer hangs
  on it.** An error while handling a pellet ACK, refusal or firmware-version message ended the
  thread that delivers pellet messages: later positions, ACKs and refusals were dropped for the
  rest of the run, and closing the app then hung before it saved the preferences and
  configuration. The error is now logged and the next message handled, and closing waits at
  most 3 s for that thread.
- **Sessions recorded since v4.2.0 pass the validator's schema check.** The app writes
  `metadataSchemaVersion: 4`, but the session validator accepted only 2 and 3, so every new
  session failed `session.schema` ("Unsupported pre-release session schema"). It now accepts 4.
- **An unreadable `stimulus_profiles.json` is no longer overwritten by the next profile edit.**
  A file from a newer version (after a rollback), with an unknown field, or cut off, left the
  defaults in memory, and the first tone, laser or automatic-shift edit saved them over every
  stored profile. Edits are now refused while the file cannot be read, the Protocol tab shows
  the error, and a copy is kept as `stimulus_profiles.unreadable-<date>.json`.
- **`Sliding last X` automatic shift settles instead of oscillating.** Reaches made before a
  shift were applied again on top of it; each reach is now kept as an absolute hand position,
  using the target its trial ran at. `Legacy batch` results are unchanged.
- **Each pellet lane has its own automatic-shift history.** Left and right reach-derived rows
  sharing a policy shared one target, so a row could be presented at the other lane's position.
- **A camera whose video, writer and timestamp counts disagree is incomplete.** It was saved
  complete with a warning. The session is now incomplete and the operator sees **Camera
  recording incomplete**. No christielab10 recording since 2026-11-01 had a mismatch.
- **The automatic quick validation waits for a running manual validation** instead of being
  skipped with a log line; the session then gets its `validation/quick.json`. The validation
  state gains `queued_session_path`.
- **A firmware version with a build suffix is not the qualified release.** `2.4.0-dirty`,
  `-rc1` or `v2.4.0-3-g...` passed as `2.4.0`; they are now refused and shown as reported.
  Boards report three numbers, so released firmware is unaffected.
- **Compiling an experiment never replaces a protocol it did not make.** Creating or compiling
  an experiment whose identifier is taken by a hand-built protocol is refused.
- **One failing notification observer no longer stops the others.** A camera whose command
  queue had closed kept every later camera from getting ENABLE or DISABLE_RECORDING. An
  observer may now also add or remove observers, or post, without deadlocking.
- **"Frames acquired" and "% inferenced" follow the posed cameras**, not the 900 Hz stimCam in
  stimulation mode. Its dropped frames still count.
- **The bench stim test is refused unless the session is Ready.** It could fire while a
  session armed, stopped, analyzed or aborted.
- **A selected training plan hid STOP** and the hardware status. Hardware Control and Hardware
  Status now sit beside the plan's panels. (Audit B7-01.)
- **The expanded Laser and Protocol panel covered STOP.** It now ends above the hardware row.
  (Audit B7-03.)
- **A double-click on Send sent two pellets.** After a click, the manual commands stay disabled
  until the command shows as in progress, or for 1 s if it was refused. (Audit B7-05.)
- **Non-finite numbers are refused where they used to be taken.** A NaN or infinite stage
  target, laser voltage or pulse-train field, saved training-plan progress, stimulus trigger
  offset, recording duration limit or stop drain timeout is refused with an error instead of
  moving, firing or never triggering. A hand-edited stimulus trigger category whose `enabled` is
  not `true` or `false` (`"false"` counted as enabled), an automatic-shift `window_size` that is
  not a whole number, and a fractional `capture_binning`, `hbin` or `vbin` are refused rather
  than coerced. Files the app writes are unaffected. (Audit B2-06, B2-07, B2-11, B2-12, B5-14,
  B5-15, B5-32, B5-33, B5-35.)
- **An empty motor configuration file is refused with a clear error** instead of an unrelated
  one. (Audit B2-10.)
- **Pellet ACKs nobody is waiting for are passed on** to the other listeners instead of being
  swallowed while a command waits for its own. (Audit B2-05.)
- **An intertrial detection that cannot start ends that trial's analysis as failed** instead of
  leaving it waiting. (Audit B2-08.)
- **The NI-DAQ signal stream starts and stops cleanly.** A start while the worker is still
  stopping is refused with a warning (`... still stopping`); the startup timeout counts from the
  worker's launch; a worker that survives terminate is killed; worker log lines never block it.
  The level poll no longer opens the device while a stream is starting, the wiring test also
  stops a stream that is still starting, and a test tone that fails is reported instead of
  raised. (Audit B3-06, B3-11, B3-12, B3-13, B3-15,
  B3-16, B3-17.)
- **Turning a second laser trace on no longer replays samples into the first.** (Audit B3-07.)
- **`validate_laser_hardware` refuses to run beside the application**, as other hardware tools
  do. (Audit B3-18.)
- **NI-DAQ discovery and the channel plan.** A probe that cannot be started is a discovery error;
  a trigger readback on an output terminal is refused however its name is spelled (`/Dev1/...`
  or `dev1/...`); the monitor survey notes digital lines on ports it does not show. (Audit
  B3-19, B3-21, B3-22.)
- **Live pose.** A live pose older than the last one delivered is dropped instead of being
  passed on after the newer one. Setting the project no longer waits forever for a pose
  result process that died; it gives up after 10 s. A body part the pose model lacks is missing
  in live 3D instead of taking the last part's position. (Audit B4-05, B4-07, B4-10.)
- **A 3D calibration index with a field of the wrong type is skipped** like any damaged index,
  instead of stopping the search through the remaining ones. (Audit B4-08.)
- **Hardware status.** A GPU query that cannot be started shows as an error entry instead of
  escaping the hardware scan. (Audit B4-17.)
- **Tone 2's post-clear delay can no longer start before the block it follows** in unlocked cue
  timing, so Tone 2 could come up to 0.5 s early. (Audit B5-13.)
- **One unreadable posed-frames file loses only its own camera's count** in the session's exact
  counts. (Audit B5-16.)
- **A compiled experiment protocol names the experiment revision the compile saved**, the only
  one kept, not the one before it. (Audit B5-18.)
- **3D calibration capture.** A reference capture that fails part way leaves no reference
  images, so the calibration no longer ships one camera's while the log says there are none.
  Every capture teardown step runs and the cameras' configurations are always restored, and an
  error there no longer hides the capture's own. (Audit B5-19, B5-20.)
- **A physical pellet board reporting wire schema 0 is refused.** 0 is what an unanswered or
  undecoded capabilities report reads as; qualified boards report 1. The emulator is unaffected.
  A malformed firmware policy file is a clear error. (Audit B5-22, B5-36.)
- **The diamond coordinate check.** A NaN diamond position counts as invalid, and the "Could not
  ensure valid diamond position" check counts from the start of inference rather than firing on
  the first bad sample. (Audit B5-26.)
- **Session files on Windows.** Atomic session writes failed on Windows (`os.fsync` on a
  read-only handle). An interrupted write no longer leaves a hidden `.tmp` beside the file, and a
  directory sync that fails after the file is in place is a warning, not a failed write. (Audit
  B5-27, B5-28.)
- **A cut-off last line of a camera timestamp file is not counted as a row**, so the camera's
  counts disagree and the camera is recording incomplete, as for any other missing row. (Audit
  B5-30.)
- **A numbered video's processed-frames file carries its number** (`_processed_frames_1.txt`),
  as its timestamps file does. Recordings that overwrite, the normal case, are unchanged. (Audit
  B5-36.)
- **Local API.** A nonce still waiting for its reply is refused for a second request, and a
  reply that cannot be encoded is reported instead of dropped. The client keeps reading after a
  line that is not a JSON object and releases a finished nonce's queue. A coalesced repeat event
  is not sent to API clients twice. API discovery ignores records of another account and
  records without a start time. (Audit B6-05, B6-06, B6-20, B6-24, B6-25.)
- **Configuration.** An unknown setting names its section and key; nested keys load as
  written. Hardware switches must be `true` or `false`. Laser command limits and scales must be
  finite, and two lasers cannot share an output line. (Audit B6-07, B6-08, B6-09, B6-10, B6-21.)
- **An infinite cue interval is refused**, and an infinite delay tau falls back to the default.
  (Audit B6-13.)
- **A stopped pellet monitor keeps no pose samples.** (Audit B6-12.)
- **DCS and animal files are written atomically** and keep their permissions. (Audit B6-14.)
- **Logging and events.** A record never reaches a file handler that is being closed. An event
  posted while the event log closes is queued before the stop marker, goes to the hour file of
  its own time, and the CSV is opened with `newline=''`. (Audit B6-15, B6-17, B6-18, B6-19.)
- **Live queue.** A put without an index clears the slot's category; a shift target is dumped
  as an offset. (Audit B6-22, B6-23.)
- **Hardware panel and laser panel.** Motor feedback says STOPPED or NEEDS HOME and shows the
  real position. The laser footer says when a pulse leaves the shutter open. (Audit B7-08,
  B7-09.)
- **A stale Next or Previous phase action at the end of a plan does nothing.** (Audit B7-10.)
- **A malformed moved-camera settings file reverts the control** like an unwritable one.
  (Audit B7-14.)
- **Pose labelling follows the frame's width** as well as its height. (Audit B7-15.)
- **Latency analysis finds each CAN ack by binary search**, not a scan of every ack. The
  rebuild tool's help says the delivery override does not supply a missing exposure. (Audit
  B8-03, B8-06.)
- **Animal metadata.** A locked or busy registry cache is no longer moved aside as corrupt. A
  server database query that writes or holds a second statement is refused. The docs and the
  refresh command's help say a refresh replaces the cache a running app reads. (Audit B8-05,
  B8-07, B8-09.)
- **The pellet delivery test tool.** Disconnect clears a command whose ack never came; a motor
  configuration that cannot be loaded closes the connection; an unused import that failed on
  Windows is gone. The README says the tool has no STOP. (Audit B8-11, B8-12, B8-13, B8-14.)
- **The NI-DAQ wiring check** uses the app's CAN transport settings, and a failed read lowers
  the output it holds. The monitor's wiring button is disabled only when the check starts.
  (Audit B8-15, B8-18, B11-08.)
- **Reach segmentation and 3D preparation.** A reach's `delay_since_presented` counts from the
  first pellet presentation offset. Offline 3D warns when it pairs cameras by row because a
  file has no frame index, and when a camera has no recorded frame rate. A recorded-offsets file
  whose checksum does not match no longer stops the search for one that does. The reach-event,
  pellet-history and 3D files are written to a temporary file and renamed. (Audit B9-04, B9-07,
  B9-10, B9-14.)
- **Pose training.** The final weights and their sidecar are written to temporary files and
  renamed, so an interrupted save leaves the previous pair. A labelled image removed from the
  dataset is deleted when the dataset is saved, not at once, and adding it again keeps it. Revert
  asks before it discards the labels. (Audit B9-08, B9-09, B11-07.)
- **The multi-resolution calibration report says when stereo checks were not possible.**
  (Audit B10-04.)
- **An `inf` camera setting no longer stops the configuration save**; it is kept as written, as
  `nan` is. (Audit B10-07.)
- **Simulation.** `--simulate` help says that a `-c` configuration keeps its own cameras and data folder, and a simulation refuses to run in the
  rig's own configuration folder. (Audit B10-09, B10-11.)
- **SoftMouse over HTTPS.** The login follows redirects only to the same scheme and host, at
  most 10, and a 301-303 is followed with a GET without the password. (Audit B10-12, B10-13.)
- **DAQ ports.** A save keeps each board's breakout, independent mode can be saved, and a
  refused save says why. (Audit B11-03, B11-04.)
- **Settings dialogs.** Animal metadata setup reports a preferences save that fails. The
  behavior page's intertrial analysis switch can be changed only when Ready and is put back
  when the change is refused. Preferences shows a configured value outside the usual range
  instead of clamping it. A protocol library action that fails on disk is reported. (Audit
  B11-06, B11-09, B11-10, B11-12.)
- **NI delivery calibration.** The tool refuses any output the laser configuration drives
  (auxiliary and PMT shutter outputs too), however the name is spelled, and the jumper check
  returns its output to 0 V when a read fails. (Audit B12-03, B12-04.)
- **A laser kill test victim whose orchestrator died closes the output** in the sigterm and
  sigkill modes too, not after an hour. (Audit B12-05.)
- **Live overlay.** A part reported without a position this frame is hidden, not left at its
  last position, and a part outside the colour table keeps its colour across restarts. A
  camera frame whose width is not a multiple of 4 is no longer drawn sheared. (Audit B12-07,
  B12-08, B12-10.)
- **The training plan card is rebuilt when a plan reloads with other phases.** (Audit B12-09.)
- **Playback cameras loop at the end of the file** even when OpenCV's frame count estimate is
  wrong, and the frame rate estimate no longer divides by zero. (Audit B12-11.)
- **A numeric new-animal name cell reads as the ID does**: a whole number is `7`, not `7.0`.
  Numeric external ID cells keep importing as text. (Audit B8-10.)
- **The licence check parses SPDX AND/OR**, so an expression that ANDs in a GPL licence fails
  while an OR with an allowed option, such as PySide6's, passes. (Audit B12-12.)

## [4.4.0] - 2026-12-17

### Added

- **Host support for the CAN IO module**, off by default (`hardware.ioModuleEnabled`,
  SocketCAN only). It has not run against a real module yet, and the app has no controls for
  the outputs: they are reached through `HardwareModel.io_outputs`.
  - **Inputs.** A session records the module's digital reads (`streams/io_digital.csv`) and
    its 1 kHz analog inputs (`streams/io_analog.h5`). The new `io_module.streams` rule
    checks both. An enabled module that is missing or failed blocks Record. One that fails
    during a session does not stop it, but marks it incomplete.
  - **Outputs.** Every power output needs a maximum on-time, capped by
    `hardware.ioModulePowerMaxOnSeconds` (10 s). A heartbeat lease that the kernel sends and
    reachAQ renews keeps outputs on, so they go off by themselves if the app stalls or dies.
    They are also turned off when a session, System Mode or the CAN connection ends.
  - **Stops.** Every pellet stop also stops the module, the operator's STOP and the app's own
    stops alike, on every pellet firmware: right after the pellet's frame the host sends the
    module its own ESTOP and turns its heartbeat off. The module shows as in ESTOP until the
    pellet's stop is cleared by a Home or a reconnect, and no output then comes back on without
    a new command. The module's own ESTOP is addressed to it alone, so it never stops or releases
    the pellet stage. See `docs/rigs/io-module-bench-check.md`.
  - **Lost data.** 0.1 s or more of analog blocks missing, analog blocks the disk could not keep,
    or more than 1 s without a digital read makes the session incomplete. An IO file that cannot
    be written fails its own source, not the session's finalization.
  - **Event times.** With a module enabled, device events move to the NI-DAQ timeline where
    the board clock chain covers them, and the captured times stay. `alignment.json` is then
    schema 5, and `device.csv` and `pressure.csv` gain `board_ni_seconds` (`pressure.csv` also
    `board_boot_id`). Without a module these files keep schema 4 and their columns.

  See `docs/acquisition/session-recording-and-synchronization.md`.
- **A USV microphone channel can be validated** against the PXI-6221's single 250 kS/s analog
  input (`nidaqStream.usv`). Nothing records it yet.
- **The pause home is an option, off by default** (`pelletDelivery.homeOnPauseEnabled`). Until
  now, pausing the running algorithm always homed the pellet stage. The setting is written to
  `system_configuration.yaml` only when it is on. v4.3.2 refuses a file that has it, so turn it off
  before going back to v4.3.2.

### Changed

- **Calibrate Coordinate System sets the spoon arm and the cap before it measures**, from the GUI
  and `reachaq-ctl`, in a dry run too. The Triangle rides the spoon, and a spoon arm pushed by hand
  while its servo was off moved the saved Z offset by about 4 mm with every check passing. The
  angles come from `move_config.yaml`. The run is refused, saving nothing, when the stage is
  stopped, an angle cannot be determined, or a move is refused or not acknowledged. The GUI asks
  before the arms move, and **`reachaq-ctl calib dcs` now needs `--confirm-motion`**. See
  `docs/acquisition/remote-control.md`, "The arms".
- **The periodic pellet home comes between trials.** After 12 loads and retracts
  (`REACHAQ_LOAD_RETRACT_COUNT_FORCE_HOME`, `0` off) the stage was homed between a LOAD and its
  SEND, with the pellet on the spoon. It now comes before the next automatic LOAD, waits for the
  stage to be ready, is refused while a stop holds, and its token is tracked. The operator's
  Load never starts one.
- **No automatic pellet motion is tried while the stage is not ready.** While a stop holds
  (from the moment STOP is pressed) or an axis needs a home, the pellet machine no longer
  tries an automatic cover, release, retract or drift home; loads and sends already waited.
  Under a STOP it re-issued a refused RELEASE, COVER or RETRACT on every pose frame, with an
  ERROR and a traceback each time. It now logs one line when it stops and one when it resumes.
  A refused automatic cover, release or retract (by the board or the host) is held until the
  stage is ready again or a pellet command is acknowledged, with one warning.
- **Refresh Hardware restarts all the synchronized reach cameras together**, and live pose with
  them, when any one of them or live pose has failed. The previews of the healthy ones stop for
  several seconds. CAN, NI-DAQ, the laser and a healthy stimCam are left alone.
- **`qualify_pellet_firmware.py --skip-reboot` no longer passes.** The skipped reboot is in the
  record as a failed check, and the tool exits 1.

### Fixed

- **A hung NI-DAQ read is shown as a failed stream.** When the driver's read neither returned
  nor raised, the stream kept reading as running. It is now shown as failed after 2.5 s
  without samples, with an alert during a recording, which goes on. If samples resume, it reads
  as running again. The laser's own shutdown on a lost stream is unchanged.
- **A NI-DAQ worker killed in the middle of a write no longer spoils later streams.** Until
  reachAQ was restarted, every later stream delivered no samples to the graphs and the
  recording, and a laser feedback read or a cleared graph could wait for ever.
- **`qualify_laser_kill.py` no longer passes on a reader that saw nothing.** A reader on the
  wrong or an unplugged input reads 0 V, as a safe output does, and the tool said it was safe to
  reconnect. It now needs the commanded level seen at least once and at least one row with a
  verdict; a run of only refused-by-design rows fails.
- **`validate_can_hardware.py` stops the stage.** A home with no answer exited 0, and Ctrl-C
  during one left the stage moving. Both now stop it (STOP on pellet 2.4.0, otherwise ESTOP)
  before the bus closes, and fail. `version` and `discover` fail when nothing answers.
- **`qualify_pellet_firmware.py` no longer passes a check it did not make.** It refuses
  `--pulses` below 1, and fails when CAN health was not measured or when the board did not
  acknowledge a tone.
- **A lost pellet command no longer blocks automatic cycles.** When the CAN command loop gave
  up on a pellet command, or the CAN reader died, the pellet machine kept waiting for it, and
  after Refresh Hardware no automatic LOAD, SEND, cover or release ever ran again, with nothing
  shown. A command that ends without an acknowledgement or a refusal now ends in the pellet
  machine too, with a warning.
- **A protocol row's cover policy prepares on the first try.** When the cover had to move,
  the preparation queued the move and then failed ("Pellet trial was not sent"), and the
  retry passed without waiting for the move. It now waits for the cover's acknowledgement.
  See `docs/linux-install/runtime-configuration.md`, "Automatic pellet homes and automatic
  motion".
- **Live pose works after Refresh Hardware brings it back.** It came back on a queue that was
  already closed. No later recording closed its own live pose files, later sessions' poses
  were written into the first session's files, and poses could stay a frame behind.
- **Refresh Hardware no longer restarts one reach camera alone.** Its frame IDs then started
  again at 0 while the others ran on, so frames from different times were paired: live pose
  nearly stopped, and the session's videos were offset with nothing reported.
- **A session whose cameras are offset in time is no longer saved as synchronized.** At the end
  of a recording, each triggered camera's frame times are compared with the primary's. If frames
  with the same ID are more than half a frame apart for two seconds in a row, that camera fails
  synchronization and the alert says by how much. `streams/camera_alignment.json` gains
  `exposureOffsetSeconds` and `exposureMismatch`; older files are unchanged.
- **A full disk no longer stops live pose.** One failed write of the live pose files ended live
  pose until System Mode was restarted. Now only that recording's pose files stop. The session is
  marked incomplete, an alert says so, and the next recording writes its own files.
- **Live pose results that stop are reported.** A pose that raised an error ended its worker
  process, which was replaced for ever, and one that died while starting was never replaced. Now
  only that pose is lost, replacement stops after 8 deaths in 5 minutes, and an alert appears when
  no results arrive.

## [4.3.2] - 2026-12-08

### Added

- **File → Hardware → Re-home After CAN Failure**, on by default (`rehomeAfterCanFailure`). When
  the CAN connection is lost during a move on pellet 2.4.0, the recovery homes the stage by
  itself, so **the stage can move with nobody asking for it**. Off, it stays stopped until Refresh
  Hardware. An operator's STOP, every other stop, and pellet 2.3.1 always stay stopped. See
  `docs/linux-install/runtime-configuration.md`, "Pellet stage stop".

### Changed

- **A tone is never played twice.** When a tone's acknowledgement was lost it was sent again. The
  loss is now logged and recorded (`can_events`, stage `ack_lost`, kind `PLAY_TONE`) and the
  command goes on, as for a STIM pulse. If the command itself was lost, no tone is heard.

### Fixed

- **The laser's shutter closes when the NI input stream ends under a pulse.** A
  board-triggered pulse (Board STIM) runs on that stream's sample clock. If the stream
  failed while the laser was on, nothing ended the pulse, and the shutter could stay open
  for the 120 s arm window and more. The laser process now watches the stream itself: the
  shutter closes about 10 ms after a stream that died or was stopped, and within about
  0.5 s of one that stalls without an error. Recording goes on without the laser. The
  current trial is recorded as a hardware error, later board-triggered trials are held
  until the stream runs again, and the Laser status says why. Once triggered, an output
  must also end within its waveform plus 0.25 s. See
  `docs/acquisition/laser-process-safety.md`; the rig still needs
  `docs/rigs/christielab10-laser-stream-loss-bench.md`.
- **Test stim no longer reports a failed pulse as completed.**
- **The laser calibration ramp turns the laser off as soon as its output ends.** A ramp with
  an even number of samples ended on its last level, and the shutter stayed open and the
  command up until the input had been read: over 5 s if the input stalled. Every ramp now
  ends on the laser's minimum, and the shutter closes and the command resets before the
  input is waited for. The calibration points are computed from the same samples as before.
- **One failed laser command reset no longer blocks every later one.** A task whose channel
  could not be added stayed open and kept its name, so NI-DAQmx refused each later reset,
  the one at close included. Such a task is now closed.
- **A pellet STOP holds through a CAN recovery and a connect.** On pellet 2.4.0 an automatic
  recovery homed a stopped stage and cleared the stop, and on every firmware a STOP pressed
  during a connect was undone by it. Only a home or reconnect the operator starts after the stop
  now clears it. A recovery with the stage stopped sends no home (one exception, above): check
  the stage, then Refresh Hardware. See
  `docs/linux-install/runtime-configuration.md`, "Pellet stage stop".
- **STOP can be pressed while the pellet board is disconnected or reconnecting.** The button was
  greyed out then, and the dialog a lost connection opens blocked it. Nothing can be sent with no
  board, but the stop is recorded, written once a recovery is back, and holds until Refresh
  Hardware; a new alert says so, and `reachaq-ctl stage stop` too. Alert dialogs no longer block
  the main window.
- **No motion frame follows a STOP.** A sequence's next step could go out just after the STOP,
  which pellet 2.4.0 then ran, and the host forgot it.
- **A lost acknowledgement no longer reorders a pellet sequence.** When the ack of a servo or
  delay step was lost, the remaining steps ran before it was sent again, and the command was
  reported as done.
- **Pre-reveal intervals, delays and tones longer than 3 s work.** The host took their ack for
  lost while they ran: the pellet was revealed early, then the CAN connection failed. The limits
  on a pending command and on a protocol's tone now allow for their length too.
- **One failed CAN write no longer ends the command loop** when it was a sequence's first frame.
- **A move the board refused no longer shortens the next one's deadline**, which could stop a
  good move.
- **The pellet is no longer taken for the Triangle when its 3-gon fit collapses.** On a round
  blob OpenCV's polygon fit could shrink to a few percent of the blob's area, which passed the
  pellet as the Triangle in camera2 on christielab10 and gave a wrong 3-view fix at 2.9 px
  (12-03 pellet grid, position 08). Such a fit is now replaced by the smallest enclosing
  triangle's.
- **An oblique view no longer pulls the Triangle's point.** At some spoon angles christielab10's
  camera2 sees the Triangle obliquely yet still as a triangle, and it joined 3-view fixes at
  1.42-1.93 px that moved the point 0.32-0.47 mm (12-03 pellet grid, 21 of 135 frame sets). A
  Triangle over three or more cameras must now reproject within 1.3 px (face-on fixes measure
  0.81-1.13 px); above that the two cameras that agree best give the point and the third
  confirms it.

## [4.3.1] - 2026-12-04

### Fixed

- **DCS finds the Triangle after a Send.** At the delivery spoon angle christielab10's camera2
  sees the Triangle edge-on, so DCS, which needs every camera, got no Triangle and refused
  with `MissingData`. The Triangle is now also found when two cameras see its face and every
  other camera shows an edge-on blob where it projects; the point comes from the face-on
  cameras only. A round blob such as the pellet never confirms it. See
  `docs/acquisition/remote-control.md`, "How DCS finds the markers".

## [4.3.0] - 2026-12-03

### Added

- **`reachaq-ctl`** runs the operator's features on the running app from a shell, without
  the display, and prints JSON. It drives the open GUI or a
  `reachaq-headless --start-mode idle` host. The features are:
  - capture start and stop, Record, live 3D, and the calibration library;
  - Calibrate Coordinate System and Make 3D calibration;
  - Refresh Hardware, pellet stage STOP, Home and Set, and the pellet buttons.

  Each command runs in the app under the GUI's own guards:
  - **Confirmations.** Commands that can move the stage need `--confirm-motion`, and Record
    with a stimulus protocol also needs `--confirm-laser`. The app enforces both.
  - **Record** refuses a camera-setup difference unless it is accepted.
  - **The rig lock.** Commands that change anything take the rig exclusive lock.

  The local API's `USER_DEFINED` command carries them. Calibrate Coordinate System's capture
  and save now live in the model, and the GUI calls them there. See
  docs/acquisition/remote-control.md.

### Changed

- **Breaking (local API): `START_ACQUISITION` needs the motion confirmation.** A request
  must carry `"data": {"confirm": ["motion"]}`, because starting acquisition connects the
  pellet board, which homes the stage. Without it the request fails and nothing starts. A
  client that sent it bare must add the confirmation. `STOP_ACQUISITION` is unchanged.
- **Calibrate Coordinate System judges the averages it saves, not each frame.** Steady
  keypoint jitter (0.2-0.7 mm per frame on christielab10) made the old gate, every per-frame
  stdev under 0.2 mm, refuse every capture, although the mean was good to about 0.03 mm.
  The new checks:
  - each saved average must have a standard error of at most 0.05 mm;
  - the stage must stand still;
  - nothing may drift across the capture;
  - no frame may be far off (2 mm);
  - the markers must be seen in at least half of the frames;
  - the cameras must agree on where each marker is (ViewDisagreement): the median per-frame
    reprojection residual must be at most 2 px, and a frame above 5 px is a miss. This catches
    a model that puts the markers in the wrong place with confidence.

  A refusal says which check failed, with the numbers. See
  docs/acquisition/remote-control.md.
- **Calibrate Coordinate System measures the markers in the camera frames.** With a format-3
  calibration it no longer uses the pose model, which on christielab10 put the Diamond and
  Triangle 30-50 px off the markers. A classical locator finds them as bright shapes and
  keeps the candidates every live camera agrees on (residual 0.5-0.8 px, 2-8 µm frame to
  frame). A marker one camera cannot see properly is reported missing, not guessed. Legacy
  and format-2 calibrations still use live pose. See docs/acquisition/remote-control.md.
- `reachaq-headless` stops cleanly on SIGTERM and SIGHUP, as on Ctrl-C. Its camera, pose and
  NI-DAQ processes no longer outlive it.

## [4.2.0] - 2026-12-02

### Changed

- **Cameras are named camera1..N**, left to right as seen from behind the camera
  mount, from a serial-keyed `cameraOrder` in the system configuration (version
  60; version 59 still loads). Files, timing columns, metadata keys and all logic
  use the id; the old label becomes a display-only `nickname` ("camera2 ·
  camera4"). Preferences → Cameras confirms the order (and can suggest it from
  the active 3D calibration); an unconfirmed or changed order warns and never
  blocks Record. Session metadata is schema 4. ReachX v1.1.0 does not find
  sessions recorded after this change. See docs/rigs/christielab10-camera-ids-migration.md.
- Installer: a host outside the supported platform list is a warning naming
  what is outside it, and the install goes on; `REACHAQ_INSTALL_UNSUPPORTED` is
  gone. A platform check that cannot run still stops the install. Ubuntu 24.04
  joins 22.04 on the list, marked not yet validated: Spinnaker 3.2 has no 24.04
  package, so a 24.04 host needs a newer Spinnaker (see
  docs/linux-install/supported-platforms.md).
- Installer: cameras another process is using (Spinnaker loaded, or a running
  reachAQ app) are not enumerated; the camera check is a WARN naming the PIDs.
- Installer: the one-CUDA-runtime check also fails on CUDA, cuDNN or TensorRT
  libraries that conda packages put in the environment's `lib`, and the NVIDIA
  guide says why PyTorch's CUDA 12.8 is the one runtime. A missing Spinnaker
  download names the exact file the installer takes from it.

### Added

- Installer release mode: the installer of a GitHub release
  (`reachaq-installer-X.Y.Z.tar.gz`) downloads that release's wheels through
  the GitHub API with `REACHAQ_UPDATER_GITHUB_TOKEN`, verifies every file
  against the release's `SHA256SUMS` before installing anything, and installs
  them without a checkout; `tools/release/build_release.py` builds the
  release's files from a tag. The checkout install is unchanged and stays the
  one for lab rigs. See docs/linux-install/release-install.md.
- The pellet firmware compatibility list moved from
  `config/pellet-firmware-compatibility.yaml` to
  `src/reachaq/app/model/pellet-firmware-compatibility.yaml`, so a wheel
  install has it; edit it there. The simulation seeds its home from package
  data, and the NI wiring test runs as `python -m reachaq.hardware.verify_nidaq_wiring`.
- Live 3D over any 2 to 6 calibrated cameras of a format-3 calibration, whatever
  they are called and at any geometry, bound to the live queue by name. New
  per-rig settings in `calibrations/settings.yaml`: `live3dCameras` (an optional
  limit, 2-6; by default every calibrated live camera, with a warning above 3) and
  `liveSeen` (`all`, `any`, `majority` or `camera:<name>`; default `all`, the
  previous pellet and mouse behaviour; star, diamond and triangle follow it too), and `min3dCameras`
  (cameras a 3D point needs, 2-6, default 2; `--min-cameras` for offline
  analysis).
- Format-3 3D is in the calibration's motor frame, with no camera special. DCS
  configurations and offsets carry `frame: motor`; under a format-3 calibration an
  unmarked DCS is out of date and must be redone.
- Reach detection, and so the pellet shift, from every calibrated camera a
  session recorded, with a format-3 calibration: no cameras named left and right
  needed.
- `reachaq-export-reachx`: two cameras of any format-3 calibration as a ReachX
  calibration folder, exact in reachAQ's oriented frame.

- The pellet board's boot chain is read at connect on a board with capability
  bit 9 (pellet 2.4.0 `BOOT_CHAIN`, no motion) and exposed read-only as
  `HardwareModel.pellet_boot_chain` (stage 0 present, MCUboot valid, descriptor
  sequence, MCUboot SHA-256 prefix, running build number, read error). It is
  None for older firmware, a board without the stage-0 layout, or no answer.
- Manual pellet commands in Hardware Control (Set, Home, Load, Send, Retract,
  Release, Cover) work in Idle as well as in Running mode.

### Fixed

- A coordinate system measured against the active 3D calibration by an earlier
  version (no motor-frame marker) now says so when it is out of date, instead of
  claiming it was measured against a different calibration.
- The pellet-delivery tool no longer converts moves with an old or out-of-date
  coordinate system after a new 3D calibration. It takes the acquisition app's decision
  (same calibration and fit, frame and stage scale, a usable, fully valid file) at start,
  at every connect and before every move given in the coordinate system. Until DCS is redone, a move given in the coordinate system is
  refused with the app's reason; motor moves are still allowed.
- Live 3D with a legacy or format-2 calibration no longer triangulates the wrong
  cameras when the live queue's first two are not left and right; it is refused
  with a warning.
- **The installer no longer changes packages outside its own environment.**
  Python in the conda environment also saw the operator's user site
  (`~/.local`), so on a host where anything had been installed with
  `pip install --user`, the installer's pip counted those packages as present
  and uninstalled them from `~/.local` when it replaced them. That broke
  whatever else used them (on a test host, the GPU libraries of a user-site
  PyTorch). Both installers now set `PYTHONNOUSERSITE=1`. A host the installer
  already ran on may be missing `~/.local` packages: `pip list --user`, and
  reinstall what the other software needs.
- The desktop launcher step of the installer stops at a failed command and
  names it; before, a failed copy was passed over and the step reported PASS.
  A failed read of a pose extra or of the environment's `LD_LIBRARY_PATH` now
  stops the install with that reason too.
- Moves given in true mm now move the stage by that distance. This covers DCS moves,
  the animal's pellet position, lane offsets, the intersession shift and drift
  monitoring. Each one divides by the stage scale that the 3D calibration measured,
  which DCS records as `stage_scale` when it is measured. Before, the stage moved
  `motor_scale` times the distance: 1.5 % short on christielab10. A DCS file without
  `stage_scale` is out of date under a calibration that measures a scale, which blocks
  Record until DCS is redone, and the notice says so. A calibration whose scale is
  more than 10 % from 1 is refused for DCS and blocks Record until another 3D
  calibration is made or activated. With no usable DCS the intersession shift is
  refused. Code before this cannot read a DCS that holds `stage_scale`, so a rollback
  restores the pre-redo DCS. New calibrations record the per-axis `stage_axis_scale`
  from a per-view fit. A per-axis scale measured on the rig, `stage_axis_scale: [x, y, z]`
  in `calibrations/settings.yaml`, replaces the calibration's. christielab10's stage is
  1.5 % short on x and z but true on y, so its single calibration scale would over-drive y.
  An unreadable `calibrations/settings.yaml` now holds the DCS out of date, which blocks
  Record, instead of silently falling back to the calibration's scale. The app also
  refuses to write settings over such a file. A DCS file whose `stage_scale` is more
  than 10 % from 1 cannot be loaded, and under a legacy calibration a DCS recording a
  scale other than 1 is out of date. `stage_axis_scale` must be three plain numbers.
  Animal pellet positions saved in DCS are not migrated. After the DCS redo, each
  one lands about 1.5 % of its distance from the DCS reference away from where it
  used to: about 0.15 mm at 10 mm on christielab10.
- An ordered protocol no longer sends its DCS pellet targets to the motor unconverted
  while the coordinate system is held off (out of date, or live 3D off). Record is
  blocked for an ordered protocol in that state, and a trial is refused.
- With no coordinate system file, an ordered protocol sends motor positions only. A trial
  that uses a left or right lane, automatic positioning, a manual pellet shift, a
  training-plan pellet offset or an animal position given in the coordinate system is
  refused, and Record is blocked naming the trial and the part. Before, those values went
  to the motor unconverted (a y or z lane offset the wrong way). An animal position given
  in the coordinate system is kept and not sent (presentation, and so Record, is blocked
  until X, Y and Z are set or the animal is selected again with a usable coordinate
  system), instead of being reset to 0 and saved, and one in motor coordinates is used
  as it is instead of being reset to 0.
- A coordinate system file that cannot be used (a `stage_scale` out of bounds or null,
  a bad value, an old version, a value that is not finite) no longer stops the
  configuration from loading, and is not taken as no file: the coordinate system is held
  off as out of date, with the file and the error in the notice and, while live 3D is on,
  the Record blocker (ordered protocols are blocked either way), until the file is fixed or its backup restored and the configuration reloaded. Animal
  positions given in it are kept. A reloaded coordinate system reaches the stage only
  once it is known to fit the active 3D calibration.
- The 3D calibration capture defaults to 35 fps at 3000 µs exposure. These are the
  settings christielab10's calibration 758099ae was captured with. camera4 refuses the
  old 40 fps at full sensor (its maximum is 38.6 fps), so a capture that included it
  stopped at camera start.
- The pellet board no longer disconnects when System Mode stops, so it stays
  connected in Idle (as it already was after start-up) instead of reading as
  disconnected until the next start or Refresh Hardware. A move running at that
  Stop finishes under its deadline instead of being stopped (use STOP to halt
  it). Closing reachAQ now disconnects the board also when it is closed from
  Idle. Refresh Hardware reconnects (re-reading the motion configuration and
  homing); a System Mode start re-reads `motor_config.yaml` /
  `move_config.yaml` only when they changed, and then homes under them.
- No move, home or pellet sequence reaches the board until its connection has
  written the motion configuration and homed (`HardwareModel.pellet_ready`):
  Hardware Control, the pellet machine and the API were able to interleave with
  the connect HOME. A move or sequence with no motor configuration loaded is
  refused instead of unchecked.

## [4.1.0] - 2026-11-25

### Added

- Pellet firmware 2.4.0 (capability bit 9, `stepper_motion_safety`): every host
  stop is an all-axes `STEPPER_STOP` on such a board, ESTOP on 2.3.1; a STOP also
  goes out at every teardown. `STEPPER_FAULT` frames and the `-ETIME`, `-EFAULT`
  and `-EIO` ACKs stop every axis and raise the blocking stopped-stage alert; each
  fault is written to `streams/device.csv` and `recording.stepperFaults`. A
  FIXED_XYZ refused for `NEEDS_HOME` prompts a home and a resend, without a stop.
  Status bits `NEEDS_HOME` and `HOMED_SINCE_BOOT` gate automatic motion and
  Record. `BOOT_CHAIN` bootloader responses decode, and an unknown bootloader
  subcommand no longer ends the CAN reader. The 2.4.0 allowlist entry requires
  `stepper_motion_safety`.
- The pellet capabilities are forgotten when the board reboots mid-session or
  stops sending timing trailers, and asked for again; stops are ESTOP until it
  answers. A pyjerrycan host refuses to connect to a board with bit 9, since it
  cannot send STOP.

### Changed

- Every stepper target is clamped to its axis's `max_pos` from
  `motor_config.yaml` (at most 15 turns, as before), matching pellet 2.4.0's
  per-axis travel caps.
- Decided: the host's acknowledgement deadlines stay shorter than pellet
  2.4.0's own per-move watchdog, so the host's STOP fires first on a stall and
  the board's watchdog is the backstop.

## [4.0.1] - 2026-11-25

### Fixed

- The installer's one-CUDA-runtime check reads the environment `conda run` runs in
  (`CONDA_PREFIX`), so its plugin-installer test no longer fails on a rig that has the
  DeepLabCut plugin installed.

## [4.0.0] - 2026-11-25

The project is renamed from Autotrainer to reachAQ throughout. There are no
compatibility aliases: every v3 name below stops working. Upgrade with the
installer, which migrates the settings; see "Upgrading from v3" in
[INSTALL.md](INSTALL.md).

### Changed (breaking)

- One distribution, `reachaq`, built from the top-level `pyproject.toml`, replaces
  `auto-trainer` and its seven sub-distributions (`auto-trainer-core`, `-video`,
  `-device`, `-inference`, `-behavior`, `-model`, `-pyside`) and
  `auto-trainer-tools`. `setup.py`, the sub-project `pyproject.toml` files and
  `auto_trainer_projects_order.txt` are gone.
- The code lives in one tree, `src/reachaq/`: `autotrainer.<pkg>` is now
  `reachaq.<pkg>`, `tools.acquisition` is `reachaq.app` (start it with
  `python -m reachaq.app`), and the other `tools.*` packages are `reachaq.hardware`,
  `.latency`, `.pellet_delivery`, `.platform_support`, `.session_validation`,
  `.simulation` and `.softmouse_sync`. Each package's tests are in `tests/<pkg>`.
  The `reachAQ/` launcher package is removed.
- The pose plugins are `reachaq-pose-deeplabcut` and `reachaq-pose-yolo`
  (`reachaq.pose_plugins.*`), registered in the `reachaq.pose_backends`
  entry-point group, which replaces `autotrainer.pose_backends`.
- Console scripts: `auto-trainer-headless` is `reachaq-headless`;
  `auto-trainer-local` is dropped (use `reachaq`).
- Environment variables: every `AUTOTRAINER_*` variable is `REACHAQ_*`. The
  application's SocketCAN settings now share the `REACHAQ_CAN_` prefix with the CAN
  bring-up script.
- Logger names start with `reachaq` instead of `autotrainer`.
- Settings: `~/Autotrainer` is now `~/reachAQ`; the preferences file
  `~/.config/Colorado/Auto Trainer.conf` is now `~/.config/reachAQ/reachAQ.conf`
  (QSettings organisation and application `reachAQ`); the running-status file is
  `~/.config/reachAQ/running_status.env`. `reachaq` and `reachaq-headless`
  refuse to start while only `~/Autotrainer` exists and `REACHAQ_CONFIG_DIR` is
  unset.
- Pose h5 files written before 2025-06-25 no longer load until converted:
  run `reachaq-convert-pose-h5 --check <dir>`, then `--in-place` or `--output-dir`.
  reachaq keeps no `autotrainer` module alias.
- The window title reads `"{serial} - reachAQ - Acquisition v{version}"`.

### Added

- `reachaq-migrate-settings` moves a v3 installation's settings: it renames
  `~/Autotrainer`, rewrites the old directory in the live yaml files there
  (keeping each original) and in `~/.config/reachaq/launcher.conf`, and copies the
  QSettings files. `--dry-run` shows the
  plan; `--reverse` restores the v3 layout byte for byte.
- `reachaq-convert-pose-h5` rewrites the pickled `SceneElement` labels of
  pre-2025-06-25 pose files as plain strings (`--check`, `--in-place` with
  `FILE.bak`, `--output-dir`). Converted files also load in v3.
- The installer upgrades a v3 install: it runs the settings migration,
  uninstalls every `auto-trainer*` distribution, restores the pose plugins v3
  registered, and replaces installed SoftMouse user units that still name a v3
  module.
- The installer stops at the first failed step and names it, checks the platform
  list (Ubuntu 22.04, NVIDIA driver 570.26 or later), uses the Spinnaker SDK and
  binding the customer downloads (3.2, no vendored FLIR wheels) and checks that the
  environment carries one CUDA runtime per engine.
- ChArUco calibration boards are the default (`board:` in the calibration
  settings; the plain checkerboard stays available), with partial board views, a
  board generator (`reachaq.calibration.make_charuco_board`) and a per-view fit in
  which board poses follow the stage. The per-camera reprojection grade uses each
  camera's own refit; stage accuracy is reported separately and only warns.

## [3.2.3] - 2026-11-24

### Fixed

- The pellet stage is stopped (ESTOP, all axes) when a stepper move or home is not
  acknowledged within its expected time, when the board reports a motion command
  busy, when a scout waypoint is not reached, when a capture or calibration fails
  or ends while the stage moves, and when the application disconnects or closes
  mid-move. A timed-out move is no longer re-sent. After a stop, the stage must be
  homed before it moves again; a blocking alert says why, and the stop is recorded
  in the session metadata.

### Added

- An always-enabled STOP button for the pellet stage.
- `pellet.profile_ack_deadlines` in `motor_config.yaml` (default on): per-move
  acknowledgement deadlines from each move's distance, speed and acceleration.
  Off falls back to a fixed 3 s timeout, which still stops the stage.

## [3.2.2] - 2026-11-24

### Added

- `kill -USR1 <pid>` prints every thread's stack from the running GUI, for diagnosing a freeze.

## [3.2.1] - 2026-11-24

### Added

- Pellet firmware 2.4.0 is accepted (config/pellet-firmware-compatibility.yaml); rollout pending.

### Fixed

- Lasers: a failed open still drives every configured laser safe; `close()` resets the command even
  when the shutter write fails; a laser Hold closes its shutter even when the restore fails; protocol
  lasers stay armed for the whole trial, up to 120 s; a stimulus trigger after the laser was released
  is refused; a timed-out Test stim cancels its armed output.
- Protocols: a Direct NI First Reach laser starts on First Reach, not its phase, and one no reach
  triggered is not a hardware error; a Stop during trial preparation halts its later hardware steps;
  the cycle's end waits for its laser without the executor lock; a row's Lock timing and post-clear
  delay reach the cue policy; recompiling the selected experiment reselects its new revision; a
  failed SEND is reported even when the operation has no recipe.
- The cue gate answers pellet presence from live pose, or from a camera ROI for Tone 2
  (`reachaq.video.pellet_roi`; a lock left held cannot wedge it, and a misfit ROI reads unknown).
- Analysis: a pellet seen again after a dropout is not counted as consumed.

## [3.2.0] - 2026-11-24

The last release before the rename; module and file names here are the v3 ones.

### Added

- Multi-camera, multi-resolution calibration library (`autotrainer.inference.multires_calibration`).
- Operator alerts (banner, alert log and data-loss dialogs), a first-run step for a new install or an
  unusable data folder, and `reachaq-diagnostics`, which exports a diagnostic bundle with secrets
  redacted (docs/acquisition/operator-alerts-and-diagnostics.md).

### Fixed

- Live pose follows the live queue's cameras and their order, pinned at the app and when a monitor
  is reused.
- Stage travel limits: positions, pellet positions and move lists outside the travel are refused
  before anything moves, checked against the base the board moves from; a refused SET is rolled
  back, no pellet is presented after a refused base position, and the intersession shift is applied
  to every axis or none.
- Closing or stopping acquisition never deletes a session unasked; a second close while a session
  saves keeps the window open; a failed or retried start stops what it started; cameras and the pose
  monitor brought back by a retry are supervised again; storage-limit and source-failure stops end
  a young session at once.

## [3.1.3] - 2026-11-19

### Fixed

- SoftMouse: every field the Animals list returns is written.

## [3.1.2] - 2026-11-19

### Changed

- Animal metadata setup asks only for the physical tag and RFID columns.

## [3.1.1] - 2026-11-19

### Added

- The reachAQ camera icon for the window and the desktop launcher.

## [3.1.0] - 2026-11-19

### Added

- A plain-torch keypoint pose backend and trainer, with a DeepLabCut dataset
  import, coverage-matched evaluation, and stoppable, resumable training.
- The pose training window, whose runs pause while a session records.
- A pose backend plugin contract and discovery; DeepLabCut and YOLO are opt-in
  plugin distributions, installed on demand and restored by the installer on update.
- Animal metadata read through pluggable sources (SoftMouse, spreadsheet,
  database, shared publication).
- A `--simulate` profile with a generated rig configuration, simulated cameras,
  NI stream, laser and STIM lines, and simulated-session provenance in validation.
- reachAQ training plans in the acquisition app, and a local NDJSON event API on an
  ephemeral port with a per-instance discovery file.
- NI delivery calibration (configuration v59), measured with a loopback tool.
- The NI laser runs in its own process, which drives it safe when the app goes,
  and latches FAILED when that process fails.
- `REACHAQ_CONFIG_DIR` names the settings directory.
- Pellet firmware 2.3.1: a refused command is stopped, reported, and ends the trial
  without presenting a pellet; a stepper driver fault is shown and blocks Record.

## [3.0.1] - 2026-11-10

### Added

- The board clock chain: per-board clock models and sequence trackers, board time
  fitted to NI time through claps and barcodes, recorded in `alignment.json`.

### Fixed

- READY after Stop is faster: 15.5 s instead of 89.8 s after a 45-minute session,
  2.3 s after a 5-minute NI-on one. The NI copies end 1 s past the session end.
- Stimulation mode: the stimCam stays out of live inference and its detector
  survives the spawn into its capture process.
- Tone durations, the board delay and the pre-reveal wait after the STIM pulse are
  timed to the millisecond.
- Validation warns on unscored pellet attempts instead of failing the session, and
  judges each board's sequence in its own order.

## [3.0.0] - 2026-11-06

First release of the reachAQ 3 line. It does not run against pellet firmware
v2.4.0.

[Unreleased]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.2.2...HEAD
[3.2.2]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.2.1...v3.2.2
[3.2.1]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.2.0...v3.2.1
[3.2.0]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.1.3...v3.2.0
[3.1.3]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.1.2...v3.1.3
[3.1.2]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.1.1...v3.1.2
[3.1.1]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.1.0...v3.1.1
[3.1.0]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.0.1...v3.1.0
[3.0.1]: https://github.com/Cerebellum-Lab/reachAQ/compare/v3.0.0...v3.0.1
[3.0.0]: https://github.com/Cerebellum-Lab/reachAQ/releases/tag/v3.0.0
