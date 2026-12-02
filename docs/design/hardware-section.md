# Hardware section: inventory and connection history (design, 2026-12-01)

Base: feature-dev 78d30fa8. Branch: `feat/hardware-section`.

The Hardware Status panel (`app/view/hardware_status_content.py`) and the Hardware Control
panel (`hardware_control_content.py`) are meant to show every device the app drives and keep
track of how each one's connection changed. This note records what they showed on 78d30fa8,
what this branch adds, where each value comes from and how often it is refreshed.

## 1. Audit (78d30fa8)

"Refresh" means the value only changes on Hardware > Refresh (`AppModel.refresh_hardware_bindings`,
run on a `RefreshHardware` thread at startup and on demand). "Event" means a model
property-change event updates it.

| Device / value | Shown on 78d30fa8 | Source | Updated by |
|---|---|---|---|
| Cameras: name, serial (binding) | camera1, camera2 and camera3 only (`CameraId` filter) | `VideoCaptureModel.camera_source` | event (`subsystem_statuses`) |
| Cameras 4-6 | **missing** (filtered out) | | |
| Camera nickname (e.g. stimCam), stim mode | **missing** | `VideoCaptureModel.nickname`, `active_config.params["stim_mode"]` | |
| Camera role (primary / sync secondary) | **missing** | `VideoCaptureModel.is_primary` | |
| Camera capture preset (binning, shape) | **missing** | `effective_capture_binning`, `capture_shape` | |
| Camera connected / streaming | idle / running / failed / missing | `capture_process_status`, refresh scan | event + refresh (missing is refresh only) |
| NI-DAQ devices, product type, present/missing | yes | refresh scan (`discover_nidaq_devices`) | refresh only |
| NI-DAQ stream state, channel bindings | yes | `nidaq_signal_monitor`, `nidaq_ports` | event |
| CAN adapter, interface up/down | yes | refresh scan (`scan_can_adapters`) | refresh only (stale between refreshes) |
| CAN connection state (connecting/ready/recovering/failed) | **missing** (only as subsystem health) | `HardwareModel.can_connection_state` | |
| Pellet firmware version, compatibility | yes | `HardwareModel.pellet_version`, `firmware_compatibility` | event |
| Pellet boot chain | **missing; not read by the host** (see 5.3) | | |
| Pellet capabilities, wire schema | **missing** (only inside the compatibility reason) | `HardwareModel._board_capabilities` | |
| Homed / needs home, driver fault | yes | `pellet_axes_needing_home`, `pellet_axes_with_driver_fault` | event |
| ESTOP active | **missing** here (alert banner and Hardware Control only) | `HardwareModel.pellet_estop` | |
| Axis positions | Hardware Control only | `last_position` | event (status frames) |
| Axis limits (travel) | **missing** (Hardware Control shows a fixed 0-35 UI range) | `motor_configurations.{x,y,z}_config` | |
| Stage scale | **missing** | active calibration `motor_scale` | |
| Status timeout (stale stage) | "connection lost" | `pellet_status_timeout_engaged` | event |
| Lasers: channels, bindings, connected | yes | `laser.configuration`, `laser.is_connected` | event (connected is refresh only) |
| RFID reader | yes | subsystem status | event |
| IO module | **not on feature-dev** (`feat/io-module-host` is unmerged) | | |
| Active calibration: id, date, cameras, calibrated/uncalibrated, DCS stale | **missing** (calibration library window only) | `active_calibration_index`, `uncalibrated_reasons`, `dcs_state` | |
| GPU identity | yes | refresh scan (`nvidia-smi`, once) | refresh only |
| Pose model and live inference state | **missing** | `inference.model_location`, `live_inference` subsystem | |
| Connection history | **missing**; only log lines | | |

## 2. What this branch adds

1. **Generic cameras.** Every configured camera is listed, in camera order, by its id
   (camera1..N), with its nickname, serial, role (`primary` / `secondary`), capture preset
   (binning and pixel shape), stim mode, and its state. Nothing is keyed on a name or a
   `CameraId`; 2 to 6 cameras show the same way.
2. **Pellet stage.** Adds the CAN link state, the capabilities the board reported (by name)
   and its wire schema, qualification, boot chain (when the model reports one), ESTOP, axis
   positions, per-axis travel limits, and the stage scale moves use (`dcs_state.stage_scale_of`:
   per axis, with its source: measured `stage_axis_scale`, the calibration's per-axis fit, its
   `motor_scale`, or 1 for a legacy calibration; "unusable" with the reason when it cannot be used).
3. **Calibration** section: active id, created date, format, cameras in it (name and serial),
   which configured cameras are 2D only and why, DCS valid / stale / missing, live 3D on/off.
4. **Pose / GPU** section: the GPU from the last refresh, the pose model path, and the live
   inference subsystem state.
5. **Connection history** section: a timestamped log of connect, disconnect, fault and
   recovery events, newest first, kept for the app's lifetime (last 500), and written into
   each session's metadata as `hardware.events`.

The rows are built by pure functions in `app/model/hardware_inventory.py` that only read model
properties, so they are tested without Qt. The log lives in `app/model/hardware_tracking.py`.

## 3. Where it comes from and how often it refreshes

**Events only. No new polling.** Every row is rebuilt from model properties when a model
property-change event arrives (`subsystem_statuses`, `hardware_scan_results`,
`camera_calibration`, the configuration load, and the HardwareModel properties). State changes
redraw at once; the two high-rate feeds, stage positions (`pos_xyz`, one per pellet status
frame) and connection-history events, are coalesced on the GUI thread to at most one redraw per
250 ms. Building the rows reads cached
values only; nothing in the view calls a device.

- **CAN**: no new frames. Positions, home bits and faults arrive on the status frames the board
  already sends; capabilities are the answer to the one request each connect already makes.
- **GPU**: `nvidia-smi` stays on Refresh only. Every `nvidia-smi` call stalls inference by
  16-19 ms on the T1000, so it is never polled. The panel says the GPU line is "as of the last
  refresh".
- **Cameras, NI-DAQ, CAN adapter presence**: discovery stays on Refresh (it enumerates the
  Spinnaker system and the NI driver, both expensive and both unsafe during a recording). The
  runtime state of each (streaming, failed, CAN ready/recovering) is live, from events.

The GPU line is labelled with the time of the last refresh.

## 4. Connection history ("keep track")

### 4.1 What is recorded

`HardwareTracker` turns state changes into `HardwareEvent(wallTime, perfTime, source, kind,
detail)`. It records a change of state, never a repeat of the same state, so a burst of
identical events adds one line.

| Source | Events |
|---|---|
| each `camera.<id>`, `nidaq_stream`, `laser`, `rfid_reader`, `live_inference`, `reach_synchronization`, `top_capture` subsystem (`can_pellet` is left out: the CAN state says the same, finer) | `ready` → connect (recover after a fault), `failed`/`blocked` → fault, `stopped`/`disabled` after ready → disconnect |
| CAN connection state | ready → connect (recover after recovering/failed), recovering → disconnect, failed → fault, stopped after ready → disconnect; connecting is not recorded |
| pellet firmware version | appears → connect (with the version), cleared → disconnect |
| pellet status timeout | engaged → fault "status frames stopped", cleared → recover |
| ESTOP | set → fault (reason), cleared by a home → recover |
| driver fault, stepper fault | fault per axis; cleared → recover |
| Refresh scan | an enabled camera (by its id; the refresh matches its serial) or a configured NI-DAQ device going missing, or coming back |
| Active calibration | changed id; DCS becoming stale (with `dcs_stale_reason`, and again when the reason changes) or valid |

`kind` is one of `connect`, `disconnect`, `fault`, `recover`, `info`.

Transient states (`starting`, `stopping`, CAN `connecting`) are passed over, so a Stop
(ready, stopping, stopped) is a disconnect and a retry (failed, starting, ready) a recovery.

Known limitation: AppModel publishes a subsystem snapshot after releasing its lock, so two
threads changing subsystems at the same moment can deliver their snapshots out of order. The
tracker then records one extra transition, corrected by the next publish. This publish race
predates the tracker.

### 4.2 Where it goes

- The panel's **Connection history** section, newest first.
- `AppModel.hardware_events` (the whole ring) for the local API and tests.
- Session metadata: every event between Record and the metadata write is appended to
  `hardware.events`, beside the existing `hardware.atRecord` and `hardware.changesAtFinalize`
  (collected like `recording.estops` and `recording.stepperFaults`; reset at Record). The key is additive, so `METADATA_SCHEMA_VERSION` stays 4, as it did for
  `stepperFaults`.
- Every event is also logged at INFO (`hardware event | <source> | <kind> | <detail>`).

## 5. Decisions (Ben, 2026-12-01, through the manager session)

1. **History retention**: in-memory ring of 500 events, plus each session's events in its
   metadata as `hardware.events`. No separate history file; the app log already keeps every
   event at INFO.
2. **Positions in the panel**: from the existing status frames, redrawn at most 4 times a
   second (250 ms coalescing). No new CAN traffic.
3. **Pellet boot chain**: read from `HardwareModel.pellet_boot_chain` (`Optional[PelletBootChain]`,
   queried once at connect by the pellet model; change event `PELLET_BOOT_CHAIN_PROPERTY`). Shown:
   stage 0 present/absent, MCUboot valid (descriptor sequence, SHA-256 prefix) or invalid, the
   running build (`+0` release, `+1` migration image), and `read_error` as a warning (row and
   header). None shows "not reported by host". This branch adds no CAN query.
   **Pellet ready**: `HardwareModel.pellet_ready` (`PELLET_READY_PROPERTY`), True once motion may
   be sent (after the connect HOME, or after a start-time configuration reload), is a row
   ("connecting, homing or reloading" while connected, "motion allowed" when ready; the header is
   a warning while connected and not ready), and each transition is an `info` history event. A
   disconnect therefore logs "not ready" just before "board disconnected", and a reload logs a
   not ready / ready pair: both are real readiness changes.
4. **IO module**: no section until `feat/io-module-host` merges.
5. **Refresh-only values**: the GPU (`nvidia-smi`) and device discovery are read only by a
   refresh, never automatically and never during a recording.
6. **Metadata**: events only (`hardware.events`), no inventory snapshot (`hardware.atRecord`
   already exists). `METADATA_SCHEMA_VERSION` stays 4: the key is additive.
