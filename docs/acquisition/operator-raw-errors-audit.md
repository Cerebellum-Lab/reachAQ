# Operator-facing raw errors: audit (2026-12-01)

Roadmap 2.4 asks that the top failure modes reach the operator as plain messages,
not as exception text. This lists every place found where an operator can see a raw
exception, a traceback, a Python class name or an errno tag, what was changed, and
what is left. Audited on `feature-dev` `78d30fa8` by searching `src/reachaq` for
the paths that put an exception's text on screen. Each path is listed below.

The full message always stays in the log. `AppModel.on_error` is logged as it is
raised (`log_on_error`), and the subsystem registry logs every status. So dropping
exception text from the screen loses nothing for support. The diagnostic bundle
(Help ▸ Export Diagnostic Bundle) carries the log.

## How exception text reaches the screen

| Channel | Where it shows | Before this change |
|---|---|---|
| `AppModel.on_error(title, message)` | status bar (first line of the message); an operator alert and, for data-loss titles, a dialog (`operator_alerts.ERROR_RULES`) | the alert and the dialog showed the message whole |
| subsystem status `error=` / `reason=` | operator alert "<subsystem> failed" (`alert_for_subsystem`); Hardware Status panel | the alert showed the error whole |
| `QMessageBox.warning(..., str(error))` in views | modal dialog | the exception's text as it was |
| `setText` / `showMessage` with `{exc}` in views | a status label or the status bar | the exception's text as it was |

## Fixed here

- **Alerts and their dialogs: one filter for every alert.**
  `operator_alerts.operator_text` is applied to every `on_error` alert and every
  failed-subsystem alert. It drops:
  - a traceback (everything from `Traceback (most recent call last):`);
  - a leading Python class name (`PermissionError: `, `nidaqmx.errors.DaqError: `);
  - errno tags (`[Errno 13] `, `[WinError 5] `).

  The rest of the text stays as written. A message that was only a traceback
  falls back to the alert's title.
- **Configuration load failure** (`main_window.py` "Failed load configuration").
  This was the worst case: the CRITICAL dialog showed the full traceback under the
  file name. It now shows the file and the error line. The traceback stays in the
  log.
- **Failed subsystems with an `OSError` text** (CAN, camera, NI-DAQ `error=str(exc)`
  in `app_model.py`, `nidaq_preflight.py`, `gpu_runtime.py`, `pellet_trial.py`):
  their alert shows the reason without the class name or the errno tag.
- **Dialogs that showed `str(error)`**, now passed through `operator_text`:
  - `protocol_content.py` "Protocol action failed";
  - `first_run_dialog.py` "Configuration not written";
  - `camera_order_widget.py` "Camera order";
  - `nidaq_monitor_window.py` "Save failed".

## Left as they are, with the reason

| Place | What the operator sees | Why it is left | Next step |
|---|---|---|---|
| Hardware Status panel (`hardware_status_content.py`) | a subsystem's `error` string as it was | that view is being reworked on `feat/hardware-section` (hw-panel) | apply `operator_text` there once it lands |
| `app_model.py` `on_error` with `str(err)`: "Recording failed", "Camera timestamp merge failed", "Session notes were not saved", "Abort cleanup failed", "Recording unavailable" (storage and allocation), "Pose model pre-validate failed", training-plan load | status bar first line (the alerts are filtered now) | `app_model.py` is being edited by another session; the status bar shows one line only | give each a fixed operator sentence, with the error in the log only |
| `session_validation_controller.py:112` | `f"{type(error).__name__}: {error}"` as the validation subsystem's error | the alert now strips the class name; the panel shows it until the hw-panel change | the same `operator_text` in the panel |
| SoftMouse and animal-metadata dialogs (`animal_source_setup_dialog.py:300,356`, `preferences_content.py:825,832`, `animal_metadata_dialog.py:173,203`, `animal_details_dialog.py:161`) | `Failed: {exc}`; a network failure shows the `requests` text (`HTTPSConnectionPool(host=...): Max retries exceeded ...`) | needs a mapping from `requests` exceptions to sentences ("Could not reach softmouse.net; check the network"), not a filter | **top remaining item**: these are the most operator-visible raw errors left |
| `main_window.py` status-bar lines: camera resolution, hardware setting, RFID setting, RFID not accepted (lines 1843-2370) | `... : {exc}` for 8 s | most of these exceptions are `ValueError`s written as sentences; the status bar is transient | filter with `operator_text` when `main_window.py` is free |
| `protocol_content.py` edit status (lines 619-820) | `str(error)` under the protocol table | validation `ValueError`s written for the operator ("cue_post_clear_delay_ms must be between 0 and ..."); field names rather than column names | map field names to column labels |
| `moved_camera_checks.py:167,196` | `not saved: {err}` | validation text, already plain | none |
| `preferences_content.py:269` "Live 3D" | the refusal's text | a sentence raised for the operator | none |
| Pose Training window (`pose_training_window.py`, `pose_training_model.py:115`) | dialogs with `str(err)`; the training log pane shows a traceback | a training tool rather than the acquisition screen; the traceback in the log pane is deliberate, for the person training | revisit if operators train models themselves |
| `camera_discovery.py:59` | `traceback_text` in the discovery result | written to the log and the diagnostic bundle only, not shown | none |
| Uncaught exceptions (`core/logging.py` `sys.excepthook`) | the "Internal software error" alert, with a fixed sentence and the diagnostic-bundle remedy | already plain | none |

## Rule for new code

Show the operator a sentence that says what failed and what to do. Put the
exception in the log (`logger.exception`), and pass any text that still contains one
through `operator_text` before it reaches a dialog or label. A new failure an operator
must act on gets an `ERROR_RULES` entry with a remedy (see
[operator-alerts-and-diagnostics.md](operator-alerts-and-diagnostics.md)).
