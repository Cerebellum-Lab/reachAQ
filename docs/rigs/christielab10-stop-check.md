# christielab10: checking the pellet STOP on the real board

What the emulated tests cannot show: that the real 2.4.0 board behaves as they assume. Run this
once after deploying the release that contains "A pellet STOP holds through a CAN recovery and a
connect" (CHANGELOG). It moves the stage.

## Before you start

- No animal, no pellets, and the laser off.
- Nobody's hands near the stage. Keep the stage's power switch in reach: **if anything moves after
  a STOP, cut the power**, and note the time.
- The rig lock held, and no other reachAQ process running.
- Pellet firmware 2.4.0 (Hardware Control shows it). Open the app log beside the app.

In every check, "no home" means no axis moves and the log has no `START | pellet XYZ home` after
the STOP.

## Checks

| # | Do | Expect |
|---|---|---|
| 1 | Idle, connected. Press Home, then Load, with no STOP. | Both finish as before the update. |
| 2 | Press Load, and STOP while an axis moves. Repeat 5 times, at different moments, and Home after each. | The steppers stop at once and no later step runs. A servo already turning may finish. The log has `Pellet STOP (all axes) sent: operator STOP`. Home works each time. |
| 3 | Press STOP. Then drop the bus: `sudo ip link set can0 down`. Wait 10 s. | **No home.** The log has `CAN recovery stopped: the pellet stage is stopped (operator STOP)`, or `CAN recovery exhausted` if the interface did not come back. The stop alert stays. |
| 4 | After check 3, bring the interface back as after a boot if it is still down, then Refresh Hardware. | It connects, homes Y, Z and X, and the alert clears. |
| 5 | With no stop active and nothing moving, drop the bus as in check 3. | The recovery reconnects and homes by itself, as before. If it is exhausted, Refresh Hardware. |
| 6 | Refresh Hardware, and press STOP while the connect home runs. | The home stops and the next axis does not start. Refresh reports the stage stopped. A second Refresh homes it. |
| 7 | Refresh Hardware, and press STOP at once, before the pellet board reconnects. | **No home.** Refresh reports the stage stopped. A second Refresh homes it. |
| 8 | A protocol row with a 3500 ms pre-reveal and the laser off, one trial. | The cover opens 3.5 s after the STIM edge on the NI recording, not at about 3.1 s. The log has no `timeout waiting ack` line. |
| 9 | File → Hardware → Re-home After CAN Failure on (the default). Press Load, and drop the bus as in check 3 while an axis moves. | The stage stops. If the interface comes back, **it homes by itself**, after the log line `CAN recovery: homing the pellet stage by itself`. If the recovery is exhausted, nothing moves. If the log says a move `was not acknowledged`, the bus dropped too late: the stage stays stopped, so Refresh Hardware and repeat. |
| 10 | As check 9, and press STOP during the automatic home. | The home stops and the next axis does not start. The alert says the operator stopped it. Refresh Hardware homes it. |
| 11 | As check 9, but press STOP as soon as the panel shows DISCONNECTED, before the stage homes. | **No home.** The alert reads `STOP registered, but not sent to the pellet board`, or that the operator stopped the stage once the recovery has written it. Refresh Hardware homes it. |
| 12 | Turn the setting off (while idle), and repeat check 9. | **No home.** The log has `CAN recovery stopped`. Refresh Hardware homes it. Turn the setting back on if wanted. |

### The STOP window and the laser

These checks need the rig's real display. The tests cover the same behaviour on the offscreen
platform only. Use the laser with the beam blocked or the fibre into a power meter, and check the
output on the NI recording or a scope.

| # | Do | Expect |
|---|---|---|
| 13 | Start reachAQ. | The small **reachAQ STOP** window opens in the bottom-right corner, above the main window, with no close button. Alt+F4 on it does nothing. |
| 14 | Open Preferences (a modal dialog). Press Load, then the STOP window's STOP while an axis moves. | The stage stops, as in check 2. The Preferences dialog stays open. |
| 15 | Select a training plan. | STOP and Hardware Status are still shown in the bottom row, beside the plan's panels. |
| 16 | Expand the Laser and Protocol panel. | It ends above the hardware row: STOP and Hardware Status stay visible. The STOP window stays on top of it. |
| 17 | System Mode running, laser connected. Run a 5 s Run Pulse (internal mode), and press STOP during it. | The output drops to 0 V and the shutter closes within about a second. The stage stops. LASER reads Failed *laser closed by STOP*. Refresh Hardware brings LASER back to Ready. |
| 18 | Run a 5 s Run Pulse and press **Stop laser** on the Laser Control status line. | The pulse stops, the shutter closes, and LASER stays Ready. |
| 19 | Drag the STOP window somewhere else, then restart reachAQ. | It reopens where it was left. |

## If a check fails

Cut the stage power, keep the app log and the session folder, and go back to the previous release.
Turn Re-home After CAN Failure back on first: a release without the setting does not load a
configuration that has it off.
Until checks 2, 3, 6, 7, 10, 11 and 12 pass, cut the stage power before reaching in.
