# IO module: checks on a real board

The host's IO-module support has only run against tests. The firmware's own hardware checks
(`firmware/io_module/README.md`, "Hardware check", in reachAQ-hardware) come first. These checks
are the host's part, with the pellet on the same bus. Some move the pellet stage.

## Before you start

- No animal, no pellets, and the laser off. Nothing that a power output drives may be dangerous
  if it switches on: use an LED or a meter on each output.
- Keep the stage's power switch in reach. **If the stage moves after a STOP, cut its power**, and
  note the time.
- The rig lock held, and no other reachAQ process running.
- `hardware.ioModuleEnabled: true`, SocketCAN, and the module at address 8.
- Open the app log beside the app, and run `candump -t a can0` in a terminal.

## Checks

| # | Do | Expect |
|---|---|---|
| 1 | Start System Mode. | The CAN IO module row reads Ready, "IO module qualified and reporting". |
| 2 | From a Python shell on the app (`HardwareModel.io_outputs()`), turn PWR1 on at 25 % for 5 s. | The output comes on, `candump` shows a HEARTBEAT to address 8 every 0.5 s, and it goes off after 5 s. |
| 3 | Turn PWR1 on for 10 s. Press the pellet STOP while it is on, on pellet 2.4.0. | `candump` shows `STEPPER_STOP` to address 0, then 3 `ESTOP(1)` frames to address 8 and none to 0x1F. The output is off within about 30 ms. The row reads "IO module in ESTOP". |
| 4 | After check 3, turn PWR1 on again. | Refused, `estop_latched`. Nothing comes on. |
| 5 | Press Home in Hardware Control. | `candump` shows `ESTOP(0)` to 0x1F before the home. The row reads Ready. **The output stays off.** |
| 6 | Turn PWR1 on again. | It comes on, and goes off at its deadline. |
| 7 | Address filters: with the pellet moving a long move, send the module its ESTOP (`HardwareModel.io_estop`), then its release (`io_release_estop`). | The pellet goes on moving: neither frame stops it. The module's outputs go off on the ESTOP and stay off after the release. |
| 8 | Address filters: stop the pellet with STOP on 2.4.0 while PWR1 is on, then release the module alone with `io_release_estop`. | The module's outputs stay off. Turn PWR1 on: refused, `estop_latched`, and nothing comes on. The pellet stays stopped until its own Home, and the module is released with it. |
| 9 | Turn PWR1 on for 10 s, then drop the bus: `sudo ip link set can0 down`. | The output goes off within 2 s of the last HEARTBEAT. After the recovery, nothing comes back on. |
| 10 | Record a 60 s session with the module, with the bus dropped for about 2 s in the middle. | The session is incomplete: `io_module.analog` names the missing blocks and `io_module.digital` the span with no reads. |

Write the time of each check, and keep the log and the `candump` output with the result.
