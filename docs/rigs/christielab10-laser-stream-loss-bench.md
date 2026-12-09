# Bench check: the NI stream stops under a laser pulse

For christielab10, laser 1, by Ben. It answers what tests with a faked driver cannot:

1. What does the PXI-6713 do with its output when its external sample clock stops?
2. Does the shutter close, and the command return to 0 V, when that happens?
3. Does the 6713 say how many samples it has put out, which the limit after the trigger needs?

Until question 3 is answered, treat a release with this change as not qualified for laser trials: see
"If step 2 fails".

## Before you start

- **No animal in the rig.** Starting System Mode connects the pellet board and homes the stage, so keep hands
  and tools out of its way.
- **Beam blocked** at the laser's output, and eyewear on. Better still, leave laser emission off at its key:
  every measurement below is electrical.
- Nothing recording, and no other session using the rig.
- Oscilloscope, 100 ms/div unless a step says otherwise:

| Channel | Signal | Where |
|---|---|---|
| 1 | laser 1 command | `PXI1Slot4/ao0`, at the laser driver's input (T it) |
| 2 | laser 1 shutter line | `PXI1Slot5/port0/line4` |
| 3 | STIM3, as the trigger | `PXI1Slot5/PFI0` |

- A laser profile `bench-hold`: 1 V, one 3000 ms pulse, no baseline, no post-stim.
- A terminal on the rig. The stream worker's pid is in the log line
  `READY | NI-DAQ signal stream | ... worker_pid=<pid>`. Use that number only; it changes at every start of
  the stream. Check it before each kill, and kill nothing by name:

```bash
ps -o pid,etime,args -p <pid>
```

## Steps

Each pulse is **Test stim** on laser 1, profile `bench-hold`, **Route: Board STIM**, in System Mode.

| # | Do | Expect | Measure and write down |
|---|---|---|---|
| 1 | Run a short Test stim: 1 V, 100 ms. | Command high for 100 ms, shutter open around it. Status says it started on `/PXI1Slot4/PXI_Trig0`. | Shutter line polarity: is **open** the high level? |
| 2 | Run `bench-hold` three times, untouched. | Each runs its full 3 s and reports success. The log has `trigger seen` for each, and **no** `cannot see its trigger`. | Pulse width on channel 1; the log lines |
| 3 | Run `bench-hold`. About 1 s in, `kill -9 <pid>`. | The shutter line goes to closed, then the command goes to 0 V. Test stim reports that the NI-DAQ input stream lost its worker process. | Time from the kill to the shutter line, and from the shutter line to 0 V. See "Reading channel 1" |
| 4 | Press Test stim again, without restarting the stream. | Refused at once, naming the stream. Channels 1 and 2 do not move. | The text |
| 5 | Press **Refresh Hardware**, wait for NI-DAQ to read ready, and repeat step 1. | The pulse runs. The Laser status no longer says board-triggered pulses are off. | Pass or fail |
| 6 | Run `bench-hold` with the new pid. About 1 s in, `kill -STOP <pid>`. After the shutter closes, `kill -CONT <pid>`. | The shutter closes about 0.5 s after the stop although nothing reported an error. | Time from the stop to the shutter line |
| 7 | Run Pulse (internal start), 1 V, 100 ms, right after a `kill -9` as in step 3. | It still runs: it has a clock of its own. | Pass or fail |

For a time from the kill, send it from a command that prints the clock, and compare with the laser process's
log line `Its shutter was closed and its output aborted`:

```bash
date +%T.%N; kill -9 <pid>
```

## Reading channel 1 in step 3

Use 10 ms/div, single shot, triggered on channel 2 closing, with half the screen before the trigger.

| Channel 1 before the reset | What the 6713 does when its clock stops |
|---|---|
| stays at 1 V until it drops to 0 V after the shutter closed | holds its last sample: the case the fix is written for |
| drops to 0 V before the shutter closes | does not hold it |
| anything else | save the trace, and stop |

Either way the shutter has to close first and the command has to end at 0 V.

## Limits

| Check | Pass |
|---|---|
| Step 3, kill to shutter line closed | under 100 ms (9 ms against the fake driver, plus the real driver's write) |
| Step 3, shutter closed to command at 0 V | under 100 ms (24-40 ms measured for an ordinary cancel) |
| Step 6, stop to shutter line closed | under 0.7 s |

## If a step fails

- **The shutter stays open, or the command stays up:** turn the laser off at its key. Do not run laser
  trials on the board route.
- **Step 2 fails:** a 3 s pulse cut short, with `did not end within its ... waveform`, means the 6713's count
  moves before its trigger. `cannot see its trigger` means it cannot be read or is not 0 while armed: the
  pulse still works and the stream is still watched, but the limit after the trigger is not active. No
  `trigger seen` and no warning means the count stays at 0, and the limit is not active either. Report which.
- **The shutter's polarity is the other way round:** every "closed" reachAQ writes is an open shutter. Stop,
  and report it before anything else.

Not covered: the output's clock lost between the boards while the stream itself is healthy. The limit after
the trigger is for that, and it has no safe way to be provoked here; step 2 shows only that the count it
depends on works.
