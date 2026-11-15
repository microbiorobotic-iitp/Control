# Control - magnetic microrobot coil system

Control of micro-robots: a planar magnetic microrobot floating on a liquid is pushed by four
electromagnetic coils (+X, -X, +Y, -Y) driven from an Arduino (Firmata PWM), with a USB camera as the
only sensor. This repository contains the original calibration / navigation / manual scripts and a
new **teleoperation layer** (`drive.py`, package `microctl/`) that adds an Xbox controller, a keyboard
interface and a command-line interface on top of one shared command pipeline, with independent
velocity and direction setpoints, a safety supervisor, a simulator and a test suite.

Documentation map (kept deliberately non-overlapping):

* this file - install, run, controls, safety, tests, limitations
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - how the existing code works, the new pipeline, threads, units, regression fixes
* [`docs/RESEARCH_MAPPING.md`](docs/RESEARCH_MAPPING.md) - the four papers, equations used, what was implemented and what was not

## Repository map

| file | role |
|---|---|
| `config.py` | all tunables: vision, pins, tracking, navigation, calibration, **teleop + research controllers (new section at the end)** |
| `hardware.py` | `Arduino` (pyfirmata2) and `currents(dir_vec, magnitude)` - the only coil writer; `Camera` thread |
| `tracker.py`, `vision.py`, `display.py` | robot detection / tracking and OpenCV drawing |
| `calib_model.py`, `caliberate.py`, `storage.py`, `check_model.py` | 8-direction calibration sweep -> restoring pull `rho(p)`, friction `phi(p)`, gain `G(p)` |
| `control.py`, `path.py`, `navigate.py` | existing closed-loop waypoint navigation (velocity PID + calibrated feedforward) |
| `manual.py`, `new_manual.py`, `recording.py` | existing per-coil manual control, with video/duty recording |
| `drive.py` | **new** entry point: CLI + keyboard + Xbox, simulator / dry run / hardware |
| `microctl/` | **new** `commands`, `setpoints`, `safety`, `estimators`, `controllers`, `plant`, `runtime`, `cli`, `inputs/{keymap,keyboard,gamepad}` |
| `tests/` | **new** pytest suite (142 tests) |
| `requirements.txt`, `pytest.ini` | **new** |

## Installation

```bash
pip install -r requirements.txt        # numpy, opencv-python, pyfirmata2, matplotlib, pygame, pytest
```

`pygame` is only needed for the gamepad; the keyboard and CLI work without it. `config.ARDUINO_PORT` defaults to
`COM6` on Windows and `/dev/ttyACM0` on Linux (override with `--port`); the camera backend and the log
directory are chosen per platform as well.
The old scripts (`navigate.py`, `manual.py`, `caliberate.py`) are unchanged and run as before.

## Running

```bash
python drive.py                    # simulator (default): nothing physical moves
python drive.py --xbox             # simulator + gamepad polling from the start
python drive.py --keyboard         # simulator + keyboard session from the start
python drive.py --dry-run          # no plant at all: exercise the CLI / validation only
python drive.py --hardware         # REAL COILS: asks for confirmation, camera tracker setup, preview window
python drive.py --hardware --no-camera     # real coils, open loop (pwm mode) only
python drive.py --controller adrc --estimator eso --log run.csv   # pick research controller, log every tick
```

With `--hardware` the camera window first runs the usual tracker setup (`tracker.setup_tracker`:
draw a box around the robot, confirm), the calibration file `config.CALIB_FILE` is loaded if present,
and a preview window with a HUD opens. **Outputs stay off until you arm** (`arm`, `E`, or Start).

### Conventions (the same as `hardware.currents` and `navigate.py`)

| quantity | unit | meaning |
|---|---|---|
| direction | degrees | control frame: 0 = +X (image right), 90 = +Y (image **up**), counter-clockwise positive |
| speed | px/s | closed-loop setpoint (`velocity` mode, needs the camera); negative = reverse along the direction |
| duty | PWM fraction 0..1 | open-loop setpoint (`pwm` mode); negative = reverse |
| limits | same units | run-time limits (`+`/`-`, triggers, `velocity limit`, `duty limit`) under hard ceilings `TELEOP_SPEED_MAX`, `TELEOP_DUTY_MAX = MAX_PWM` |

Direction and magnitude are **independent setpoints**: `direction set 90` never changes the speed,
`velocity set 20` never changes the direction, `stop` zeroes the magnitude and keeps the direction.
Reverse is a negative magnitude (the stored direction is untouched). The only times the magnitude is
zeroed for you are a mode change, a stop, and a hand-over between input sources. Transitions are
smoothed (`DIRECTION_SLEW_DEG_S`, `SPEED_SLEW`, `DUTY_SLEW`); stops are immediate.

Two drive modes, switched with `mode`, `M` or X:

* `pwm` - open loop. The duty vector goes to the coils (same physics as `manual.py`, but as a
  direction + magnitude). Works without a camera. The status shows the measured speed when a camera
  exists, but nothing regulates it.
* `velocity` - closed loop in px/s. Needs the camera tracker (or the simulator); refused otherwise.
  The controller is `config.VELOCITY_CONTROLLER` (`pid` = existing law, `adrc`, `adaptive`, `smc`
  from the papers) with velocity estimator `VELOCITY_ESTIMATOR` (`ema` = existing, `hgo`, `eso`).

## Xbox controller

Connect any XInput-compatible pad (USB or Bluetooth) before or after start; `pygame` reports
connects and disconnects. Start polling with `--xbox` or the CLI command `control xbox`. The axis /
button indices differ between Windows and Linux SDL builds: `GAMEPAD_LAYOUT = 'auto'` picks
`xbox_windows` or `xbox_linux`; run `diagnostics` while moving a stick to see the raw indices and
change the preset in `microctl/inputs/gamepad.py::LAYOUTS` if your pad differs.

| input | action |
|---|---|
| Left stick up / down | magnitude forward / reverse, proportional to deflection times the active-mode limit (**hold-to-move**: releasing stops) |
| Left stick left / right | steer: rotates the direction at `GAMEPAD_STEER_RATE_DEG_S` x deflection (left = counter-clockwise) |
| Right stick (deflection > 50 %) | point: direction = stick angle (absolute, up = 90 deg) |
| RT / LT | raise / lower the limit of the active mode continuously (`GAMEPAD_LIMIT_RATE`) |
| LB / RB | rotate direction +45 / -45 deg |
| D-pad up / down, left / right | fine magnitude step, fine direction step |
| **B** | **safe stop** (magnitude 0, outputs off, direction kept) |
| Back | emergency stop (stop + disarm, latched until the next stop) |
| Start | arm / disarm toggle |
| A | toggle latch mode (keep the magnitude when the stick is released) |
| X | cycle drive mode `pwm` <-> `velocity` |
| Y | direction -> 0 deg |

Processing: radial dead zone `GAMEPAD_DEADZONE` (0.15), trigger dead zone, response curve
`GAMEPAD_EXPO` (0 linear .. 1 cubic), exponential smoothing `GAMEPAD_SMOOTHING`, poll rate
`GAMEPAD_POLL_HZ`. All live-tunable with `config set`.

Disconnect handling: on a disconnect the source immediately sends stop + disarm; independently the
runtime's watchdog disarms when no gamepad heartbeat arrives for `INPUT_TIMEOUT_S['xbox']` (0.5 s),
so a hung poll thread or a frozen pad is caught too. After reconnecting you must press Start again.

## Keyboard

Enter with `--keyboard` or `control keyboard`; leave with Esc (control returns to the CLI with a safe
stop). Keys are read from the terminal (raw mode) and, with `--hardware`, also from the camera preview
window when it has focus (like `manual.py`). A one-line status refreshes at `STATUS_HZ`.

| key | action | key | action |
|---|---|---|---|
| W / S | magnitude +/- `SPEED_STEP` (velocity) or `DUTY_STEP` (pwm); below 0 = reverse | A / D | direction +/- `DIRECTION_STEP` (A = left = counter-clockwise) |
| Up / Down | fine magnitude step | Left / Right | fine direction step |
| + / = and - | raise / lower the active-mode limit | 0-8 | direction presets 0, 0, 45, 90, ... 315 deg |
| Space | **safe stop** | X | emergency stop (latched) |
| E | arm / disarm | M | cycle mode |
| H or ? | help | Esc | leave the keyboard interface |

Conflicts resolved against `manual.py`: there W/A/S/D toggled single coils and 1-4 selected a coil.
Here W/S act on the magnitude and A/D on the direction; the old script keeps its own mapping.

## Command-line interface

`drive.py` always starts in the CLI (`microctl> `). The REPL runs in the main thread; the control
loop runs in its own thread, so typing never blocks the coils, and every command goes through the
same validation and safety supervisor as the pad and the keyboard.

```
help [command]            status                diagnostics
control keyboard|xbox|cli arm | disarm          stop | estop
mode pwm|velocity         velocity set|limit|adjust <px/s>     duty set|limit|adjust <0..1>
direction set <deg> | left [deg] | right [deg]  limit up|down   latch on|off
config show [key] | config set <key> <value>    log start <file.csv> | log stop     exit
```

Invalid input is rejected with the reason (`velocity set abc`, `duty set 2`, a speed command in pwm
mode, a command from a source that is not in control, ...). `status` prints the commanded setpoints,
the shaped values the controller receives, the measured/estimated position, velocity and speed along
the command (or "no feedback" when there is none), the actual coil duties and the controller state.
`config set` changes live-tunable settings (steps, slews, controller/estimator choice and gains,
gamepad processing) and rebuilds the controller.

## Safety

* Coils are off until armed; `stop`/Space/B stop at once from **any** source; `estop`/X/Back also
  disarms and latches until a `stop`.
* Exactly one source (`cli`, `keyboard`, `xbox`) is in control; hand-overs apply a safe stop.
* Stale-input watchdog per source (`INPUT_TIMEOUT_S`), gamepad disconnect -> stop + disarm.
* Velocity mode: robot lost > `LOST_TIMEOUT` cuts the outputs, > `ABORT_LOST_S` disarms (as `navigate.py`).
* Wall guard: tracked robot within `WALL_MARGIN_PX` of the edge it is pushed toward -> outputs off.
* One duty cap for all modes (`duty limit`, hard max `MAX_PWM`), symmetric PWM rate limit in velocity mode.
* Any exception in the loop zeroes the coils; `drive.py` always writes zero on exit.
* `--hardware` asks for an explicit confirmation; default is the simulator.

The hardware path (`ArduinoCoilDriver` -> `hardware.currents`) is the unchanged original code.

## Research-based improvements (summary)

| source | implemented as | config |
|---|---|---|
| Fan et al. 2022 (ESO decoupling / disturbance rejection) | `estimators.ExtendedStateObserver` (eq. 22-23), `controllers.ADRC` (eq. 19-21, velocity form) | `VELOCITY_ESTIMATOR='eso'`, `VELOCITY_CONTROLLER='adrc'`, `ESO_OMEGA`, `ESO_B0`, `ADRC_KV` |
| Arcese et al. 2013 (adaptive backstepping + high-gain observer) | `estimators.HighGainObserver` (eq. 21), `controllers.AdaptiveGain` (eq. 19-20 at the velocity level, projection) | `'hgo'`, `'adaptive'`, `HGO_*`, `ADAPT_*` |
| Liu et al. 2023 (RBF network + sliding mode) | `controllers.RBFSlidingMode` (eq. 10, 16, 17, 28; constant switching gain) | `'smc'`, `SMC_*`, `RBF_*` |
| Jiang et al. 2022 (review) | design rationale for open/closed-loop modes, observers and watchdogs; no algorithm | - |

Only one controller commands the coils at a time; the existing PID is kept as `'pid'`.  The default is now
`'pid2'`: the PID rewritten in actuator units, SIMC-tuned from the measured plant, with a filtered
derivative, back-calculation anti-windup and a static linearisation of the squared duty-to-speed law found on
the rig (`ACTUATOR_LAW`).  On hardware it halved the legacy PID's tracking error; the measurements, the
design and the references are in `docs/CONTROL_IMPROVEMENT.md`.  `hwtest.py` repeats those measurements.
Details, equations, caveats and the simulation comparison: `docs/RESEARCH_MAPPING.md`.

## Tests

```bash
python -m pytest            # 142 tests, < 1 s, no hardware needed
```

Covered: command validation, independent velocity/direction setpoints and shaping, safety
supervisor (arbitration, stale input, robot lost, wall guard, e-stop), keyboard mapping and session,
gamepad processing / mapping / disconnect, CLI parsing and execution, estimators, each velocity
controller against the simulator (including "research controllers beat the legacy PID without a
calibration file"), the pipeline end to end, and regressions of the untouched modules
(`hardware.currents` with a fake board, `VelocityPID`, `path.py`, `calib_model`, `manual.key_down`).
Two tests import `hardware`/`manual` and are skipped automatically when `pyfirmata2` is not installed.

## Known limitations

* **Not verified on the physical rig.** Everything closed-loop was tuned and tested on the built-in
  simulator; the Arduino/camera path reuses the original code but was not exercised here. Expect to
  re-tune `ESO_OMEGA`, `ADRC_KV`, `HGO_L`, `SMC_K`, `RBF_GAMMA` and the limits on the hardware.
* The research controllers assume a nominal input gain `b0 = K_FALLBACK / TAU_V`; `TAU_V` (velocity
  time constant) is not measured by the existing calibration.
* The sliding-mode controller uses a constant switching gain; the paper's adaptive-gain law could not
  be read reliably from the PDF and was not reproduced.
* `navigate.py` is unchanged apart from the `M_MAX` fix; the new estimators are not wired into it.
* Gamepad index presets cover XInput pads on Windows and Linux SDL; other pads need a layout entry.
* Hardware status (2026-10-29, Linux laptop, Uno R3 + USB microscope): camera, tracker, Arduino link and one
  open-loop pulse (duty 0.10, direction 180 deg, 1 s) were verified on the real rig. The robot moved about
  115 px in the commanded direction at a peak of roughly 200 px/s and drifted back about 55 px when the
  coils switched off. Duty 0.10 is already fast for this rig, so start with a lower limit
  (`config set duty_limit 0.10`). Later the same day the closed-loop velocity controllers were compared on
  the rig with a different (grey, weakly magnetic) particle: see `docs/CONTROL_IMPROVEMENT.md`.
* The keyboard session needs an interactive terminal (or the preview window); it refuses to start
  on a piped stdin. Key-up events are not available in a terminal, so keyboard control is setpoint
  based (W increments, Space stops) rather than hold-to-move.

## Experiment GUI (phase 1 of the experiment / evaluation platform)

```
python experiment_gui/main.py              # simulator: synthetic microscope, nothing physical moves
python experiment_gui/main.py --hardware   # Arduino + microscope, asks for confirmation
python experiment_gui/main.py --dry-run    # no plant
```

A PyQt5 window with the live feed (drag a box around the robot to start the tracker), Control tab
(source GUI / Xbox, mode pwm / velocity / coils, independent direction and magnitude, limits, ARM, STOP,
E-STOP), Coils tab (per-coil manual duties), Experiment tab (IDs, particle shape, coil configuration,
electrical observations; creates `Experiments/<timestamp>_<id>/experiment.json`), Status tab and an event
log.  Every GUI action is a `microctl` command from source `'gui'`, so the same validation, safety
supervisor and limits apply as for the pad and the CLI; a frozen GUI stops the outputs after 2 s.  The
dataset layout and metadata models live in `shared/`; the plan is in `docs/PLATFORM_ASSESSMENT.md` and the
phase reports in `docs/PHASE1_EXPERIMENT_GUI.md` and `docs/PHASE2_RECORDING.md`.

RECORD / Pause / Resume / Stop and save write, into the current experiment folder, `video.mkv` (FFV1
lossless; `--video-codec mjpg` for a small lossy AVI), `frames.csv` (one row per camera frame with its
grab time), `control.csv` (one row per control tick), `inputs.csv` (every command, accepted or rejected),
`events.csv` (supervisor events, recorder events, operator notes and DC-supply readings) and
`recording_info.json`; all on one monotonic time base with the UTC origin in `experiment.json`.
`--camera-only` runs the GUI with a camera but no Arduino.  With a recording, `electrical.csv` and
`field.csv` hold per-tick ESTIMATES (bench-table currents, coil-model or table-scaled field and gradient,
labelled with method and assumptions; nothing is measured at run time), `manifest.json` holds sizes and
SHA-256 of every file, and `python -m shared.data_schema.validate <experiment dir>` (or the "Validate
dataset" button) checks a dataset's completeness, integrity and frame / control alignment.  Reports:
`docs/PHASE3_4_ESTIMATES_AND_VALIDATION.md`.

## Evaluation GUI (offline, no hardware)

```
python evaluation_gui/main.py Experiments/<dir> [...]      # or --all Experiments
```

Opens experiment directories, validates them, shows metadata, recording information and plots, and plays
the raw video frame-accurately with the time and control state of each frame; Calibration tab (two-point
um/px with uncertainty, experiment or library) and Tracking tab (box, automatic tracking on the recorded
frames with the recorded times, manual correction, full projected geometry, `analysis/track.csv`).
Motion tab (displacement, velocity, acceleration, direction, distance from the recorded frame times, gaps
respected, excitation joined per frame) and Geometry tab (shape measures vs time, coils-on vs coils-off),
both exporting to `analysis/`; Correlation tab (field / gradient / current / duty / direction vs response, per
pulse or per frame, linear / proportional / quadratic / power fits with 95 % CIs and residuals), Comparison
tab (several experiments, grouped statistics, overlaid plots) and Export tab (CSVs, PNG + SVG figures,
Markdown reports).  Reports: `docs/PHASE5_EVALUATION_SHELL.md`, `docs/PHASE6_CALIBRATION_TRACKING.md`,
`docs/PHASE7_MOTION_GEOMETRY.md`, `docs/PHASE8_CORRELATION_COMPARISON_EXPORT.md`.  `protocol.py` runs the standard particle characterization
(`docs/TEST_PROTOCOL.md`), `pinmap.py` checks the coil wiring.

## Camera check

`python camcheck.py` grabs frames, Hough-detects the robot, tries to lock the tracker and writes an annotated frame to the log dir. It never touches the coils.
