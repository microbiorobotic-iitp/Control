# Phase 1 report: Experiment GUI on top of the existing control stack

Date: 2026-11-14.  Brief: "Refactor the existing system into a reliable Experiment GUI without breaking
existing hardware functionality."  Decisions applied from the operator: no electrical sensor (values are
read off the DC supply by hand), field table in mT, pole face 10 mm from the dish centre, existing modules
stay at the repository root, lossless raw video (FFV1 in MKV, verified bit-exact with this OpenCV build).

## 1. What was built

```
experiment_gui/
  main.py                      entry point: --sim (default) | --hardware | --dry-run, --port, --no-camera,
                               --controller, --estimator, --yes, --experiments-dir, --fps
  gui/main_window.py           live view + HUD, tabs, event log, 30 Hz refresh, GUI heartbeat, key map, shutdown
  gui/live_view.py             Qt frame widget with drag-a-box robot selection (replaces cv2.selectROI)
  gui/panels.py                ControlPanel, CoilPanel, StatusPanel, ExperimentForm, RecordBar (phase 2 stub), LogPanel
  hardware/live_feedback.py    camera-paced feedback: frames always flow; tracker 'none' -> 'learning' -> 'locked'
  hardware/sim_camera.py       synthetic microscope for the simulator (renders the particle, advances the sim)
  hardware/plant_factory.py    builds driver + feedback + ControlRuntime for sim / dry-run / hardware
  coil_controller/gui_source.py  the GUI as a microctl command source ('gui')
  experiment_manager/manager.py  creates Experiments/<utc>_<id>/experiment.json
shared/
  data_schema/layout.py        schema version, file names, directory naming (both applications)
  metadata/models.py           ExperimentMetadata, CoilConfig, CoilGeometry, Coil, PWMConfig, Limits, CameraConfig
  utilities/timebase.py        TimeBase: t_mono (perf_counter) + t0_utc; conversions
  utilities/versioning.py      git commit/branch/dirty, package versions, full config snapshot
```

Changes to existing modules (all backward compatible, 159 tests pass, `drive.py` / `hwtest.py` unchanged in behaviour):

| file | change |
|---|---|
| `microctl/commands.py` | new source `'gui'`; new mode `'coils'` (set_mode only, `cycle_mode` still toggles pwm/velocity); new command `set_coil_duty (coil, duty)` with validation against the hard ceiling |
| `microctl/setpoints.py` | per-coil duties, zeroed by stop / e-stop / mode change / disarm like every other magnitude; clipped to the live duty limit |
| `microctl/runtime.py` | `'coils'` branch in the tick: per-coil cap at `min(MAX_PWM, duty_limit)`, written through `driver.write_duties`, wall guard uses the net coil vector; loop pacing follows the camera whenever the feedback is camera-driven (so the loop runs at frame rate even before a robot is selected) |
| `microctl/plant.py` | `CoilDriver.write_duties` (simulator / dry run collapse to the net vector; the Arduino driver writes each coil pin directly with the same direction-pin convention as `hardware.currents`) |
| `config.py` | `INPUT_TIMEOUT_S['gui'] = 2.0`: if the GUI thread freezes the supervisor stops the outputs |
| `tests/test_cli.py` | restores the configured controller instead of hard-coding `'pid'` (it was leaking the legacy controller into later tests) |
| `.gitignore` | `Experiments/`, `logs/`, `*.pkl` added to the existing entries |

## 2. Functionality

* **Live microscope feed** with HUD (arm state, source, mode, setpoints, pwm, frame index, t_mono, tracker
  state), robot circle and commanded-direction arrow.  Drag a box to start the tracker; "Deselect robot"
  takes velocity mode away again (and stops first if it was active).
* **Control source selection**: GUI (buttons + the same key map as the terminal: W/S magnitude, A/D
  direction, arrows fine, +/- limit, Space stop, X e-stop, E arm, M mode) or Xbox controller (the existing
  `GamepadSource`).  Stop and e-stop work from the GUI whichever source is active.
* **Modes**: `pwm` (open loop), `velocity` (closed loop, `pid2` default, refused until the tracker is
  locked), `coils` (per-coil manual duties, both coils of an axis may be on).
* **Independent direction and magnitude** (dial + spin box + compass presets; magnitude in the units of the
  mode, negative = reverse), live limit for the current mode, ARM / Disarm / STOP / E-STOP.
* **Status tab**: measured loop rate, outputs, per-coil duties, robot position / velocity, tracker state,
  controller status, gamepad diagnostics, fault count.
* **Experiment tab**: experiment / sample / particle IDs, particle shape (Spherical, Ellipsoidal,
  Miscellaneous / Irregular), operator, notes, coil count and geometry (defaults from
  `a1_analytical.py`), pole-face distance (10 mm), core fitted, PWM (490 Hz, read-only), DC-supply limits
  and displayed voltage / current as *operator observations*, camera parameters from the device.  "New
  experiment" writes `experiment.json` with the metadata, the git commit / dirty flag, package versions and
  the full `config.py` snapshot; "Save metadata" rewrites it.
* **Safety unchanged**: every GUI action is a validated, supervised `microctl` command; hard limits
  (`MAX_PWM`, lost-robot timeout, wall margin, input timeouts) are not editable from the GUI; closing the
  window closes the runtime, which cuts the coils.

## 3. Tests (all run with `QT_QPA_PLATFORM=offscreen python -m pytest`)

```
159 passed in 5.3 s
```

New tests: `tests/test_coils_mode.py` (6: validation, independent coils, caps, stop/disarm, simulator
motion, gui arbitration, cycle_mode), `tests/test_shared.py` (4: time base, metadata round trip and
validation, directory naming, provenance), `tests/test_experiment_gui.py` (3: synthetic camera + tracker
lock without Qt; full GUI flow on the simulator: frames -> box -> lock -> velocity mode moves the particle
-> coils mode -> experiment folder -> e-stop -> deselect -> clean shutdown; dry-run GUI without camera).

Smoke runs: `experiment_gui/main.py --sim` driven by a timer for 5 s (loop 29.3 Hz at a 30 fps synthetic
camera, tracker locked, velocity mode running, clean exit).  Hardware: not run, see section 4.

## 4. Hardware

**Not exercised in this phase.**  At the time of the check (2026-11-14) no Arduino was connected to the
laptop (`/dev/ttyACM*` absent), so `build_plant('hardware')` could not be opened and the GUI was not run
on the rig.  What is known: the `pwm` and `velocity` coil paths are unchanged from the October hardware
sessions; `coils` mode uses the same pins and direction-pin convention as `hardware.currents` but has only
run on the simulator and the dry-run driver.  First use on the rig: `python experiment_gui/main.py
--hardware`, confirm the dialog, draw the robot box, then one coil at a time at a low duty while watching
the supply current.

## 5. Limitations and what phase 2 adds

* RECORD / Pause / Resume / Stop buttons are present but disabled: synchronized recording (video FFV1,
  frames.csv, control.csv, inputs.csv, events.csv) is phase 2.  `LiveTrackerFeedback.frame_listeners` is
  the hook the recorder will use, so frames are stamped where they are grabbed.
* Electrical and magnetic-field values are not shown yet (phase 3): the bench table `exp.csv` becomes the
  duty -> current -> field estimate, labelled as such; the operator's supply readings go into the metadata
  and, in phase 2, into events.
* PWM frequency is displayed as the fixed Firmata value; it cannot be changed from the PC.
* The keyboard works when the main window has focus and no text field is active.
* The GUI refresh scales each frame with Qt's smooth transform; at 640x480 this costs ~2 ms per frame.
