# Architecture assessment: Experiment GUI + offline Evaluation GUI

Date: 2026-11-14.  Scope: the brief "Magnetic Microrobotics Experimental Control and Offline Evaluation
Platform", step 0 ("inspect the existing repository and provide an architecture assessment").  Nothing in
this document changes code.

## 1. What exists today (verified by reading and running it)

### 1.1 Hardware and its software interface

| item | state |
|---|---|
| Coils | 4 (x+, x-, y+, y-), one PWM pin + one direction pin each, `config.PINS` (D3/D2, D11/D7, D9/D13, D10/D12) |
| Coil geometry | from `magnetic force analysis/a1_analytical.py`: bobbin R1 5 mm, R2 15 mm, length 38 mm, wire 0.559 mm, 790 turns, 2 A rated; thick-solenoid (Fabry) on-axis model implemented |
| Driver | Arduino Uno R3 running **StandardFirmata 2.5**, driven with pyfirmata2 (`hardware.Arduino`); PWM is 8-bit at the Uno default frequency (~490 Hz on pins 3/9/10/11); **PWM frequency is not settable through Firmata** |
| Electrical measurement | **none**.  No current or voltage sensor is wired or read anywhere in the code.  The only electrical data is the bench table `magnetic force analysis/exp.csv`: duty -> coil current -> field at the pole face for the Y- coil, with and without core (20 points each) |
| Field measurement | the same table (`MEAS_FIELD`, unit ambiguous in the file: the code says mT, the comments allow gauss; 188 at full duty without core, 1139 with core; 1139 mT is implausible, 1139 G = 114 mT is plausible: **needs confirming with whoever took the data**) |
| Camera | USB microscope, 640x480 at ~31 fps, V4L2 on Linux / DirectShow on Windows, `hardware.Camera` (background grab thread) |
| Tracker | `tracker.RobotTracker` (dark blob, learned shape/darkness, partial-at-edge fitting); a benchmarked copy exists in `video_exp/` |
| Inputs | Xbox pad (pygame), keyboard (terminal and OpenCV window), CLI, all through `microctl` (added Oct 2026) |
| Control | `microctl.runtime.ControlRuntime`: command pipeline, safety supervisor, PWM and velocity modes, controllers pid / pid2 / adrc / adaptive / smc, estimators ema / hgo / eso; `drive.py` is the entry point |
| Safety | arm/disarm, e-stop, duty cap, slew, lost-robot timeout, wall guard, input timeouts, pad-disconnect stop (`microctl/safety.py`, tested) |
| Recording | `recording.py`: per-run folder with `video.avi`, `log.csv` (one row per frame, duty active during that frame), `events.csv`, `run_info.json`, `meta.json`; writer thread + queue; used by `manual.py`/`navigate.py`, **not** by `drive.py` (which has its own CSV logger `ControlRuntime.start_log`) |
| Analysis | `analyze.py` (pickled navigate logs, matplotlib), `calib_model.py`/`caliberate.py` (8-direction drive calibration), `video_exp/a1_track.py` (offline tracker on a video file) |
| Tests | 146 pytest tests (microctl, simulator, regression of the old modules) |
| Docs | README, `docs/ARCHITECTURE.md`, `docs/RESEARCH_MAPPING.md`, `docs/CONTROL_IMPROVEMENT.md` |

### 1.2 Measured facts about the plant that the platform must respect

* Speed is **not** proportional to duty: for the grey particle v = 870 u^2 px/s; for the iron fragment
  v = 1900 u px/s (`docs/CONTROL_IMPROVEMENT.md`).  Coil current is also not proportional to duty
  (`exp.csv`: 0.5 duty -> 0.6 A, 1.0 -> 2.21 A).  The brief's rule "do not assume PWM alone determines
  field" is therefore correct for this rig twice over.
* The meniscus pulls the particle toward a rest position with up to ~40 px/s; it is position dependent.
* Timing today: `time.perf_counter()` inside the loop (monotonic, good), `time.time()` only in
  `recording.py` (`t_wall`).  No UTC in the microctl logs.
* The GUI layer today is OpenCV windows (`cv2.imshow` in `drive.py`'s `Preview`, `manual.py`, tracker
  setup).  On Linux the Qt build of OpenCV requires those windows on the main thread (fixed in Oct).

## 2. What must be preserved (and how)

Keep as the hardware layer, called by the new Experiment GUI, not rewritten:

* `hardware.py` (Arduino + Camera, port/camera auto-resolution), `config.PINS`, `hardware.currents`.
* `microctl/` entirely: commands, safety supervisor, setpoints, runtime loop, controllers, estimators,
  gamepad and keyboard sources.  The GUI becomes one more command **source** (`source='gui'`) through the
  same `ControlRuntime.submit`, so every safety rule applies to GUI buttons unchanged.
* `tracker.py` for the live overlay (optional in Part 1; mandatory in Part 2).
* Safety limits in `config.py` (`MAX_PWM`, `LOST_TIMEOUT`, `ABORT_LOST_S`, `WALL_MARGIN_PX`, input timeouts)
  stay read-only from the GUI, as they are in the CLI today (`READ_ONLY` list).

Replace / retire gradually: the OpenCV preview window (becomes a Qt widget fed by the same frames), the
interactive `setup_tracker` (becomes a box-selection on the Qt image), `recording.py`'s folder layout
(superseded by the shared schema, but its design: writer thread, one log row per frame, duty active
during the frame, is right and is carried over).

## 3. Gaps against the brief

| brief requirement | gap | proposal |
|---|---|---|
| Voltage / current information | no sensors | Phase 1-3: show **estimated** current from the duty->current table (`exp.csv`), labelled "estimated (bench table 2026-10)", never as measured.  Add a sensor path (INA219 on I2C through Firmata, or a shunt on an Arduino analog pin) behind an interface `ElectricalSource`; the GUI shows "not connected" until one exists.  Do not fake values. |
| PWM frequency configurable | Firmata fixes it | record the actual fixed frequency (490 Hz, pins 3/9/10/11 on an Uno) in metadata as a *known constant*; expose a field but mark it read-only until custom firmware exists |
| Magnetic field strength / components / gradient | only a one-coil on-axis model and one bench table | Phase 3: `magnetic_field/` module with (a) the existing Fabry on-axis model extended to a 4-coil superposition with configurable coil positions/orientations relative to the workspace centre, current from the estimate or sensor; (b) the bench table as an empirical per-coil lookup; (c) a COMSOL grid importer (CSV/TXT export: x, y, [z], Bx, By, [Bz]) with interpolation and finite-difference gradient.  Each sample stores `method`, `model_version`, `assumptions`, `is_measured=false`.  **Coil positions relative to the dish are not in the repo and must be measured and entered.** |
| Common time base, UTC | microctl logs use perf_counter only | Phase 2: every record carries `t_mono` (perf_counter, seconds) and the session's `t0_utc`; frames carry the grab timestamp from the camera thread, not the processing time; sources with their own rate (gamepad 50 Hz, loop 31 Hz, future sensors) write their own files with their own timestamps; no resampling in raw files |
| Record / pause / resume / stop | partial (`recording.py` has start/stop) | Phase 2: `Recorder` with state machine, segment index on pause/resume, bounded queues, drop counters reported |
| Experiment metadata (IDs, particle shape, coil config, limits, camera) | `ask_meta` in `recording.py` asks free text | Phase 1/3: schema in `shared/data_schema`, Qt form, saved as `experiment.json` with schema version, software git hash, and the full `config.py` snapshot |
| Independent evaluation app | `analyze.py` reads pickles of navigate runs only | Phases 5-8: new `evaluation_gui/` reading only the experiment directory |
| Pixel-to-micrometre calibration | none | Phase 6 (two-point on a paused frame, reusable per optical configuration, with an uncertainty from the click precision) |
| Particle geometry (major/minor axis, Feret, eccentricity, ...) | tracker computes area, circularity, solidity only | Phase 6/7: `cv2.fitEllipse`, `cv2.minAreaRect`, convex hull, rotating-calipers Feret; shape class from metadata as the initial assumption, never as a measurement |

## 4. Proposed architecture

Both applications live in this repository (the brief's tree), with the existing modules kept at the root
as the hardware layer during Phase 1 and moved under `experiment_gui/hardware/` only once the GUI runs,
to avoid breaking `drive.py` / `navigate.py` / tests midway.

    Control/
    ├── experiment_gui/
    │   ├── main.py                 PyQt5 application; GUI thread only draws and submits commands
    │   ├── gui/                    main window, live view widget, coil panel, experiment form, record bar
    │   ├── hardware/               thin adapters over hardware.py / microctl (no logic duplicated)
    │   ├── coil_controller/        'gui' command source: per-coil manual duty + the existing modes
    │   ├── magnetic_field/         estimators: coil model, bench table, COMSOL grid; common interface
    │   ├── data_acquisition/       timestamped sample buses (loop, gamepad, keyboard, electrical, field)
    │   ├── recording/              Recorder state machine, video writer thread, CSV/JSONL writers
    │   └── experiment_manager/     experiment directory creation, metadata, integrity manifest
    ├── evaluation_gui/
    │   ├── main.py                 PyQt5, no hardware imports
    │   ├── experiment_loader/      reads the shared schema, validates, reports gaps
    │   ├── calibration/            px -> um
    │   ├── particle_detection/     OpenCV contour + geometry (from tracker.py and video_exp/)
    │   ├── particle_tracking/      offline tracker with manual correction
    │   ├── motion_analysis/        kinematics with real timestamps and gaps
    │   ├── magnetic_analysis/      time alignment with field/current logs, regressions
    │   ├── geometry_analysis/      shape-vs-time
    │   ├── comparison/             multi-experiment overlays and statistics
    │   └── export/                 CSV, figures, report
    ├── shared/
    │   ├── data_schema/            experiment directory layout, JSON schemas, schema_version
    │   ├── metadata/               dataclasses for experiment / coil / camera / particle metadata
    │   └── utilities/              time base, CSV/JSONL helpers, versioning (git hash)
    ├── microctl/, hardware.py, tracker.py, config.py ...   (existing hardware/control layer, unchanged API)
    └── Experiments/                one directory per experiment (gitignored)

Threads in the Experiment GUI (all already exist except the GUI thread):

* camera grab thread (`hardware.Camera`) -> timestamped frames,
* control loop thread (`ControlRuntime`, paced by frames) -> per-tick samples,
* gamepad thread (`GamepadSource`) -> command events,
* recorder writer thread(s) -> disk,
* Qt main thread: paints the latest frame + HUD at <= 30 Hz, submits commands.  No OpenCV windows.

GUI toolkit: **PyQt5** (installed, works with the system Qt that OpenCV already loads; Tkinter is the
fallback but has no good video widget).  Plots in the Evaluation GUI: matplotlib embedded in Qt
(installed); pyqtgraph is optional for speed later.

## 5. Shared experiment dataset (draft, to be finalised in Phase 2/4)

    Experiments/<YYYYMMDD_HHMMSS>_<experiment_id>/
      experiment.json        schema_version, ids, particle shape (manual), operator notes, software
                             (git hash, config snapshot), coil configuration, camera configuration,
                             limits, t0_utc, t0_mono, recording segments (pause/resume)
      video.avi (or .mkv)    raw frames, no overlay, codec recorded
      frames.csv             frame_index, t_mono, t_utc, (segment)
      control.csv            one row per control tick: t_mono, mode, setpoints, pwm per coil, duty limit,
                             tracker position (if the live tracker ran), controller name
      electrical.csv         t_mono, per-coil current/voltage, source ('estimated:bench_table_v1' | sensor id)
      field.csv              t_mono, B components, |B|, gradient components, method, model_version
      inputs.csv             t_mono, source (xbox/keyboard/cli/gui), command kind, value
      events.csv             t_mono, event (arm, estop, record, pause, note, fault, ...)
      manifest.json          file list with sizes and SHA-256 for integrity checks (Phase 4)

Rules carried over from `recording.py`: the duty logged with a frame is the duty active while it was
captured; every file keeps its own timestamps; nothing is resampled in raw files; the video is never
modified afterwards.

## 6. Phase plan with concrete deliverables

| phase | deliverable | files | test |
|---|---|---|---|
| 1 | PyQt5 Experiment GUI wrapping `ControlRuntime`: live view, status, source selection, per-coil manual duty, limits display, arm/stop/e-stop, experiment form | `experiment_gui/main.py, gui/, hardware/, coil_controller/`, `shared/metadata` | all existing tests pass; `drive.py` still works; GUI smoke test with the simulator |
| 2 | time base + Recorder (record/pause/resume/stop), frames.csv, control.csv, inputs.csv, events.csv | `shared/utilities/timebase.py`, `experiment_gui/recording/`, `data_acquisition/` | frame-to-row alignment test with the simulator; dropped-frame accounting |
| 3 | field estimation + electrical estimate + metadata storage | `experiment_gui/magnetic_field/`, `electrical/`, `experiment_manager/` | model vs `exp.csv` table check; COMSOL import unit test with a synthetic grid |
| 4 | dataset validation | `shared/data_schema/validate.py`, manifest | validator run on real recordings from the rig |
| 5 | Evaluation GUI shell: open / multi-open / metadata / integrity | `evaluation_gui/main.py, experiment_loader/` | opens Phase 4 datasets without hardware |
| 6 | px->um calibration, detection, tracking with manual correction | `calibration/, particle_detection/, particle_tracking/` | synthetic video tests; `video_exp` videos |
| 7 | motion + geometry analysis | `motion_analysis/, geometry_analysis/` | analytic trajectories |
| 8 | field correlation, regression, comparison, export | `magnetic_analysis/, comparison/, export/` | regressions on synthetic data |
| 9 | end-to-end on real experiments | report | real datasets |

## 7. Decisions needed before Phase 1 starts

1. **Electrical sensing**: is any current/voltage sensor available or planned (INA219, ACS712, shunt +
   analog pin)?  Until then the GUI will show the bench-table *estimate*, clearly labelled.
2. **Field table units** in `exp.csv` / `a1_analytical.py`: mT or gauss?  (188 vs 1139 at full duty,
   with/without core.)  This decides the empirical field model's scale.
3. **Coil positions** relative to the dish centre (distance from pole face to workspace centre, per coil)
   and whether cores are fitted: needed for any field estimate at the particle.
4. **Repository layout**: move the existing modules under `experiment_gui/hardware/` now (breaks the
   current scripts until updated) or keep them at the root as the hardware layer (my recommendation for
   Phases 1-4, move at Phase 5 when the Evaluation GUI needs a clean import boundary).
5. **Video container/codec** for the raw recording: MJPG in AVI (large, lossless per frame, universally
   readable) or H.264 (small, lossy).  Recommendation: MJPG for scientific raw data.

## 8. Risks

* Camera frame timestamps come from the grab thread on the PC, not from the sensor; exposure start is
  unknown.  Jitter is ~1 frame.  Documented in metadata, not hidden.
* Field at the particle without measured coil positions is a model extrapolation; the gradient even more
  so.  The evaluation app must carry the `method`/`assumptions` fields through to every plot label.
* The Uno + Firmata path has ~5 ms serial latency and no current feedback; the platform records what was
  commanded, not what flowed.
* Qt + OpenCV on the same process: keep all GUI work on the main thread (already learned the hard way).
