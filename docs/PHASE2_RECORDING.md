# Phase 2 report: time base and synchronized recording

Date: 2026-11-14.  Brief: "Implement timestamp synchronization and synchronized recording."

## 1. Time base

One `shared.utilities.TimeBase` per GUI session: `t_mono` is seconds since session start on
`time.perf_counter()` (monotonic, sub-millisecond); `t0_utc` is the UTC instant of `t_mono = 0`, stored in
`experiment.json` (`timebase`) and repeated in `recording_info.json`.  Every recorded row carries `t_mono`
and `t_utc = t0_utc + t_mono`.  Intervals are never computed from wall-clock time.

Where each stream is stamped:

| stream | stamped by | clock read |
|---|---|---|
| camera frames | the camera grab thread (`hardware.Camera._loop`, `SimCamera.snapshot`) right after `cap.read()` returns | `t_perf` of arrival on the PC (the sensor has no timestamp; exposure start is unknown, ~1 frame earlier) |
| control ticks | `ControlRuntime._tick`: the tick now takes the **observation time of the frame it used** (`Sample.t` = grab time) instead of the clock read before blocking for the frame | same `t_perf` as the frame, so frame and tick align exactly; the actuator write follows within the tick (tracker + controller, a few ms) |
| commands | `Command.t` at creation in the source (GUI, keyboard, pad, CLI) | `perf_counter` |
| supervisor events | `SafetySupervisor._log` | the tick / command time that caused them |
| recorder events, notes, supply readings | `Recorder.event` | `TimeBase.now()` when logged |

Streams with different rates keep their own files and timestamps (frames at camera rate, ticks at loop
rate, commands when they happen).  Nothing is interpolated or resampled in the raw files.

## 2. Recorder (`experiment_gui/recording/recorder.py`)

* Producers (camera thread, control-loop thread, any thread that submits a command) only **copy and
  enqueue**.  Two writer threads do the disk work: one encodes video and writes `frames.csv`, one writes
  the three CSV streams.  The video queue is bounded (120 frames); when it is full the frame is dropped
  and counted, the camera and the control loop are never blocked.  Drops are shown live and stored in
  `recording_info.json`.
* State machine idle -> recording <-> paused -> stopped.  Pause stops the video, control and input
  streams; resume starts a new **segment** (column in every file, start/end times in the metadata).
  Events are logged in every state.  One recording per experiment directory; "New experiment" creates the
  next directory.
* Codecs: FFV1 in Matroska (lossless, default; 6 ms/frame encode and ~130 kB/frame on synthetic
  microscope frames here, 37 MB for 4 s of webcam video) or MJPG in AVI (`--video-codec mjpg`).  The
  container frame rate is nominal; the true frame times are in `frames.csv`.
* Files written into the experiment directory (`shared/data_schema/layout.py`):

| file | one row per | columns |
|---|---|---|
| `video.mkv` | camera frame | raw frames, no overlay |
| `frames.csv` | camera frame | frame_index (position in the video), source_frame_index (camera counter), segment, t_mono, t_utc |
| `control.csv` | control tick | t_mono, t_utc, segment, source_frame_index, dt, mode, armed, enabled, reason, source, setpoints and shaped setpoints, robot position / velocity / speed along command, pwm vector and magnitude, duty per coil, controller, estimator, controller status |
| `inputs.csv` | submitted command | t_mono, t_utc, segment, source, kind, value, accepted, reason |
| `events.csv` | event | t_mono, t_utc, segment, recorder state, kind (supervisor, record_start/pause/resume/stop, note, supply_observation), text, extra_json |
| `recording_info.json` | recording | codec, lossless flag, frame size, frames written / dropped, rows per stream, segments, recorded seconds, time reference |

`experiment.json` gets `timebase` at start and `recording` at stop.

* Operator entries from the Record bar: free-text notes and **DC-supply readings** (voltage, current typed
  from the supply display).  They are stored as `supply_observation` events with
  `"source": "operator observation of the supply display"`, never as measurements.

## 3. Hooks added to existing modules

| file | change |
|---|---|
| `hardware.py` | `Camera.listeners` (called from the grab thread with frame, t_perf, counter), `Camera.snapshot_ts()` returning the grab stamp and counter; `snapshot()` unchanged |
| `microctl/runtime.py` | `tick_listeners` (status snapshot after every tick), `command_listeners` (every submitted command with its decision); live ticks adopt the sample's observation time |
| `microctl/safety.py` | `SafetySupervisor.listeners` for every logged event |
| `experiment_gui/hardware/live_feedback.py` | uses the grab stamp and the camera counter (`frame_index` is now the camera's counter, 1-based) |
| `experiment_gui/hardware/sim_camera.py` | same listener / `snapshot_ts` contract as the real camera |
| `experiment_gui/gui/panels.py`, `main_window.py` | Record bar wired (Record, Pause, Resume, Stop and save, note, supply reading), live recording status, recording stopped and saved on window close, recorder reset by "New experiment" |
| `experiment_gui/main.py` | `--video-codec {ffv1,mjpg}` |

## 4. Tests

```
QT_QPA_PLATFORM=offscreen python -m pytest  ->  163 passed in 11 s
```

New: `tests/test_recording.py` (3) and `test_gui_record_pause_resume_stop_writes_the_dataset` in
`tests/test_experiment_gui.py`.  They check, on the simulator: every file exists; video frame count equals
`frames.csv` rows; frame indices contiguous and timestamps strictly increasing; camera counter strictly
increasing (no duplicated frames); two segments with a real gap at the pause; the first video frame is
bit-identical to the frame the camera produced (lossless path); every control row references a frame that
is in the video and is stamped within [0, 50 ms] after that frame's grab time; accepted and rejected
commands both appear in `inputs.csv` with reasons, and commands issued while paused do not; recorder,
supervisor, note and supply-observation events with structured extra data; UTC columns consistent with the
time base; `experiment.json` carries time base and recording info; the MJPG fallback; one recording per
experiment; and that a slow writer drops and counts frames without blocking the producers.

## 5. Measured on the laptop webcam (camera-only mode, 640x480, V4L2, FFV1), 4 s with one 0.5 s pause

| quantity | value |
|---|---|
| frames in video / rows in frames.csv | 119 / 119, 0 dropped |
| frame interval within a segment | mean 33.7 ms, std 2.0 ms, min 31.5, max 36.4 (nominal 33.3) |
| control rows | 119, every one referencing a frame present in the video |
| tick time minus grab time of its frame | 0.00 ms by construction (before the fix it was -32.7 ms: the tick was stamped before waiting for the frame) |
| commands / events logged | 4 / 9 |
| size | 35 MB for 4 s (FFV1); MJPG would be ~2 MB |

The microscope and the Arduino were not connected on this date; the real-camera path was exercised with
the built-in webcam, which uses the same `hardware.Camera` code.

## 6. Limitations

* Frame timestamps are PC arrival times.  Exposure-start time is not available from this camera; the
  offset is roughly one frame period and is noted in `CameraConfig.note`.
* `control.csv` rows are stamped with the observation time of the frame they used; the moment the duty
  reached the coils is a few milliseconds later (tracker + controller + serial), not logged separately.
* FFV1 at 30 fps writes ~9 MB/s on real frames; long recordings need disk space (about 0.5 GB per minute).
  Use `--video-codec mjpg` when lossless frames are not needed.
* No electrical or magnetic-field streams yet (phase 3): `electrical.csv` / `field.csv` are not written.
* Dataset integrity manifest (hashes) is phase 4.
