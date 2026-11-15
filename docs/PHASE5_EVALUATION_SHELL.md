# Phase 5 report: Evaluation GUI shell

Date: 2026-11-14.  Brief: "Develop the separate Evaluation GUI: Open Experiment, Load Multiple Experiments,
Display Experiment Metadata, Display Recording Information, Validate Dataset Integrity; show missing files
or synchronization problems before analysis."  No hardware is required or imported (checked by a test that
imports the package in a fresh interpreter and asserts that neither `microctl`, `hardware`, `pyfirmata`,
`pygame` nor `experiment_gui` is loaded).

## Modules

```
evaluation_gui/
  main.py                          python evaluation_gui/main.py [dir ...] [--all Experiments]
  experiment_loader/loader.py      Experiment (metadata, recording info, validation report, lazy pandas streams,
                                   frame <-> t_mono mapping, control row of a frame), ExperimentSet, VideoReader
  gui/main_window.py               EvalMainWindow: experiment list, Open / Load multiple / Remove, tabs, log
  gui/widgets.py                   ExperimentList, MetadataTree, RecordingPanel (matplotlib), IntegrityPanel, VideoPlayer
```

## Functionality

* **Open experiment / Load multiple**: one directory, or every sub-directory of a folder that contains
  `experiment.json`.  Each experiment is validated on load (`shared.data_schema.validate`) and listed with an
  `[OK]` / `[INVALID]` badge; invalid ones are shown in red and can still be inspected.
* **Video tab**: frame-accurate player (slider = video frame index; previous / next frame; play at 0.25x to
  2x of the recorded rate, which is taken from `frames.csv`, not the container).  The caption shows `t_mono`,
  `t_utc`, segment, camera frame counter and the control row that used that frame (mode, setpoints, pwm,
  tracked position).  An `overlay` hook draws on the displayed frame; phase 6 uses it for the trajectory.
* **Recording tab**: codec, losslessness, frame size, frames written / dropped, recorded seconds, segments,
  row counts, streams present, time reference, estimate method, pixel calibration; plots of camera frame
  intervals (pause gaps marked) and of coil duties with the tracked position over time.
* **Metadata tab**: the whole `experiment.json` as a tree (ids, particle shape, coil configuration, limits,
  camera, software provenance, config snapshot, time base, recording, field model).
* **Integrity tab**: the validator report (errors, warnings, counts) and a re-validate button that recomputes
  the SHA-256 hashes.
* Raw files are never written by this application.

## Tests (`tests/test_evaluation_gui.py`, 3; whole suite 175)

Loader: streams, validation, frame <-> time mapping in both directions, control row of a frame, exact
backwards seeking in the video, metadata-only experiments, duplicate loading, set table.  GUI (offscreen):
list badges, selection drives all tabs, metadata tree populated, recording info text, video navigation by
button / slider / play timer, overlay hook, no-video experiment, loading a whole folder, remove,
re-validate.  Package isolation from hardware modules.

Smoke run on the two real webcam datasets from phase 2: the one recorded before the timestamp fix is
listed `[INVALID]`, the other `[OK]`; frame 50 of the second shows `t_mono 2.323 s`, its UTC time, camera
frame 104 and the control row that used it.

## Limitations / next

* No analysis yet: calibration, detection, tracking (phase 6), motion and geometry (phase 7), field
  correlation, comparison, export (phase 8) are added as tabs on this shell.
* Large recordings are read fully into pandas on first access of a stream (tens of MB of CSV are fine; hours
  of recording would need chunking).
* The container frame rate is ignored on purpose; playback speed comes from the recorded frame times.
