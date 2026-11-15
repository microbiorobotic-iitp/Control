# Phase 6 report: image calibration, particle detection and characterization, tracking with correction

Date: 2026-11-14.  All offline, in the Evaluation GUI; verified on simulator recordings (synthetic
microscope) because the real microscope was not available.

## Modules

```
evaluation_gui/
  calibration/calibration.py          PixelCalibration (two points + distance -> um/px with uncertainty), CalibrationLibrary
  particle_detection/detect.py        detect_contours (Otsu / fixed threshold, dark or bright, ROI), geometry(), classify_notes()
  particle_tracking/offline_tracker.py OfflineTracker (reuses tracker.RobotTracker frame-to-frame on the recorded video),
                                      reseed / clear_from (manual correction), save -> analysis/track.csv + track_meta.json + contours
  gui/analysis_tabs.py                CalibrationTab, TrackingTab (worker thread, progress, per-frame geometry table, overlay)
  gui/widgets.py                      SelectableImage: click (point) / drag (box) on the video frame in image coordinates
```

## Calibration

Pause the video at a frame with a known distance, click two points, enter the distance (and optionally
its uncertainty).  `um_per_px = d_um / d_px`; the uncertainty takes each click as 0.5 px (1 sigma) and
combines the resulting relative error with the distance's relative error in quadrature; the result is
shown as `x.xxxx +/- y.yyyy um/px (z %)`.  Saved with the experiment (`analysis/calibration.json`, with the
frame index, the two points and the optical configuration text) and/or in `<Experiments>/calibrations/`
for reuse on experiments taken with the same, validated optics (the GUI says so when loading one).
Without a calibration every geometric quantity is reported in pixels only.

## Detection and characterization (projected, 2-D)

Centroid (moments), area, perimeter, equivalent diameter, circularity, solidity, fitted-ellipse major and
minor axes, orientation (degrees counter-clockwise from +x as seen by a viewer; image y is down), aspect
ratio, eccentricity, maximum and minimum Feret diameters (hull pair distance and minimum width over hull
edge normals), all in px and in um when calibrated.  The particle shape chosen manually in the Experiment
GUI is shown as the *initial classification* and only selects derived numbers: spherical particles get the
equivalent projected diameter and a volume explicitly marked `_MODEL` with "assumes a sphere";
ellipsoidal particles get projected axes with the note that the third axis is unmeasured and no volume;
irregular particles get contour measures only.  Verified on synthetic shapes: a 30 px disc gives
equivalent diameter 60 +/- 3 px and circularity > 0.9; a 50 x 20 px ellipse at 30 degrees gives axes
100 / 40 px (within 7 / 10 %), aspect 2.5, eccentricity 0.92 and orientation 150 +/- 4 degrees.

## Tracking

Draw a box on the current frame, "Track forward": the recorded video is read frame by frame and the live
tracker's association logic (learned area / shape / darkness gates, reachability from the previous
position, partial fit at the frame edge, no coasting) is applied, with the recorded `t_mono` of each
frame.  Each row: frame index, camera frame counter, segment, `t_mono`, `t_utc`, status (full / partial /
absent / manual), confidence (1 / 0.5 / 0 / 1), the geometry, and a `manual` flag on seed frames.  Absent
frames keep NaN positions; nothing is interpolated.  Corrections: "Correct here" draws a new box on any
frame and re-tracks forward from it (rows before are kept, the seed is recorded in `track_meta.json`);
"Clear from this frame" discards rows.  The video overlay shows the trajectory history, the current
contour, the fitted ellipse and the status; the table shows the current frame's measures.  Output goes to
`analysis/` next to the raw files, which are never modified (the dataset still validates afterwards).

Verified against the simulator recording: 95 % or more of the frames tracked; median distance to the
positions the live tracker logged during the recording below 3 px; the synthetic ellipse's axes and
aspect ratio recovered within 12 %; correction in the middle of a run keeps earlier rows and marks the new
seed.

## Tests

`tests/test_phase6.py` (4): calibration math / IO / library, synthetic geometry, offline tracker with
correction and save, GUI tabs end to end (pick points, compute, save to experiment and library, box,
track in the worker thread, per-frame table with um values and shape notes, save, reload).

```
QT_QPA_PLATFORM=offscreen python -m pytest  ->  179 passed
```

## Limitations

* The tracker is the dark-blob tracker of the rig; bright particles need `dark=False` detection (available
  in `detect_contours`, not yet exposed in the tracking tab).
* One particle per track; several particles need several tracks (one `analysis/` file set each) - not yet
  in the GUI.
* Orientation of near-circular particles is ill-defined (reported but meaningless when aspect ~ 1).
* Not verified on real microscope frames in this phase (the earlier webcam datasets have no particle).
