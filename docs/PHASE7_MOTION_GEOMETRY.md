# Phase 7 report: motion and geometry analysis

Date: 2026-11-14.  Two new tabs in the Evaluation GUI and two analysis packages, applied to simulator
recordings (tests) and to the iron-particle protocol run of the same day.

## Modules

```
evaluation_gui/motion_analysis/kinematics.py     positions_from_experiment, kinematics, summarise_motion, align_excitation
evaluation_gui/geometry_analysis/shape_time.py   geometry_time_series, summarise_geometry
evaluation_gui/gui/motion_tabs.py                MotionTab, GeometryTab (plots + export to <experiment>/analysis/)
```

## Motion

Positions come from the offline track (`analysis/track.csv`, Tracking tab) or, as a fallback, from the
live tracker's positions logged in `control.csv`, mapped to video frames through `source_frame_index`.
Per frame: displacement, instantaneous velocity (x, y, speed, direction in the control frame, 0 = +x, 90 =
+y), acceleration, cumulative distance.  Rules enforced by the code and by tests:

* every interval is the recorded `t_mono` difference of the two frames, never a nominal frame rate;
* derivatives exist only between consecutive detected frames of the same segment whose interval is below
  `max_gap` x the median interval; across a missed detection, a pause or a long gap the derivative is NaN
  and the row is flagged `gap = 1`;
* no interpolation into the output; optional smoothing (window in frames) applies to the velocity only and
  keeps the NaNs;
* average velocity = net displacement / elapsed time between the first and the last detection of the
  window (with its direction); mean speed = mean of instantaneous speeds; distance = sum of detected steps
  (travel inside a gap is not counted).
* um and um/s columns appear when a calibration is active.

`align_excitation` joins to every frame the control state that used that camera frame (mode, commanded
direction and magnitude, pwm, per-coil duties), the estimated coil currents and the estimated field (|B|,
components, grad |B|, method), so the Motion tab shows speed and direction against the excitation and the
export carries everything needed for phase 8 (field / current / duty vs response).

Plots: trajectory (coils-on frames in red), speed with the pwm duty shaded, acceleration magnitude,
direction of motion against the commanded direction.  Export: `analysis/motion.csv`,
`analysis/motion_summary.json`.

## Geometry

From the saved track: eccentricity, aspect ratio, major / minor axis, projected area, perimeter,
equivalent diameter, circularity, solidity, Feret diameters and orientation versus time, with the
orientation unwrapped (axial, 180 deg period) for plotting and summarised as an axial mean with an
alignment index (1 = identical orientation in every frame).  The excitation of each frame is joined in;
the summary gives each measure for all frames, for coils-on and for coils-off frames so that geometrical
changes can be compared with the magnetic excitation, and the orientation plot overlays the commanded
direction.  Export: `analysis/geometry.csv`, `analysis/geometry_summary.json`.

## Tests (`tests/test_phase7.py`, 4; suite 183)

Synthetic constant-velocity track with irregular intervals, a detection gap and a pause: velocity,
direction, zero acceleration and um conversion recovered exactly; no derivative at the first frame,
inside the gap, at the first detection after the gap or across the pause; distance excludes the gap;
smoothing keeps NaNs; a long interval counts as a gap.  Orientation unwrapping and axial statistics.  On a
simulator recording: live-tracker positions, excitation alignment with estimated current and field, motion
toward the commanded direction; GUI tabs compute and export, geometry needs a saved track, motion prefers
the offline track once it exists, and the raw dataset still validates.

## Applied to the iron particle (run `Experiments/20261114_114637_protocol_FE1`, live-tracker positions, 3-frame smoothing)

| case | frames detected | coils-on mean speed | coils-on net displacement and direction | commanded |
|---|---|---|---|---|
| step +X duty 0.10 r1 | 93 / 93 | 50.0 px/s | 50.1 px at 15 deg | 0 deg |
| step -Y duty 0.10 r2 | 92 / 92 | 20.4 px/s | 20.2 px at 258 deg | 270 deg |
| step -X duty 0.10 r1 | 92 / 92 | 5.0 px/s | 2.8 px at 92 deg (no response along -X) | 180 deg |
| idle (after centring nudges) | 138 / 138 | - | 35 px at 89 deg: the meniscus returning the particle upward, max 86 px/s | - |

Estimated excitation during those pulses (coil model, dish centre): |B| ~ 0.24 mT, coil current ~ 0.07 A
at duty 0.10, labelled estimates.  No frames were lost in any case.

## Limitations

* The live-tracker fallback has the controller's loop rate (one position per control tick = per frame here)
  but no geometry; shape-vs-time needs the offline track.
* Acceleration from frame differences of a 31 Hz camera with ~1 px jitter is noisy; use the smoothing
  window or the window summaries rather than single-frame values.
* The pixel scale is still uncalibrated on the rig, so all real-data numbers are in pixels.
