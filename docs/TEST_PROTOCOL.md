# Standard particle characterization protocol (v1)

Purpose: give every magnetic microparticle the same, scripted, fully recorded set of tests so that
particles, duties, directions and later control runs can be compared in the Evaluation GUI without
depending on who operated the rig.  The runner is `protocol.py`; it drives exactly the pipeline the
Experiment GUI uses (runtime, safety supervisor, tracker, recorder, field estimator) and writes standard
experiment directories.

## Before a run (operator checklist)

1. Microscope focused, particle roughly in the middle of the field, nothing else dark and particle-sized in
   view (the auto-locator picks the largest dark blob clear of the frame edge; use `--roi X Y W H` otherwise).
2. Coil supply on, current limit set; note the supply voltage / current limit for the Experiment metadata.
3. Pixel scale known or a calibration target photographed in the same optical configuration (the
   Evaluation GUI's Calibration tab turns it into um/px; the protocol itself works in pixels).
4. `python pinmap.py --names xplus xminus yplus yminus` once per wiring session if anything was re-plugged.
5. No other program holding the camera (OBS, a GUI instance).

## Run

```
python protocol.py --hardware --particle-id FE1 --shape irregular --sample-id dish1 --operator <name> --yes
```

Defaults: duties 0.10, 0.20, 0.30, 0.50 (ascending), pulse 1.0 s with 0.5 s before and 1.5 s after, idle
3 s, ramp to 0.8 over 4 s, FFV1 lossless video, watchdog margin 40 px, maximum allowed predicted speed
150 px/s.  Everything is adjustable on the command line and recorded in each case's `protocol.json`.

## Cases, in order

| case id | stimulus | purpose |
|---|---|---|
| `idle` | coils off, 3 s | tracker jitter, meniscus / flow drift, baseline |
| `step_dDDD_uU.UU_rN` | one coil (direction 0 / 90 / 180 / 270 deg = x+ / y+ / x- / y-) at duty U for the pulse length | speed, breakaway, direction fidelity, drift-back after the pulse; one experiment per step |
| `ramp_dDDD_uU.UU` | duty ramped linearly from 0 to U over 4 s toward the direction with most room | breakaway duty and the speed-vs-duty curve in one record |

Scheduling rules (automatic):

* Lowest duty first.  Within a duty the direction with the most free room is run first, so the opposite
  case brings the particle back toward the centre.
* The room required for a case is `margin + 1.3 x predicted peak speed x pulse`, where the predicted speed
  is extrapolated linearly from the highest duty measured so far; a duty whose predicted speed exceeds
  `--max-speed` is skipped (the tracker loses fast particles and the watchdog cannot stop them in time).
* After every case the runner checks that the particle is still tracked.  If not, it re-selects it in the
  current frame; failing that, it pulls with the coil opposite to the last push (duty 0.1, 0.2, 0.3, 3 s each)
  while watching the camera and stops the instant a particle-sized dark blob appears.  Recovery is never
  recorded as a case.  If recovery fails the remaining cases are marked `skipped: particle lost`.
* Watchdog during a pulse: particle not visible for 0.3 s or within `--margin` px of the frame edge ->
  coils off, case marked `aborted`.

## Outputs

```
Experiments/<utc>_protocol_<particle-id>/
  protocol_log.txt               timestamped log of everything the runner did
  protocol_summary.csv           one row per case: parameters, frames, dropped, displacement along the command,
                                 perpendicular drift, peak and steady (last 0.5 s) speed, breakaway time,
                                 drift-back after the pulse, lost ticks; skipped / aborted reasons
  protocol_summary.json          the same plus the particle's tracked size / darkness, pins, arguments and a
                                 duty -> speed fit (linear and square law, R^2, per direction) with a suggested
                                 ACTUATOR_LAW / K_PLANT
  <utc>_<particle>_<case>/       one standard experiment per case: video, frames / control / inputs / events /
                                 electrical / field CSV, experiment.json, recording_info.json, manifest.json,
                                 protocol.json (case parameters, particle size, duty slew, pin map)
```

Open the run folder in the Evaluation GUI with "Load multiple" (or `python evaluation_gui/main.py --all
<run folder>`) to inspect every case, validate integrity, track, and (phase 7/8) compare.

## Reading the summary

* `tail_speed_px_s` vs `duty` per direction is the plant characteristic.  The fit tells whether the
  particle behaves linearly (permanent moment) or quadratically (induced moment) and gives `K_PLANT` for
  `config.py`.  Directions should agree within the meniscus asymmetry; a direction that is systematically
  slower or absent points at a coil / wiring problem (see `docs/HARDWARE_NOTES.md`).
* `breakaway_s` (steps) and `breakaway_duty` (ramp) quantify static friction.
* `post_drift_along_px` after the pulse is the meniscus restoring pull at that position.
* `disp_perp_px` is the cross-axis motion: coil misalignment or a flow in the dish.

## Generalising to new particles

The protocol is particle-agnostic: run it once per particle with its own `--particle-id` and `--shape`.
Expect to adjust only `--duties` (start low for responsive particles) and `--thresh` (grey particles need a
higher threshold, e.g. 110).  Because every case is a standard experiment directory with the same metadata
and streams, the comparison tools of phase 8 can put particles side by side on duty, current, field or
gradient axes.  Closed-loop (velocity-mode) cases are deliberately not in v1; they should be added as a
v2 case type once `K_PLANT` and the actuator law for the particle have been set from a v1 run.

## Runs on the iron particle FE1 (2026-11-14)

Particle: R 6.3 px, very dark (grey 37 on a 117 background), rest position near the top of the frame
(x ~ 358, y ~ 85 - 140); the meniscus pulls it back there after every push.

Run 1 (duties from 0.3): x- at 0.3 moved 26 px (steady 11.5 px/s); y- at 0.3 pulled the particle out of
the field within 0.2 s, recovery failed, repositioned by hand.  Fixes: duties start low, speed-based room
prediction, re-selection / recovery, dark-threshold seeding of the tracker (an Otsu seed picked the dark
meniscus band next to the particle).

Run 2 (0.1 only; 3 steps + ramp): y- 63 px/s steady / 131 peak; x+ 24 / 157; x- 2 / 19; ramp to 0.1
toward y-: breakaway at duty ~0.033.

Run 3 (USB bus reset mid-run): camera feed froze silently and the Arduino dropped (I/O error); every case
after the freeze had 0 frames.  Fixes: camera-stall detection aborts the run and cuts the coils, a lost
serial link no longer hides the summary.  The camera had re-enumerated ~68 times during the day (USB
device number 68): check the hub / cable; put the Arduino and the microscope on separate root ports.

Run 4 (complete, `Experiments/20261114_114637_protocol_FE1/`, 364 MB, 12 steps + idle + ramp, 0 frames
lost, every case validates):

| coil | duty | steady speed px/s | peak px/s | displacement px | drift back px |
|---|---|---|---|---|---|
| +X (D3) | 0.05 / 0.07 / 0.10 / 0.10 | 10.3 / 27.1 / 16.0 / 29.5 | 13 / 43 / 121 / 100 | 10 / 25 / 43 / 49 | -5 / -18 / -36 / -34 |
| -X (D10) | 0.05 / 0.07 / 0.10 / 0.10 | 0.5 / 1.9 / -1.2 / 1.3 | 2 / 3 / 4 / 7 | 0 / 2 / 0 / 2 | ~0 |
| -Y (D11) | 0.05 / 0.07 / 0.10 / 0.10 | 4.8 / 6.3 / 7.9 / 17.2 | 18 / 35 / 48 / 40 | 8 / 13 / 15 / 20 | -8 / -11 / -15 / -20 |
| +Y (D9) | all | skipped: no room (the rest position is 85 - 140 px from the top edge) | | | |

Per-direction gain at this position (steady speed / duty): +X ~250, -Y ~120, -X ~6 px/s per unit duty.
Ramp toward -Y to 0.18: breakaway at duty 0.033, then a runaway to 290 px/s as the particle approached the
coil (the gradient grows toward the coil).  Repeatability at the same duty is poor (16 vs 30 px/s for +X
at 0.10): the pulse is short compared with the breakaway stick and the meniscus load depends on the
position reached.

What this says about the rig, not the particle: the response is strongly position dependent (the particle
sits far from the -X coil and close to the top), so a single `K_PLANT` is not meaningful here; the
per-direction values above are what the plant looks like *at the rest position*.  Centring with the coils
failed because the meniscus returns the particle to its rest point within seconds; a flatter meniscus
(larger dish / more liquid / clean rim) or a mechanical stage move is needed before a symmetric
characterization is possible.
