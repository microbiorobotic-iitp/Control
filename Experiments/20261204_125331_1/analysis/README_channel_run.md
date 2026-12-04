# Experiment `1` (2026-12-04 12:53 UTC): race-track microchannel, offline re-analysis

Recording: 191.7 s, 5884 lossless frames (0 dropped), PWM mode at duty 1.0, 21 direction commands from the GUI
(+X / -X / +Y / -Y), 2 mm wide transparent channel, view moved by hand to follow the particle.

## What went wrong live

| Finding | Evidence |
|---|---|
| The live tracker never followed the particle | it reported a position in 2443 of 5720 ticks; **0** of them within 10 px of the particle (median error 227 px). At t = 0 it was already locked on a stripe crossing 139 px away (`figures/live_vs_true.png`, `figures/live_tracker_error.png`) |
| Why it locked on the wrong object | it seeds and follows the **darkest blob** in the box. Here the particle is light grey with a light centre (median grey 131, rim about 60), while the channel walls (< 90) and the diagonal stripes under the dish are darker |
| Why it then drifted to the frame edges | it assumes a fixed camera; the view was moved continuously (up to 15 px per frame, about 1.3 mm total drift per lap), so the stripe or wall piece it held slid out of view |
| Side effect on the run | the false edge positions triggered the **wall guard 66 times, cutting the coils for 169 ticks (about 5.5 s)** while you were steering |

## Offline method (tools in `Control/tools/`)

1. `track_moving_view.py`: view motion by phase correlation of consecutive frames (median response 0.91); first-pass particle
   track (Hough circles + appearance template), used only to collect verified particle images.
2. `track_dp.py`: in every frame, all circles of the particle's size (two Hough sensitivities) scored against a bank of 61 particle
   images; a global dynamic-programming (Viterbi) search picks the single most consistent path (appearance, missed frames,
   random-walk motion with a speed gate from the measured maximum of 11.6 px per frame). 17 004 candidates, 5201 chosen.
3. `fix_view_drift.py`: frame-to-frame view motion drifts; every 10th frame is re-registered to a mosaic of the first lap
   (corrections up to 33 px in x, 64 px in y), giving the sharp stitched track in `mosaic_corrected.png`.
4. `measure_channel_width.py`: scale from the 2 mm channel width (see below).
5. `analyse_channel_run.py --um-per-px 28.968`: channel-frame trajectory, laps, speeds, direction response, live-vs-offline comparison.
6. `channel_physics.py`: per-lap values, speeds in mm/s and particle diameters/s, Reynolds number, Stokes drag, old vs new scale.

Verification: 42 frames spread over the video and the hardest stretches were checked by eye; every reported position is on the
particle (no false positions found). Frames without a position (333, 5.7 %) are times when the particle was out of view or
pressed against a dark wall; gaps of up to 10 frames are interpolated and flagged (`interpolated` = 1).

## Scale: from the 2 mm channel width

The scale is now set by the **2 mm channel (lumen) width**, measured by `tools/measure_channel_width.py`:

* 869 cross-sections perpendicular to the walls, cut through the drift-corrected stitched view along the whole
  track. Lumen edge = half level between each wall's darkest point and the lumen brightness, applied the same way to the thick
  outer wall and the thin inner wall.
* Median lumen width **69.04 px = 2 mm, so 28.968 um/px** (95 % CI of the median
  28.544 to 29.255). The channel is not uniform: p10 to p90 is
  59.8 to 80.8 px (1.73 to 2.34 mm
  if the mean is 2 mm). The bottom and right sections are wider than the top and left (`figures/channel_width_calibration.png`).
  The choice of edge rule is the main systematic uncertainty, roughly +-10 %.
* Cross-checks: the field of view becomes 18.54 x 13.9 mm, so the operator's "14 mm"
  matches the frame **height** (480 px, 29.17 um/px, 0.7 % from this value). The earlier analysis had applied it to the width
  (640 px, 21.875 um/px). The particle measures 0.979 mm across (IQR 0.944 to
  1.008), consistent with a 1 mm bead.
* **Effect: every length and speed in mm is 1.324 x the earlier value.** Times, lap counts and
  direction results are unchanged. The earlier outputs are kept in `old_scale_14mm_fov/`.

## Results (scale 28.968 um/px)

| Quantity | Value |
|---|---|
| Particle diameter | 0.979 mm (0.49 of the channel width) |
| Laps | 2.98 (clockwise) |
| Lap times | 71.7 s, 42.6 s, 74.1 s (the last lap is 0.99 of a lap) |
| Lap path lengths | 77.8, 64.6, 65.0 mm (total path 208.5 mm) |
| Mean speed per lap | 1.08, 1.51, 0.88 mm/s |
| Speed with coils on | median 0.88 mm/s, mean 1.15 mm/s, 99th percentile 4.56 mm/s |
| Median speed with each coil on (duty 1.0) | +X 0.46, -X 1.22, +Y 1.04, -Y 0.65 mm/s (= 0.47, 1.25, 1.06, 0.66 particle diameters/s) |
| Reynolds number (water assumed) | median 0.864, 99th percentile 4.46 (Stokes regime at typical speeds, not at the peaks) |
| Stokes drag (water, free stream, lower bound) | median 8.16 nN, 99th percentile 42.07 nN; near the floor the drag is about 2 to 4 x larger, so the magnetic force is at least this |
| Model field at dish centre, one coil at duty 1.0 | 7.62 mT, gradient 0.923 mT/mm (coil model, not measured) |
| Peaks | short bursts to 3 to 5 mm/s near the end of a coil period, as the particle nears that coil |
| Direction fidelity (moving frames, within 45 deg of the command) | -Y 80 %, +Y 67 %, -X 62 %, +X 50 %; deviations are mostly along the channel walls |

Files: `particle_track_final.csv` (one row per frame; `x_mm`, `y_mm`, `speed_um_s` now at the new scale), `channel_width.json` and
`channel_width_samples.csv` (calibration), `channel_physics.json` (laps, speeds, Re, drag), `channel_run_summary.json`.
Figures: `channel_width_calibration.png`, `channel_width_examples.png`, `channel_path_on_mosaic.png`, `channel_laps_mm.png`,
`channel_speed_mm.png`, `channel_speed_laps.png`, `channel_direction_response.png`, `scale_old_vs_new.png`, `live_vs_true.png`,
`live_tracker_error.png`. Raw files are unchanged.

## For the next channel run

* Do not rely on the live dark-blob tracker for this particle in this channel: either use the circle-based detector (the method
  above could be ported to the live view) or keep the view fixed.
* Turn the wall guard off (or the tracker off) when steering by eye with a moving view; it acts on false positions.
* The whole track is about 20 x 23 mm, larger than the 14 mm field, so either lower the magnification to see the whole track
  or log the stage position; then channel coordinates come directly.
* A photo of a ruler / graticule at the same zoom would remove the remaining scale uncertainty (about +-10 %, from where exactly the channel edge is taken), and record the fluid so drag and force can be stated properly.
