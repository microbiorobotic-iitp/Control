# Experiment `1` (2026-12-04 12:53 UTC): race-track microchannel, offline re-analysis

Recording: 191.7 s, 5884 lossless frames (0 dropped), PWM mode at duty 1.0, 21 direction commands from the GUI
(+X / -X / +Y / -Y), 2 mm wide transparent channel, view moved by hand to follow the particle.

## What went wrong live

| Finding | Evidence |
|---|---|
| The live tracker never followed the particle | it reported a position in 2443 of 5720 ticks; **0** of them within 10 px of the particle (median error 227 px). At t = 0 it was already locked on a stripe crossing 139 px away (`figures/live_vs_true.png`, `figures/live_tracker_error.png`) |
| Why it locked on the wrong object | it seeds and follows the **darkest blob** in the box. Here the particle is light grey with a light centre (median grey 131, rim about 60), while the channel walls (< 90) and the diagonal stripes under the dish are darker |
| Why it then drifted to the frame edges | it assumes a fixed camera; the view was moved continuously (up to 15 px per frame, about 1 mm total drift per lap), so the stripe or wall piece it held slid out of view |
| Side effect on the run | the false edge positions triggered the **wall guard 66 times, cutting the coils for 169 ticks (about 5.5 s)** while you were steering |

## Offline method (tools in `Control/tools/`)

1. `track_moving_view.py`: view motion by phase correlation of consecutive frames (median response 0.91); first-pass particle
   track (Hough circles + appearance template), used only to collect verified particle images.
2. `track_dp.py`: in every frame, all circles of the particle's size (two Hough sensitivities) scored against a bank of 61 particle
   images; a global dynamic-programming (Viterbi) search picks the single most consistent path (appearance, missed frames,
   random-walk motion with a speed gate from the measured maximum of 11.6 px per frame). 17 004 candidates, 5201 chosen.
3. `fix_view_drift.py`: frame-to-frame view motion drifts; every 10th frame is re-registered to a mosaic of the first lap
   (corrections up to 33 px in x, 64 px in y), giving the sharp stitched track in `mosaic_corrected.png`.
4. `analyse_channel_run.py`: channel-frame trajectory, laps, speeds, direction response, live-vs-offline comparison.

Verification: 42 frames spread over the video and the hardest stretches were checked by eye; every reported position is on the
particle (no false positions found). Frames without a position (333, 5.7 %) are times when the particle was out of view or
pressed against a dark wall; gaps of up to 10 frames are interpolated and flagged (`interpolated` = 1).

## Results (scale 21.875 um/px from the operator-stated 14 mm field of view; channel about 90 px wall-centre to wall-centre for 2 mm, so about +-15 %)

| Quantity | Value |
|---|---|
| Laps | 3.0 (clockwise) |
| Lap times | 71.5 s, 42.1 s, 74.1 s |
| Lap path lengths | 58.5, 48.4, 49.3 mm (total path 157 mm) |
| Mean speed per lap | 0.82, 1.15, 0.67 mm/s |
| Median speed with each coil on (duty 1.0) | +X 0.35, -X 0.92, +Y 0.79, -Y 0.49 mm/s |
| Peaks | short bursts to 3 to 4 mm/s near the end of a coil period, as the particle nears that coil (not camera artefacts: correlation with view speed 0.03) |
| Direction fidelity (moving frames, within 45 deg of the command) | -Y 80 %, +Y 67 %, -X 62 %, +X 50 %; deviations are mostly along the channel walls (the channel constrains the path) |

Files: `particle_track_final.csv` (one row per frame: image and channel coordinates in px and mm, speed, motion direction,
commanded direction, coils on, wall-guard flag, live tracker position and its error, lap), `channel_run_summary.json`,
`figures/channel_path_on_mosaic.png`, `figures/channel_speed_laps.png`, `figures/channel_direction_response.png`,
`figures/live_vs_true.png`, `figures/live_tracker_error.png`. Raw files are unchanged.

## For the next channel run

* Do not rely on the live dark-blob tracker for this particle in this channel: either use the circle-based detector (the method
  above could be ported to the live view) or keep the view fixed.
* Turn the wall guard off (or the tracker off) when steering by eye with a moving view; it acts on false positions.
* The whole track is about 20 x 23 mm, larger than the 14 mm field, so either lower the magnification to see the whole track
  or log the stage position; then channel coordinates come directly.
* A photo of a ruler / graticule at the same zoom would remove the +-15 % scale uncertainty.
