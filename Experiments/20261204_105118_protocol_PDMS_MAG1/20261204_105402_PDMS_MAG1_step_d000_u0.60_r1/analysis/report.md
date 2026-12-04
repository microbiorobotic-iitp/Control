# Experiment report: PDMS_MAG1_step_d000_u0.60_r1

Generated 2026-12-04T11:50:27+00:00 by the Evaluation GUI from `/home/lochan/btp/biobr/Control/Experiments/20261204_105118_protocol_PDMS_MAG1/20261204_105402_PDMS_MAG1_step_d000_u0.60_r1`.

## Identity

- sample `dish1`, particle `PDMS_MAG1`, shape (manual) **spherical**, operator lab
- recorded 2026-12-04T10:54:02+00:00; control mode pwm, controller pid2 / ema
- software: git 08415b8ef0676e57a85643bfaf3b73d3eca3c0a0, dirty=True
- notes: protocol v1 (2026-11-14): idle, single-coil duty steps in 4 directions, duty ramp; case {"id": "step_d000_u0.60_r1", "type": "step", "direction_deg": 0.0, "coil": "xplus", "duty": 0.6, "rep": 1, "pre_s": 0.5, "pulse_s": 1.5, "post_s": 1.5}; pixel size 21.875 um/px from operator-stated field-of-view width 14.0 mm (not a graticule calibration)

## Dataset integrity

**VALID** (0 errors, 0 warnings)

## Recording

- video video.mkv (FFV1, lossless=True), 108 frames, 0 dropped, 3.53 s in 1 segment(s)
- time reference t0_utc 2026-12-04T10:51:26.400784+00:00; frame times from frames.csv
- estimates: coil_model (coil_model_v1 (thick-solenoid on-axis Fabry formula, 4-coil superposition, air core)); all electrical / field values are model estimates, not measurements

## Protocol case

```
{
  "id": "step_d000_u0.60_r1",
  "type": "step",
  "direction_deg": 0.0,
  "coil": "xplus",
  "duty": 0.6,
  "rep": 1,
  "pre_s": 0.5,
  "pulse_s": 1.5,
  "post_s": 1.5
}
```

## Calibration

- none: all lengths in pixels

## Motion

- positions: analysis/track.csv (offline tracker)
- 108/108 frames detected, 0 gaps; distance 116 px; net displacement 21.8 px at 359 deg; average velocity 6.24 px/s; mean speed 32.9 px/s; max 60 px/s

### Pulses (coils-on episodes)

| # | duty | direction cmd | est. I [A] | est. |B| [mT] | est. |grad B| [mT/mm] | duration [s] | mean speed [px/s] | peak [px/s] | net disp [px] | motion dir [deg] | dir error [deg] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.582 | 0 | 0.863 | 2.37 | 0.271 | 1.5 | 43 | 60 | 65.4 | 359 | -1.4 |

## Field / excitation vs response (empirical fits, coefficients are not physical constants)

- A field strength vs velocity: not available (need at least 3 points, have 1)
- B field strength vs displacement: not available (need at least 3 points, have 1)
- C field strength vs acceleration: not available (need at least 3 points, have 1)
- D field gradient vs acceleration: not available (need at least 3 points, have 1)
- E coil current vs velocity: not available (need at least 3 points, have 1)
- F PWM duty vs response (speed): not available (need at least 3 points, have 1)
- G field direction vs trajectory (n=1): mean direction error -1.4 deg, circular std 0.0 deg, within 30 deg: 100 %
- H response under excitation sequences: 1 pulses, see the table above

## Geometry (projected, over detected frames)

| measure | mean | std | n |
|---|---|---|---|
| eccentricity | 0.2191 | 0.0347 | 108 |
| aspect_ratio | 1.026 | 0.00829 | 108 |
| major_axis_px | 36.05 | 0.24 | 108 |
| minor_axis_px | 35.15 | 0.186 | 108 |
| area_px2 | 983.2 | 8.44 | 108 |
| circularity | 0.8362 | 0.00865 | 108 |
| solidity | 0.9643 | 0.00335 | 108 |
| equiv_diameter_px | 35.38 | 0.152 | 108 |
| feret_max_px | 38.09 | 0.443 | 108 |
| feret_min_px | 35.04 | 0.219 | 108 |
| orientation_deg | axial mean 112.5 deg | alignment 0.89 | 108 |

- spherical: equivalent projected diameter reported; any volume is a sphere-model estimate.

## Figures

![motion](figures/motion.png)

![geometry](figures/geometry.png)

![A field strength vs velocity](figures/correlation_A.png)

![B field strength vs displacement](figures/correlation_B.png)

![C field strength vs acceleration](figures/correlation_C.png)

![D field gradient vs acceleration](figures/correlation_D.png)

![E coil current vs velocity](figures/correlation_E.png)

![F PWM duty vs response (speed)](figures/correlation_F.png)

![G field direction vs trajectory](figures/correlation_G.png)

![H response under excitation sequences](figures/correlation_H.png)
