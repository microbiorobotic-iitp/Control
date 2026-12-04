# Experiment report: FE1_step_d000_u0.10_r1

Generated 2026-11-14T13:34:58+00:00 by the Evaluation GUI from `/home/lochan/btp/biobr/Control/Experiments/20261114_114637_protocol_FE1/20261114_115357_FE1_step_d000_u0.10_r1`.

## Identity

- sample `dish1`, particle `FE1`, shape (manual) **irregular**, operator -
- recorded 2026-11-14T11:53:57+00:00; control mode pwm, controller pid2 / ema
- software: git 0d441cdbfacbb749d337085f255f5f3630cdb3f0, dirty=True
- notes: protocol v1 (2026-11-14): idle, single-coil duty steps in 4 directions, duty ramp; case {"id": "step_d000_u0.10_r1", "type": "step", "direction_deg": 0.0, "coil": "xplus", "duty": 0.1, "rep": 1, "pre_s": 0.5, "pulse_s": 1.0, "post_s": 1.5}

## Dataset integrity

**VALID** (0 errors, 0 warnings)

## Recording

- video video.mkv (FFV1, lossless=True), 93 frames, 0 dropped, 3.02 s in 1 segment(s)
- time reference t0_utc 2026-11-14T11:46:44.732286+00:00; frame times from frames.csv
- estimates: coil_model (coil_model_v1 (thick-solenoid on-axis Fabry formula, 4-coil superposition, air core)); all electrical / field values are model estimates, not measurements

## Protocol case

```
{
  "id": "step_d000_u0.10_r1",
  "type": "step",
  "direction_deg": 0.0,
  "coil": "xplus",
  "duty": 0.1,
  "rep": 1,
  "pre_s": 0.5,
  "pulse_s": 1.0,
  "post_s": 1.5
}
```

## Calibration

- none: all lengths in pixels

## Motion

- positions: control.csv (live tracker during the recording)
- 93/93 frames detected, 0 gaps; distance 88 px; net displacement 17.6 px at 31 deg; average velocity 5.88 px/s; mean speed 28.7 px/s; max 105 px/s

### Pulses (coils-on episodes)

| # | duty | direction cmd | est. I [A] | est. |B| [mT] | est. |grad B| [mT/mm] | duration [s] | mean speed [px/s] | peak [px/s] | net disp [px] | motion dir [deg] | dir error [deg] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1 | 0 | 0.07 | 0.241 | 0.0292 | 0.98 | 33.4 | 105 | 50.1 | 14.6 | 14.6 |

## Field / excitation vs response (empirical fits, coefficients are not physical constants)

- A field strength vs velocity: not available (need at least 3 points, have 1)
- B field strength vs displacement: not available (need at least 3 points, have 1)
- C field strength vs acceleration: not available (need at least 3 points, have 1)
- D field gradient vs acceleration: not available (need at least 3 points, have 1)
- E coil current vs velocity: not available (need at least 3 points, have 1)
- F PWM duty vs response (speed): not available (need at least 3 points, have 1)
- G field direction vs trajectory (n=1): mean direction error 14.6 deg, circular std 0.0 deg, within 30 deg: 100 %
- H response under excitation sequences: 1 pulses, see the table above