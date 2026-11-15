# Velocity-controller improvement: what was wrong, what was changed, what was measured

Date of the measurements: 2026-10-29, on the real rig (Arduino Uno R3 + StandardFirmata on a Linux laptop,
USB microscope at 640x480 / 31 fps, four coils, dish with a floating microrobot).  All numbers below are
from the CSV logs in `logs/hwtest/` (hardware) and from `microctl/plant.py` (simulator).  Nothing in this
document is a simulator number unless it says so.

## 1. Summary

* The existing velocity PID (`control.VelocityPID`, kept as controller `'pid'`) is **effectively open
  loop**.  Its gains act on a px/s "trim" that is divided by the plant gain before reaching the coils, so a
  35 px/s error changes the duty by 0.00008.  On the rig it overshot a 40 px/s setpoint by 2x in one
  direction and undershot it by half in the other.
* The plant was identified from open-loop duty steps.  The robot that was in the dish during the closed-loop
  tests (a grey, roughly elliptical particle, R ~25 px) has **speed proportional to duty squared**
  (v = 870 u^2 px/s), a time constant below one camera frame, a breakaway near duty 0.1 and a
  position-dependent meniscus pull of up to ~40 px/s.  An earlier iron fragment behaved linearly
  (v = 1900 u px/s) with a 0.3 s stick before breakaway.  Both profiles are in `config.py`.
* A new controller `'pid2'` was written: PID in actuator units, tuned with the SIMC rules from the
  identified model, derivative on the measurement, back-calculation anti-windup, model feedforward, and a
  **static linearisation of the squared actuator law** in the runtime (controllers command a virtual linear
  input w, the coil gets sqrt(w)).  The research controllers (`adrc`, `adaptive`, `smc`) run on the same
  linearised input.
* **Hardware result (40 px/s step, 2 s, both directions, 6 runs each):** whole-run RMSE 12.1 px/s for
  `pid2` versus 26.9 px/s for the legacy PID (55 % lower), settling in 0.3 s instead of never settling to
  the right value.  `adrc` came second (20.9 px/s, slow to settle), `smc` and `adaptive` were worse than
  `pid2` on this plant.  `pid2` with the existing EMA velocity estimate is now the default
  (`VELOCITY_CONTROLLER = 'pid2'`).

## 2. What was wrong with the legacy PID

`control.VelocityPID.step` (and its vector form `microctl.controllers.VectorPID`) computes

    M = clip(Kp e + Ki int(e) + Kd de/dt, +/- M_MAX)      [px/s]
    u = ff + dir * phi + (v_ref + M) / G                   [duty]

with `KP_V = 2e-3`, `KI_V = 3e-3`, `G = K_FALLBACK = 900` when no calibration file exists.  The feedback
part of the duty is `M / G`, so the effective proportional gain is `KP_V / G = 2.2e-6` duty per px/s and the
integral gain `KI_V / G = 3.3e-6` duty per px.  Even the `M_MAX` clip (35 px/s) limits the whole feedback
contribution to 0.04 duty.  The command is therefore the feedforward `v_ref / 900` with a negligible
correction, i.e. open loop with a guessed gain.  The two hardware symptoms match: constant duty 0.211 for
every run (`pwm_max` column), 79 px/s in the direction the meniscus helps and 20 px/s in the direction it
resists, for the same 40 px/s setpoint.

Secondary issues fixed in `pid2`:

* the integral clamp (`MAX_INTEGRAL_V`, in px/s) is unrelated to the actuator saturation, so the
  integrator winds up whenever the duty limit or the slew limiter is active;
* derivative on the error kicks the coils on every setpoint change (the keyboard/CLI changes the setpoint in
  steps);
* `K_FALLBACK = 900` is wrong by a factor 2 for the iron fragment and the wrong *shape* for the grey particle.

## 3. Plant identification (hardware)

### 3.1 Iron fragment (first object, two 1 s pulses at duty 0.10, `logs/drive_test_*.csv`)

| quantity | value |
|---|---|
| steady speed at duty 0.10 | 180 - 200 px/s, so K ~ 1900 px/s per unit duty (linear) |
| time from breakaway to 90 % speed | ~0.1 s (`TAU_V` 0.1) |
| stick before breakaway at duty 0.10 | 0.3 s in both pulses |
| drift back after coils off | 60 - 80 px/s toward the rest position (meniscus) |
| tracker drop-outs | 6 - 8 of ~110 frames, only above ~150 px/s (motion blur) |

### 3.2 Grey particle (object present during all closed-loop tests, `logs/hwtest/sweep_d*.csv`)

Open-loop duty steps toward image-left (`python hwtest.py sweep`), 1.2 - 1.5 s each, PWM-mode slew
0.3 duty/s, speed from the tracked position:

| duty | speed in the last 0.4 s of the pulse (px/s) | 870 u^2 |
|---|---|---|
| 0.05 | 3.7 | 2.2 |
| 0.08 | 5.8 | 5.6 |
| 0.12 | 7.6 | 12.5 |
| 0.20 | 25.8 (peaked at 46, then the meniscus load grew) | 34.8 |
| 0.30 | 74.5 | 78.3 |
| 0.45 (duty still ramping) | 166 | 176 |

Along the 0.3 ramp the pairs (u, v) = (0.137, 17), (0.176, 30), (0.215, 39.5), (0.255, 50), (0.293, 66),
(0.300, 75) all sit on v ~ 870 u^2 (a straight line v = 399 (u - 0.09) fits the tails worse, and fails the
ramp).  A squared law is what is expected for a particle whose magnetic moment is induced by the field:
the force is proportional to the gradient of B^2, hence to the coil current squared, and in a viscous
regime speed is proportional to force.  After coil-off the speed reverses within one 31 Hz frame, so the
velocity time constant is below ~0.05 s and the plant is essentially static: v = K u^2 - d(x), where d(x)
is the meniscus pull (up to ~40 px/s here, growing with distance from the rest position).  Below duty ~0.1
the particle does not move (static friction).

### 3.3 Camera / loop

31 Hz loop paced by the camera, ~1 px tracker jitter, so the raw finite-difference velocity has ~30 px/s
of noise per sample before filtering.  Effective dead time (exposure + transfer + tracker + half a loop)
is taken as `DEAD_TIME_S = 0.07` s; it was not measured separately.

## 4. Changes

### 4.1 Actuator law and static linearisation (`config.ACTUATOR_LAW`, `microctl/runtime.py`)

With `ACTUATOR_LAW = 'square'`, every velocity controller commands a virtual input w with
v = K_PLANT w, and the actuator stage sends u = sqrt(|w|) along the commanded direction to the coils
(cap and slew still act on u).  The applied w is fed back to the controllers for anti-windup.  This is
plain static feedback linearisation of an invertible input nonlinearity (Khalil 2002, ch. 13; Astrom and
Hagglund 2006 treat the same idea under gain scheduling / nonlinear compensation).  With
`ACTUATOR_LAW = 'linear'` nothing changes.  The simulator applies the same law to its input.

### 4.2 `pid2` (`microctl/controllers.py`, class `ImprovedPID`)

Per axis, with e = v_ref - v_hat:

    u_ff = v_ref / G  (+ calibration phi and meniscus terms when a calibration model exists)
    P    = Kc e
    I'   = Kc / Ti * e + (w_applied - w_computed) / Tt       (back-calculation), |I| <= PID2_IMAX
    D    = first-order filtered Kc Td d(v_hat)/dt, filter time Td / N   (measurement only)
    w    = u_ff + P + I - D

Tuning follows the SIMC rules (Skogestad 2003) for a first-order-plus-dead-time model K, tau, theta:

    Kc = tau / (K (tau_c + theta)),   Ti = min(tau, 4 (tau_c + theta)),   Td = 0

with tau_c = theta (the "tight" SIMC choice).  For the grey particle K = 870, tau = 0.05, theta = 0.07:
Kc = 4.1e-4 w per px/s.  Ti was then doubled to 2 tau = 0.10 s after the simulator sweep (section 5)
showed the stiction-induced overshoot halves with no loss in steady-state error.  Anti-windup by
back-calculation with tracking time Tt = 0.1 s is from Astrom and Hagglund 2006, section 3.5.  The
derivative term is off by default (Td = 0, SIMC gives none for a first-order model) but implemented on the
measurement with a filter, as recommended in the same reference.

### 4.3 Research controllers

`adrc` (Fan 2022), `adaptive` (Arcese 2013) and `smc` (Liu 2023) are unchanged in structure (see
`docs/RESEARCH_MAPPING.md`); their nominal input gain b0 = K_PLANT / TAU_V now comes from the measured
plant (17 400 px/s^2 per unit w), and their gains were re-swept in the measured-plant simulator:
`ESO_OMEGA` 12, `ADRC_KV` 10, `ADAPT_GAMMA` 0.5, `SMC_LAMBDA` 2, `SMC_K` 0.03 (the 0.005 value from the
sweep stalled on hardware; 0.03 is the better of the two values tried on the rig).

### 4.4 Tools

* `hwtest.py sweep|step` runs scripted open-loop duty steps or closed-loop velocity steps on the rig with
  a watchdog (lost robot, frame edge), logs one CSV per pulse and prints RMSE / settle time / tail speed.
  `--set KEY=VALUE` overrides a config value for one run.
* `camcheck.py` checks the camera and tracker without touching the coils.

## 5. Simulator results (measured-plant model, `microctl/plant.py`)

Plant: `law='square'`, k = 870, tau = 0.05, breakaway 0.01 (w units), latency 0.07 s, 0.8 px camera noise,
meniscus 0.0005 w per px.  40 px/s step for 2 s, 3 seeds, RMSE of the true speed along the command:

| controller / estimator | RMSE whole (px/s) | RMSE last 1 s | overshoot |
|---|---|---|---|
| pid / ema (legacy) | 32.8 | 20.0 | 0 (never reaches the setpoint) |
| pid2 / ema, Kc 4.1e-4, Ti 0.1 | 10.5 | 5.9 | 12 |
| pid2 / hgo, same gains | 9.0 | 5.2 | 8.5 |
| adrc / eso, kv 10, omega 8 - 12 | 10.4 - 11.0 | 7.1 - 8.4 | 13 - 18 |
| adaptive / hgo (best of sweep, k1 40) | 20.2 | 14.1 | 0 |
| smc / hgo (best of sweep, K 0.005) | 12.0 | 9.0 | 15 |

The simulator was used only to choose gains; the decision is based on the hardware runs below.  The test
suite (`tests/test_runtime.py`) pins these simulator numbers with margin.

## 6. Hardware results (the evidence)

`python hwtest.py step --controller X --estimator Y --vref 40 --seconds 2 --duty-limit 0.4 --speed-limit 100`,
direction alternating between image-left (180 deg, meniscus helps) and image-right (0 deg, meniscus
resists), robot started between x = 256 and 352 px.  RMSE is of the finite-difference speed along the
commanded direction (3-sample smoothed) against 40 px/s, from switch-on to switch-off.  "Settle" is the
first time within 20 % of the setpoint.  Logs: `logs/hwtest/step_*_v40_*.csv`.

| controller / estimator | runs | RMSE whole run, mean [min..max] (px/s) | RMSE after settle | settle (s) | speed in last 0.5 s, dir 0 / dir 180 (px/s) | lost frames |
|---|---|---|---|---|---|---|
| **pid2 / ema** (new default) | 6 | **12.1 [9.5..14.4]** | 7.2 (6/6 settled) | 0.30 | 32 / 40 | 0 |
| pid2 / hgo | 2 | 16.7 [12.2..21.2] | 13.1 (2/2) | 0.24 | 32 / 36 | 0 |
| adrc / eso (omega 12, kv 10) | 4 | 19.7 [17.4..24.7] | 7.0 (3/4) | 1.4 | 24 / 33 | 0 |
| adrc / eso (omega 8) | 2 | 23.3 [19.2..27.4] | 9.2 (1/2) | 1.6 | 17 / 30 | 0 |
| smc / hgo (K 0.03) | 2 | 18.8 [14.8..22.8] | 12.9 (1/2) | 0.16 | 20 / 36 | 0 |
| smc / hgo (K 0.005) | 2 | 34.3 | - (0/2) | - | 4 / - | 0 |
| adaptive / hgo | 2 | 26.0 [15.6..36.5] | 23.8 (2/2) | 0.57 | 28 / 73 | 0 |
| pid / ema (legacy) | 6 | 26.9 [15.2..41.7] | 26.0 (6/6*) | 0.30 | 24 / 67 | 0 |

\* the legacy PID "settles" only in the sense that it passes through the 20 % band on its way to 2x the
setpoint (dir 180) or stays at half of it (dir 0): its duty was 0.211 in every run regardless of error.

Reading of the table:

* `pid2/ema` is the only configuration that is consistent in both directions.  Its remaining error is a
  steady 8 px/s shortfall toward image-right, where the meniscus load keeps growing as the particle moves;
  the integrator (Ti = 0.1 s) chases that ramp with a lag.  A calibration model (`caliberate.py`) would
  turn that load into feedforward and should remove most of it; this was not run.
* `adrc` has no steady-state error in principle but was slow here (1.4 s to settle in a 2 s window): the
  extended state observer with omega 8 - 12 rad/s at 31 Hz and 70 ms dead time estimates the disturbance
  slowly, and raising omega made it noisier, not faster (simulator sweep).  It is a reasonable second
  choice if the setpoint is held for several seconds.
* `smc` and `adaptive` were tuned on the earlier linear plant and were not re-derived for the squared one
  beyond a gain sweep; their results are reported for completeness, not as a recommendation.
* The `hgo` estimator did not beat the plain EMA filter on hardware for `pid2` (one of its two runs
  overshot to 90 px/s); the simulator preferred it slightly.  EMA stays the default.

## 7. How to use

    python drive.py --hardware                      # pid2 / ema is the default velocity controller
    python drive.py --hardware --controller adrc --estimator eso
    microctl> config set PID2_KC 0.0006             # live tuning; config show lists every PID2_* key
    microctl> config set ACTUATOR_LAW linear        # iron-fragment profile: also set K_PLANT 1900, TAU_V 0.1
    python hwtest.py step --controller pid2 --vref 40 --repeat 4    # repeat the measurement

## 8. Limitations and open points

* Two different objects were in the dish during the day; the closed-loop comparison is for the grey
  particle only.  The iron fragment got only open-loop pulses.  If the robot is swapped, re-run
  `hwtest.py sweep` and set `ACTUATOR_LAW`, `K_PLANT`, `TAU_V` accordingly.
* One setpoint (40 px/s), 2 s windows, 6 runs per configuration for the two main contenders and 2 - 4 for
  the rest.  The ranking pid2 > adrc > rest is clear at this sample size; the exact numbers are not.
* `DEAD_TIME_S` is an estimate, not a measurement.
* No calibration model was used (none exists for this dish); the meniscus load is handled by feedback only.
* Tracker drop-outs did not occur in any closed-loop run (speeds stayed below 100 px/s).
* The simulator's stiction model is a breakaway threshold; it does not reproduce the 0.3 s stick of the
  iron fragment.

## 9. References

Papers supplied with the project (PDFs in the project folder; titles as on the PDFs):

1. L. Arcese, M. Fruchard, A. Ferreira, "Adaptive Controller and Observer for a Magnetic Microrobot",
   IEEE Transactions on Robotics 29(4), 2013 - high-gain observer and adaptive input-gain law
   (`estimators.HighGainObserver`, `controllers.AdaptiveGain`).
2. Q. Fan et al., "Combined Magnetic Field Decoupling and Disturbance Rejection Control of Microrobots Based
   on Extended State Observer", IEEE Robotics and Automation Letters 7(2), 2022 - extended state observer and
   ADRC law (`estimators.ExtendedStateObserver`, `controllers.ADRC`).
3. Liu, Wang, Fan et al., "Adaptive Learning and Sliding Mode Control for a Magnetic Microrobot Precision
   Tracking With Uncertainties", IEEE Robotics and Automation Letters 8(11), 2023 - RBF-network sliding-mode
   law (`controllers.RBFSlidingMode`).
4. Jiang et al., "Control and Autonomy of Microrobots: Recent Progress", 2022 (review) - open-loop vs
   closed-loop rationale and observer choices; no equations were taken from it.

Textbook and tuning references used for `pid2`, the anti-windup and the actuator linearisation:

5. S. Skogestad, "Simple analytic rules for model reduction and PID controller tuning", Journal of Process
   Control 13(4), 291-309, 2003 - the SIMC tuning rules (section 4.2).
6. K. J. Astrom, T. Hagglund, *Advanced PID Control*, ISA, 2006 - PID in actuator units, derivative on the
   measurement with filtering, back-calculation anti-windup (chapter 3, section 3.5), gain scheduling /
   nonlinear compensation.
7. K. J. Astrom, R. M. Murray, *Feedback Systems: An Introduction for Scientists and Engineers*, Princeton
   University Press, 2008 - integrator windup and setpoint weighting (chapter 10).
8. H. K. Khalil, *Nonlinear Systems*, 3rd ed., Prentice Hall, 2002 - feedback linearisation (chapter 13).
9. Z. Gao, "Scaling and bandwidth-parameterization based controller tuning", Proceedings of the American
   Control Conference, 4989-4996, 2003 - ESO gains L = [3w, 3w^2, w^3] used by `adrc`.
10. J. Han, "From PID to Active Disturbance Rejection Control", IEEE Transactions on Industrial Electronics
    56(3), 900-906, 2009 - background for the ADRC alternative.
11. B. Armstrong-Helouvry, P. Dupont, C. Canudas de Wit, "A survey of models, analysis tools and
    compensation methods for the control of machines with friction", Automatica 30(7), 1083-1138, 1994 -
    stiction / breakaway model used in the simulator and in the interpretation of the stick time.

Physics of the squared actuator law (induced moment, force ~ grad(B^2)): any electromagnetism text, e.g.
D. J. Griffiths, *Introduction to Electrodynamics*, 4th ed., 2013, section 6.1 (force on a magnetic dipole,
F = grad(m . B) with m proportional to B for a linear material).
