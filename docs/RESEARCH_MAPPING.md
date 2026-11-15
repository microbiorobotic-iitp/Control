# Research papers -> implementation mapping

The four papers in the project folder were read in full. This document records, for each one, what
it contributes, which equations were used, how they map onto this repository, and what was *not*
reproduced. Nothing here claims results on the physical rig: all numbers are from the built-in
simulator (`microctl/plant.py`) and are illustrative only.

Common ground: all four papers deal with magnetic microrobots driven by electromagnetic coils with
camera position feedback and a Python/real-time loop at 20-50 ms, i.e. exactly this repository's
setting (gradient-driven planar robot, 4 coils, ~30 Hz camera, velocity derived from vision). The
recurring technical themes that transfer directly are: (1) the velocity is not measured and must be
reconstructed from noisy positions (observers), (2) the unmodelled forces (here the meniscus pull,
friction, drag) dominate and must be estimated or rejected online, (3) the actuator gain is uncertain
and drifts (liquid, position), so adaptive or disturbance-based schemes beat fixed-gain PID.

## 1. Fan, Chen, Huang, Xie, Bi, Zhu (2022) - "Combined Magnetic Field Decoupling and Disturbance Rejection Control of Microrobots Based on Extended State Observer", IEEE RA-L 7(2)

* **Contribution.** Path tracking of a gradient-driven microrobot where coil cross-coupling, drag,
  friction and modelling error are lumped into a *total disturbance* estimated online by a linear
  Extended State Observer (ESO) and cancelled by feedforward (ADRC structure).
* **Model / equations used.** Dynamics (6)-(8): `m p'' = F - F_d + Delta`, `F_d = 6 pi eta R v` (4);
  per axis with the total disturbance (16)-(18): `p'' = f + b0 u`. ESO (22)-(23) with states
  `x1 = p, x2 = p', x3 = f`: `z' = (A - L C) z + B u + L y`, `A = [[0,1,0],[0,0,1],[0,0,0]]`,
  `B = [0, b0, 0]^T`, `C = [1,0,0]`. Control law (19)-(21): `u = (u0 - z3)/b0`,
  `u0 = kp (pr - z1) + kd (pr' - z2)`. The paper refers to Zheng/Gao [32] for the gain calculation;
  the standard bandwidth parameterisation `L = [3w, 3w^2, w^3]` from that line of work is used here.
* **Setup / results in the paper.** Helmholtz + Maxwell coils, 2x3 mm NdFeB robot in silicone oil,
  Python, 20 ms control period, camera position. Rectangular / Z / circular paths: RMSE 0.05-0.09 mm,
  better than coupling and structure-decoupling control (Tables II-IV).
* **Implemented here.**
  * `microctl/estimators.py::ExtendedStateObserver` - eq. (22)-(23) per axis, forward-Euler at the
    loop period, bandwidth `ESO_OMEGA`, nominal gain `ESO_B0` (default `K_FALLBACK / TAU_V`, i.e. the
    calibrated steady-state gain over an assumed velocity time constant). Selectable as the velocity
    estimator (`VELOCITY_ESTIMATOR = 'eso'`); its `z2` replaces the finite-difference + EMA velocity
    that `navigate.py` uses, and `z3` is reported as the disturbance estimate.
  * `microctl/controllers.py::ADRC` - eq. (19)-(21) with `kp = 0` (velocity tracking rather than
    position tracking): `u = (kv (v_ref - z2) - z3)/b0`. No calibration feedforward is added because
    the ESO already estimates the meniscus pull; adding it would compensate twice. Selectable with
    `VELOCITY_CONTROLLER = 'adrc'`.
  * Config: `ESO_OMEGA`, `ESO_B0`, `TAU_V`, `ADRC_KV` (all live-tunable with `config set`).
  * Tests: `tests/test_estimators.py` (ESO converges on clean motion, estimates a constant
    disturbance, filters noise better than finite differences), `tests/test_runtime.py`
    (`adrc/eso` tracks a 30 px/s step in the simulator; beats the legacy PID without calibration).
* **Not reproduced.** The combined Helmholtz/Maxwell coupling matrix (2)-(3), (13)-(15): this rig
  has no Helmholtz pair (the robot is not steered by torque), so the "decoupling" half of the paper
  does not apply; the magnetic coupling term in (16) is simply absent. Position tracking (`kp` term)
  is not used because the deliverable is velocity/direction teleoperation; it is a one-line change.
* **Caveats.** `b0` is not identified on the rig (the calibration measures the steady-state gain,
  not the acceleration gain); `TAU_V` is an assumption and the ESO is tolerant to it only up to a
  point. `w * dt` must stay well below 1 at the camera rate.

## 2. Arcese, Fruchard, Ferreira (2013) - "Adaptive Controller and Observer for a Magnetic Microrobot", IEEE T-RO 29(4)

* **Contribution.** For a bead pulled by gradient coils: a nonlinear force model, an optimal
  reference trajectory, an adaptive backstepping controller that stabilises tracking while
  estimating the most sensitive uncertain parameters (magnetisation = input gain, electrostatic
  charge), and a high-gain observer for the unmeasured velocity.
* **Equations used.** State form (15)-(18): `X' = Z`, `Z' = F0(X,Z) + phi theta u` with `theta`
  the unknown input gain. Adaptive law with projection (19)-(20):
  `theta_hat' = P(Gamma phi u^T [Z - Xr' + k1 (X - Xr)])`, `P` freezing the update at the lower
  bound `epsilon`. High-gain observer (21): `X_hat' = Z_hat + L G1 (X_hat - Y)`,
  `Z_hat' = F(X_hat, Z_hat, theta_hat, u) + L^2 G2 (X_hat - Y)` with `Hu` Hurwitz. Appendix A/B:
  `V = 1/2 X~^T X~ + 1/2 (theta_hat - theta)^T Gamma^-1 (theta_hat - theta)`, `V' = -k1 X~^2 - k2 Z~^2`.
* **Setup / results.** Aeon Scientific coil set, 257 um NdFeB ball in glycerine-water, 50 ms
  sampling, 40 um camera resolution; average tracking error ~100 um in experiment, robust to 20 %
  parameter errors in simulation.
* **Implemented here.**
  * `microctl/estimators.py::HighGainObserver` - eq. (21) per axis with gains `L g1`, `L^2 g2`
    (`g1 = 2, g2 = 1` puts both poles at `-L`). By default the drift model `F` is zero (kinematic
    observer); `HGO_USE_MODEL = True` uses `F = -z/tau + theta_hat u`, which only makes sense together
    with the calibration model (without it the unmodelled meniscus pull biased the velocity by ~20 %
    in simulation). Selectable with `VELOCITY_ESTIMATOR = 'hgo'`.
  * `microctl/controllers.py::AdaptiveGain` - Proposition 4 reduced to the velocity level (one
    backstepping step, no position error): `u = u_ff + (v_ref' - k1 e - F0)/theta_hat` with
    `e = v_hat - v_ref`, `F0 = -v/tau`, and `theta_hat = b0 kappa_hat`,
    `kappa_hat' = P(Gamma u e / max(|v_ref|, 1))` with the projection of eq. (20) (`kappa >= ADAPT_THETA_MIN`,
    plus an upper cap). The Lyapunov argument of Appendix A carries over unchanged for this
    first-order case (`V = e^2/2 + theta~^2/(2 Gamma)` gives `V' = -k1 e^2`). The calibrated meniscus
    feedforward is the "known model" part `F0` of the paper (`ADAPT_USE_CALIB_FF`). The observer's
    model gain `b` is kept equal to `theta_hat`, as in (21).
  * Config: `HGO_L`, `HGO_G1`, `HGO_G2`, `HGO_USE_MODEL`, `ADAPT_K1`, `ADAPT_GAMMA`, `ADAPT_THETA_MIN`, `ADAPT_USE_CALIB_FF`.
  * Tests: `test_estimators.py` (HGO convergence and noise), `test_runtime.py`
    (`adaptive/hgo` tracks with a synthetic calibration; `kappa_hat` moves from 1.0 toward the true
    gain ratio 500/900 when the simulator gain is lowered).
* **Not reproduced.** The blood-vessel force model (drag with wall effects, electrostatic and
  contact forces, pulsatile flow) and the optimal B-spline reference trajectory - none applies to a
  robot floating on a dish. The second-order backstepping (position + velocity) is not used because
  only velocity is commanded.
* **Caveats.** Without a calibration model this controller has no disturbance model (`F0` is only
  drag) and shows a steady-state error, exactly as the paper's structure predicts: it is meant to be
  used *with* the calibrated feedforward, where its value is correcting the input gain online.

## 3. Liu, Wang, Fan (2023) - "Adaptive Learning and Sliding Mode Control for a Magnetic Microrobot Precision Tracking With Uncertainties", IEEE RA-L 8(11)

* **Contribution.** Learning-based adaptive sliding-mode control (LBASMC): an RBF neural network
  learns the unknown dynamics online from the tracking state, a sliding-mode term with an adaptive
  switching gain handles the non-parametric disturbances, finite-time convergence by Lyapunov.
* **Equations used.** Model (3)-(4): `m x'' = u - c + d`, `c = 6 pi eta R x'`. RBF (5)-(6):
  `f(z) = W^T Phi(z) + eps`, Gaussian `phi_i(z) = exp(-(z - mu_i)^T (z - mu_i) / (2 sigma^T sigma))`.
  Error and sliding vector (9)-(10): `e = x - x_d`, `s = e' + lambda e`. Controller (16):
  `u = W_hat^T Phi(z) - K sign(s)`, weight law (17): `W_hat_i' = -Gamma_i^-1 Phi_i(z) s_i`,
  `z = [x', x_d'', e, e']`. Boundary layer (28): `sign(s)` replaced by `s/eps` for `|s| <= eps`.
* **Setup / results.** Same Jiangnan rig as Fan 2022, 30 Hz camera and control, Python; 11 RBF
  nodes, `Gamma = diag(0.1, 0.1)`, boundary layer 0.01. RMSE 6.5 / 4.7 px versus PID 7.4 / 10.8 px
  on two trajectories (Fig. 10).
* **Implemented here.**
  * `microctl/controllers.py::RBFSlidingMode` - per axis, velocity-tracking form. A virtual reference
    position integrates the commanded velocity (`x_d' = v_ref`) so that (9)-(10) keep their meaning
    (`e` is the position error against a point moving at the commanded speed, `e' = v_hat - v_ref`).
    (16), (17), (28) as written, with `z = [v_hat, v_d', e, e']` normalised to the configured ranges
    and 11 Gaussian nodes with centres spread over `[-1, 1]`. Weights start at zero (the paper's
    specific initial weights are not transferable). `SMC_E_MAX` caps the virtual position error
    (anti-windup when the robot cannot follow, e.g. at the duty limit).
  * Config: `SMC_LAMBDA`, `SMC_K`, `SMC_EPS`, `SMC_E_MAX`, `RBF_NODES`, `RBF_WIDTH`, `RBF_GAMMA`, `SMC_USE_CALIB_FF`.
  * Tests: `test_runtime.py` (`smc/hgo` tracks the step with the lowest RMSE of the four in the
    simulator; beats the legacy PID).
* **Not reproduced.** The adaptive switching-gain laws (20)-(21) (after Plestan et al. 2010): the PDF
  text of these two equations did not extract legibly enough to implement them faithfully, so `K` is a
  constant (`SMC_K`) with the boundary layer providing chattering reduction; Lemma 1 (bounded gain)
  then holds trivially. The finite-time convergence proof (23)-(27) assumes the adaptive gain.
* **Caveats.** The RBF weights are a PWM-valued function of the normalised state; the learning rate
  `RBF_GAMMA` interacts with the duty limit (fast learning + saturation = windup). Adding the
  calibration feedforward on top of the network made tracking *worse* in simulation (double counting
  while the network is still learning), hence `SMC_USE_CALIB_FF = False` by default.

## 4. Jiang, Yang, Ferreira, Zhang (2022) - "Control and Autonomy of Microrobots: Recent Progress and Perspective", Adv. Intell. Syst. 4, 2100279

* **Contribution.** A survey (no new method). It frames microrobot control "from open-loop to
  closed-loop": actuation and localisation as the two halves of the loop, single-robot closed-loop
  control (PID with/without ESO, adaptive, sliding mode, backstepping + high-gain observers, MPC,
  LQR), planning, swarms, and learning-based control. It prints no controller equations (the only
  equation is the Q-learning update in Sec. 6.1.1).
* **How it was used.** As the design rationale for the architecture rather than as an algorithm
  source:
  * Its definition of open loop as "human-in-the-loop ... relies on the experience of the operators
    [whose] concentration may decay" motivates having *both* an open-loop (`pwm`) mode for manual work
    and a closed-loop (`velocity`) mode that the same inputs drive, plus the watchdogs.
  * Its Table 3 lists PI + ESO (Yang et al. 2018) as the closest single-agent scheme for a planar
    gradient-driven robot and high-gain / ESO observers as the standard way to obtain the velocity
    from vision, which is why the ESO and HGO were given priority over heavier schemes (MPC, RL).
  * Its remarks on PID being "inadequate for some control tasks" under unmodelled dynamics and
    "inaccuracy of the actuation system" are the reason the research controllers are selectable
    alternatives to, not replacements of, the existing PID (kept as `'pid'` for comparison).
  * It contains nothing on joystick/gamepad/haptic teleoperation; the input design here follows
    the task brief and standard robot-teleop practice (dead zones, expo, hold-to-move), not the review.
* **Not applicable.** Swarm control, in-vivo imaging modalities, planning and RL sections.

## Simulation comparison (illustrative, not hardware)

Step of 30 px/s along +Y for 4 s, 30 Hz, 0.7 px position noise, meniscus pull 0.0005 PWM/px;
RMSE of the *true* speed along the command over t = 1.5-4 s, averaged over 3 noise seeds
(`tests/helpers.py`, `tests/test_runtime.py::test_research_controllers_beat_legacy_pid_without_calibration`).

| controller (`VELOCITY_CONTROLLER`) | estimator | calibration model | RMSE px/s | mean error px/s |
|---|---|---|---|---|
| `pid` (existing law) | `ema` (existing) | no  | 25.7 | 25.7 (stalls against the meniscus pull) |
| `pid` (existing law) | `ema` (existing) | yes | 8.0 | -6.5 |
| `pid` | `hgo` | yes | 8.0 | -6.5 |
| `adrc` (Fan 2022) | `eso` (Fan 2022) | no / yes (not used) | 8.8 | 7.7 |
| `adaptive` (Arcese 2013) | `hgo` (Arcese 2013) | no  | 15.6 | 15.5 (no disturbance model, as expected) |
| `adaptive` (Arcese 2013) | `hgo` (Arcese 2013) | yes | 6.1 | 4.9 |
| `smc` (Liu 2023) | `hgo` | no / yes (not used) | 3.2 | 1.2 |

Reading: the legacy law cannot overcome the meniscus pull without its calibration file (its trim is
capped at `M_MAX`); the ESO-based and RBF/SMC controllers do so without any model; the adaptive-gain
controller needs the model (as in the paper) and then corrects the gain online. All gains were set in
simulation and **must be re-tuned on the rig** (`config set ...` while running).

## Addendum (2026-10-29): measured plant, actuator law, `pid2`

The hardware tests described in `docs/CONTROL_IMPROVEMENT.md` changed the plant assumptions all three
research controllers rely on: the nominal input gain is now `b0 = K_PLANT / TAU_V` from measured values
(not `K_FALLBACK`), and with `ACTUATOR_LAW = 'square'` every controller commands a virtual linear input w
(v = K_PLANT w) that the runtime converts to coil duty sqrt(w).  The papers' equations are unchanged by
this; it is the same input linearisation one would apply before any of them.  The legacy PID was found to
be effectively open loop and was replaced as default by `pid2` (SIMC-tuned PID, Skogestad 2003 /
Astrom-Hagglund 2006).  On the rig: pid2 12.1 px/s RMSE, adrc 19.7, legacy pid 26.9 (40 px/s step).
