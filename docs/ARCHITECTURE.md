# Architecture

## 1. The existing system (as found in the repository)

**Platform.** A physical magnetic microrobot (a small dark disc, ~10-60 px radius in the camera
image) floating on a liquid surface inside a workspace surrounded by four electromagnetic coils
(`xplus`, `xminus`, `yplus`, `yminus`). Each coil is driven through an Arduino running Firmata
(`pyfirmata2`): one direction pin and one PWM pin per coil (`config.PINS`). A USB camera (OpenCV)
looks down on the workspace. The code was written for Windows (`COM6`, `cv2.CAP_DSHOW`, an `F:` log
path). There is no simulator in the original code.

**Actuation model.** `hardware.currents(ard, dir_vec, magnitude)` is the only place that writes to
the coils. The command is a unit *direction* vector in the **control frame** (x right, y up) and a
*magnitude* that is a PWM duty fraction in `[0, 1]`. The x component selects `xplus` or `xminus`,
the y component `yplus` or `yminus`; only one coil per axis is on at a time. Because the magnetic
force on the robot follows the field gradient, the command is effectively a planar force vector.

**Units.**

| quantity | unit | where |
|---|---|---|
| position | image pixels (y down) | tracker, navigate.py, logs |
| velocity | px/s, control frame (y up) for the control law | `navigate.py` computes `raw_velocity = (pos - prev)/dt` and projects it on the path tangent |
| direction | unit vector / angle, control frame, 0 = +X, 90 deg = +Y (image up) | `hardware.currents`, `calib_model.FLIP` |
| magnitude | PWM duty fraction, hard cap `MAX_PWM` | `hardware.currents`, `config` |

**Existing control.** `navigate.py` is the closed-loop entry point: click waypoints, then a loop
at camera rate does: tracker position -> carrot-point path following (`path.py`) -> steering
direction (`control.steering_direction`) -> `control.VelocityPID` (PI(D) on the forward speed, output
in px/s, converted to PWM with the calibrated gain `G` and friction `phi`) -> calibrated meniscus
feedforward (`control.feedforward`, `calib_model.restoring_drive`) -> `combine_commands` -> one-sided
PWM slew (`PWM_SLEW`) -> `hardware.currents`. Robot lost for more than `LOST_TIMEOUT` cuts the
motors; more than `ABORT_LOST_S` aborts the run.

**Existing manual control.** `manual.py` / `new_manual.py` toggle individual coils with W/A/S/D,
select a coil with 1-4 and ramp its PWM with the arrows, in an OpenCV window. There is no
velocity/direction abstraction in manual mode and no safety supervisor beyond "Esc stops all coils".

**Calibration.** `caliberate.py` sweeps each of eight directions, `calib_model.build_model` turns
the sweeps into an inverse-distance-weighted map of restoring pull `rho(p)`, friction `phi(p)` and
speed gain `G(p)` (px/s per PWM). `storage.load_calibration` loads `sensitivity_a.pkl`.

**Tests.** None existed.

### Regression fixes made while reading the code

* `control.VelocityPID.step` clips its trim with `C.M_MAX`, which was never defined in `config.py`,
  so `navigate.py` raised `AttributeError` on its first control step. `M_MAX = CRUISE_SPEED` was added
  to `config.py` (the trim can at most double or zero the speed request). Covered by
  `tests/test_regression_existing.py::test_velocity_pid_step_runs_with_m_max_defined`.
* `calib_model.py` defined `restoring_drive` and `motion_drive` twice. The second definitions (the
  ones Python kept) referenced model keys `r_grid` / `R_grid` that `build_model` never creates, and
  interpolated a 2-D array with `np.interp`, so `control.feedforward` would have crashed as soon as a
  calibration file was present. The dead duplicates were removed; the surviving versions are the
  ones consistent with `build_model` and `local_params`. Covered by
  `test_calibration_model_functions_consistent_with_build_model_keys`.

`navigate.py`, `manual.py`, `new_manual.py`, `caliberate.py`, `hardware.py`, `tracker.py` and
`recording.py` are otherwise untouched.

## 2. The teleoperation layer (`microctl/`, `drive.py`)

```
Xbox pad  (inputs/gamepad.py) ─┐
Keyboard  (inputs/keyboard.py) ┼─ Command (commands.py) ─► ControlRuntime.submit()
CLI       (cli.py) ────────────┘        │  validate()            commands.py   range / type checks
                                        │  authorise()           safety.py     one source in control, stop always allowed
                                        │  Setpoints.apply()     setpoints.py  direction_deg | speed | duty (independent)
                                        ▼
                          control loop thread (runtime.py, one tick):
                             feedback.read()   plant.py   camera tracker | simulator | none
                             estimator.update  estimators.py  ema | hgo (Arcese) | eso (Fan)
                             supervisor.evaluate  safety.py  armed? stale input? robot lost? wall?
                             shaper.step       setpoints.py  rate-limited direction + magnitude
                             controller.step   controllers.py pid | adrc | adaptive | smc   (velocity mode)
                             actuator stage    cap |u| <= min(MAX_PWM, duty_limit), slew, write
                             driver.write()    plant.py   ArduinoCoilDriver -> hardware.currents (unchanged)
```

* **Only the loop thread writes to the coils.** Inputs never call `hardware.currents`.
* **`submit()` is synchronous**: an input gets `Decision(ok, reason)` immediately (useful error
  messages in the CLI), but the setpoints are only *read* by the loop; nothing is applied to the
  coils until the next tick passes the supervisor.
* **Setpoints** (`Setpoints`): `direction_deg`, `speed` (px/s, velocity mode), `duty` (PWM, pwm
  mode), both limits, the drive mode. The magnitude of the active mode times the unit vector of the
  direction is the command vector. A negative magnitude flips the *effective* direction by 180 deg
  without touching the stored direction. Changing one field never resets another; the only
  exceptions are deliberate: a mode change, a safe stop and a hand-over between sources zero the
  magnitude (never the direction).
* **Shaping** (`SetpointShaper`): direction turns along the shorter arc at most
  `DIRECTION_SLEW_DEG_S`, the magnitude ramps at `SPEED_SLEW` / `DUTY_SLEW`; a stop is immediate.
* **Modes.** `pwm` = open loop: the duty vector goes straight to the actuator stage (what the old
  manual scripts did, but with a direction/magnitude interface). `velocity` = closed loop: needs a
  feedback device; the selected controller turns the px/s reference into a PWM vector. Switching to
  velocity mode is rejected when no feedback exists.
* **Actuator stage.** `|u|` is capped by `MAX_PWM` *and* by the run-time duty limit in every mode
  (one knob caps the coil current); in velocity mode the controller output is rate-limited
  symmetrically (`VELOCITY_PWM_SLEW`). `navigate.py` only limits the rise; with a noisy velocity
  estimate a one-sided limit lets the PWM drop instantly on every downward noise excursion but rise
  slowly, which biased the mean PWM downward by ~30 % in simulation. `navigate.py` itself is unchanged.
* **Status.** `runtime.status()` reports commanded setpoints, shaped values, the measured/estimated
  state (position, velocity, speed along the command, motion heading) and the actual coil duties, so
  the CLI and the keyboard line always distinguish *commanded* from *measured*. Without a camera the
  measured fields are reported as unavailable; nothing is claimed to be closed loop.

### Threads

| thread | owner | blocking? |
|---|---|---|
| control loop | `ControlRuntime.start()` | blocks on `cam.snapshot()` when the camera paces the loop (as `navigate.py`), else sleeps to `LOOP_HZ` |
| CLI REPL | main thread (`CLI.loop`) | `input()`; never touches the coils directly |
| keyboard session | main thread (modal, replaces the REPL until Esc) | non-blocking reader, 50 Hz |
| gamepad | `GamepadSource` thread, `GAMEPAD_POLL_HZ` | no |
| preview | `drive.Preview` (hardware only) | `cv2.waitKeyEx`; forwards keys to the keyboard session |

### Safety supervisor (`safety.py`)

| check | behaviour |
|---|---|
| armed | outputs are off until `arm` / E / Start; `disarm` keeps the setpoints |
| source arbitration | exactly one of `cli`, `keyboard`, `xbox` is in control; `stop`, `estop`, `disarm`, `heartbeat` are accepted from any source; a hand-over applies a safe stop |
| stale input | `INPUT_TIMEOUT_S` per source (xbox 0.5 s, keyboard 1 s, cli none): no heartbeat -> outputs off and **disarmed** |
| gamepad disconnect | the source submits `stop` + `disarm` at once; the watchdog is the backstop |
| robot lost (velocity mode) | > `LOST_TIMEOUT` outputs off, > `ABORT_LOST_S` disarmed (same constants as `navigate.py`) |
| wall guard | tracked robot within `WALL_MARGIN_PX` of the edge it is pushed toward -> outputs off (any mode) |
| e-stop | `estop` latches: `arm` is refused until a `stop` clears it |
| loop errors | any exception in a tick -> outputs zeroed, request cleared; 5 in a row -> disarmed |
| limits | hard ceilings `TELEOP_SPEED_MAX`, `TELEOP_DUTY_MAX` (= `MAX_PWM`) on every command |
| shutdown | `ControlRuntime.close()` and `drive.py`'s `finally` write zero to every coil before exit |

### Simulator (`plant.MeniscusSim`)

A first-order velocity response `v' = (k (u - rho(r) r_hat - phi sign) - v) / tau` with a meniscus
pull growing with the distance from the rest centre, Coulomb-like friction, Gaussian pixel noise and
a `visible` flag, in the same units as the hardware (px, PWM, `K_FALLBACK = 900` px/s per PWM). It is
a plausibility model for tests, not an identified model of the real dish.
