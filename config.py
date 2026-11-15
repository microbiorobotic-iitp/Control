# ---------------- vision ----------------
RMIN = 10
RMAX = 60
HOUGH_PARAM1 = 100   # Canny high threshold used by HoughCircles
HOUGH_PARAM2 = 25    # accumulator threshold (lower = more sensitive, ~imfindcircles Sensitivity 0.9)
CAMERA_INDEX = 0
CAMERA_NAME = 'USB 2.0 Camera'   # Linux: pick the V4L2 capture node whose name contains this (index may change on re-plug)
FRAME_SIZE = (640, 480)
WARMUP_FRAMES = 35

# ---------------- hardware ----------------
import sys as _sys
# Windows: COM port of the Uno. Linux: the Uno enumerates as /dev/ttyACM0 (override with drive.py --port).
ARDUINO_PORT = 'COM6' if _sys.platform.startswith('win') else '/dev/ttyACM0'
# Coil -> Arduino pins.  RE-MAPPED 2026-11-14 from a pin check on the rig (pinmap.py): with the original map
# the channel called 'yminus' (D10/D12) pushed the particle toward -X, and the channel called 'xminus' (D11/D7)
# produced no motion at all up to duty 1.0 for 2 s (coil disconnected, driver channel dead, or not powered).
# Measured: D3 -> +X (12 px at duty 0.75), D9 -> +Y (10 px at 0.75), D10 -> -X (13 px at 0.75), D11 -> nothing.
# So 'xminus' is now D10/D12.  'yminus' = D11/D7 is an ASSUMPTION (the only channel left) and is UNVERIFIED:
# check the -Y coil wiring and run `python pinmap.py --names yminus` before relying on it.
# Direction pins do not change the push for this particle (induced moment, checked by flipping D2).
PINS = dict(
    xminus_dir='D12', xminus='D10',      # verified 2026-11-14: pushes -X
    yminus_dir='D7', yminus='D11',       # UNVERIFIED: produced no motion in the pin check
    yplus_dir='D13', yplus='D9',         # verified: pushes +Y
    xplus_dir='D2', xplus='D3',          # verified: pushes +X
)
# Original map (before 2026-11-14): xminus D11/D7, yminus D10/D12.

# ---------------- tracking ----------------
TRACK_LEARN_FRAMES = 30     # live frames used to learn robot size/shape/darkness
TRACK_DARK_MARGIN  = 12     # allowed gray-level rise above learned robot darkness
TRACK_MAX_SPEED    = None   # px/SECOND the robot can physically move (None = 20*radius)
LOST_TIMEOUT       = 0.3    # seconds without robot before motors are cut

# ---------------- navigation ----------------
K_FALLBACK = 900
K_FIXED = 30000
ROA = 10
LOOKAHEAD = 40           # px, how far ahead on the line the bot steers toward
CRUISE_SPEED = 35        # px/sec, velocity setpoint
DECEL_RADIUS = 10        # px, start slowing within this distance of the final goal
MIN_SPEED = 5            # px/sec floor while decelerating

USE_FEEDFORWARD = True
FF_GAIN_SCALE = 1.0
FF_MAX_MAG = 0.9          # must be <= MAX_PWM
TRIM_MAX = 1.0            # max PWM the PID may add or subtract around the calibrated base
MAX_EXCESS_PWM = 1.0      # cap on the v/k term in the calibrated drive
PWM_SLEW = 0.3            # max PWM increase per second (calibration ramp was much slower)

KP_V = 2e-3
KI_V = 3e-3
KD_V = 0
MAX_INTEGRAL_V = 100
SIMPLE_TEST_PWM = None   # back to closed loop
ABORT_LOST_S = 1.5
FREEZE_RADIUS = 20       # below this, direction noise dominates - don't trust it

MAX_PWM = 1.0
MIN_PWM = 0.00
VEL_FILTER_ALPHA_INIT = 0.5   # 1 = no filtering, lower = smoother/laggier
ALPHA_POS = 0.4               # separate from vel filter alpha, tune independently
LINE_TIME_CONST = 1           # seconds - how long a persistent deflection takes to "move" the line

VISUALIZE = True
SHOW_DEBUG = True

CALIB_FILE = 'sensitivity_a.pkl'
ROBOT_ID = 'a'
LOG_DIR = "F:/Mohit's BTP/Python Code/analysis/logs" if _sys.platform.startswith('win') else 'logs'   # Linux: ./logs next to the code

# ---------------- calibration ----------------
TEST_MAGNITUDE = 0.15    # PWM used for gain/restoring tests
TEST_DURATION = 2.0      # sec, how long each push lasts
SAMPLE_DT = 0.01         # sec, spacing between position samples while pushing/relaxing

RAMP_START      = 0.01
SWEEP_MAX       = 0.5
RAMP_STEP       = 0.005
MODEL_BINS      = 12
N_REPEATS       = 1      # loops per direction
RELAX_DURATION  = 2.0    # relax 2 s
RAMP_MAX = 0.5
MOVE_THRESH_PX = 3

RELAX_DURATION = 2       # sec, free-drift window after each push
RETURN_TOL_PX = 5        # how close to pos0 counts as "returned home"

N_LOOPS = 3              # repetitions per axis
RUN_PIN_DIAG = False
STORE_RAW_TRACES = True
MOVING_SPEED_PX_S = 8   # speed along the commanded direction that counts as "moving"


RETREAT_STEP_PWM = 0.005  # step used when lowering PWM back to 0 (raise, e.g. 0.002, to go faster)
STEP_HOLD = 0.3            # sec each PWM level is held (needs >= 3 samples: 0.4 / SAMPLE_DT = 5)
SWEEP_MAX = 0.5            # absolute safety cap on PWM during the wall sweep
FINE_START_BACKOFF = 0.02  # fine ramp starts this far below the coarse threshold
WALL_MARGIN_PX = 40        # bot counts as "at the wall" this far inside the edge
WALL_LOST_STEPS = 2        # consecutive steps with bot not visible => treated as out of workspace
WALL_NEAR_MARGIN_PX = 80   # "vanished near the wall" if last position was this close to the edge

MODEL_BINS = 12                 # position bins per ray
USE_HEADING_CORRECTION = False
HEADING_CORR_GAIN = 1.0


# ---------------- manual coil control ----------------
KEY_HOLD_TIMEOUT = 0.75   # sec; repeats of a toggle key within this gap count as "held"
DEFAULT_PWM = 0.0  # value with which the PWM will start 
MANUAL_RAMP_STEP = 0.002


# ---------------- manual coil control with recording ----------------
RECORD_FPS = 30
# RECORD_CODEC, EXPERIMENT_DIR, MIN_RAMP_STEP, MM_PER_PX

# ---------------- regression fix ----------------
# control.VelocityPID.step() clips its PID trim to +/- M_MAX (px/s) but M_MAX was never defined,
# so navigate.py raised AttributeError on the first control step. CRUISE_SPEED keeps the trim
# at most equal to the cruise setpoint (it can at most double or zero the speed request).
M_MAX = CRUISE_SPEED

# ---------------- teleoperation (drive.py / microctl package) ----------------
# Conventions: direction is an angle in degrees in the CONTROL frame (0 = +X = image right,
# 90 = +Y = image UP, counter-clockwise positive).  Speed is in px/s (needs camera feedback),
# duty is a coil PWM fraction in [0, 1] (open loop).  Both may be negative = reverse.
LOOP_HZ = 50                      # control loop rate when no camera paces the loop
TELEOP_MODE = 'pwm'               # start-up drive mode: 'pwm' (open loop) or 'velocity' (closed loop)
TELEOP_SPEED_LIMIT = CRUISE_SPEED # px/s, initial |speed| limit (adjustable at run time)
TELEOP_SPEED_MAX = 150.0          # px/s, hard ceiling the run-time limit can never exceed
TELEOP_DUTY_LIMIT = 1.0          # initial |duty| limit (adjustable at run time); 0.10 gave ~200 px/s on the real rig (2026-10-29)
TELEOP_DUTY_MAX = MAX_PWM         # hard ceiling for the duty limit
SPEED_STEP = 5.0                  # px/s per W/S press
SPEED_FINE_STEP = 1.0             # px/s per up/down arrow
DUTY_STEP = 0.01                  # duty per W/S press in pwm mode
DUTY_FINE_STEP = MANUAL_RAMP_STEP # duty per up/down arrow in pwm mode (same least count as manual.py)
DIRECTION_STEP = 15.0             # deg per A/D press
DIRECTION_FINE_STEP = 2.0         # deg per left/right arrow
LIMIT_STEP_SPEED = 5.0            # px/s per '+'/'-' press (velocity mode)
LIMIT_STEP_DUTY = 0.05            # duty per '+'/'-' press (pwm mode)
DIRECTION_SLEW_DEG_S = 360.0      # max rate at which the shaped direction turns (None = instant)
SPEED_SLEW = 100.0                # px/s^2 max rate of change of the shaped speed setpoint
DUTY_SLEW = PWM_SLEW              # duty/s max ramp of the open-loop duty (reuses navigate's PWM_SLEW)
VELOCITY_PWM_SLEW = 1.0           # duty/s symmetric rate limit on the closed-loop controller output
INPUT_TIMEOUT_S = {'xbox': 0.5, 'keyboard': 1.0, 'cli': None, 'gui': 2.0}   # stale-source watchdog (None = off); the GUI heartbeats at its refresh rate
WALL_GUARD = True                 # stop when the tracked robot is within WALL_MARGIN_PX of the edge it moves toward
STATUS_HZ = 5                     # refresh rate of the one-line status in keyboard mode

# closed-loop velocity control (used only in 'velocity' mode)
VELOCITY_CONTROLLER = 'pid2'      # 'pid' (existing law, vector form) | 'adrc' (Fan 2022) | 'adaptive' (Arcese 2013) | 'smc' (Liu 2023)
VELOCITY_ESTIMATOR = 'ema'        # 'ema' (existing finite difference + filter) | 'hgo' (Arcese 2013) | 'eso' (Fan 2022)
# ---- measured plant (hardware step/ramp tests 2026-10-29, see docs/CONTROL_IMPROVEMENT.md).  Two robots were measured:
#   iron fragment   : v = 1900 * u      px/s (duty 0.10 -> 180-200 px/s), tau ~0.1 s, ~0.3 s stick before breakaway
#   grey particle   : v =  870 * u^2    px/s (0.2 -> 36, 0.3 -> 75, fits the whole ramp), tau < 0.05 s, breakaway ~0.1 duty,
#                     meniscus pull up to ~40 px/s depending on position
# ACTUATOR_LAW tells the runtime how speed scales with duty; velocity controllers then work on a VIRTUAL LINEAR
# input w (v = K_PLANT * w) and the actuator stage applies u = sqrt(w) for 'square' (static feedback linearisation).
ACTUATOR_LAW = 'square'           # 'linear' (v = K u) | 'square' (v = K u^2, induced-moment particle: force ~ grad(B^2) ~ I^2)
K_PLANT = 870.0                   # px/s at full duty under ACTUATOR_LAW (grey particle; iron fragment: 'linear', 1900)
TAU_V = 0.05                      # s, velocity time constant (grey particle: speed reverses within one 31 Hz frame after coil-off)
DEAD_TIME_S = 0.07                # s, effective loop dead time (camera exposure+transfer ~1 frame at 30 fps, tracker, half a loop period)
BREAKAWAY_DUTY = 0.10             # duty below which the grey particle does not move (static friction); iron fragment stuck ~0.3 s at 0.10
# ---- 'pid2': PID in duty units (Astrom & Hagglund 2006 form) tuned with the SIMC rules (Skogestad 2003) from the
# measured first-order-plus-dead-time model K_PLANT, TAU_V, DEAD_TIME_S with tau_c = DEAD_TIME_S:
#   Kc = TAU_V / (K_PLANT * (tau_c + theta)) ,  Ti = min(TAU_V, 4 (tau_c + theta)) ,  Td = 0
PID2_KC = TAU_V / (K_PLANT * (2 * DEAD_TIME_S))     # (virtual) duty per px/s = 4.1e-4: SIMC with tau_c = theta; best of the grey-particle sim sweep (x0.5 and x4 were worse)
PID2_TI = 2 * TAU_V               # s integral time: SIMC gives min(tau, 4(tau_c+theta)) = tau; doubled after the sim sweep (overshoot halved, same steady error)
PID2_TD = 0.0                     # s derivative time (0 = off; derivative acts on the measurement only, filtered by PID2_N)
PID2_N = 5.0                      # derivative filter ratio (Td/N filter time constant)
PID2_TT = 0.10                    # s back-calculation tracking time for anti-windup (Astrom & Hagglund 2006, sec. 3.5)
PID2_IMAX = 0.10                  # duty, hard clamp on the integral term
PID2_FF = True                    # add the model feedforward v_ref / G (+ calibration meniscus/friction terms when a model exists)
# Fan 2022 - extended state observer / ADRC
ESO_OMEGA = 12.0                  # rad/s observer bandwidth; L = [3w, 3w^2, w^3] (bandwidth parameterisation); keep w*dt < 0.5
ESO_B0 = None                     # px/s^2 per PWM nominal input gain (None = K_PLANT / TAU_V)
ADRC_KV = 10.0                    # 1/s velocity-error gain (eq. 20-21 with kp = 0)
# Arcese 2013 - high-gain observer / adaptive input gain
HGO_L = 8.0                       # high-gain parameter L (>1); correction gains are L*g1 and L^2*g2 (poles at -L for g1=2, g2=1)
HGO_G1 = 2.0
HGO_G2 = 1.0
HGO_USE_MODEL = False             # True: include the drift model -z/tau + theta*u (only sensible with a calibration file)
ADAPT_K1 = 20.0                   # 1/s velocity error gain
ADAPT_GAMMA = 0.5                 # dimensionless adaptation gain (kappa' = Gamma * u * e / max(|v_ref|, 1))
ADAPT_THETA_MIN = 0.1             # lower bound (fraction of nominal b0) enforced by the projection operator
ADAPT_USE_CALIB_FF = True         # add the calibrated meniscus feedforward as a known input (the model term F0 of the paper)
# Liu 2023 - RBF network + boundary-layer sliding mode
SMC_LAMBDA = 2.0                  # 1/s, sliding surface s = e_dot + lambda*e
SMC_K = 0.03                      # PWM switching gain (paper's adaptive law (20)-(21) not reproduced, see docs)
SMC_EPS = 5.0                     # px/s boundary-layer thickness
RBF_NODES = 11                    # Gaussian nodes per axis
RBF_WIDTH = None                  # None = spread automatically over the input range
RBF_GAMMA = 0.1                   # learning rate (Gamma^-1 in eq. 17, applied to s normalised by TELEOP_SPEED_MAX)
SMC_E_MAX = 50.0                  # px, anti-windup cap on the virtual position error
SMC_USE_CALIB_FF = False          # the RBF network learns the equivalent control itself; adding the calibration feedforward double-counts it

# gamepad
GAMEPAD_LAYOUT = 'auto'           # 'auto' | 'xbox_linux' | 'xbox_windows' (axis/button index presets)
GAMEPAD_POLL_HZ = 50
GAMEPAD_DEADZONE = 0.15           # radial stick dead zone (fraction of full deflection)
GAMEPAD_TRIGGER_DEADZONE = 0.05
GAMEPAD_EXPO = 0.5                # 0 = linear, 1 = cubic response curve
GAMEPAD_SMOOTHING = 0.35          # EMA factor applied to axes each poll (1 = none)
GAMEPAD_STEER_RATE_DEG_S = 90.0   # left-stick X full deflection turns the direction this fast
GAMEPAD_LIMIT_RATE = 0.1          # fraction of the hard max per second while a trigger is fully pulled (slow: 0.10 duty already moves the real robot fast)
GAMEPAD_HOLD_TO_MOVE = True       # releasing the stick zeroes the magnitude (A toggles latch mode)

# ---------------- magnetic field / electrical estimates (experiment_gui.magnetic_field) ----------------
FIELD_METHOD = 'coil_model'        # 'coil_model' | 'bench_table_scaled' | 'comsol'  (all ESTIMATES; nothing is measured at run time)
BENCH_TABLE_FIELD_UNIT = 'mT'      # unit of the 'Field (0 mm)' column in magnetic force analysis/exp.csv (operator decision 2026-11-14)
COMSOL_GRIDS = {}                  # {'xplus': ('path/to/export.txt', export_current_a), ...} for FIELD_METHOD = 'comsol'
COMSOL_LENGTH_UNIT = 'm'           # units of the COMSOL export columns
COMSOL_FIELD_UNIT = 'T'
