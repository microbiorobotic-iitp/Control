EXPERIMENT_DIR = 'experiments'
RECORD_CODEC = 'MJPG'
RECORD_FPS = 30
LOG_DIR = "F:/Mohit's BTP/Python Code/analysis/logs"

# ---------------- camera ----------------
CAMERA_INDEX = 0
FRAME_SIZE = (640, 480)
WARMUP_FRAMES = 35

# ---------------- hardware ----------------
ARDUINO_PORT = 'COM6'
PINS = dict(
    yminus_dir='D7', yminus='D11',
    xminus_dir='D12', xminus='D10',
    yplus_dir='D6', yplus='D9',
    xplus_dir='D13', xplus='D3',
)

# ---------------- navigation ----------------
# Defaults only: profiles.apply_scale() overwrites these (in px) from the profile JSON.
ROA = 10
LOOKAHEAD = 40
CRUISE_SPEED = 35
DECEL_RADIUS = 10
MIN_SPEED = 5
FREEZE_RADIUS = 20

MAX_PWM = 1.0
MIN_PWM = 0.00
VEL_FILTER_ALPHA_INIT = 0.5   # 1 = no filtering, lower = smoother/laggier
ALPHA_POS = 1.0
LOST_TIMEOUT = 0.3            # seconds without robot before motors are cut
ABORT_LOST_S = 1.5

VISUALIZE = True

# ---------------- UNVERIFIED: no reader in the files I have ----------------
# Grep each name; delete the line if nothing outside config.py uses it.
RMIN = 10                     # old Hough tracker (vision.py / simple_tracker.py?)
RMAX = 60
HOUGH_PARAM1 = 100
HOUGH_PARAM2 = 25
LINE_TIME_CONST = 1           # crosstrack.py?
SHOW_DEBUG = True
PWM_SLEW = 0.3                # action.py?

# ---------------- manual coil control (new_manual.py) ----------------
KEY_HOLD_TIMEOUT = 0.75
DEFAULT_PWM = 0.0
MANUAL_RAMP_STEP = 0.002