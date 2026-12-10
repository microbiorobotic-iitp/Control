"""Per-fluid profiles. One JSON file per fluid in ./profiles/ holds everything that changes with the liquid:
PID gains for BOTH modes, speeds, ramp times and slews. All lengths/speeds are in micrometres;
apply_scale() converts the approach-mode ones to pixels for the current magnification."""
import copy
import json
import os

import config as C

PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'profiles')

DEFAULTS = {
    "fluid": "unnamed",
<<<<<<< HEAD
    "calib_file": None,
    "tracker_max_speed_um_s": 1500.0,
    "approach": {
        # speeds / distances (um)
        "cruise_um_s": 100.0, "min_speed_um_s": 10.0,
        "lookahead_um": 200.0, "decel_radius_um": 150.0, "roa_um": 100.0, "freeze_radius_um": 70.0,
        "speed_ramp_s": 5.0,
        # speed PI (normalised error -> PWM)
        "Kp_u": 0.05, "Ki_u": 0.05, "P_max": 0.05, "deadzone": 0.1,
        "ramp_up_per_s": 0.05, "ramp_down_per_s": 0.05,       # slew limits on the integrator (PWM/s)
        # steering
        "max_turn_deg_s": 30.0,
        # filters
        "alpha_pos": 0.4, "vel_filter_alpha": 0.15, "line_time_const_s": 1.0,
        # limits / safety
        "max_pwm": 1.0, "min_pwm": 0.0,
        "lost_timeout_s": 0.3, "abort_lost_s": 1.5,
        "reconfigure_hold_scale": 1.0,
    },
    "action": {
        # reference profile (um, um/s, s)
        "speed_um_s": 50.0, "distance_um": 200.0,
        "ramp_up_s": 3.0, "ramp_down_s": 3.0,
        "retract": True, "retract_speed_um_s": 50.0,
        "retract_ramp_up_s": 3.0, "retract_ramp_down_s": 3.0, "dwell_s": 1.0,
        # along-line PI on position error
        "max_lag_um": 40.0, "Kp_u": 0.05, "Ki_u": 0.05,
        "pos_filter_tau_s": 0.08, "pwm_tau_s": 0.2,
        "pwm_slew_per_s": 0.3, "pwm_slew_down_per_s": 0.3,
        # lateral PI (keeps the robot on the line)
        "max_lat_um": 30.0, "max_lat_pwm": 0.4,
        "Kp_lat": 0.004, "Ki_lat": 0.03, "Kd_lat": 0.0, "lat_slew_per_s": 0.1,
        # limits / safety
        "max_pwm": 0.6, "end_tol_um": 10.0, "settle_timeout_s": 5.0,
        "lost_timeout_s": 0.3, "abort_lost_s": 1.5,
    },
=======
    "tracker_max_speed_um_s": 1500.0,        # tracker search-window speed: >= fastest the robot can go
    "approach": {
        "cruise_um_s": 50.0, "min_speed_um_s": 10.0,
        "lookahead_um": 100.0, "decel_radius_um": 50.0, "roa_um": 50.0,
        "freeze_radius_um": 93.0,
        "speed_ramp_s": 5.0, "Kp_u": 0.05, "Ki_u": 0.05, "P_max": 0.001,
        "alpha_pos": 0.4, "vel_filter_alpha": 0.5,       # note: 0.4 = position smoothing ON (1.0 = off)
        "pwm_slew_per_s": 0.01, "pwm_slew_down_per_s": 0.0005,
        "vec_slew_per_s": 0.3,
        "max_pwm": 1.0, "min_pwm": 0.0,
        "lost_timeout_s": 0.3, "abort_lost_s": 1.5,
        "reconfigure_hold_scale": 1.0,
        # cross-track compensator / lateral damper (crosstrack.py)
        "Kp_ct": 0.05, "Ki_ct": 0.02, "ct_range_um": 30, "ct_deadband_um": 2,
        "max_ct_pwm": 0.2, "ct_slew_per_s": 0.3, "ct_int_vmax_um_s": 80,
        "Kd_lat_damp": 0.0, "max_damp_pwm": 0.01,
        "damp_v_dead_um_s": 60, "damp_env_on_um_s": 100, "damp_env_tau_s": 0.05
    },
    "action": {
        # kept as before: action.py may read any of these, so remove only after checking it
        "G_um_s_per_pwm": 4194.0, "phi_pwm": 0.0,
        "speed_um_s": 50.0, "distance_um": 200.0,
        "ramp_up_s": 3.0, "ramp_down_s": 3.0,
        "retract": True, "retract_speed_um_s": 50.0, "retract_ramp_up_s": 3.0, "retract_ramp_down_s": 3.0, "dwell_s": 1.0,
        "Kp_pos": 1.5, "Ki_pos": 0.6,
        "max_integral_um": 100.0, "max_lag_um": 40.0, "min_cmd_um_s": 2.0,
        "max_pwm": 0.6, "pwm_slew_per_s": 0.3, "end_tol_um": 10.0, "settle_timeout_s": 5.0,
        "lost_timeout_s": 0.3, "abort_lost_s": 1.5
    }
>>>>>>> temp-work
}


def apply_scale(profile, upp):
    """Write the approach settings into config (C) in PIXELS for the current um_per_px.
    Call after loading a profile AND every time the magnification changes."""
    a = profile['approach']
    C.CRUISE_SPEED = a['cruise_um_s'] / upp          # px/s
    C.MIN_SPEED = a['min_speed_um_s'] / upp
    C.LOOKAHEAD = a['lookahead_um'] / upp            # px
    C.DECEL_RADIUS = a['decel_radius_um'] / upp
    C.ROA = a['roa_um'] / upp
    C.FREEZE_RADIUS = a['freeze_radius_um'] / upp
    C.ALPHA_POS = a['alpha_pos']
    C.VEL_FILTER_ALPHA_INIT = a['vel_filter_alpha']
    C.LINE_TIME_CONST = a['line_time_const_s']
    C.MAX_PWM, C.MIN_PWM = a['max_pwm'], a['min_pwm']
    C.LOST_TIMEOUT, C.ABORT_LOST_S = a['lost_timeout_s'], a['abort_lost_s']


def summary(profile, upp):
    a, b = profile['approach'], profile['action']
    return (f"profile '{profile['name']}' ({profile['fluid']}) at {upp:.3f} um/px\n"
            f"  approach: cruise={a['cruise_um_s']:.0f} um/s lookahead={a['lookahead_um']:.0f} um "
            f"Kp_u={a['Kp_u']} Ki_u={a['Ki_u']} turn={a['max_turn_deg_s']} deg/s\n"
            f"  action  : speed={b['speed_um_s']:.0f} um/s distance={b['distance_um']:.0f} um "
            f"ramps={b['ramp_up_s']}/{b['ramp_down_s']} s Kp_u={b['Kp_u']} Ki_u={b['Ki_u']} "
            f"Kp_lat={b['Kp_lat']} Ki_lat={b['Ki_lat']} max_pwm={b['max_pwm']}")

def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def list_profiles():
    if not os.path.isdir(PROFILE_DIR):
        return []
    return [f[:-5] for f in sorted(os.listdir(PROFILE_DIR)) if f.endswith('.json') and not f.startswith('_')]


def load_profile(name):
    path = os.path.join(PROFILE_DIR, f'{name}.json')
    with open(path, encoding='utf-8') as f:
        p = _merge(DEFAULTS, json.load(f))
    p['name'] = name
    return p
<<<<<<< HEAD
=======


def apply_scale(profile, upp):
    """Write the approach-mode settings into config (C) in PIXELS for the current um_per_px.
    Call after loading a profile AND every time the magnification changes."""
    a = profile['approach']
    C.CRUISE_SPEED = a['cruise_um_s'] / upp          # px/s
    C.MIN_SPEED = a['min_speed_um_s'] / upp
    C.LOOKAHEAD = a['lookahead_um'] / upp            # px
    C.DECEL_RADIUS = a['decel_radius_um'] / upp
    C.ROA = a['roa_um'] / upp
    C.FREEZE_RADIUS = a['freeze_radius_um'] / upp
    C.ALPHA_POS, C.VEL_FILTER_ALPHA_INIT = a['alpha_pos'], a['vel_filter_alpha']
    C.MAX_PWM, C.MIN_PWM = a['max_pwm'], a['min_pwm']
    C.LOST_TIMEOUT, C.ABORT_LOST_S = a['lost_timeout_s'], a['abort_lost_s']


def summary(profile, upp):
    a, b = profile['approach'], profile['action']
    return (f"profile '{profile['name']}' ({profile['fluid']}) at {upp:.3f} um/px\n"
            f"  approach: cruise={a['cruise_um_s']:.0f} um/s Kp_u={a['Kp_u']} Ki_u={a['Ki_u']} "
            f"slew={a['pwm_slew_per_s']}/{a['pwm_slew_down_per_s']} per s\n"
            f"  action  : speed={b['speed_um_s']:.0f} um/s distance={b['distance_um']:.0f} um "
            f"ramps={b['ramp_up_s']}/{b['ramp_down_s']} s max_pwm={b['max_pwm']}")
>>>>>>> temp-work
