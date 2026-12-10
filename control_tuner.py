"""control_tuner.py - single-window "glass box" view of the approach-mode control loop, with live sliders.

Run:   python control_tuner.py            (optional: --scale 0.8 to shrink the window on a small screen)

It does the same start-up as navigate.py (experiment name, fluid profile, magnification, tracker set-up, goals),
then opens ONE window that contains:

  top-left     live camera with the path, trail and one coloured ARROW PER CONTROL TERM
  top-right    tabs of SLIDERS (every approach parameter in the loop). Changes act on the very next frame.
               Right-click a slider = back to the loaded value, wheel or +/- over a slider = fine adjust.
  bottom-left  4 scopes: speed | push PWM | cross-track error | lateral PWM
  bottom-right TERM TABLE: every stage of the control flow, its live value, a sparkline and a flag
               (CLIP / LIMIT / SLEW / CAP / FROZEN / AXIS ...) that tells you when a limiter is the one in charge
  bottom       hover help (what the thing under the mouse does, what happens if you raise/lower it)
               + an automatic DIAGNOSIS ("speed low and slew limiter active -> raise pwm_slew_per_s")

Keys - the SAME as navigate.py (menu / approach / start screen):
  start screen   S or ENTER select robot (tracker set-up)   M manual coil panel (drive the robot out of a dark spot)   Q quit
  idle ("menu")  P approach (go to the goals)   M manual   G new goals   R robot / magnification / mask   F reload profile JSON
                 A action (pull the cell)   T tune last run   Q quit
  during a run   Q stop (back to idle)   R stop + reconfigure, then continue   M switch to manual (duty is held)
  manual panel   exactly new_manual.py: ENTER/P = hold the duty and leave, ESC = coils off
Tuner-only extras (none of them collides with navigate.py):
  1 cross-track comp on/off   2 lateral damper on/off   3 smoother bypass   4 corner blend off
        (the four toggles are "mute" switches: turn one off to SEE what it was contributing)
  Z zero the speed integrator   B clear learned cross-track bias   S save tuned profile (not on the start screen)
  SPACE pause the plots   , .  previous / next tab   + - over a slider = fine adjust   ESC = also stops a run
  V replay the last run (video + every vector drawn on it + scopes with a moving cursor), in this same window

Arrow colours on the camera (length = sqrt scale, so tiny terms are still visible):
  white = path direction   green = speed-PID push   grey = baseline   orange = cross-track compensator
  magenta = lateral damper   yellow = FINAL command

Everything is recorded like a normal approach run (navigate.start_run), plus tuner_terms.csv (every term, every
frame) and approach_params_end.json in the run folder; each slider move is written to events.csv.
S writes ONLY the changed approach keys to profiles/<fluid>_tuned_<time>.json (the original JSON is never touched).
"""
import csv
import json
import os
import sys
import textwrap
import time
import traceback
from collections import deque
from dataclasses import asdict
from datetime import datetime

import cv2
import numpy as np

import config as C
import display
import navigate as N
import profiles
from action import ConstantHolder, PositionHolder, VectorSmoother
from control import VelocityPID, axis_limit
from crosstrack import CrossTrackCompensator, LateralDamper
from hardware import Arduino, Camera, currents
from live_tune import LIVE
from path import advance_segment, segment_geometry
from recording import Experiment, duties_from_vector, duty_columns
from storage import save_log
from tracker_config import Cfg, Scale
from tracker_setup import robot_geometry, setup_tracker
from vision import get_tracker, set_tracker
import threading
from types import SimpleNamespace
import run_metrics
import shutil
import profile_compare
# ============================================================================ layout (design pixels)
W, H = 1440, 990
CAM_X, CAM_Y, CAM_W, CAM_H = 10, 40, 640, 480
PX, PW = 660, 770                                  # slider panel
TAB_Y, TAB_H = 40, 28
ROW_Y0, ROW_H = 80, 48
TX0, TX1 = PX + 200, PX + 470                                # slider track
SC_X, SC_Y, SC_W, SC_H, SC_GAP = 10, 528, 345, 160, 4
TB_X, TB_Y, TB_ROW = 720, 528, 13                  # term table
HELP_Y = 858
AFTER_REACHED = 'manual'      # when the goal is reached: 'manual' = back to the last manual duty, 'position_hold' = navigate.py's PositionHolder
NH = 450                                           # samples kept (~15 s @ 30 fps)

BG, PANEL, GRID = (26, 26, 30), (40, 40, 46), (70, 70, 78)
WHITE, GREY, DIM = (235, 235, 235), (150, 150, 150), (100, 100, 105)
GREEN, YELLOW, ORANGE, MAGENTA = (90, 220, 90), (0, 230, 255), (0, 150, 255), (230, 80, 230)
CYAN, RED, BLUE = (230, 220, 60), (70, 70, 255), (255, 150, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX

AFTER_REACHED = 'keep'

def put(img, s, x, y, sc=0.42, col=WHITE, th=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, sc, col, th, cv2.LINE_AA)


def draw_arrow(img, o, v_coil, col, thick=2):
    """Arrow from pixel o along a COIL-frame vector (y up). Length ~ sqrt(|v|) so tiny terms stay visible."""
    n = float(np.linalg.norm(v_coil))
    if n < 1e-7:
        return
    L = 140.0 * np.sqrt(min(n / 0.3, 1.0))
    d = np.array([v_coil[0], -v_coil[1]]) / n
    cv2.arrowedLine(img, o, (int(o[0] + d[0] * L), int(o[1] + d[1] * L)), col, thick, cv2.LINE_AA, tipLength=0.25)


def draw_chain(cv, x, y, size, v):
    """Head-to-tail vector sum (LINEAR scale): hold + push + lateral + damper, and the real FINAL command from the origin.
    v: dict of COIL-frame vectors base / push / lat / damp / cmd."""
    cv2.rectangle(cv, (x, y), (x + size, y + size), (18, 18, 22), -1)
    cv2.rectangle(cv, (x, y), (x + size, y + size), GRID, 1)
    put(cv, "VECTOR SUM (linear)", x + 5, y + 13, 0.36, GREY)
    pts = [np.zeros(2)]
    for k in ('base', 'push', 'lat', 'damp'):
        pts.append(pts[-1] + np.asarray(v[k], float))
    cmd = np.asarray(v['cmd'], float)
    allp = np.array(pts + [cmd])
    lo, hi = allp.min(0), allp.max(0)
    ext = max(float((hi - lo).max()), 1e-6)
    sc = (size - 44) / ext
    c = (lo + hi) / 2
    P = lambda p: (int(x + size / 2 + (p[0] - c[0]) * sc), int(y + size / 2 + 8 - (p[1] - c[1]) * sc))
    for i, col in enumerate((GREY, GREEN, ORANGE, MAGENTA)):
        if float(np.linalg.norm(pts[i + 1] - pts[i])) > 1e-9:
            cv2.arrowedLine(cv, P(pts[i]), P(pts[i + 1]), col, 2, cv2.LINE_AA, tipLength=0.2)
    cv2.arrowedLine(cv, P(np.zeros(2)), P(cmd), YELLOW, 1, cv2.LINE_AA, tipLength=0.15)
    cv2.circle(cv, P(np.zeros(2)), 3, WHITE, -1)
    put(cv, "head to tail; yellow = FINAL", x + 5, y + size - 5, 0.3, YELLOW)


# ============================================================================ slider specs
class Spec:
    """One slider. mode 'lin' or 'log'; zero=True lets a log slider reach exactly 0 at its left end."""

    def __init__(self, key, label, lo, hi, unit, mode, up, dn, help, zero=False, default=None):
        self.key, self.label, self.lo, self.hi, self.unit, self.mode = key, label, lo, hi, unit, mode
        self.up, self.dn, self.help, self.zero, self.default = up, dn, help, zero, default

    def to_t(self, v):
        if self.mode == 'lin':
            return float(np.clip((v - self.lo) / (self.hi - self.lo), 0, 1))
        if v <= 0:
            return 0.0
        t = float(np.clip(np.log(max(v, self.lo) / self.lo) / np.log(self.hi / self.lo), 0, 1))
        return 0.03 + 0.97 * t if self.zero else t

    def from_t(self, t):
        t = float(np.clip(t, 0, 1))
        if self.mode == 'lin':
            v = self.lo + t * (self.hi - self.lo)
        elif self.zero:
            v = 0.0 if t < 0.03 else self.lo * (self.hi / self.lo) ** ((t - 0.03) / 0.97)
        else:
            v = self.lo * (self.hi / self.lo) ** t
        return float(f'{v:.4g}')


S = Spec
TABS = [
    ("SPEED", "Speed PI loop: turns (target speed - measured speed) into the PWM pushed along the path.", [
        S('cruise_um_s', 'cruise speed', 5, 300, 'um/s', 'lin', 'faster target', 'slower, gentler',
          "Speed the PID tries to hold along the path after the ramp. It also sets the scale of the error: e_n = error / cruise. Too high: the robot cannot follow, the integrator winds up. Too low: slow run."),
        S('min_speed_um_s', 'min speed (decel)', 1, 100, 'um/s', 'lin', 'faster final creep', 'slower final creep',
          "Floor of the target speed in the decel zone, so the robot does not stall before reaching the goal."),
        S('decel_radius_um', 'decel radius', 10, 300, 'um', 'lin', 'start slowing earlier', 'brake late',
          "Inside this distance of the waypoint the target becomes cruise*sqrt(dist/radius) (floored at min speed) and the speed filter switches to alpha 0.1."),
        S('speed_ramp_s', 'speed ramp time', 0.2, 20, 's', 'lin', 'softer start', 'abrupt start',
          "Target speed = cruise * min(1, t/ramp). A long ramp keeps the error small at the start so the integrator does not overshoot."),
        S('Kp_u', 'Kp_u (P gain)', 1e-4, 1, '', 'log', 'stronger instant trim', 'weaker trim',
          "P gain on the normalised speed error e_n. The result is clipped to +-P_max, so with the default P_max it is only a small fast trim on top of the integrator."),
        S('Ki_u', 'Ki_u (I gain)', 1e-3, 1, 'PWM/s', 'log', 'PWM climbs faster, may hunt', 'slow climb, lags target',
          "The MAIN gain. The integrator IS the PWM level: it rises by Ki_u*e_n per second while the robot is slower than the target. Too high: speed overshoot/hunting. Too low: never reaches target."),
        S('P_max', 'P_max (P clip)', 1e-5, 0.1, 'PWM', 'log', 'P can act harder', 'P nearly disabled',
          "Hard clip on the P term. If the P row in the table says CLIP all the time, Kp_u is irrelevant until you raise this."),
        S('vel_filter_alpha', 'speed filter alpha', 0.05, 1.0, '', 'lin', 'less filtering, noisier', 'smoother but laggy',
          "1 = no filtering. Low-pass on the tracker speed that the PID uses as feedback. Lag here makes the loop oscillate; noise here makes P/I jitter."),
        S('alpha_pos', 'position smoothing', 0.05, 1.0, '', 'lin', 'raw position (1.0 = off)', 'smoothed, laggy position',
          "Smooths the robot position used for path geometry (cross-track, distance to waypoint). Lower = steadier cross-track but delayed."),
    ]),
    ("OUTPUT", "Output shaping: rate limits, vector smoother and caps between the PID and the coils.", [
        S('pwm_slew_per_s', 'PWM slew UP', 1e-4, 1, 'PWM/s', 'log', 'PWM may rise faster', 'PWM rises slowly',
          "Max rate at which the along-path PWM may RISE. If speed lags the target while the SLEW flag is on, this limiter - not the PID - is the bottleneck."),
        S('pwm_slew_down_per_s', 'PWM slew DOWN', 1e-4, 1, 'PWM/s', 'log', 'brakes faster', 'coasts on PWM, overshoots',
          "Max rate at which the along-path PWM may FALL. Too low: speed overshoot cannot be corrected quickly."),
        S('vec_slew_per_s', 'vector slew (smoother)', 5e-3, 2, 'PWM/s', 'log', 'command changes faster', 'command very sluggish',
          "Rate limit on the TOTAL duty vector (push + lateral + baseline). Protects against sudden direction jumps but delays every correction."),
        S('vec_tau_s', 'vector low-pass tau', 0.01, 2, 's', 'log', 'smoother, more delay', 'snappier, more jitter',
          "Time constant of the low-pass in the vector smoother (hard-coded 0.25 in navigate.py). The damper is added AFTER it, so it is not delayed by this."),
        S('max_pwm', 'max PWM (axis cap)', 0.05, 1.0, 'PWM', 'lin', 'more headroom', 'hard ceiling lower',
          "Per-axis duty cap. Both the PID output and the final command are limited so no coil exceeds it (flag AXIS)."),
        S('min_pwm', 'min PWM (PID floor)', 0.0, 0.3, 'PWM', 'lin', 'constant minimum push', 'can go to zero push',
          "Lower clamp of the speed integrator. >0 keeps a minimum push so the robot never loses the meniscus fight when slowing down."),
    ]),
    ("PATH", "Geometry: when a waypoint counts as reached and when the corner blend starts.", [
        S('roa_um', 'radius of acceptance', 5, 150, 'um', 'lin', 'switch/finish earlier', 'must get closer',
          "Distance at which a waypoint (and the final goal) counts as reached. Also the inner end of the corner blend."),
        S('home_x_roa', 'corner blend radius (xROA)', 1.5, 10, 'xROA', 'lin', 'aim at waypoint from farther', 'follow line until close',
          "Replaces the hard-coded R_HOME = 4*ROA. Inside this radius the steering aims straight at the waypoint (w goes 0->1) and cross-track compensation fades out."),
        S('lookahead_um', 'lookahead (visual only)', 10, 300, 'um', 'lin', 'carrot farther (display)', 'carrot nearer (display)',
          "In this loop the carrot point is only drawn; steering uses the line direction, so this does not change the control."),
        S('lost_timeout_s', 'lost: motors off after', 0.05, 2, 's', 'lin', 'tolerate longer dropouts', 'cut motors sooner',
          "Robot not confirmed for this long: coils are zeroed and all controller states reset."),
        S('abort_lost_s', 'lost: abort run after', 0.3, 5, 's', 'lin', 'wait longer', 'give up sooner',
          "Robot not confirmed for this long: the run is aborted."),
    ]),
    ("CROSS-TRACK", "Lateral PI on the ORIGINAL path line; fights the constant sideways meniscus pull.", [
        S('Kp_ct', 'Kp_ct', 1e-4, 0.1, 'PWM', 'log', 'instant sideways push', 'rely on the bias only', "PWM at full normalised error. Acts immediately, does not accumulate.", zero=True),
        S('Ki_ct', 'Ki_ct', 1e-4, 0.1, 'PWM/s', 'log', 'bias grows faster, may swing', 'bias grows slowly, error persists',
          "Rate at which the learned bias vector grows while the robot is off the line. This is the 'increasing PWM' against the meniscus.", zero=True),
        S('ct_range_um', 'error range (=1.0)', 5, 200, 'um', 'lin', 'weaker per um', 'stronger per um',
          "Cross-track error that counts as 1.0. Both Kp_ct and Ki_ct are scaled by error/range."),
        S('ct_deadband_um', 'deadband', 0, 30, 'um', 'lin', 'ignore larger errors', 'react to tiny errors',
          "Errors smaller than this are ignored (tracker noise). Too large: the robot rides permanently this far off the line."),
        S('max_ct_pwm', 'max |bias| / |lat|', 1e-3, 0.5, 'PWM', 'log', 'allows stronger meniscus fight', 'bias saturates early (CAP)',
          "Clamp on the learned bias and on the lateral output (anti-windup). The CAP flag on the bias row means this is too low for the meniscus force."),
        S('ct_slew_per_s', 'lateral slew', 1e-3, 1, 'PWM/s', 'log', 'lateral output changes faster', 'lateral output lags',
          "Max rate of change of the lateral output vector."),
        S('ct_int_vmax_um_s', 'freeze I above lat. speed', 10, 300, 'um/s', 'lin', 'integrate while swinging', 'freeze bias sooner',
          "While the robot swings sideways faster than this (and is moving back toward the line) the bias stops integrating (FROZEN flag)."),
    ]),
    ("DAMPER", "Lateral damper: zero while quiet, brakes the cross-track swing only when it oscillates.", [
        S('Kd_lat_damp', 'Kd_lat_damp', 1e-6, 0.1, 'PWM/(um/s)', 'log', 'stronger braking', 'damper off at far left',
          "PWM per (um/s) of lateral speed above the dead zone. 0 = damper off. Use it only if the cross-track error oscillates.", zero=True),
        S('max_damp_pwm', 'max damper PWM', 1e-3, 0.2, 'PWM', 'log', 'allow stronger braking', 'damper capped low',
          "Clip on the damper output."),
        S('damp_v_dead_um_s', 'lateral speed dead zone', 0, 200, 'um/s', 'lin', 'ignore more swing', 'brake smaller swings',
          "Lateral speeds below this are not damped."),
        S('damp_env_on_um_s', 'envelope for full effect', 10, 400, 'um/s', 'lin', 'engage only on big swings', 'engage on small swings',
          "Speed envelope at which the damper gate reaches 1.0. Below it the damper fades in linearly."),
        S('damp_env_tau_s', 'envelope decay tau', 0.01, 2, 's', 'log', 'stays engaged longer', 'disengages fast',
          "How long the 'oscillating' state lingers after the swing stops."),
        S('damp_v_tau_s', 'lateral speed filter tau', 0.02, 1, 's', 'log', 'smoother, laggy speed', 'noisy lateral speed',
          "Low-pass on the lateral speed estimate (also used by the integrator-freeze test)."),
    ]),
]
ALL_SPECS = [s for _, _, specs in TABS for s in specs]
SPEC_DEFAULTS = {'vec_tau_s': 0.25, 'home_x_roa': 4.0, 'damp_v_tau_s': 0.12}

# ============================================================================ term table (the whole control flow)
GROUP_COL = {'SPEED': GREEN, 'CT': ORANGE, 'OUT': YELLOW}
ROWS = [
    ('SPEED', 'speed_raw', 'speed along path (tracker)', 'um', "Tracker velocity projected on the (blended) path direction, um/s. Raw feedback measurement; noisy because it is the derivative of the position."),
    ('SPEED', 'speed_pos', 'speed from position diff (check)', 'um', "Speed along the path worked out from how far the robot's POSITION moved between frames (smoothed). Independent of the tracker's velocity estimate: if 'raw' spikes but this stays flat, the spike is a tracker artefact, not real motion."),
    ('SPEED', 'speed_filt', 'filtered speed (PID feedback)', 'um', "Low-pass of the raw speed (vel_filter_alpha, 0.1 during decel). THE value the PID compares with the target."),
    ('SPEED', 'speed_tgt', 'target speed (ramp / decel)', 'um', "cruise * min(1, t/speed_ramp_s); inside decel_radius it becomes cruise*sqrt(dist_final/decel_radius), floored at min_speed. Flags: RAMP, DECEL."),
    ('SPEED', 'err_v', 'speed error (target - filtered)', 'um', "What the PI loop drives to zero. Positive = robot too slow -> the integrator raises PWM."),
    ('SPEED', 'P', 'P term', 'pwm', "Kp_u * e_n (e_n = error/cruise clipped to +-1), clipped to +-P_max. Flag CLIP = P_max is limiting it."),
    ('SPEED', 'I', 'I term = base PWM', 'pwm', "The integrator IS the PWM level; it grows by Ki_u*e_n per second while the robot is slow. Anti-windup makes it follow what the slew limiter really allowed. LIMIT = sitting at min PWM or at the axis cap."),
    ('SPEED', 'pid_mag', 'PID output I+P', 'pwm', "Magnitude the PID wants this frame, before the slew limiter."),
    ('SPEED', 'mag', 'after slew limit (sent along path)', 'pwm', "What really goes along the path direction. Rising rate limited by pwm_slew_per_s, falling by pwm_slew_down_per_s. Flag SLEW = limiter active."),
    ('SPEED', 'slew', 'slew limiter removed', 'pwm', "mag - pid_mag. Non-zero means the rate limiter, not the PID gains, decides the PWM: speed lag is then a slew problem."),
    ('SPEED', 'base', 'baseline duty |v_base|', 'pwm', "Duty carried over from a manual hold / previous waypoint (frozen at each waypoint switch). Added to the push unchanged."),
    ('CT', 'ct', 'cross-track error (+normal side)', 'um', "Signed distance from the ORIGINAL path line, um. Positive on the +normal side (normal = (-uy, ux) in image coords); a restoring force has the opposite sign. Flag DEAD = inside the deadband."),
    ('CT', 'w', 'corner blend w (0..1)', 'w', "0 on the straight, rises to 1 as the robot enters the corner blend radius. Steering then aims at the waypoint and the error given to the compensator is scaled by (1-w)."),
    ('CT', 'bias', 'learned meniscus bias (n-comp)', 'pwm', "Integral of the cross-track error, kept as a fixed coil-frame vector, clamped at max_ct_pwm. Shown along +normal. This is the growing PWM that fights the meniscus pull. FROZEN = integration paused, CAP = clamped."),
    ('CT', 'lat', 'lateral comp output (n-comp)', 'pwm', "bias + Kp_ct*e_vec after clipping and the ct_slew limiter, along +normal. Added to the main push before the smoother."),
    ('OUT', 'pre', 'sum before smoother', 'pwm', "|baseline + push + lateral| in PWM."),
    ('OUT', 'smd', 'smoother effect (out - in)', 'pwm', "Norm after the vector smoother (low-pass vec_tau_s + rate limit vec_slew_per_s) minus norm before it. A big value means the smoother is delaying or clipping your commands."),
    ('OUT', 'damp', 'lateral damper (n-comp)', 'pwm', "Kd_lat_damp * (|v_lat| - dead zone) * gate, only when the cross-track error is swinging. Added AFTER the smoother. Flag ON when the gate is open."),
    ('OUT', 'dmp_v', 'lateral speed (damper input)', 'um', "Filtered rate of change of cross-track error: input of the damper and of the integrator-freeze test, um/s."),
    ('OUT', 'cmd', 'FINAL command magnitude', 'pwm', "|smoothed + damper| after the per-axis cap. This is what the coils get. Flag AXIS = the cap clipped it."),
    ('OUT', 'c_al', 'final: component along path', 'pwm', "Final command projected on the path direction."),
    ('OUT', 'c_cr', 'final: component across (+normal)', 'pwm', "Final command projected on +normal. Compare its sign with the cross-track error."),
    ('OUT', 'dist', 'distance to goal', 'um', "Straight-line distance to the final goal."),
]
FMT = {'um': '{:+8.1f}', 'pwm': '{:+8.5f}', 'w': '{:8.2f}'}
KEYS = [r[1] for r in ROWS] + ['bias_abs']

SCOPES = [
    ("SPEED  um/s", [('speed_tgt', GREEN, 'target'), ('speed_filt', YELLOW, 'filtered'), ('speed_raw', DIM, 'raw'), ('speed_pos', BLUE, 'pos-diff')],
     "target = what the PID wants along the path. filtered = tracker speed after the low-pass (the PID feedback). raw = tracker speed before the filter. pos-diff = speed worked out from how far the position moved (independent check: if raw spikes but pos-diff does not, it is a tracker artefact)."),
    ("PUSH PWM  (vector LENGTHS)", [('base', GREY, 'hold'), ('mag', WHITE, 'push'), ('I', CYAN, 'I(PID)'), ('cmd', ORANGE, 'FINAL')],
     "hold = length of the manual duty carried into the run (grey). push = what the speed PID adds ALONG the path on top of it (white; I(PID) is the same before the slew limiter). FINAL = length of the vector sum hold + push + lateral (+damper) after the smoother (orange). These are vector LENGTHS: they add as vectors (see the chain box on the camera), not as plain numbers."),
    ("CROSS-TRACK  um", [('ct', RED, 'error'), ('dmp_v', MAGENTA, 'lat v')],
     "error = signed distance from the original path line (um). lat v = how fast that error is changing (um/s)."),
    ("LATERAL PWM (+normal)", [('bias', ORANGE, 'bias'), ('lat', YELLOW, 'lat out'), ('damp', MAGENTA, 'damp'), ('c_cr', WHITE, 'F.across')],
     "Components along the path normal. bias = learned meniscus compensation, lat out = compensator output, damp = damper. F.across = the part of the FINAL command that points ACROSS the path: if it is large from the start, the manual hold duty points mostly sideways to the path."),
]
BUTTONS = [("P/Q run", 'p'), ("M manual", 'm'), ("G goals", 'g'), ("R setup", 'r'), ("F reload", 'f'),
           ("V replay", 'v'), ("Z zero I", 'z'), ("B clr bias", 'b'), ("S save", 's'),
           ("1 CT", '1'), ("2 DAMP", '2'), ("3 SMTH", '3'), ("4 BLND", '4')]
BTN_HELP = {
    'p': "P = start the approach run toward the goals (continues from a held manual duty). Q = stop the run.",
    'm': "M = manual coil panel (same as navigate.py). Works idle or during a run; the current duty is held while you drive.",
    'g': "G = pick new goals on the camera image.",
    'r': "R = re-pick robot / magnification / mask. During a run it holds the duty, reconfigures, then continues.",
    'f': "F = reload the profile JSON from disk; all sliders go back to the file's values.",
    'v': "V = replay the last run in this window: raw video with every control vector drawn on it, scopes with a moving cursor.",
    'z': "Zero the speed integrator (the base PWM). Useful to see how fast it climbs again.",
    'b': "Clear the learned cross-track bias and lateral output.",
    's': "Save only the changed approach keys to profiles/<fluid>_tuned_<time>.json.",
    '1': "MUTE the cross-track compensator (bias and Kp part) to see what the robot does without it.",
    '2': "MUTE the lateral damper.",
    '3': "BYPASS the vector smoother (low-pass + rate limit).",
    '4': "Turn the corner blend off: always steer along the line direction.",
}


# ============================================================================ the app
class Tuner:
    def __init__(self, cam, ard, exp, exp_name, profile, scale, tcfg, goals, fluid, ui_scale=1.0, holder=None):
        self.cam, self.ard, self.exp, self.exp_name = cam, ard, exp, exp_name
        self.profile, self.scale, self.tcfg, self.goals, self.fluid = profile, scale, tcfg, goals, fluid
        self.ui_scale = ui_scale
        self.holder, self.quit, self.t_idle = holder, False, time.perf_counter()
        self.last_manual = holder.vec.copy() if isinstance(holder, ConstantHolder) else None   # duty last set in the manual panel
        self.a = profile['approach']
        self.fill_defaults()
        self.orig = {s.key: self.a[s.key] for s in ALL_SPECS}
        self.tab, self.drag, self.mouse = 0, None, (0, 0)
        self.mute = dict(ct=False, dmp=False, sm=False, blend=False)
        self.running, self.paused, self.note = False, False, 'ready - [P] run, [M] manual, [ESC] quit'
        self.hist = {k: deque(maxlen=NH) for k in KEYS}
        self.snap = {k: [] for k in KEYS}
        self.T, self.flags, self.vecs = {}, {}, {}
        self.ct = self.dmp = self.sm = self.pid = self.rec = None
        self.trail = deque(maxlen=300)
        self.diag, self.diag_t = [], 0.0
        self.bot_pos = np.zeros(2)
        self.bot_r = 10.0
        self.path_pts = np.empty((0, 2))
        self.terms_rows = []
        self.res = None
        self.marker_age = None                                # samples since run start (scopes draw a 'run start' line)
        self.idle_prev, self.pos_prev, self.v_pos_f = None, None, float('nan')
        self.last_idle_sent, self.start_jump, self.n_calls = None, None, 0
        self.touched, self.t_changed, self.backed_up = set(), 0.0, set()
        self.baselines = {fluid: dict(self.orig)}   # each profile's values when first loaded this session
        self.other, self.cmp_lines = None, None
        self.apply_all()

    def fill_defaults(self):
        for s in ALL_SPECS:                                   # keys that may be missing from the JSON
            if s.key not in self.a:
                self.a[s.key] = SPEC_DEFAULTS.get(s.key, s.default if s.default is not None else s.lo)

    @property
    def upp(self):
        return self.scale.um_per_px

    # ------------------------------------------------------------------ parameters
    def apply_all(self):
        profiles.apply_scale(self.profile, self.upp)
        a = self.a
        if self.ct is not None:
            self.ct.Kp, self.ct.Ki, self.ct.L = a['Kp_ct'], a['Ki_ct'], a['ct_range_um']
            self.ct.dead, self.ct.cap, self.ct.slew = a['ct_deadband_um'], a['max_ct_pwm'], a['ct_slew_per_s']
        if self.dmp is not None:
            d = self.dmp
            d.Kd, d.v_dead, d.env_on = a['Kd_lat_damp'], a['damp_v_dead_um_s'], a['damp_env_on_um_s']
            d.env_tau, d.v_tau, d.cap = a['damp_env_tau_s'], a['damp_v_tau_s'], a['max_damp_pwm']
        if self.sm is not None:                               # attribute names guessed; ignored if absent
            for attr, key in (('tau', 'vec_tau_s'), ('max_rate', 'vec_slew_per_s')):
                if hasattr(self.sm, attr):
                    setattr(self.sm, attr, a[key])

    def set_param(self, key, val):
        old = self.a[key]
        if val == old:
            return
        self.a[key] = val
        self.touched.add(key)
        self.t_changed = time.perf_counter()
        self.apply_all()
        if self.rec is not None:
            self.rec.event(f'param {key}: {old} -> {val}')

    def revert_all(self):
        for k, v in self.orig.items():
            self.set_param(k, v)
        self.note = 'all sliders reverted to the loaded profile'

    def autosave(self):
        if not self.touched:
            return
        src = os.path.join(profiles.PROFILE_DIR, f'{self.fluid}.json')
        try:
            with open(src, encoding='utf-8') as f:
                raw = json.load(f)
            if self.fluid not in self.backed_up:
                shutil.copy2(src, src + '.bak')
                self.backed_up.add(self.fluid)
            raw.setdefault('approach', {}).update({k: self.a[k] for k in self.touched})
            with open(src + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(raw, f, indent=2)
            os.replace(src + '.tmp', src)               # avoids a half-written profile
            self.note = f'saved {self.fluid}.json ({len(self.touched)} keys)'
            self.touched.clear()
        except (OSError, ValueError) as e:
            self.note = f'AUTOSAVE FAILED: {e}'
            self.t_changed = time.perf_counter()        # try again shortly

    # ------------------------------------------------------------------ mouse
    def slider_rect(self, i):
        return PX, ROW_Y0 + i * ROW_H, PW, ROW_H

    def specs(self):
        return TABS[self.tab][2]

    def slider_at(self, x, y):
        for i, s in enumerate(self.specs()):
            rx, ry, rw, rh = self.slider_rect(i)
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return i
        return None

    def button_rect(self, i):
        w = 57
        return PX + i * (w + 1), 6, w, 26

    def nudge(self, i, dirn):
        s = self.specs()[i]
        t = s.to_t(self.a[s.key])
        self.set_param(s.key, s.from_t(t + dirn * 0.02))

    def on_mouse(self, ev, x, y, flags, _):
        x, y = int(x / self.ui_scale), int(y / self.ui_scale)
        self.mouse = (x, y)
        wheel = getattr(cv2, 'EVENT_MOUSEWHEEL', 10)
        if ev == cv2.EVENT_LBUTTONDOWN:
            for i, (_, ch) in enumerate(BUTTONS):
                bx, by, bw, bh = self.button_rect(i)
                if bx <= x < bx + bw and by <= y < by + bh:
                    self.pending_key = ord('q') if (ch == 'p' and self.running) else ord(ch)
                    return
            if TAB_Y <= y < TAB_Y + TAB_H and PX <= x < PX + PW:
                self.tab = min(int((x - PX) / (PW / len(TABS))), len(TABS) - 1)
                return
            i = self.slider_at(x, y)
            if i is not None and TX0 - 10 <= x <= TX1 + 10:
                self.drag = i
                self.drag_to(x)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
            self.drag_to(x)
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif ev == cv2.EVENT_RBUTTONDOWN:
            i = self.slider_at(x, y)
            if i is not None:
                k = self.specs()[i].key
                self.set_param(k, self.orig[k])
        elif ev == wheel:
            i = self.slider_at(x, y)
            if i is not None:
                try:
                    d = 1 if cv2.getMouseWheelDelta(flags) > 0 else -1
                except Exception:
                    d = 1 if flags > 0 else -1
                self.nudge(i, d)

    def drag_to(self, x):
        s = self.specs()[self.drag]
        self.set_param(s.key, s.from_t((x - TX0) / (TX1 - TX0)))

    # ------------------------------------------------------------------ run control
    def push_hist(self, T=None):
        for k in KEYS:
            self.hist[k].append(T.get(k, float('nan')) if T is not None else float('nan'))
        if self.marker_age is not None:
            self.marker_age += 1

    def idle_sample(self, res, t):
        """While idle keep the scopes running (speed only, towards the first goal) so you can see whether the robot
        is already drifting under the held duty BEFORE the run starts."""
        T = {}
        if res is not None and self.goals is not None and len(self.goals):
            pos = np.asarray(res['center'], float)
            g = np.asarray(self.goals[0], float) - pos
            n = float(np.linalg.norm(g))
            if n > 1e-6:
                u = g / n
                T['speed_raw'] = float(np.dot(np.asarray(res['vel_um_s'], float), u))
                if self.idle_prev is not None and t > self.idle_prev[1]:
                    vp = float(np.dot(pos - self.idle_prev[0], u)) * self.upp / (t - self.idle_prev[1])
                    self.v_pos_f = vp if not np.isfinite(self.v_pos_f) else self.v_pos_f + 0.2 * (vp - self.v_pos_f)
                    T['speed_pos'] = self.v_pos_f
            self.idle_prev = (pos, t)
        else:
            self.idle_prev = None
        self.push_hist(T)

    def rlog(self, frame, t, **row):
        self.rec.log(frame, t=t, **row)
        self.n_calls += 1                                     # k-th rec.log call <-> k-th row of log.csv / video frame

    def start_run(self, resume=False):
        """resume=True: continue from the held duty (HOLD) exactly like navigate.run_approach(resume=True)."""
        frame, t, res, _ = N.wait_for_robot(self.cam, 5.0 if resume else 2.0)
        if res is None:
            self.note = 'robot not found - cannot start'
            if not resume:
                N.motors_off(self.ard)
                N.HOLD['magnitude'] = 0.0
                N.HOLD['lat'] = np.zeros(2)
            return False
        if self.goals is None or len(self.goals) == 0:
            self.note = 'no goals - press G'
            return False
        self.bot_pos, self.bot_r = res['center'].copy(), res['R']
        self.path_pts = np.vstack([self.bot_pos, self.goals])
        self.num_seg = len(self.path_pts) - 1
        self.final_goal = self.goals[-1]
        self.seg_idx, self.seg_origin = 0, self.bot_pos.copy()
        total0 = N.HOLD['direction'] * N.HOLD['magnitude'] if resume else np.zeros(2)
        lat0 = np.array(N.HOLD['lat'], float) if resume else np.zeros(2)
        v_base0 = total0 - lat0          # lateral part is added back by self.ct
        self.last_cmd, self.last_lat = total0.copy(), lat0.copy()
        self.pid = VelocityPID(self.a, u0=0.0)                 # shares the dict -> sliders act live
        self.ct = CrossTrackCompensator(self.a, self.upp, b0=N.HOLD['lat'] if resume else None)
        self.dmp = LateralDamper(self.a, self.upp)
        self.sm = VectorSmoother(tau=self.a['vec_tau_s'], max_rate=self.a['vec_slew_per_s'],
                         v0=total0.copy())
        self.apply_all()
        self.v_base, self.last_main, self.prev_mag = v_base0.copy(), v_base0.copy(), 0.0
        self.t_cam_prev, self.trail = None, deque(maxlen=300)
        self.log = {k: [] for k in N.LOG_KEYS}
        self.terms_rows = []
        self.marker_age = 0                                   # scopes keep the pre-roll; a line marks the run start
        self.start_jump, self.n_calls, self.pos_prev = None, 0, None
        run_dir, self.rec = N.start_run(self.exp, 'approach', self.profile, self.scale,
                                        dict(goals_px=self.goals, start_px=self.bot_pos, tuner=True))
        self.run_dir = run_dir
        try:
            with open(os.path.join(run_dir, 'tuner_meta.json'), 'w') as f:
                json.dump(dict(goals_px=np.asarray(self.goals).tolist(), path_pts=self.path_pts.tolist(),
               um_per_px=self.upp, bot_r_px=float(self.bot_r), start_px=self.bot_pos.tolist(),
               resume=bool(resume), v_base0=v_base0.tolist(), params_start=self.a,
               profile_name=self.fluid),
          f, indent=2, default=str)
        except Exception:
            traceback.print_exc()
        cv2.imwrite(os.path.join(run_dir, 'start_frame.png'), frame)
        self.rec.event('approach start (control_tuner)')
        self.t_start = time.perf_counter()
        self.t_loop = self.t_start
        get_tracker().reset_clock()
        self.running, self.status = True, 'aborted'
        self.note = 'running - [Q] stop  [R] reconfigure  [M] manual'
        return True

    def restore_manual(self):
        """End of a run: go back to the duty that was last set in the manual panel (coils off if there was none)."""
        if self.last_manual is not None and float(np.linalg.norm(self.last_manual)) > 1e-6:
            self.holder = ConstantHolder(self.last_manual.copy(), C.MAX_PWM)
            N.sync_hold(self.holder)
            N.send_vec(self.ard, self.holder.vec, self.holder.cap)
            self.last_idle_sent = self.holder.vec.copy()
        else:
            self.holder = None
            N.motors_off(self.ard)
            N.HOLD['magnitude'] = 0.0
            N.HOLD['lat'] = np.zeros(2)

    def finish_run(self, status):
        if status in ('reconfigure', 'manual'):               # do NOT zero the duty: the meniscus would pull the robot away
            if status == 'reconfigure':
                N.HOLD['magnitude'] *= self.a.get('reconfigure_hold_scale', 1.0)
            currents(self.ard, N.HOLD['direction'], N.HOLD['magnitude'])
        elif status == 'reached' and AFTER_REACHED == 'position_hold':
            N.HOLD['pos'] = self.bot_pos.copy()               # duty is kept; after_run hands it to a PositionHolder
        elif status == 'reached' and AFTER_REACHED == 'keep':
            self.holder = ConstantHolder(self.last_cmd.copy(), C.MAX_PWM)
            self.holder.lat = self.last_lat.copy()
            N.sync_hold(self.holder)
            N.send_vec(self.ard, self.holder.vec, self.holder.cap)
            self.last_idle_sent = self.holder.vec.copy()
        else:
            self.restore_manual()                             # stop / abort / lost / reached -> last manual duty
        self.running = False
        self.vecs = {}
        try:
            self.rec.event(f'run end: {status}')
            if self.terms_rows:
                with open(os.path.join(self.run_dir, 'tuner_terms.csv'), 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(self.terms_rows[0].keys()))
                    w.writeheader()
                    w.writerows(self.terms_rows)
            with open(os.path.join(self.run_dir, 'approach_params_end.json'), 'w') as f:
                json.dump(self.a, f, indent=2)
            summary = self.rec.close()
            print(f"[recording] {self.run_dir}: {summary['n_frames']} frames, dropped {summary['dropped_frames']}")
            if len(self.log.get('t', [])):
                save_log({k: np.array(v) for k, v in self.log.items()},
                         dict(profile=self.profile, um_per_px=self.upp, magnification=self.scale.key,
                              raw_goals=self.goals, path_pts=self.path_pts, status=status,
                              timestamp=datetime.now().strftime('%d-%b-%Y %H:%M:%S')), self.exp_name)
        except Exception:
            traceback.print_exc()
        if self.terms_rows:                      # background thread, so the control loop isn't paused
            threading.Thread(target=run_metrics.export, args=(self.run_dir,)).start()
        self.rec = None
        self.note = f'run finished: {status} - [P] to run again, tweak sliders first if you like'

    # ------------------------------------------------------------------ one control frame (mirrors navigate.run_approach)
    def control(self, frame, t, res, trk_ms):
        a, upp, trk = self.a, self.upp, get_tracker()
        loop_ms = (time.perf_counter() - self.t_loop) * 1000.0
        self.t_loop = time.perf_counter()
        if res is None:
            lost_for = trk.time_lost()
            self.rlog(frame, t, **N.base_row(None, 'approach', upp, trk_ms, loop_ms, 'lost'),
                         **duty_columns(duties_from_vector([0, 0], 0)))
            self.vecs = {}
            self.push_hist(None)
            self.pos_prev = None
            if lost_for > C.ABORT_LOST_S:
                return 'robot lost'
            if lost_for > C.LOST_TIMEOUT:
                currents(self.ard, [0, 0], 0)
                self.prev_mag = 0.0
                self.sm.v[:] = 0
                self.v_base[:] = 0
                self.last_main[:] = 0
                self.pid = VelocityPID(a, u0=0.0)
                self.ct.release()
                self.dmp.reset()
            self.t_cam_prev = None
            return None

        now = time.perf_counter()
        self.bot_pos = C.ALPHA_POS * res['center'] + (1 - C.ALPHA_POS) * self.bot_pos
        self.bot_r = res['R']
        dt = (t - self.t_cam_prev) if self.t_cam_prev is not None else 1.0 / 30.0
        self.t_cam_prev = t
        dt = 1.0 / 30.0 if dt <= 0 else min(dt, 0.2)
        bot = self.bot_pos

        dist_final = float(np.linalg.norm(self.final_goal - bot))
        if dist_final <= C.ROA:
            self.rlog(frame, t, **N.base_row(res, 'approach', upp, trk_ms, loop_ms, 'goal'),
                         dist_goal_um=dist_final * upp, **duty_columns(duties_from_vector([0, 0], 0)))
            return 'reached'

        self.seg_idx, advanced = advance_segment(bot, self.path_pts, self.seg_idx, self.num_seg)

        if not advanced and self.seg_idx + 1 < self.num_seg:
            wp = self.path_pts[self.seg_idx + 1]
            u_s, _, ct_s, _ = segment_geometry(bot, self.seg_origin, wp)
            if np.dot(wp - bot, u_s) <= 0:                  # passed the waypoint
                self.seg_idx += 1
                advanced = True
                self.rec.event(f'passed waypoint {self.seg_idx}, cross-track {ct_s * upp:.1f} um')

        if advanced:
            self.seg_origin = bot.copy()
            self.dmp.reset()
            self.v_base = self.last_cmd - self.last_lat
            self.sm.v = self.last_cmd.copy()
            self.pid = VelocityPID(a, u0=0.0)
            self.prev_mag = 0.0
        seg_start, seg_end = self.seg_origin, self.path_pts[self.seg_idx + 1]
        u_true, seg_len, ct_true, proj = segment_geometry(bot, seg_start, seg_end)
        dist_wp = float(np.linalg.norm(seg_end - bot))

        # --- corner blend
        u_dir, w = u_true, 0.0                              # never re-aim at the waypoint
        R_HOME = max(a['home_x_roa'], 1.05) * C.ROA         # still used by the display and CSV

        remaining = float(np.dot(seg_end - bot, u_true))    # distance left along the line, px
        if self.seg_idx == self.num_seg - 1 and remaining <= 0:
            self.rec.event(f'passed goal, cross-track {ct_true * upp:.1f} um')
            return 'reached'

        # --- speed PI
        fwd = float(np.dot(np.asarray(res['vel_um_s'], float) / upp, u_dir))
        rc = np.asarray(res['center'], float)                  # independent check: speed from the position change
        if self.pos_prev is not None:
            vp = float(np.dot(rc - self.pos_prev, u_dir)) * upp / dt
            self.v_pos_f = vp if not np.isfinite(self.v_pos_f) else self.v_pos_f + 0.2 * (vp - self.v_pos_f)
        self.pos_prev = rc
        direction = np.array([u_dir[0], -u_dir[1]])
        n_img = np.array([-u_true[1], u_true[0]])
        n_coil = np.array([n_img[0], -n_img[1]])
        u_max = axis_limit(direction, C.MAX_PWM)
        po = self.pid.step(fwd, dist_wp, dist_final, dt, u_max)
        slew_up = a['pwm_slew_per_s']
        slew_dn = a.get('pwm_slew_down_per_s', slew_up)
        mag = float(np.clip(po['magnitude'], self.prev_mag - slew_dn * dt, self.prev_mag + slew_up * dt))
        mag = min(mag, u_max)
        slew_removed = mag - po['magnitude']
        self.pid.u += slew_removed
        self.prev_mag = mag

        # --- lateral: damper, integrator freeze, compensator
        damp = self.dmp.step(ct_true, n_img, dt)
        drifting_away = (self.dmp.v * ct_true) > 0
        freeze = abs(self.dmp.v) > a['ct_int_vmax_um_s'] and not drifting_away
        if self.mute['ct']:
            lat_vec = np.zeros(2)
        else:
            lat_vec = self.ct.step(ct_true * (1.0 - w), n_img, dt, freeze_i=freeze)
        if self.mute['dmp']:
            damp = np.zeros(2)

        # --- combine, smooth, damp, cap
        push = direction * mag
        self.last_main = self.v_base + push
        pre = self.last_main + lat_vec
        if self.mute['sm']:
            cmd_s = pre.copy()
            self.sm.v[:] = cmd_s
        else:
            cmd_s = self.sm.step(pre, dt)
        cmd = cmd_s + damp
        cmd_mag0 = float(np.linalg.norm(cmd))
        if cmd_mag0 > 1e-6:
            cmd_dir = cmd / cmd_mag0
            cmd_mag = min(cmd_mag0, axis_limit(cmd_dir, C.MAX_PWM))
        else:
            cmd_dir, cmd_mag = direction, 0.0
        currents(self.ard, cmd_dir, cmd_mag)
        self.last_cmd = cmd_dir * cmd_mag
        self.last_lat = lat_vec.copy()
        hm = float(np.linalg.norm(cmd_s))
        N.HOLD['direction'] = cmd_s / hm if hm > 1e-6 else direction.copy()
        N.HOLD['magnitude'], N.HOLD['lat'] = hm, lat_vec.copy()

        # --- every term, for the display and the csv
        cmd_vec = cmd_dir * cmd_mag
        if self.start_jump is None and self.last_idle_sent is not None:      # is there a step in the duty at run start?
            self.start_jump = float(np.linalg.norm(cmd_vec - self.last_idle_sent))
            self.rec.event(f'start jump |first cmd - last idle duty| = {self.start_jump:.4f}')
        gate = float(np.clip((self.dmp.env - self.dmp.env_on) / max(self.dmp.env_on, 1e-9), 0, 1))
        T = dict(speed_raw=fwd * upp, speed_filt=po['filtered_speed'] * upp, speed_tgt=po['target_speed'] * upp,
                 err_v=po['error_v'] * upp, P=po['P'], I=self.pid.u, pid_mag=po['magnitude'], mag=mag,
                 slew=slew_removed, base=float(np.linalg.norm(self.v_base)), ct=ct_true * upp, w=w,
                 bias=float(self.ct.bias @ n_coil), bias_abs=float(np.linalg.norm(self.ct.bias)),
                 lat=float(lat_vec @ n_coil), pre=float(np.linalg.norm(pre)),
                 smd=float(np.linalg.norm(cmd_s)) - float(np.linalg.norm(pre)), damp=float(damp @ n_coil),
                 dmp_v=self.dmp.v, cmd=cmd_mag, c_al=float(cmd_vec @ direction), c_cr=float(cmd_vec @ n_coil),
                 dist=dist_final * upp, speed_pos=self.v_pos_f)
        pmax = a.get('P_max', 0.001)
        self.flags = {
            'speed_tgt': 'DECEL' if self.pid.in_decel else ('RAMP' if self.pid.t < a['speed_ramp_s'] else ''),
            'P': 'CLIP' if abs(po['P']) >= pmax * 0.999 else '',
            'I': 'LIMIT' if (self.pid.u <= C.MIN_PWM + 1e-9 or self.pid.u >= u_max - 1e-9) else '',
            'mag': 'SLEW' if abs(slew_removed) > 1e-7 else '',
            'ct': 'DEAD' if abs(ct_true * upp) <= a['ct_deadband_um'] else '',
            'w': 'BLEND' if w > 0 else '',
            'bias': 'MUTED' if self.mute['ct'] else ('FROZEN' if freeze else ('CAP' if T['bias_abs'] >= 0.98 * a['max_ct_pwm'] else '')),
            'lat': 'MUTED' if self.mute['ct'] else '',
            'smd': 'BYPASS' if self.mute['sm'] else '',
            'damp': 'MUTED' if self.mute['dmp'] else ('ON' if gate > 0 else ''),
            'cmd': 'AXIS' if cmd_mag0 - cmd_mag > 1e-7 else '',
        }
        self.T = T
        self.push_hist(T)
        self.vecs = dict(path=np.array([u_dir[0], -u_dir[1]]), push=push, base=self.v_base.copy(), lat=lat_vec.copy(),
                         damp=damp.copy(), cmd=cmd_vec)
        self.u_true, self.seg_start, self.seg_end, self.proj, self.seg_len = u_true, seg_start, seg_end, proj, seg_len
        self.R_HOME = R_HOME
        tt = now - self.t_start
        self.terms_rows.append(dict(
            t=round(tt, 4), t_cam=t, log_row=self.n_calls, seg=self.seg_idx + 1, bot_x=bot[0], bot_y=bot[1],
            sx=seg_start[0], sy=seg_start[1], ex=seg_end[0], ey=seg_end[1], rhome=R_HOME, roa=C.ROA,
            pdx=direction[0], pdy=direction[1], push_x=push[0], push_y=push[1],
            base_x=self.v_base[0], base_y=self.v_base[1], lat_x=lat_vec[0], lat_y=lat_vec[1],
            damp_x=damp[0], damp_y=damp[1], cmd_x=cmd_vec[0], cmd_y=cmd_vec[1],
            flags=';'.join(f'{k}={v}' for k, v in self.flags.items() if v), **{k: T[k] for k in KEYS}))

        vals = [tt, bot[0], bot[1], po['target_speed'], fwd, po['filtered_speed'], po['error_v'], po['P'], po['I'],
                po['D'], mag, ct_true, self.seg_idx + 1, lat_vec[0], lat_vec[1], po['base'], cmd_mag]
        for k, v in zip(N.LOG_KEYS, vals):
            self.log[k].append(v)
        row = N.base_row(res, 'approach', upp, trk_ms, loop_ms, 'approach')
        row.update(target_speed_um_s=po['target_speed'] * upp, speed_along_um_s=fwd * upp,
                   filtered_speed_um_s=po['filtered_speed'] * upp, error_v=po['error_v'] * upp,
                   P=po['P'], I=po['I'], D=po['D'], M=po['M'], base=po['base'], pwm=cmd_mag,
                   dir_x=cmd_dir[0], dir_y=cmd_dir[1], cross_track_um=ct_true * upp, dist_goal_um=dist_final * upp,
                   seg=self.seg_idx + 1, lat_x=lat_vec[0], lat_y=lat_vec[1], ct_true_um=ct_true * upp)
        row.update(duty_columns(duties_from_vector(cmd_dir, cmd_mag)))
        self.rlog(frame, t, **row)
        self.trail.append(bot.copy())
        return None

    # ------------------------------------------------------------------ diagnosis
    def arr(self, key, n=60):
        a = np.array(self.snap[key][-n:], float)
        return a[np.isfinite(a)]

    @staticmethod
    def crossings(x, thr):
        s = np.sign(x[np.abs(x) > thr])
        return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0

    def diagnose(self):
        if not self.running:
            return ["Idle. Press [P] to run toward the goals from the current robot position ([M] manual first if the robot is in a dark spot). "
                    "Sliders are live: change them during the run and watch which table row / scope reacts."]
        if len(self.arr('speed_tgt')) < 25:
            return ["collecting data..."]
        a, L = self.a, []
        if self.start_jump is not None and self.pid.t < 10:
            if self.start_jump > 0.005:
                L.append(f"[START] STEP at run start: first command differs from the duty sent just before by {self.start_jump:.4f} PWM -> something besides the PID changed the duty (holder.step vs holder.vec, smoother state).")
            else:
                L.append(f"[START] duty is continuous at start (step {self.start_jump:.4f} PWM): early motion is not a control kick. Compare raw vs pos-diff speed, and check the hold was a true equilibrium.")
        tgt, fil = self.arr('speed_tgt').mean(), self.arr('speed_filt').mean()
        slewfrac = float(np.mean(np.abs(self.arr('slew')) > 1e-7))
        if self.pid.t < a['speed_ramp_s']:
            L.append(f"[SPEED] target is still ramping ({self.pid.t:.1f}/{a['speed_ramp_s']:.1f} s) - judge speed after the ramp.")
        elif tgt > 1:
            r = fil / tgt
            if r < 0.7:
                if slewfrac > 0.5:
                    L.append(f"[SPEED] only {r * 100:.0f}% of target and the SLEW limiter is active {slewfrac * 100:.0f}% of the time -> raise pwm_slew_per_s (OUTPUT tab).")
                elif self.T.get('I', 0) >= 0.98 * axis_limit(self.vecs.get('path', np.array([1., 0.])), C.MAX_PWM):
                    L.append(f"[SPEED] {r * 100:.0f}% of target with PWM at its cap -> raise max_pwm or lower cruise_um_s.")
                else:
                    L.append(f"[SPEED] {r * 100:.0f}% of target, integrator still climbing -> raise Ki_u or wait; check P is not CLIPped.")
            elif r > 1.3:
                L.append(f"[SPEED] {r * 100:.0f}% of target (overshoot) -> lower Ki_u or raise pwm_slew_down_per_s.")
            else:
                L.append(f"[SPEED] tracking the target ({r * 100:.0f}%).")
            if self.crossings(self.arr('err_v', 90), 0.15 * tgt) >= 4:
                L.append("[SPEED] speed error keeps changing sign (hunting) -> lower Ki_u or lower vel_filter_alpha.")
        ct = self.arr('ct')
        if len(ct) > 10:
            m = float(np.mean(np.abs(ct)))
            capfrac = float(np.mean(self.arr('bias_abs') >= 0.95 * a['max_ct_pwm']))
            if self.crossings(ct, 3.0) >= 4 and ct.std() > 6:
                L.append(f"[CT] cross-track error oscillates (+-{ct.std():.0f} um) -> lower Kp_ct / Ki_ct, or use Kd_lat_damp.")
            elif m > 15 and capfrac > 0.5:
                L.append(f"[CT] error stays at {m:.0f} um and the bias is saturated -> raise max_ct_pwm.")
            elif m > 15:
                L.append(f"[CT] error stays at {m:.0f} um, bias still building -> raise Ki_ct / ct_slew_per_s, or lower the deadband.")
            else:
                L.append(f"[CT] cross-track error small ({m:.0f} um).")
        pre, smd = self.arr('pre'), self.arr('smd')
        if len(pre) > 10 and np.mean(np.abs(pre)) > 1e-4 and np.mean(np.abs(smd)) / np.mean(np.abs(pre)) > 0.3:
            L.append("[SMOOTH] the smoother removes >30% of the command -> commands lag: raise vec_slew_per_s or lower vec_tau_s.")
        muted = [n for n, v in zip(('cross-track', 'damper', 'smoother', 'blend'), self.mute.values()) if v]
        if muted:
            L.append("[MUTE] switched off: " + ", ".join(muted))
        return L

    # ------------------------------------------------------------------ drawing
    def cp(self, p, sx, sy):
        return int(CAM_X + p[0] * sx), int(CAM_Y + p[1] * sy)

    def arrow(self, img, o, v_coil, col, sx, thick=2):
        draw_arrow(img, o, v_coil, col, thick)

    def draw_cam(self, cv, frame, res):
        fh, fw = frame.shape[:2]
        sx, sy = CAM_W / fw, CAM_H / fh
        view = cv2.resize(frame, (CAM_W, CAM_H))
        if view.ndim == 2:
            view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        cv[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = view
        ov = cv[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W]

        def P(p):
            return int(p[0] * sx), int(p[1] * sy)

        if self.goals is not None and len(self.goals):
            for i, g in enumerate(self.goals):
                cv2.circle(ov, P(g), max(int(C.ROA * sx), 3), (0, 200, 255), 1, cv2.LINE_AA)
                put(ov, str(i + 1), P(g)[0] + 5, P(g)[1] - 5, 0.5, (0, 200, 255))
        if self.running:
            pp = self.path_pts
            for i in range(len(pp) - 1):
                cv2.line(ov, P(pp[i]), P(pp[i + 1]), (110, 110, 110), 1, cv2.LINE_AA)
            cv2.line(ov, P(self.seg_start), P(self.seg_end), (255, 200, 80), 1, cv2.LINE_AA)
            cv2.circle(ov, P(self.seg_end), max(int(self.R_HOME * sx), 3), (120, 120, 60), 1, cv2.LINE_AA)
            carrot = self.seg_start + min(self.proj + C.LOOKAHEAD, self.seg_len) * self.u_true
            cv2.circle(ov, P(carrot), 4, (255, 255, 0), 1, cv2.LINE_AA)
            if len(self.trail) > 1:
                cv2.polylines(ov, [np.array([P(p) for p in self.trail], np.int32).reshape(-1, 1, 2)], False,
                              (180, 0, 180), 1, cv2.LINE_AA)
        pos = res['center'] if res is not None else self.bot_pos
        if res is not None:
            try:
                cv2.polylines(ov, [res['contour']], True, GREEN, 1)
            except Exception:
                pass
        o = P(pos)
        cv2.circle(ov, o, max(int(self.bot_r * sx), 3), GREEN if res is not None else RED, 1, cv2.LINE_AA)
        if self.running and self.vecs:
            o_cv = o
            self.arrow(ov, o_cv, self.vecs['path'] * 0.05, WHITE, sx, 1)
            self.arrow(ov, o_cv, self.vecs['push'], GREEN, sx)
            self.arrow(ov, o_cv, self.vecs['base'], GREY, sx)
            self.arrow(ov, o_cv, self.vecs['lat'], ORANGE, sx)
            self.arrow(ov, o_cv, self.vecs['damp'], MAGENTA, sx)
            self.arrow(ov, o_cv, self.vecs['cmd'], YELLOW, sx, 3)
        if res is None:
            put(ov, 'ROBOT NOT FOUND', 10, 40, 0.8, RED, 2)
        for i, (txt, col) in enumerate([("path", WHITE), ("speed PID push", GREEN), ("baseline", GREY),
                                         ("cross-track comp", ORANGE), ("lateral damper", MAGENTA), ("FINAL cmd", YELLOW)]):
            put(ov, txt, 8, CAM_H - 8 - 14 * i, 0.4, col)
        put(ov, "arrow length ~ sqrt(PWM)", 8, CAM_H - 8 - 14 * 6, 0.36, DIM)
        cv2.rectangle(cv, (CAM_X, CAM_Y), (CAM_X + CAM_W, CAM_Y + CAM_H), GRID, 1)
        if self.running and self.vecs:
            draw_chain(cv, CAM_X + CAM_W - 176, CAM_Y + 6, 170, self.vecs)

    def draw_top(self, cv):
        state = 'RUNNING' if self.running else 'IDLE'
        if not self.running and self.holder is not None:
            state += f' - holding duty {float(np.linalg.norm(self.holder.vec)):.4f}'
        put(cv, f"CONTROL TUNER  [{state}]  {self.profile['fluid']}  {self.scale.key}x {self.upp:.2f} um/px", 10, 26, 0.55,
            GREEN if self.running else YELLOW, 1)
        for i, (lab, ch) in enumerate(BUTTONS):
            x, y, w, h = self.button_rect(i)
            col = PANEL
            if ch in '1234':
                off = list(self.mute.values())[int(ch) - 1]
                col = (60, 60, 150) if off else (60, 110, 60)
            if ch == 'p':
                col = (60, 60, 150) if self.running else (60, 110, 60)
            cv2.rectangle(cv, (x, y), (x + w, y + h), col, -1)
            cv2.rectangle(cv, (x, y), (x + w, y + h), GRID, 1)
            put(cv, ("Q stop" if (ch == 'p' and self.running) else lab), x + 4, y + 17, 0.34)

    def draw_panel(self, cv):
        n = len(TABS)
        tw = PW / n
        for i, (name, _, _) in enumerate(TABS):
            x0 = int(PX + i * tw)
            cv2.rectangle(cv, (x0, TAB_Y), (int(x0 + tw - 2), TAB_Y + TAB_H), (70, 70, 85) if i == self.tab else PANEL, -1)
            put(cv, name, x0 + 10, TAB_Y + 19, 0.45, WHITE if i == self.tab else GREY)
        cv2.rectangle(cv, (PX, TAB_Y + TAB_H), (PX + PW, ROW_Y0 + 9 * ROW_H), PANEL, -1)
        put(cv, TABS[self.tab][1][:120], PX + 8, TAB_Y + TAB_H + 14, 0.38, DIM)
        for i, s in enumerate(self.specs()):
            rx, ry, rw, rh = self.slider_rect(i)
            v = self.a[s.key]
            hot = (self.drag == i)
            put(cv, s.label, rx + 8, ry + 18, 0.45, WHITE)
            changed = abs(v - self.orig[s.key]) > 1e-12
            put(cv, f"{v:.4g} {s.unit}", rx + 8, ry + 37, 0.45, YELLOW if changed else CYAN)
            cy = ry + 24
            cv2.line(cv, (TX0, cy), (TX1, cy), GRID, 3, cv2.LINE_AA)
            t0 = s.to_t(self.orig[s.key])
            cv2.line(cv, (int(TX0 + t0 * (TX1 - TX0)), cy - 8), (int(TX0 + t0 * (TX1 - TX0)), cy + 8), GREY, 1)   # loaded value tick
            t = s.to_t(v)
            hx = int(TX0 + t * (TX1 - TX0))
            cv2.line(cv, (TX0, cy), (hx, cy), (120, 180, 120), 3, cv2.LINE_AA)
            cv2.circle(cv, (hx, cy), 7, WHITE if hot else (200, 200, 90), -1, cv2.LINE_AA)
            if (s.mode == 'lin' and not (s.lo <= v <= s.hi)) or (s.mode == 'log' and v > s.hi):
                put(cv, '!', TX1 + 2, cy + 4, 0.5, RED)
            put(cv, '+ ' + s.up, TX1 + 22, ry + 20, 0.36, (140, 220, 140))
            put(cv, '- ' + s.dn, TX1 + 22, ry + 38, 0.36, (140, 140, 230))
            cv2.line(cv, (rx, ry + rh - 1), (rx + rw, ry + rh - 1), (52, 52, 58), 1)

    def draw_scopes(self, cv):
        for i, (title, traces, _h) in enumerate(SCOPES):
            x = SC_X + (i % 2) * (SC_W + SC_GAP)
            y = SC_Y + (i // 2) * (SC_H + SC_GAP)
            self.scope(cv, x, y, SC_W, SC_H, title, traces)

    def scope(self, cv, x, y, w, h, title, traces):
        cv2.rectangle(cv, (x, y), (x + w, y + h), PANEL, -1)
        put(cv, title, x + 6, y + 14, 0.42, WHITE)
        px, py, pw, ph = x + 44, y + 36, w - 52, h - 44
        series = []
        for key, col, lab in traces:
            a = np.array(self.snap[key], float)
            series.append((a, col, lab))
        fin = np.concatenate([a[np.isfinite(a)] for a, _, _ in series] + [np.zeros(1)])
        lo, hi = float(fin.min()), float(fin.max())
        if hi - lo < 1e-9:
            hi, lo = hi + 1e-3, lo - 1e-3
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        yy = lambda v: int(py + ph - (v - lo) / (hi - lo) * ph)
        if lo < 0 < hi:
            cv2.line(cv, (px, yy(0)), (px + pw, yy(0)), GRID, 1)
        put(cv, f"{hi:.3g}", x + 2, py + 8, 0.34, DIM)
        put(cv, f"{lo:.3g}", x + 2, py + ph, 0.34, DIM)
        for a, col, lab in series:
            n = len(a)
            if n:
                xs = px + pw - (n - 1 - np.arange(n)) * pw / (NH - 1)
                pts, runs = [], []
                for xv, v in zip(xs, a):
                    if np.isfinite(v):
                        pts.append((int(xv), yy(v)))
                    elif pts:
                        runs.append(pts); pts = []
                if pts:
                    runs.append(pts)
                for r in runs:
                    if len(r) > 1:
                        cv2.polylines(cv, [np.array(r, np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
        if self.marker_age is not None and 1 <= self.marker_age < NH:
            mx = int(px + pw - (self.marker_age - 1) * pw / (NH - 1))
            cv2.line(cv, (mx, py), (mx, py + ph), (0, 200, 255), 1)
            put(cv, 'run start', mx + 3, py + 10, 0.32, (0, 200, 255))
        # legend row (spread evenly)
        for j, (a, col, lab) in enumerate(series):
            cur = a[-1] if len(a) and np.isfinite(a[-1]) else None
            cv2.rectangle(cv, (x + 6 + j * 84, y + 20), (x + 6 + j * 84 + 82, y + 33), PANEL, -1)
            put(cv, f"{lab} {cur:.3g}" if cur is not None else f"{lab} --", x + 6 + j * 84, y + 30, 0.34, col)

    def draw_table(self, cv):
        x0 = TB_X
        put(cv, "CONTROL FLOW  (top to bottom = signal order)", x0, TB_Y + 11, 0.4, GREY)
        for i, (grp, key, label, kind, _) in enumerate(ROWS):
            y = TB_Y + 16 + i * TB_ROW
            hov = (x0 <= self.mouse[0] < x0 + 710 and y <= self.mouse[1] < y + TB_ROW)
            if hov:
                cv2.rectangle(cv, (x0, y), (x0 + 710, y + TB_ROW), (55, 55, 65), -1)
            cv2.rectangle(cv, (x0, y + 1), (x0 + 4, y + TB_ROW - 1), GROUP_COL[grp], -1)
            live = self.running and key in self.T
            col = WHITE if live else DIM
            put(cv, label, x0 + 9, y + 11, 0.38, col)
            val = self.snap[key][-1] if self.snap[key] else None
            if val is not None and np.isfinite(val):
                put(cv, FMT[kind].format(val), x0 + 235, y + 11, 0.38, CYAN if live else DIM)
            fl = self.flags.get(key, '') if self.running else ''
            if fl:
                put(cv, fl, x0 + 320, y + 11, 0.36, RED if fl in ('CLIP', 'LIMIT', 'SLEW', 'CAP', 'AXIS') else YELLOW)
            self.spark(cv, x0 + 385, y + 1, 320, TB_ROW - 2, key, GROUP_COL[grp] if live else DIM)

    def spark(self, cv, x, y, w, h, key, col):
        a = np.array(self.snap[key], float)
        f = a[np.isfinite(a)]
        if len(f) < 2:
            return
        lo, hi = float(f.min()), float(f.max())
        if hi - lo < 1e-12:
            hi, lo = hi + 1e-6, lo - 1e-6
        n = len(a)
        xs = x + w - (n - 1 - np.arange(n)) * w / (NH - 1)
        pts = [(int(xv), int(y + h - (v - lo) / (hi - lo) * h)) for xv, v in zip(xs, a) if np.isfinite(v)]
        if len(pts) > 1:
            cv2.polylines(cv, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)

    def hover_text(self):
        x, y = self.mouse
        if TAB_Y <= y < TAB_Y + TAB_H and PX <= x < PX + PW:
            return TABS[min(int((x - PX) / (PW / len(TABS))), len(TABS) - 1)][1]
        for i, (_, ch) in enumerate(BUTTONS):
            bx, by, bw, bh = self.button_rect(i)
            if bx <= x < bx + bw and by <= y < by + bh:
                return BTN_HELP[ch]
        i = self.slider_at(x, y)
        if i is not None:
            s = self.specs()[i]
            return f"{s.key} = {self.a[s.key]:.4g} (loaded {self.orig[s.key]:.4g}).  {s.help}"
        for i, (_, key, label, _, help_) in enumerate(ROWS):
            ty = TB_Y + 16 + i * TB_ROW
            if TB_X <= x < TB_X + 710 and ty <= y < ty + TB_ROW:
                return f"{label}: {help_}"
        for k, (title, _t, hlp) in enumerate(SCOPES):
            sx0, sy0 = SC_X + (k % 2) * (SC_W + SC_GAP), SC_Y + (k // 2) * (SC_H + SC_GAP)
            if sx0 <= x < sx0 + SC_W and sy0 <= y < sy0 + SC_H:
                return f"{title}: {hlp}"
        return ("Hover a slider, table row or button for an explanation.  Drag a slider; right-click = reset; wheel or +/- = fine adjust.  "
                "Arrows on the camera show each term's push direction.")

    def draw_help(self, cv):
        cv2.rectangle(cv, (0, HELP_Y - 6), (W, H), (20, 20, 24), -1)
        put(cv, "HELP", 10, HELP_Y + 8, 0.4, GREY)
        for i, ln in enumerate(textwrap.wrap(self.hover_text(), 96)[:6]):
            put(cv, ln, 10, HELP_Y + 24 + 14 * i, 0.4, WHITE)
        put(cv, "DIAGNOSIS   " + self.note, 720, HELP_Y + 8, 0.4, YELLOW)
        y = HELP_Y + 24
        for ln in self.diag:
            for sub in textwrap.wrap(ln, 96)[:2]:
                if y < H - 4:
                    put(cv, sub, 720, y, 0.4, (200, 230, 200))
                    y += 14

    def render(self, frame, res):
        cv = np.full((H, W, 3), BG, np.uint8)
        if not self.paused:
            self.snap = {k: list(v) for k, v in self.hist.items()}
        now = time.perf_counter()
        if now - self.diag_t > 0.5:
            self.diag, self.diag_t = self.diagnose(), now
        self.draw_top(cv)
        self.draw_cam(cv, frame, res)
        self.draw_panel(cv)
        self.draw_scopes(cv)
        self.draw_table(cv)
        self.draw_help(cv)
        if self.cmp_lines is not None and not self.running:
            profile_compare.draw(cv, self.cmp_lines)
        put(cv, f"profile: {self.fluid}   [ ] switch   C compare", 12, 536 - 18, 0.4, YELLOW)
        if self.paused:
            put(cv, "PLOTS PAUSED [P]", 460, 26, 0.5, RED, 1)
        return cv

    # ------------------------------------------------------------------ keys / loop
    pending_key = -1

    def enter_ui(self):
        try:
            LIVE.passthrough = True
        except Exception:
            pass
        cv2.setMouseCallback(N.WIN, self.on_mouse)

    def leave_ui(self):
        cv2.setMouseCallback(N.WIN, lambda *a: None)
        try:
            LIVE.passthrough = False
            LIVE.reinstall()
        except Exception:
            pass

    def stop_if_running(self, why='stopped by user'):
        if self.running:
            self.finish_run(why)

    # ---- navigate-style helpers
    def with_ui_off(self, fn, *a, **k):
        """Run one of navigate's own screens (manual panel, set-up, goal picker...) in the same window."""
        self.leave_ui()
        try:
            return fn(*a, **k)
        finally:
            self.enter_ui()

    def prepare(self, ch):
        """navigate.main: a held duty survives only for p/m/g/f/r (ConstantHolder); anything else switches the motors off."""
        if self.holder is not None and ch != 'a':
            keep = isinstance(self.holder, ConstantHolder) and ch in ('p', 'm', 'g', 'f', 'r', 'v')
            if not keep:
                N.motors_off(self.ard)
                N.HOLD['magnitude'] = 0.0
                self.holder = None

    def go_manual(self, start_vec):
        self.holder = self.with_ui_off(N.manual_panel, self.cam, self.ard, self.exp, start_vec)
        self.last_manual = self.holder.vec.copy() if isinstance(self.holder, ConstantHolder) else None   # ESC (coils off) -> None
        self.note = 'holding manual duty - [P] continue automatic' if self.holder is not None else 'manual stopped'

    def do_reconfigure(self, hold):
        if self.with_ui_off(N.reconfigure, self.cam, self.scale, self.tcfg, self.profile, self.ard, hold) is None:
            self.quit = True
            return False
        self.exp.update_meta(robot_geometry=robot_geometry(get_tracker()), magnification=self.scale.key,
                             um_per_px=self.scale.um_per_px)
        self.apply_all()
        self.goals = self.with_ui_off(N.ask_goals, self.cam)     # old goals are meaningless after a zoom / move
        return True

    def reload_profile(self):
        self.autosave()
        try:
            new = profiles.load_profile(self.fluid)
        except Exception as e:
            self.note = f'reload failed: {e}'
            return
        self.a.clear()
        self.a.update(new['approach'])
        for k, v in new.items():
            if k != 'approach':
                self.profile[k] = v
        self.profile['approach'] = self.a
        self.fill_defaults()
        now = {s.key: self.a[s.key] for s in ALL_SPECS}
        self.orig = dict(self.baselines.setdefault(self.fluid, now))
        self.tcfg.max_speed_um_s = new['tracker_max_speed_um_s']
        self.apply_all()
        self.exp.update_meta(profile=self.profile)
        self.note = 'profile reloaded from JSON'

    def switch_profile(self, step):
        names = sorted(profiles.list_profiles())
        if self.fluid not in names or len(names) < 2:
            self.note = 'no other profile to switch to'
            return
        new = names[(names.index(self.fluid) + step) % len(names)]
        self.autosave()                              # save the old one first
        if self.touched:                             # save failed: stay here
            return
        try:
            profiles.load_profile(new)               # check it loads before switching
        except Exception as e:
            self.note = f'cannot load {new}: {e}'
            return
        self.other, self.fluid = self.fluid, new
        self.reload_profile()
        self.note = f'profile: {new}  (previous: {self.other})'
        if self.cmp_lines is not None:
            self.build_compare()

    def build_compare(self):
        other_vals = None
        if self.other:
            other_vals = profiles.load_profile(self.other)['approach']
        self.cmp_lines = profile_compare.build(
            getattr(C, 'EXPERIMENT_DIR', 'experiments'), self.fluid, self.a,
            self.orig, self.other, other_vals)

    def open_replay(self):
        d = getattr(N, 'LAST_RUN', {}).get('dir')
        if not d or not os.path.exists(os.path.join(d, 'tuner_terms.csv')):
            self.note = 'no tuner run to replay yet - run with [P] first'
            return
        self.note = 'replay closed'
        try:
            Replay(self, d).run()
        except Exception:
            traceback.print_exc()
            self.note = 'replay failed - see console'
        finally:
            self.enter_ui()

    def begin_approach(self):
        if self.goals is None or len(self.goals) == 0:
            self.goals = self.with_ui_off(N.ask_goals, self.cam)
            if len(self.goals) == 0:
                return
        resume, old = False, self.holder
        if isinstance(self.holder, ConstantHolder):             # coming from a manual hold
            N.sync_hold(self.holder)
            resume = True
            if hasattr(self.holder, 'lat'):
                N.HOLD['lat'] = self.holder.lat.copy()
        self.holder = None
        if not self.start_run(resume) and resume:               # still holding: go drive it into view
            self.holder = old
            self.note = 'robot not found - still holding, press [M] to drive'

    def after_run(self, status):
        if status == 'reached' and AFTER_REACHED == 'position_hold':
            self.holder = PositionHolder(N.HOLD['pos'], N.HOLD['direction'] * N.HOLD['magnitude'],
                                         self.upp, self.profile['action'])
        elif status == 'manual':                                  # M pressed during the run
            self.go_manual(N.HOLD['direction'] * N.HOLD['magnitude'])
            if self.holder is not None:                           # ENTER/P -> set-up screen, NOT automatic
                ok, self.goals = self.with_ui_off(N.after_manual, self.cam, self.scale, self.tcfg, self.profile,
                                                  self.ard, self.exp, self.goals)
                if not ok:
                    self.quit = True
                    return
                self.note = 'holding manual duty - [P] continue automatic'
        elif status == 'reconfigure':                             # R pressed during the run
            if not self.do_reconfigure(True):
                return
            if len(self.goals):
                self.start_run(resume=True)
            else:
                N.motors_off(self.ard)
                N.HOLD['magnitude'] = 0.0
                N.HOLD['lat'] = np.zeros(2)

    def handle_key(self, k):
        if k in (-1, 255):
            return
        ch = chr(k).lower() if 0 < k < 128 else ''
        # ---- tuner-only keys (work idle and running)
        if ch != '' and ch in '1234':
            name = list(self.mute)[int(ch) - 1]
            self.mute[name] = not self.mute[name]
            if self.rec is not None:
                self.rec.event(f"mute {name} = {self.mute[name]}")
            return
        if ch == ',':
            self.tab = (self.tab - 1) % len(TABS)
            return
        if ch == '.':
            self.tab = (self.tab + 1) % len(TABS)
            return
        if ch == ' ':
            self.paused = not self.paused
            return
        if ch == 's':
            self.autosave()
            return
        if ch == 'z':
            if self.pid is not None:
                self.pid.u = 0.0
                self.prev_mag = 0.0
            return
        if ch == 'b':
            if self.ct is not None:
                self.ct.bias[:] = 0
                self.ct.out[:] = 0
            return
        if ch != '' and ch in '+=-':
            i = self.slider_at(*self.mouse)
            if i is not None:
                self.nudge(i, 1 if ch in '+=' else -1)
            return
        # ---- navigate keys
        if k == 27:                                   # ESC = quit the whole program (stops a run first)
            self.stop_if_running('stopped by user')
            self.prepare('q')                         # motors off, drop any held duty
            self.quit = True
            return
        if self.running:
            if ch == 'q':                             # Q = end the run only, back to idle
                self.finish_run('stopped by user')
            elif ch in ('r', 'm'):
                st = 'reconfigure' if ch == 'r' else 'manual'
                self.finish_run(st)
                self.after_run(st)
            return
        if ch in ('[', ']'):
            self.switch_profile(-1 if ch == '[' else 1)
            return
        if ch == 'c':
            if self.cmp_lines is None:
                self.build_compare()
            else:
                self.cmp_lines = None
            return
        if ch not in ('p', 'm', 'g', 'r', 'f', 'a', 't', 'v'):
            return
        self.prepare(ch)
        if ch == 'f':
            self.reload_profile()
        elif ch == 'g':
            self.goals = self.with_ui_off(N.ask_goals, self.cam)
        elif ch == 'r':
            hold = isinstance(self.holder, ConstantHolder)
            if hold:
                N.sync_hold(self.holder)
            self.do_reconfigure(hold)
        elif ch == 'p':
            self.begin_approach()
        elif ch == 'm':
            self.go_manual(self.holder.vec if isinstance(self.holder, ConstantHolder) else None)
        elif ch == 'a':
            st = self.with_ui_off(N.run_action, self.cam, self.ard, self.exp, self.profile, self.scale, N.WIN, self.holder)
            if st != 'cancelled':
                self.holder = None                                # run_action already switched the motors off
            self.note = f'action {st}'
        elif ch == 't':
            self.note = self.with_ui_off(N.tune_last_run)
        elif ch == 'v':
            self.open_replay()

    def run(self):
        self.enter_ui()
        while not self.quit:
            try:
                frame, t, res, trk_ms = N.grab(self.cam)
                self.res = res
                now = time.perf_counter()
                dt = max(now - self.t_idle, 1e-3)
                self.t_idle = now
                if self.running:
                    status = self.control(frame, t, res, trk_ms)
                    if status is not None:
                        self.finish_run(status)
                        self.after_run(status)
                elif self.holder is not None and (res is not None or not self.holder.needs_robot):
                    # a held duty (manual / position hold) keeps being sent while idle, like navigate.menu
                    vec = self.holder.step(res['center'] if res is not None else None, dt)
                    self.last_idle_sent = np.asarray(vec, float).copy()
                    N.send_vec(self.ard, vec, self.holder.cap)
                if not self.running:
                    if self.holder is None:
                        self.last_idle_sent = None
                    self.idle_sample(res, t)
                    if res is not None:
                        self.bot_pos, self.bot_r = res['center'].copy(), res['R']
                cv = self.render(frame, res)
                if self.ui_scale != 1.0:
                    cv = cv2.resize(cv, None, fx=self.ui_scale, fy=self.ui_scale, interpolation=cv2.INTER_AREA)
                cv2.imshow(N.WIN, cv)
                k = cv2.waitKey(1) & 0xFF
                if self.pending_key != -1:
                    k, self.pending_key = self.pending_key, -1
                self.handle_key(k)
                if self.touched and self.drag is None and time.perf_counter() - self.t_changed > 1.0:
                    self.autosave()
            except Exception:
                traceback.print_exc()
                self.stop_if_running('exception')
                self.note = 'exception - see console'
        self.autosave()
        self.leave_ui()


# ============================================================================ replay of a recorded run
RKEYS = KEYS + ['t', 't_cam', 'log_row', 'seg', 'bot_x', 'bot_y', 'sx', 'sy', 'ex', 'ey', 'rhome', 'roa', 'pdx', 'pdy',
                'push_x', 'push_y', 'base_x', 'base_y', 'lat_x', 'lat_y', 'damp_x', 'damp_y', 'cmd_x', 'cmd_y']
TL_X0, TL_X1, TL_Y = 10, W - 10, 874                # replay timeline


class Replay:
    """Rewind a recorded run: raw video + every control vector drawn on it, all scopes with a moving cursor.
    Data: tuner_terms.csv (+ tuner_meta.json, video.avi, log.csv) written by Tuner during the run."""

    def __init__(self, tuner, run_dir):
        self.tn, self.cap = tuner, None
        self.mouse, self.drag, self.robust = (0, 0), None, True
        self.scope_rects = []
        self.load(run_dir)

    # ---------------------------------------------------------------- data
    def load(self, run_dir):
        self.dir = run_dir
        self.name = os.path.basename(os.path.normpath(run_dir))
        with open(os.path.join(run_dir, 'tuner_terms.csv'), newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise RuntimeError('tuner_terms.csv is empty')

        def col(k):
            out = []
            for r in rows:
                try:
                    out.append(float(r[k]))
                except Exception:
                    out.append(float('nan'))
            return np.array(out)

        self.D = {k: col(k) for k in RKEYS}
        self.flags = [dict(p.split('=', 1) for p in (r.get('flags') or '').split(';') if '=' in p) for r in rows]
        self.n, self.tt = len(rows), self.D['t']
        self.meta = {}
        try:
            with open(os.path.join(run_dir, 'tuner_meta.json')) as f:
                self.meta = json.load(f)
        except Exception:
            pass
        self.goals = np.array(self.meta.get('goals_px', []), float).reshape(-1, 2)
        self.path = np.array(self.meta.get('path_pts', []), float).reshape(-1, 2)
        self.bot_r = float(self.meta.get('bot_r_px', 10))
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(os.path.join(run_dir, 'video.avi'))
        self.nvid = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.cap.isOpened() else 0
        self.fmap, self.map_note = self.frame_map(rows)
        self.idx, self.cur_t, self.playing, self.speed = 0, float(self.tt[0]), False, 1.0
        self.last_vid, self.last_img = -2, None

        try:
            self.result = run_metrics.compute(run_dir)[0]
        except Exception:
            traceback.print_exc()
            self.result = None

    def frame_map(self, rows):
        """term row -> video frame. log.csv has one row per rec.log call (row i <-> frame i, 'frame' column if present)."""
        calls = [int(float(r['log_row'])) for r in rows]
        frames, note = None, ''
        try:
            with open(os.path.join(self.dir, 'log.csv'), newline='') as f:
                L = list(csv.DictReader(f))
            frames = [int(float(r['frame'])) for r in L] if (L and 'frame' in L[0]) else list(range(len(L)))
        except Exception:
            note = 'log.csv not readable: assuming log row = video frame'
        if frames is None:
            m = calls
        else:
            m = [frames[min(c, len(frames) - 1)] for c in calls]
            if calls and max(calls) >= len(frames):
                note = 'log.csv has fewer rows than control frames: video sync approximate'
        if self.nvid:
            m = [int(min(max(v, 0), self.nvid - 1)) for v in m]
        return m, note

    def get_frame(self, f):
        if self.cap is None or not self.cap.isOpened():
            return None
        if f == self.last_vid:
            return self.last_img
        if f != self.last_vid + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = self.cap.read()
        if ok:
            self.last_vid, self.last_img = f, img
        return self.last_img

    def vecs_at(self, i):
        D = self.D
        g = lambda k: np.array([D[k + '_x'][i], D[k + '_y'][i]], float)
        return dict(path=np.array([D['pdx'][i], D['pdy'][i]]) * 0.05, base=g('base'), push=g('push'), lat=g('lat'),
                    damp=g('damp'), cmd=g('cmd'))

    # ---------------------------------------------------------------- drawing
    def draw_video(self, cv, i):
        D = self.D
        img = self.get_frame(self.fmap[i])
        if img is None:
            img = np.zeros((CAM_H, CAM_W, 3), np.uint8)
            put(img, 'video.avi not readable', 10, 40, 0.6, RED)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        fh, fw = img.shape[:2]
        sx, sy = CAM_W / fw, CAM_H / fh
        cv[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = cv2.resize(img, (CAM_W, CAM_H))
        ov = cv[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W]
        P = lambda p: (int(p[0] * sx), int(p[1] * sy))
        for k, g in enumerate(self.goals):
            cv2.circle(ov, P(g), max(int(D['roa'][i] * sx), 3), (0, 200, 255), 1, cv2.LINE_AA)
            put(ov, str(k + 1), P(g)[0] + 5, P(g)[1] - 5, 0.5, (0, 200, 255))
        for k in range(len(self.path) - 1):
            cv2.line(ov, P(self.path[k]), P(self.path[k + 1]), (110, 110, 110), 1, cv2.LINE_AA)
        cv2.line(ov, P((D['sx'][i], D['sy'][i])), P((D['ex'][i], D['ey'][i])), (255, 200, 80), 1, cv2.LINE_AA)
        cv2.circle(ov, P((D['ex'][i], D['ey'][i])), max(int(D['rhome'][i] * sx), 3), (120, 120, 60), 1, cv2.LINE_AA)
        full = np.array([P(p) for p in zip(D['bot_x'], D['bot_y'])], np.int32).reshape(-1, 1, 2)
        cv2.polylines(ov, [full], False, (70, 40, 70), 1, cv2.LINE_AA)                  # whole run, faint
        cv2.polylines(ov, [full[:i + 1]], False, (200, 60, 200), 1, cv2.LINE_AA)       # up to the cursor
        o = P((D['bot_x'][i], D['bot_y'][i]))
        cv2.circle(ov, o, max(int(self.bot_r * sx), 3), GREEN, 1, cv2.LINE_AA)
        v = self.vecs_at(i)
        draw_arrow(ov, o, v['path'], WHITE, 1)
        for k, col, th in (('push', GREEN, 2), ('base', GREY, 2), ('lat', ORANGE, 2), ('damp', MAGENTA, 2), ('cmd', YELLOW, 3)):
            draw_arrow(ov, o, v[k], col, th)
        for j, (txt, col) in enumerate([("path", WHITE), ("push (speed PID)", GREEN), ("hold (manual duty)", GREY),
                                         ("lateral (cross-track)", ORANGE), ("damper", MAGENTA), ("FINAL cmd", YELLOW)]):
            put(ov, txt, 8, CAM_H - 8 - 14 * j, 0.4, col)
        put(ov, "arrow length ~ sqrt(PWM)", 8, CAM_H - 8 - 14 * 6, 0.36, DIM)
        cv2.rectangle(cv, (CAM_X, CAM_Y), (CAM_X + CAM_W, CAM_Y + CAM_H), GRID, 1)

    def spark(self, cv, x, y, w, h, key, col, i):
        a = self.D[key]
        f = a[np.isfinite(a)]
        if len(f) < 2:
            return
        lo, hi = float(f.min()), float(f.max())
        if hi - lo < 1e-12:
            hi, lo = hi + 1e-6, lo - 1e-6
        span = max(self.tt[-1] - self.tt[0], 1e-9)
        xs = x + (self.tt - self.tt[0]) / span * w
        pts = [(int(xv), int(y + h - (v - lo) / (hi - lo) * h)) for xv, v in zip(xs, a) if np.isfinite(v)]
        if len(pts) > 1:
            cv2.polylines(cv, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
        cv2.line(cv, (int(xs[i]), y), (int(xs[i]), y + h), WHITE, 1)

    ROW_H = 19

    def draw_table(self, cv, i):
        x0, y0 = PX, 44
        cv2.rectangle(cv, (x0, y0 - 4), (x0 + 570, 520), PANEL, -1)
        put(cv, "VALUES AT THE CURSOR   (sparkline = whole run, white tick = now)", x0 + 6, y0 + 8, 0.4, GREY)
        fl = self.flags[i]
        for r, (grp, key, label, kind, _) in enumerate(ROWS):
            y = y0 + 16 + r * self.ROW_H
            if x0 <= self.mouse[0] < x0 + 570 and y <= self.mouse[1] < y + self.ROW_H:
                cv2.rectangle(cv, (x0, y), (x0 + 570, y + self.ROW_H), (55, 55, 65), -1)
            cv2.rectangle(cv, (x0, y + 1), (x0 + 4, y + self.ROW_H - 1), GROUP_COL[grp], -1)
            put(cv, label, x0 + 9, y + 14, 0.42, WHITE)
            val = self.D[key][i]
            if np.isfinite(val):
                put(cv, FMT[kind].format(val), x0 + 280, y + 14, 0.42, CYAN)
            if fl.get(key):
                put(cv, fl[key], x0 + 365, y + 14, 0.38, RED if fl[key] in ('CLIP', 'LIMIT', 'SLEW', 'CAP', 'AXIS') else YELLOW)
            self.spark(cv, x0 + 425, y + 1, 140, self.ROW_H - 3, key, GROUP_COL[grp], i)

    def draw_chain_panel(self, cv, i):
        x0 = 1240
        v = self.vecs_at(i)
        v['path'] = v['path'] / 0.05
        draw_chain(cv, x0, 44, 190, v)
        names = [('hold (manual duty)', 'base', GREY), ('push (speed PID)', 'push', GREEN),
                 ('lateral (cross-track)', 'lat', ORANGE), ('damper', 'damp', MAGENTA), ('FINAL cmd', 'cmd', YELLOW)]
        for j, (lab, k, col) in enumerate(names):
            vx, vy = v[k]
            put(cv, lab, x0, 262 + j * 28, 0.4, col)
            put(cv, f"|v|={np.hypot(vx, vy):.4f}  {np.degrees(np.arctan2(vy, vx)):+.0f} deg", x0, 276 + j * 28, 0.36, WHITE)
        s = v['base'] + v['push'] + v['lat'] + v['damp']
        fin = float(np.hypot(*v['cmd']))
        put(cv, f"sum of the four = {np.hypot(*s):.4f}", x0, 424, 0.38, WHITE)
        put(cv, f"FINAL           = {fin:.4f}", x0, 438, 0.38, YELLOW)
        put(cv, f"smoother/cap    = {fin - np.hypot(*s):+.4f}", x0, 452, 0.38, GREY)
        put(cv, "angles: coil frame, 0 = +x, +90 = up", x0, 472, 0.34, DIM)
        put(cv, "FINAL = smoother(hold+push+lat)+damper", x0, 486, 0.34, DIM)

    def draw_scopes(self, cv, i):
        self.scope_rects = []
        for k, (title, traces, _) in enumerate(SCOPES):
            x = SC_X + (k % 2) * (SC_W + SC_GAP)
            y = SC_Y + (k // 2) * (SC_H + SC_GAP)
            self.rscope(cv, x, y, SC_W, SC_H, title, traces, i)

    def rscope(self, cv, x, y, w, h, title, traces, i):
        cv2.rectangle(cv, (x, y), (x + w, y + h), PANEL, -1)
        px, py, pw, ph = x + 44, y + 36, w - 52, h - 44
        self.scope_rects.append((px, py, pw, ph))
        series = [(self.D[k], col, lab) for k, col, lab in traces]
        fin = np.concatenate([a[np.isfinite(a)] for a, _, _ in series] + [np.zeros(1)])
        lo, hi, clipped = float(fin.min()), float(fin.max()), False
        if self.robust and len(fin) > 50:
            plo, phi = np.percentile(fin, [1, 99])
            if 1e-9 < phi - plo < 0.5 * (hi - lo):
                m = 0.15 * (phi - plo)
                lo, hi, clipped = min(plo - m, 0.0), max(phi + m, 0.0), True
        if hi - lo < 1e-9:
            hi, lo = hi + 1e-3, lo - 1e-3
        pad = 0.06 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        yy = lambda v: int(np.clip(py + ph - (v - lo) / (hi - lo) * ph, py, py + ph))
        put(cv, title + ("  (spikes clipped, [Y] full scale)" if clipped else ""), x + 6, y + 14, 0.4, WHITE)
        span = max(self.tt[-1] - self.tt[0], 1e-9)
        xs = px + (self.tt - self.tt[0]) / span * pw
        if lo < 0 < hi:
            cv2.line(cv, (px, yy(0)), (px + pw, yy(0)), GRID, 1)
        put(cv, f"{hi:.3g}", x + 2, py + 8, 0.34, DIM)
        put(cv, f"{lo:.3g}", x + 2, py + ph, 0.34, DIM)
        put(cv, "0 s", px, py + ph + 9, 0.3, DIM)
        put(cv, f"{span:.1f} s", px + pw - 34, py + ph + 9, 0.3, DIM)
        for j, (a, col, lab) in enumerate(series):
            pts, runs = [], []
            for xv, v in zip(xs, a):
                if np.isfinite(v):
                    pts.append((int(xv), yy(v)))
                elif pts:
                    runs.append(pts)
                    pts = []
            if pts:
                runs.append(pts)
            for r in runs:
                if len(r) > 1:
                    cv2.polylines(cv, [np.array(r, np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
            cur = a[i]
            put(cv, f"{lab} {cur:.3g}" if np.isfinite(cur) else f"{lab} --", x + 6 + j * 84, y + 30, 0.34, col)
        cv2.line(cv, (int(xs[i]), py), (int(xs[i]), py + ph), WHITE, 1)                # the cursor

    def draw_metrics(self, cv):
            x, y = 716, 528
            cv2.rectangle(cv, (x, y), (W - 10, y + 324), PANEL, -1)
            if self.result is None:
                put(cv, "metrics not available", x + 8, y + 20, 0.45, RED)
                return
            put(cv, "PERFORMANCE (whole run)   error in um, speed in um/s", x + 8, y + 20, 0.45, GREY)
            put(cv, run_metrics.headline(self.result), x + 8, y + 44, 0.45, YELLOW)
            for r, row in enumerate(run_metrics.table(self.result)):
                for c, text in enumerate(row):
                    put(cv, text, x + 8 + c * 78, y + 76 + r * 22, 0.38, GREY if r == 0 else WHITE)

    def draw_timeline(self, cv, i):
        span = max(self.tt[-1] - self.tt[0], 1e-9)
        cv2.rectangle(cv, (TL_X0, TL_Y - 5), (TL_X1, TL_Y + 5), GRID, -1)
        hx = int(TL_X0 + (self.cur_t - self.tt[0]) / span * (TL_X1 - TL_X0))
        cv2.rectangle(cv, (TL_X0, TL_Y - 5), (hx, TL_Y + 5), (90, 160, 90), -1)
        for s in range(int(span) + 1):
            tx = int(TL_X0 + s / span * (TL_X1 - TL_X0))
            cv2.line(cv, (tx, TL_Y + 6), (tx, TL_Y + (12 if s % 5 == 0 else 8)), DIM, 1)
            if s % 5 == 0:
                put(cv, f"{s}s", tx - 6, TL_Y + 24, 0.32, DIM)
        cv2.circle(cv, (hx, TL_Y), 8, WHITE, -1, cv2.LINE_AA)
        put(cv, f"t = {self.cur_t:5.2f} s / {self.tt[-1]:.2f} s    step {i + 1}/{self.n}    video frame {self.fmap[i]}"
                f"    segment {int(self.D['seg'][i])}    {'PLAYING' if self.playing else 'paused'} x{self.speed:g}"
                + (f"    [{self.map_note}]" if self.map_note else ""), 10, TL_Y + 42, 0.42, YELLOW)

    def hover_text(self):
        x, y = self.mouse
        for r, (_, key, label, _, help_) in enumerate(ROWS):
            ty = 44 + 16 + r * self.ROW_H
            if PX <= x < PX + 570 and ty <= y < ty + self.ROW_H:
                return f"{label}: {help_}"
        for k, (title, _, hlp) in enumerate(SCOPES):
            sx0, sy0 = SC_X + (k % 2) * (SC_W + SC_GAP), SC_Y + (k // 2) * (SC_H + SC_GAP)
            if sx0 <= x < sx0 + SC_W and sy0 <= y < sy0 + SC_H:
                return f"{title}: {hlp}   (click / drag inside a scope to move the cursor)"
        return ("Drag the timeline or click a scope to move the cursor.  SPACE play/pause   , . step one frame   [ ] jump 1 s   "
                "+ - play speed   0 start   Y scope scale   O / I older / newer run   Q or ESC back to the tuner.  "
                "Arrows on the video: grey = hold (manual duty), green = push, orange = lateral, magenta = damper, yellow = FINAL. "
                "The chain box (top right of the video) adds them head to tail.")

    def render(self):
        i = self.idx
        cv = np.full((H, W, 3), BG, np.uint8)
        put(cv, f"REPLAY  {self.name}   (read-only, motors keep their held duty)", 10, 26, 0.55, YELLOW)
        self.draw_video(cv, i)
        self.draw_table(cv, i)
        self.draw_chain_panel(cv, i)
        self.draw_scopes(cv, i)
        self.draw_metrics(cv)
        self.draw_timeline(cv, i)
        for k, ln in enumerate(textwrap.wrap(self.hover_text(), 190)[:4]):
            put(cv, ln, 10, TL_Y + 62 + 14 * k, 0.4, WHITE)
        return cv

    # ---------------------------------------------------------------- input
    def seek_t(self, t):
        self.cur_t = float(np.clip(t, self.tt[0], self.tt[-1]))

    def seek_idx(self, i):
        i = int(np.clip(i, 0, self.n - 1))
        self.cur_t = float(self.tt[i])

    def update_idx(self):
        self.idx = int(np.clip(np.searchsorted(self.tt, self.cur_t, side='right') - 1, 0, self.n - 1))

    def seek_x(self, x, x0, w):
        self.seek_t(self.tt[0] + (x - x0) / max(w, 1) * (self.tt[-1] - self.tt[0]))

    def on_mouse(self, ev, x, y, flags, _):
        s = self.tn.ui_scale
        x, y = int(x / s), int(y / s)
        self.mouse = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            if TL_Y - 14 <= y <= TL_Y + 14 and TL_X0 - 8 <= x <= TL_X1 + 8:
                self.drag = (TL_X0, TL_X1 - TL_X0)
            else:
                for px, py, pw, ph in self.scope_rects:
                    if px <= x <= px + pw and py <= y <= py + ph:
                        self.drag = (px, pw)
            if self.drag:
                self.playing = False
                self.seek_x(x, *self.drag)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag and (flags & cv2.EVENT_FLAG_LBUTTON):
            self.seek_x(x, *self.drag)
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None

    def switch_run(self, step):
        try:
            parent = os.path.dirname(os.path.normpath(self.dir))
            sibs = sorted(d for d in os.listdir(parent) if os.path.exists(os.path.join(parent, d, 'tuner_terms.csv')))
            j = sibs.index(self.name) + step
            if 0 <= j < len(sibs):
                self.load(os.path.join(parent, sibs[j]))
        except Exception:
            traceback.print_exc()

    def handle_key(self, k):
        """True = leave the replay."""
        if k in (-1, 255):
            return False
        ch = chr(k).lower() if 0 < k < 128 else ''
        if ch == 'q' or k == 27:
            return True
        if ch == ' ':
            if self.cur_t >= self.tt[-1] - 1e-6:
                self.seek_idx(0)
            self.playing = not self.playing
        elif ch == ',':
            self.playing = False
            self.seek_idx(self.idx - 1)
        elif ch == '.':
            self.playing = False
            self.seek_idx(self.idx + 1)
        elif ch == '[':
            self.seek_t(self.cur_t - 1.0)
        elif ch == ']':
            self.seek_t(self.cur_t + 1.0)
        elif ch in ('+', '='):
            self.speed = min(self.speed * 2, 8.0)
        elif ch == '-':
            self.speed = max(self.speed / 2, 0.125)
        elif ch == '0':
            self.seek_idx(0)
        elif ch == 'y':
            self.robust = not self.robust
        elif ch in ('o', 'i'):
            self.switch_run(-1 if ch == 'o' else 1)
        return False

    def run(self):
        cv2.setMouseCallback(N.WIN, self.on_mouse)
        last = time.perf_counter()
        try:
            while True:
                now = time.perf_counter()
                dt, last = now - last, now
                h = self.tn.holder                                  # keep a held manual duty alive while replaying
                if isinstance(h, ConstantHolder):
                    N.send_vec(self.tn.ard, h.step(None, dt), h.cap)
                if self.playing:
                    self.cur_t += dt * self.speed
                    if self.cur_t >= self.tt[-1]:
                        self.cur_t, self.playing = float(self.tt[-1]), False
                self.update_idx()
                cv = self.render()
                if self.tn.ui_scale != 1.0:
                    cv = cv2.resize(cv, None, fx=self.tn.ui_scale, fy=self.tn.ui_scale, interpolation=cv2.INTER_AREA)
                cv2.imshow(N.WIN, cv)
                if self.handle_key(cv2.waitKey(1) & 0xFF):
                    break
        finally:
            if self.cap is not None:
                self.cap.release()


# ============================================================================ start-up (same as navigate.main)
def main():
    ui_scale = 1.0
    if '--scale' in sys.argv:
        ui_scale = float(sys.argv[sys.argv.index('--scale') + 1])
    if '--replay' in sys.argv:
        cv2.namedWindow(N.WIN)
        stub = SimpleNamespace(ui_scale=ui_scale, holder=None, ard=None)
        Replay(stub, sys.argv[sys.argv.index('--replay') + 1]).run()
        cv2.destroyAllWindows()
        return
    exp_name = input('Experiment name (no spaces): ').strip()
    names = profiles.list_profiles()
    print('Fluid profiles:', names)
    fluid = input(f'Fluid profile [{names[0] if names else "?"}]: ').strip() or names[0]
    profile = profiles.load_profile(fluid)
    scale = Scale(key=(input('Magnification key [default from magnification.json]: ').strip() or None))
    scale.check_resolution(*C.FRAME_SIZE)

    print('Connecting to Arduino...')
    ard = Arduino(C.ARDUINO_PORT, C.PINS)
    print('Initializing Camera...')
    cam = Camera()
    cam.warmup()
    cv2.namedWindow(N.WIN)
    LIVE.install(N.WIN)

    tcfg = Cfg()
    tcfg.max_speed_um_s = profile['tracker_max_speed_um_s']
    try:
        profiles.apply_scale(profile, scale.um_per_px)
        display.set_scale(scale.um_per_px)
        exp = Experiment(exp_name, answers=dict(fluid=fluid), geometry={},
                         settings=dict(profile=profile, tracker=asdict(tcfg), magnification=scale.key,
                                       um_per_px=scale.um_per_px, tool='control_tuner'),
                         root=getattr(C, 'EXPERIMENT_DIR', 'experiments'))
        holder = None
        while True:                                      # start screen: select robot OR go manual (robot in a dark spot)
            c = N.startup_choice(cam, ard, holder)
            if c == 'q':
                return
            if c == 'm':
                holder = N.manual_panel(cam, ard, exp, holder.vec if holder is not None else None)
                continue
            break                                         # 's'
        tick = None
        if holder is not None:                            # duty keeps being re-sent during tracker set-up
            N.sync_hold(holder)
            tick = lambda: currents(ard, N.HOLD['direction'], N.HOLD['magnitude'])
        tracker = setup_tracker(cam, N.WIN, scale, tcfg, tick=tick, live=LIVE)
        if tracker is None:
            return
        set_tracker(tracker)
        print(profiles.summary(profile, scale.um_per_px))
        exp.update_meta(robot_geometry=robot_geometry(tracker), tracker=asdict(tcfg), tracker_params=asdict(tracker.p))
        goals = N.ask_goals(cam)
        Tuner(cam, ard, exp, exp_name, profile, scale, tcfg, goals, fluid, ui_scale, holder).run()
    finally:
        print('Shutting down safely...')
        N.motors_off(ard)
        try:
            cam.release()
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == '__main__':
    main()