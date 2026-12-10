"""
navigate.py - approach / action modes with the FastTracker, per-fluid profiles and frame-synchronised recording.

Flow
----
  start -> pick fluid profile -> pick robot / mask / magnification -> click goals -> MENU
  MENU keys:  P approach (go to the goals)   A action (pull the cell)   G new goals
              R re-pick robot / magnification / mask (approach side only)   F reload the profile JSON   Q quit
  During an APPROACH run:  R = stop motors and reconfigure (magnification, robot, mask, goals), then continue
                           Q = stop and go back to the menu
  During an ACTION run:    only Q (stop). Magnification / tracker keys are deliberately disabled.

Recording (one folder per run, see recording.py): video.avi is the RAW camera frame (nothing drawn on it);
log.csv has one row per video frame (row i <-> frame i) with position, velocity, controller terms and duties.
Overlays are drawn only on the live window.
"""
import os
import time
import traceback
from collections import deque
from dataclasses import asdict
from datetime import datetime

import cv2
import numpy as np

import config as C
import display
import profiles
from action import ActionController, PositionHolder, ConstantHolder, VectorSmoother
from display import draw_scene, select_goals
from hardware import Arduino, Camera, currents
<<<<<<< HEAD
from path import advance_segment, carrot_point, segment_geometry
from control import VelocityPID, DirectionSmoother, steering_direction, axis_limit
=======
from path import advance_segment, segment_geometry
from control import VelocityPID,  axis_limit
>>>>>>> temp-work
from recording import DUTY_COLUMNS, Experiment, Recorder, duties_from_vector, duty_columns
from storage import save_log
from tracker_config import Cfg, Scale
from tracker_setup import robot_geometry, setup_tracker
from vision import get_tracker, set_tracker, to_gray, track
from crosstrack import CrossTrackCompensator, LateralDamper
import json
from live_tune import LIVE
import tuner as TUNER
from simple_tracker import Params

HOLD = dict(direction=np.zeros(2), magnitude=0.0, lat=np.zeros(2)) # last duty sent in approach mode (kept during a reconfigure)
LAST_RUN = {}        # dir / upp / mode of the most recent recorded run (for [T] tune last run)
WIN = 'Microrobot Control'
LOG_KEYS = ['t', 'x', 'y', 'target_speed', 'raw_speed', 'filtered_speed', 'error_v',
            'P_term', 'I_term', 'D_term', 'magnitude', 'cross_track', 'seg_idx', 'ff_x', 'ff_y', 'base', 'pwm_sent']

# one row per video frame in log.csv ('frame', 't_s', 't_wall' are added by the Recorder)
COLUMNS = (['mode', 'phase', 'kind', 'um_per_px', 'x_px', 'y_px', 'x_um', 'y_um', 'R_um',
            'vx_um_s', 'vy_um_s', 'speed_um_s', 'vrawx_um_s', 'vrawy_um_s', 'drift',
            'target_speed_um_s', 'speed_along_um_s', 'filtered_speed_um_s', 'error_v', 'P', 'I', 'D', 'M', 'base',
            'pwm', 'dir_x', 'dir_y', 'cross_track_um', 'dist_goal_um', 'seg',
<<<<<<< HEAD
            's_ref_um', 's_meas_um', 'e_pos_um', 's_ref_um', 's_meas_um', 'e_pos_um', 'lat_um', 'u_along', 'u_lat', 'tracker_ms', 'loop_ms', 'tracker_ms', 'loop_ms'] + DUTY_COLUMNS)
=======
            's_ref_um', 's_meas_um', 'e_pos_um', 'tracker_ms', 'loop_ms', 'lat_x', 'lat_y', 'ct_true_um'] + DUTY_COLUMNS)
>>>>>>> temp-work


# ----------------------------------------------------------------- small helpers
def have_tracker():
    try:
        return get_tracker() is not None
    except Exception:
        return False

def grab(cam):
    frame, t = cam.snapshot_t()
    if not have_tracker():
        return frame, t, None, 0.0
    t0 = time.perf_counter()
    res = track(to_gray(frame), t)
    return frame, t, res, (time.perf_counter() - t0) * 1000.0

def send_vec(ard, vec, cap):
    m = float(np.linalg.norm(vec))
    if m < 1e-6:
        currents(ard, [0, 0], 0)
        return
    d = vec / m
    currents(ard, d, min(m, axis_limit(d, cap)))

def base_row(res, mode, upp, tracker_ms, loop_ms, phase=''):
    row = dict(mode=mode, phase=phase, um_per_px=upp, tracker_ms=round(tracker_ms, 3), loop_ms=round(loop_ms, 2))
    if res is None:
        row['kind'] = 'lost'
        return row
    c, cu, v, vr = res['center'], res['center_um'], res['vel_um_s'], res['vel_raw_um_s']
    row.update(kind=res['kind'], x_px=c[0], y_px=c[1], x_um=cu[0], y_um=cu[1], R_um=res['R_um'],
               vx_um_s=v[0], vy_um_s=v[1], speed_um_s=res['speed_um_s'], vrawx_um_s=vr[0], vrawy_um_s=vr[1],
               drift=res['drift'])
    return row


def motors_off(ard):
    try:
        currents(ard, [0, 0], 0)
    except Exception:
        traceback.print_exc()
def log_params(rec):
    """Write every slider change made in the sidebar into events.csv of the running recording."""
    for k, old, new in LIVE.pop_log():
        rec.event(f'param {k}: {old} -> {new}')

class DirectionSmoother:
    """Limits how fast the commanded direction (coil frame) can rotate."""
    def __init__(self, max_rate_deg_s=30.0):
        self.max = np.radians(max_rate_deg_s)
        self.ang = None

    def step(self, direction, dt):
        if np.linalg.norm(direction) < 1e-6:
            return direction
        target = np.arctan2(direction[1], direction[0])
        if self.ang is None:
            self.ang = target
        d = (target - self.ang + np.pi) % (2 * np.pi) - np.pi
        self.ang += np.clip(d, -self.max * dt, self.max * dt)
        return np.array([np.cos(self.ang), np.sin(self.ang)])

def tune_last_run():
    """Full 9-panel tuner.py in the SAME window on the raw video of the last run."""
    d = LAST_RUN.get('dir')
    if not d:
        return 'no run recorded yet'
    video = os.path.join(d, 'video.avi')
    if not os.path.exists(video):
        return 'last run has no video.avi'
    try:
        params = Params.load(os.path.join(d, 'simple_params.json'))      # parameters used DURING that run
    except Exception:
        params = None
    mask = os.path.join(d, 'mask.png')
    LIVE.passthrough = True
    try:
        TUNER.run_tuner([video], upp=LAST_RUN['upp'], params=params,
                        mask=mask if os.path.exists(mask) else None,
                        win=WIN, live_params=get_tracker().p)
    finally:
        LIVE.passthrough = False
        LIVE.reinstall()
        LIVE.dirty = True
    return 'tuner closed (E inside the tuner copies params to the live tracker)'

def start_run(exp, mode, profile, scale, extra):
    """Make the run folder + recorder; also save a reference frame and the mask for later analysis."""
    run_dir = exp.new_run_dir()
    trk = get_tracker() if have_tracker() else None
    info = dict(mode=mode, fluid=profile['fluid'], profile=profile['name'], um_per_px=scale.um_per_px,
                magnification=scale.key, magnification_verified=scale.verified,
                settings=profile[mode], **extra)
    if trk is not None:
        info.update(robot_diameter_um=2 * trk.R * scale.um_per_px, tracker_params=asdict(trk.p))
    rec = Recorder(run_dir, COLUMNS, fps=C.RECORD_FPS, codec=getattr(C, 'RECORD_CODEC', 'MJPG'), info=info)
    if trk is not None:
        m = trk.exclusion_total()
        if m is not None:
            cv2.imwrite(os.path.join(run_dir, 'mask.png'), m)
        trk.p.save(os.path.join(run_dir, 'simple_params.json'))          # parameters at the START of this run
        if trk.valid:                                                    # robot box so tuner.py auto-learns on this video
            r = 1.6 * trk.R
            with open(os.path.join(run_dir, 'video.avi.init.json'), 'w') as f:
                json.dump(dict(frame=0, rect=[float(trk.pos[0] - r), float(trk.pos[1] - r), 2 * r, 2 * r]), f)
    LAST_RUN.update(dir=run_dir, upp=scale.um_per_px, mode=mode)
    return run_dir, rec


def wait_for_robot(cam, timeout=2.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        frame, t, res, ms = grab(cam)
        if res is not None:
            return frame, t, res, ms
    return None, None, None, None

# Manual MODE
def sync_hold(holder):
    """Copy a ConstantHolder's duty into HOLD so run_approach(resume=True) / reconfigure(hold=True) continue from it."""
    m = float(np.linalg.norm(holder.vec))
    HOLD['magnitude'] = m
    HOLD['direction'] = holder.vec / m if m > 1e-6 else np.zeros(2)
    HOLD['lat'] = np.zeros(2)

def manual_panel(cam, ard, exp, start_vec=None):
    """Open the coil dashboard from new_manual.py. start_vec = duty (coil frame) to continue from.
    Returns a ConstantHolder (ENTER/P) or None (ESC -> coils off)."""
    import new_manual as NM
    start = None
    if start_vec is not None and np.linalg.norm(start_vec) > 1e-6:
        m = float(np.linalg.norm(start_vec))
        start = duties_from_vector(start_vec / m, m)       # vector -> per-coil duties
    sent = NM.run_panel(cam, ard, exp, WIN, start_duties=start,
                        grab_fn=lambda c: grab(c)[:3])    # grab works with or without a tracker
    if sent is None:
        motors_off(ard)
        HOLD['magnitude'] = 0.0
        HOLD['lat'] = np.zeros(2)
        return None
    vec = np.array([sent.get('xplus', 0.0) - sent.get('xminus', 0.0),
                    sent.get('yplus', 0.0) - sent.get('yminus', 0.0)])
    if np.linalg.norm(vec) < 1e-6:
        motors_off(ard)
        return None
    holder = ConstantHolder(vec, C.MAX_PWM)
    sync_hold(holder)
    return holder


def startup_choice(cam, ard, holder=None):
    """Live camera before the tracker exists. S/ENTER = select robot, M = manual coil panel, Q = quit."""
    while True:
        frame, t = cam.snapshot_t()
        if holder is not None:
            send_vec(ard, holder.vec, holder.cap)          # keep the held duty alive on this screen
        img = frame.copy()
        for i, s in enumerate(["START   [S] select robot (tracker set-up)   [M] manual coil control   [Q] quit",
                               "If the robot is in a dark spot: press M, drive it into view, then ENTER/P and S",
                               f"holding duty: {np.linalg.norm(holder.vec):.4f}" if holder is not None else ""]):
            cv2.putText(img, s, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('s'), 13, 10):
            return 's'
        if k == ord('m'):
            return 'm'
        if k == ord('q'):
            return 'q'

def run_manual(cam, ard, exp, profile, scale, win, holder=None):
    """Ramp PWM along one direction (COIL frame, y up). No robot needed.
    Keys: W/A/S/D direction | , . rotate | + ramp up | - ramp down | SPACE freeze ramp
          ENTER or M = leave and HOLD the duty | Q = stop (motors off)
    Returns (status, holder): 'hold' with a ConstantHolder, or 'stopped' with None."""
    p = profile.get('manual', {})
    ramp, cap = p.get('ramp_per_s', 0.005), p.get('max_pwm', 0.5)
    rot = np.radians(p.get('rot_step_deg', 15))
    upp = scale.um_per_px
    trk = get_tracker() if have_tracker() else None

    if holder is not None and np.linalg.norm(holder.vec) > 1e-6:      # re-entering from a hold
        mag = float(np.linalg.norm(holder.vec)); d = holder.vec / mag
    else:
        mag, d = 0.0, np.array(p.get('start_dir', [1.0, 0.0]), float)
        d /= np.linalg.norm(d)
    ramp_dir, status = 0, 'stopped'

    run_dir, rec = start_run(exp, 'manual', profile, scale, dict(start_pwm=mag))
    rec.event('manual start')
    t_prev = t_loop = time.perf_counter()
    while True:
        try:
            frame, t, res, trk_ms = grab(cam)
            now = time.perf_counter()
            dt = max(now - t_prev, 1e-3); t_prev = now
            loop_ms = (now - t_loop) * 1000.0; t_loop = now

            mag = float(np.clip(mag + ramp_dir * ramp * dt, 0.0, cap))
            if ramp_dir > 0 and mag >= cap:
                ramp_dir = 0
            send_vec(ard, d * mag, cap)
            HOLD['direction'], HOLD['magnitude'], HOLD['lat'] = d.copy(), mag, np.zeros(2)

            row = base_row(res, 'manual', upp, trk_ms, loop_ms, 'manual')
            row.update(pwm=mag, dir_x=d[0], dir_y=d[1])
            row.update(duty_columns(duties_from_vector(d, mag)))
            rec.log(frame, t=t, **row)

            img = None  
            if C.VISUALIZE:
                hud = [f"MANUAL  PWM {mag:.4f}/{cap:.2f}  dir ({d[0]:+.2f},{d[1]:+.2f})  ramp {('+' if ramp_dir > 0 else '-' if ramp_dir < 0 else 'off')} {ramp:.4f}/s",
                       "[W/A/S/D] dir  [, .] rotate  [+/-] ramp  [SPACE] freeze  [ENTER/P] hold + go automatic  [Q] stop",
                       f"{'robot OK' if res is not None else 'no robot (fine in manual)'}"]
                if trk is not None:
                    pos = res['center'] if res is not None else trk.pos
                    img = draw_scene(frame, pos, trk.R, None,
                                    dict(hud=hud, lost=res is None, img_dir=np.array([d[0], -d[1]])),
                                    trk.last_contour)
                else:
                    img = frame.copy()
                    for i, s in enumerate(hud):
                        cv2.putText(img, s, (10, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            k = LIVE.show(win, img, ms=trk_ms, frame=frame)     
            log_params(rec)
            if k == ord('q'):
                rec.event('manual stopped'); break
            elif k in (13, 10, ord('m'), ord('p')):
                status = 'hold'; rec.event(f'manual -> hold {mag:.4f}'); break
            elif k == ord('w'): d = np.array([0.0, 1.0])
            elif k == ord('s'): d = np.array([0.0, -1.0])
            elif k == ord('a'): d = np.array([-1.0, 0.0])
            elif k == ord('d'): d = np.array([1.0, 0.0])
            elif k in (ord(','), ord('.')):
                th = rot if k == ord(',') else -rot
                d = np.array([d[0]*np.cos(th) - d[1]*np.sin(th), d[0]*np.sin(th) + d[1]*np.cos(th)])
            elif k in (ord('+'), ord('=')): ramp_dir = 1
            elif k == ord('-'): ramp_dir = -1
            elif k == ord(' '): ramp_dir = 0
        except Exception:
            traceback.print_exc(); rec.event('exception'); break

    summary = rec.close()
    print(f"[recording] {run_dir}: {summary['n_frames']} frames")
    if status == 'hold':
        return 'hold', ConstantHolder(d * mag, cap)
    motors_off(ard); HOLD['magnitude'] = 0.0; HOLD['lat'] = np.zeros(2)
    return 'stopped', None


# ----------------------------------------------------------------- APPROACH mode (your PID, in px at the current mag)
def run_approach(cam, ard, exp, profile, scale, raw_goals, win, resume=False):
    """Returns (log, path_pts, status) with status in 'reached' | 'aborted' | 'reconfigure'.
    resume=True: continue after a reconfigure WITHOUT dropping the duty to zero (PWM slew starts from the held value)."""
    upp = scale.um_per_px
    trk = get_tracker()
    frame, t, res, _ = wait_for_robot(cam, timeout=5.0 if resume else 2.0)
    if res is None:
        print('Robot not found - cannot start')
        if resume:                                   # keep pushing, let the user go manual
            return {}, np.empty((0, 2)), 'no_robot'
        motors_off(ard)
        HOLD['magnitude'] = 0.0
        HOLD['lat'] = np.zeros(2)
        return {}, np.empty((0, 2)), 'aborted'
    bot_pos, bot_r = res['center'].copy(), res['R']

    path_pts = np.vstack([bot_pos, raw_goals])
    num_seg = len(path_pts) - 1
    final_goal = raw_goals[-1]
    seg_idx = 0
    seg_origin = bot_pos.copy()          # start of the CURRENT line (moves to the robot at every waypoint)
    log = {k: [] for k in LOG_KEYS}
    status = 'aborted'
<<<<<<< HEAD
    prev_mag = HOLD['magnitude'] if resume else 0.0
    pid = VelocityPID(profile['approach'], u0=prev_mag) 
    dsm = DirectionSmoother(profile['approach'].get('max_turn_deg_s', 30.0))
=======
    # the duty we were already sending (manual hold) becomes the static baseline;
    # the PID push starts from ZERO along the goal direction and is added on top of it
    if resume:
        v_base0 = HOLD['direction'] * HOLD['magnitude']
    else:
        v_base0 = np.zeros(2)
    prev_mag = 0.0
    pid = VelocityPID(profile['approach'], u0=0.0)
    ct = CrossTrackCompensator(profile['approach'], upp, b0=HOLD['lat'] if resume else None)
    dmp = LateralDamper(profile['approach'], upp)
    # low-pass + rate limit on the FINAL duty vector (coil frame): keeps the signal continuous
    sm = VectorSmoother(tau=0.25, max_rate=profile['approach'].get('vec_slew_per_s', 0.15),
                        v0=(HOLD['direction'] * HOLD['magnitude']) if resume else None)
>>>>>>> temp-work
    trail = deque(maxlen=300)
    v_base = v_base0.copy()    # baseline duty (manual hold, or carried over from previous goals), coil frame
    last_main = v_base0.copy() # so a waypoint switch on the first frame also keeps the baseline
    last_print = 0.0
    t_cam_prev = None                        # camera timestamp of the previous processed frame (None -> fallback dt)

    run_dir, rec = start_run(exp, 'approach', profile, scale, dict(goals_px=raw_goals, start_px=bot_pos))
    cv2.imwrite(os.path.join(run_dir, 'start_frame.png'), frame)
    rec.event('approach start')
    t_start = t_loop = time.perf_counter()
    trk.reset_clock()

    while True:
        try:
            frame, t, res, trk_ms = grab(cam)
            loop_ms = (time.perf_counter() - t_loop) * 1000.0
            t_loop = time.perf_counter()
            key = -1

            if res is None:
                # robot not confirmed -> do NOT run control on a stale position
                lost_for = trk.time_lost()
                rec.log(frame, t=t, **base_row(None, 'approach', upp, trk_ms, loop_ms, 'lost'),
                        **duty_columns(duties_from_vector([0, 0], 0)))
                if lost_for > C.ABORT_LOST_S:
                    print('Robot lost - aborting run')
                    rec.event('robot lost - abort')
                    break
                if lost_for > C.LOST_TIMEOUT:
                    currents(ard, [0, 0], 0)
                    prev_mag = 0.0
                    sm.v[:] = 0                                                      # drop the smoother state too
                    v_base[:] = 0
                    last_main[:] = 0
                    HOLD['magnitude'] = 0.0
                    pid = VelocityPID(profile['approach'], u0=prev_mag)              # drop the old integral state
                    ct.release()
                    dmp.reset()
                t_cam_prev = None                    # avoid a huge dt when it comes back
                img = draw_scene(frame, bot_pos, bot_r, raw_goals,
                                 dict(lost=True, hud=["ROBOT LOST   [M] manual   [R] reconfigure   [Q] stop   [T] tuner"]),
                                 trk.last_contour) if C.VISUALIZE else None
                key = LIVE.show(win, img, ms=trk_ms, frame=frame)
            else:
                bot_pos = C.ALPHA_POS * res['center'] + (1 - C.ALPHA_POS) * bot_pos   
                bot_r = res['R']
                now = time.perf_counter()
                # dt = real sampling interval from the camera timestamps (not loop-time jitter)
                dt = (t - t_cam_prev) if t_cam_prev is not None else 1.0 / 30.0
                t_cam_prev = t
                if dt <= 0:
                    dt = 1.0 / 30.0
                dt = min(dt, 0.2)

                dist_final = np.linalg.norm(final_goal - bot_pos)
                if dist_final <= C.ROA:
                    rec.log(frame, t=t, **base_row(res, 'approach', upp, trk_ms, loop_ms, 'goal'),
                            dist_goal_um=dist_final * upp, **duty_columns(duties_from_vector([0, 0], 0)))
                    rec.event('goal reached')
                    status = 'reached'
                    break

                seg_idx, advanced = advance_segment(bot_pos, path_pts, seg_idx, num_seg)
                if advanced:
                    seg_origin = bot_pos.copy()
                    dmp.reset()
                    v_base = last_main.copy()                                  # freeze what was being applied at this goal
                    pid = VelocityPID(profile['approach'], u0=0.0)             # the new push starts from zero and ramps up
                    prev_mag = 0.0
                seg_start = seg_origin
                seg_end = path_pts[seg_idx + 1]
                u_true, seg_len, ct_true, proj = segment_geometry(bot_pos, seg_start, seg_end)
                dist_to_waypoint = np.linalg.norm(seg_end - bot_pos)

                # corner blending: rotate smoothly from this segment's direction to the next one
                # (w goes 0 -> 1 between R_blend and ROA from the waypoint, so it is already 1 when the segment switches)
                u_dir, w = u_true, 0.0
                R_HOME = 4.0 * C.ROA
                if 1e-6 < dist_to_waypoint < R_HOME:
                    u_dir = (seg_end - bot_pos) / dist_to_waypoint          # aim at the waypoint, not along the line
                    w = float(np.clip((R_HOME - dist_to_waypoint) / (R_HOME - C.ROA), 0.0, 1.0))
                    w = w * w * (3 - 2 * w)                                 # fades the cross-track bias out as we home in

                
                # speed along the (blended) direction: tracker's own filtered velocity
                v_img_px = np.asarray(res['vel_um_s'], float) / upp
                forward_speed = float(np.dot(v_img_px, u_dir))

<<<<<<< HEAD
                direction, last_good_dir = steering_direction(vector_to_target, last_good_dir)
                direction = dsm.step(direction, dt)
                u_max = axis_limit(direction, C.MAX_PWM)
                pid_out = pid.step(forward_speed, dist_final, dt, u_max)
                magnitude = pid_out['magnitude']
=======
                direction = np.array([u_dir[0], -u_dir[1]])              # COIL frame (y up)
                u_max = axis_limit(direction, C.MAX_PWM)
                pid_out = pid.step(forward_speed, dist_to_waypoint, dist_final, dt, u_max)
                slew_up = profile['approach']['pwm_slew_per_s']
                slew_dn = profile['approach'].get('pwm_slew_down_per_s', slew_up)
                magnitude = float(np.clip(pid_out['magnitude'], prev_mag - slew_dn * dt, prev_mag + slew_up * dt))
                magnitude = min(magnitude, u_max)
                pid.u += magnitude - pid_out['magnitude']      # anti-windup: integrator follows what was actually sent
>>>>>>> temp-work
                prev_mag = magnitude

                # smooth the total duty VECTOR (continuous even when the magnitude is small)
                n_img = np.array([-u_true[1], u_true[0]])
                damp = dmp.step(ct_true, n_img, dt)                      # updates dmp.v first

                drifting_away = (dmp.v * ct_true) > 0
                freeze = abs(dmp.v) > profile['approach'].get('ct_int_vmax_um_s', 80.0) and not drifting_away
                lat_vec = ct.step(ct_true * (1.0 - w), n_img, dt, freeze_i=freeze)

                last_main = v_base + direction * magnitude                    # baseline + new push
                cmd_s = sm.step(last_main + lat_vec, dt)                      # lat_vec (meniscus compensation) is still added separately                
                cmd = cmd_s + damp
                cmd_mag = float(np.linalg.norm(cmd))
                if cmd_mag > 1e-6:
                    cmd_dir = cmd / cmd_mag
                    cmd_mag = min(cmd_mag, axis_limit(cmd_dir, C.MAX_PWM))
                else:
                    cmd_dir, cmd_mag = direction, 0.0

                currents(ard, cmd_dir, cmd_mag)
                hm = float(np.linalg.norm(cmd_s))
                HOLD['direction'] = cmd_s / hm if hm > 1e-6 else direction.copy()
                HOLD['magnitude'], HOLD['lat'] = hm, lat_vec.copy()

                if time.perf_counter() - last_print > 0.25:
                    last_print = time.perf_counter()
                    ang = np.degrees(np.arctan2(cmd_dir[1], cmd_dir[0]))
                    line_ang = np.degrees(np.arctan2(direction[1], direction[0]))
                    print(f"t={now - t_start:5.2f} dt={dt * 1000:3.0f}ms pos=({bot_pos[0]:5.0f},{bot_pos[1]:5.0f}) "
                          f"speed={forward_speed * upp:6.1f}um/s pwm={magnitude:.4f} cmd={cmd_mag:.4f} cmd_ang={ang:6.1f} "
                          f"line_ang={line_ang:6.1f} xtrack={ct_true * upp:+.1f}um {trk.last_kind}")

                vals = [now - t_start, bot_pos[0], bot_pos[1], pid_out['target_speed'], forward_speed,
                        pid_out['filtered_speed'], pid_out['error_v'], pid_out['P'], pid_out['I'], pid_out['D'],
                        magnitude, ct_true, seg_idx + 1, lat_vec[0], lat_vec[1], pid_out['base'], cmd_mag]
                for k, v in zip(LOG_KEYS, vals):
                    log[k].append(v)

                row = base_row(res, 'approach', upp, trk_ms, loop_ms, 'approach')
                row.update(target_speed_um_s=pid_out['target_speed'] * upp, speed_along_um_s=forward_speed * upp,
                           filtered_speed_um_s=pid_out['filtered_speed'] * upp, error_v=pid_out['error_v'] * upp,
                           P=pid_out['P'], I=pid_out['I'], D=pid_out['D'], M=pid_out['M'], base=pid_out['base'],
                           pwm=cmd_mag, dir_x=cmd_dir[0], dir_y=cmd_dir[1],
                           cross_track_um=ct_true * upp, dist_goal_um=dist_final * upp, seg=seg_idx + 1,
                           lat_x=lat_vec[0], lat_y=lat_vec[1], ct_true_um=ct_true * upp)
                row.update(duty_columns(duties_from_vector(cmd_dir, cmd_mag)))
                rec.log(frame, t=t, **row)                          # RAW frame: nothing is drawn on it

                trail.append(bot_pos.copy())
                img = None
                if C.VISUALIZE:
                    # carrot is now only a visual marker: a point LOOKAHEAD px ahead on the original line
                    carrot = seg_start + min(proj + C.LOOKAHEAD, seg_len) * u_true
                    debug = dict(
                        path_pts=path_pts, trail=list(trail), seg_start=seg_start, seg_end=seg_end,
                        final_goal=final_goal, decel_centre=seg_end, carrot=carrot, frozen=False,
                        img_dir=np.array([cmd_dir[0], -cmd_dir[1]]),
                        hud=[f"APPROACH seg {seg_idx + 1}/{num_seg}  goal {dist_final * upp:.0f}um  xtrack {ct_true * upp:+.0f}um",
                             f"speed {forward_speed * upp:.0f} (filt {pid_out['filtered_speed'] * upp:.0f}) / target {pid_out['target_speed'] * upp:.0f} um/s",
                             f"PWM {magnitude:.4f} (base {pid_out['base']:.4f})  {scale.key}x {upp:.2f}um/px   [M] manual  [R] reconfigure  [Q] stop",
                             f"line-follow  lat ({lat_vec[0]:+.3f},{lat_vec[1]:+.3f})  {trk.last_kind}  rec backlog {rec.backlog}"])
                    img = draw_scene(frame, bot_pos, bot_r, raw_goals, debug, trk.last_contour)
                key = LIVE.show(win, img, ms=trk_ms, frame=frame)

            log_params(rec)
            if key == ord('q'):
                rec.event('stopped by user')
                break
            if key == ord('r'):                       # approach mode only: stop and reconfigure
                rec.event('reconfigure requested')
                status = 'reconfigure'
                break
            if key == ord('m'):                       # switch to manual, keep the current duty
                rec.event('switch to manual')
                status = 'manual'
                break
        except Exception:
            traceback.print_exc()
            rec.event('exception')
            break

    if status in ('reconfigure', 'manual'):
        # do NOT zero the duty: the meniscus would pull the robot away
        if status == 'reconfigure':
            HOLD['magnitude'] *= profile['approach']['reconfigure_hold_scale']
        currents(ard, HOLD['direction'], HOLD['magnitude'])
        rec.event(f"holding duty {HOLD['magnitude']:.4f} ({status})")
        print(f"[hold] keeping the last duty ({HOLD['magnitude']:.4f}) for {status}")
    elif status == 'reached':
        HOLD['pos'] = bot_pos.copy()          # duty is KEPT; main() hands it to a PositionHolder
        rec.event(f"goal reached, keeping duty {HOLD['magnitude']:.4f}")
    else:
        motors_off(ard)
        HOLD['magnitude'] = 0.0
        HOLD['lat'] = np.zeros(2)
    summary = rec.close()
    print(f"[recording] {run_dir}: {summary['n_frames']} frames, dropped {summary['dropped_frames']}, "
          f"{summary['measured_fps']} fps")
    return {k: np.array(v) for k, v in log.items()}, path_pts, status
# ----------------------------------------------------------------- ACTION mode (pull the cell along a fixed direction)
def select_direction(win, cam, tick=None):
    """Click ONE point: the cell is pulled from the robot towards it. ENTER confirms, Q cancels.
    Returns unit vector in IMAGE coordinates (y down) or None."""
    pt = {'p': None}

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt['p'] = np.array([x, y], float)

    cv2.setMouseCallback(win, on_mouse)
    u = None
    while True:
        frame, t, res, _ = grab(cam)
        if tick is not None:
            tick(res)
        img = frame.copy()
        if res is not None:
            cv2.polylines(img, [res['contour']], True, (0, 255, 0), 1)
            if pt['p'] is not None:
                cv2.arrowedLine(img, tuple(int(v) for v in res['center']), tuple(int(v) for v in pt['p']),
                                (0, 255, 255), 2, tipLength=0.05)
        cv2.putText(img, 'ACTION: click the pull direction, ENTER to confirm, Q to cancel', (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        k = LIVE.show(win, img, frame=frame)
        if k == ord('q'):
            break
        if k in (13, 10) and pt['p'] is not None and res is not None:
            d = pt['p'] - res['center']
            if np.linalg.norm(d) > 3:
                u = d / np.linalg.norm(d)
                break
    cv2.setMouseCallback(win, lambda *a: None)
    return u


def run_action(cam, ard, exp, profile, scale, win, holder=None):
    """Locked mode: no magnification / tracker changes. Returns status 'done' | 'aborted' | 'cancelled'."""
    upp = scale.um_per_px
    p = profile['action']
    trk = get_tracker()

    def tick(res):
        if holder is None or (res is None and holder.needs_robot):
            return
        now = time.perf_counter()
        dt = max(now - tick.t, 1e-3)
        tick.t = now
        send_vec(ard, holder.step(res['center'] if res is not None else None, dt), holder.cap)
    tick.t = time.perf_counter()

    u_img = select_direction(win, cam, tick)
    if u_img is None:
        return 'cancelled'
<<<<<<< HEAD
    u_coil = np.array([u_img[0], -u_img[1]])              # coil axes: y is up
    n_img = np.array([-u_img[1], u_img[0]])               # unit normal to the pull line (image frame)
    n_coil = np.array([n_img[0], -n_img[1]])              # same vector in coil frame (y up)
=======
    u_coil = np.array([u_img[0], -u_img[1]])
    n_img = np.array([-u_img[1], u_img[0]])
    n_coil = np.array([n_img[0], -n_img[1]])
>>>>>>> temp-work
    u_max = p['max_pwm'] / max(abs(u_coil[0]), abs(u_coil[1]))

    pts, frame = [], None
    t0 = time.perf_counter()
    while len(pts) < 8 and time.perf_counter() - t0 < 3.0:
        frame, t, res, _ = grab(cam)
        tick(res)                                   # keep holding while averaging
        if res is not None:
            pts.append(res['center'])
    if len(pts) < 8:
        print('Robot not found - cannot start action')
        motors_off(ard)
        return 'aborted'
    pos0 = np.mean(pts, axis=0)

    v0 = holder.vec if holder is not None else np.zeros(2)
    ctl = ActionController(p, upp, u0_along=float(v0 @ u_coil), u0_lat=float(v0 @ n_coil))

    run_dir, rec = start_run(exp, 'action', profile, scale,
                             dict(pull_dir_img=u_img, start_px=pos0, planned_duration_s=ctl.ref.T))
    cv2.imwrite(os.path.join(run_dir, 'start_frame.png'), frame)
    rec.event('action start')
    print(f"Action: {p['distance_um']:.0f} um at {p['speed_um_s']:.0f} um/s, planned {ctl.ref.T:.1f} s. Q = stop.")
    status = 'aborted'
    t_prev = t_loop = time.perf_counter()
    trk.reset_clock()
    last_print = 0.0
    trail = deque(maxlen=600)

    while True:
        try:
            frame, t, res, trk_ms = grab(cam)
            loop_ms = (time.perf_counter() - t_loop) * 1000.0
            t_loop = time.perf_counter()
            now = time.perf_counter()
            dt = max(now - t_prev, 1e-3)
            t_prev = now
            hud = []

            if res is None:
                lost_for = trk.time_lost()
                ctl.hold()
                row = base_row(None, 'action', upp, trk_ms, loop_ms, 'lost')
                row.update(duty_columns(duties_from_vector([0, 0], 0)))
                rec.log(frame, t=t, **row)
                if lost_for > C.LOST_TIMEOUT:
                    currents(ard, [0, 0], 0)
                if lost_for > p['abort_lost_s']:
                    print('Robot lost - aborting action')
                    rec.event('robot lost - abort')
                    break
                hud = ['ROBOT NOT FOUND - motors off, reference paused']
            else:
<<<<<<< HEAD
                rel = res['center'] - pos0
                s_meas = float(np.dot(rel, u_img)) * upp          # um along the pull direction
                d_meas = float(np.dot(rel, n_img)) * upp          # um off the line (+ = on the n_img side)
                out = ctl.step(s_meas, d_meas, dt, u_max)

                # along-line drive + lateral correction, then cap the largest coil duty at max_pwm
                vec = out['u_along'] * u_coil + out['u_lat'] * n_coil
                peak = float(np.max(np.abs(vec)))
                if peak > p['max_pwm']:
                    vec *= p['max_pwm'] / peak
                magnitude = float(np.linalg.norm(vec))
                direction = vec / magnitude if magnitude > 1e-6 else np.zeros(2)
                currents(ard, direction, magnitude)
=======
                d = res['center'] - pos0
                s_meas = float(np.dot(d, u_img)) * upp
                d_meas = float(np.dot(d, n_img)) * upp            # signed distance from the pull line
                out = ctl.step(s_meas, d_meas, dt, u_max)
                vec = out['u_along'] * u_coil + out['u_lat'] * n_coil
                send_vec(ard, vec, p['max_pwm'])
                mag = float(np.linalg.norm(vec))
                direction = vec / mag if mag > 1e-6 else np.zeros(2)
>>>>>>> temp-work

                v_along = float(np.dot(res['vel_um_s'], u_img))
                row = base_row(res, 'action', upp, trk_ms, loop_ms, out['phase'])
                row.update(target_speed_um_s=out['v_ref'], speed_along_um_s=v_along, filtered_speed_um_s=v_along,
<<<<<<< HEAD
                           error_v=out['v_ref'] - v_along, P=out['P'], I=out['I'], M=out['P'] + out['I'],
                           pwm=magnitude, dir_x=direction[0], dir_y=direction[1],
                           s_ref_um=out['s_ref'], s_meas_um=s_meas, e_pos_um=out['e'],
                           lat_um=out['lat_um'], u_along=out['u_along'], u_lat=out['u_lat'])
                row.update(duty_columns(duties_from_vector(direction, magnitude)))
                rec.log(frame, t=t, **row)                                          # RAW frame
=======
                           error_v=out['v_ref'] - v_along, P=out['P'], I=out['I'], M=out['P'] + out['I'], pwm=mag,
                           dir_x=direction[0], dir_y=direction[1], s_ref_um=out['s_ref'], s_meas_um=s_meas,
                           e_pos_um=out['e'], lat_um=out['lat_um'], P_lat=out['P_lat'], I_lat=out['I_lat'])
                row.update(duty_columns(duties_from_vector(direction, mag)))
                rec.log(frame, t=t, **row)
>>>>>>> temp-work
                trail.append(res['center'].copy())
                # print / hud: use mag instead of out['pwm'] and add f"lat {out['lat_um']:+.1f} um" to a HUD line
                if out['done']:
                    rec.event('action done')
                    status = 'done'
                    break

            img = None
            if C.VISUALIZE:
                img = frame.copy()
                if res is not None:
                    cv2.polylines(img, [res['contour']], True, (0, 255, 0), 1)
                    if len(trail) > 1:
                        cv2.polylines(img, [np.round(np.array(trail)).astype(np.int32).reshape(-1, 1, 2)], False,
                                      (180, 0, 180), 1, cv2.LINE_AA)
                    ref_pt = pos0 + u_img * out['s_ref'] / upp
                    cv2.line(img, tuple(int(v) for v in pos0), tuple(int(v) for v in pos0 + u_img * p['distance_um'] / upp),
                             (255, 150, 0), 1, cv2.LINE_AA)
                    cv2.circle(img, tuple(int(v) for v in ref_pt), 5, (255, 255, 0), 2)     # where the robot SHOULD be
                for i, s in enumerate(hud):
                    cv2.putText(img, s, (10, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            k = LIVE.show(win, img, ms=trk_ms, frame=frame)
            log_params(rec)
            if k == ord('q'):                            # still the ONLY stop key; T/Tab just toggle the sidebar
                rec.event('stopped by user')
                break
        except Exception:
            traceback.print_exc()
            rec.event('exception')
            break

    motors_off(ard)
    summary = rec.close()
    print(f"[recording] {run_dir}: {summary['n_frames']} frames, dropped {summary['dropped_frames']}, "
          f"{summary['measured_fps']} fps")
    return status


# ----------------------------------------------------------------- menu + session
MENU_LINES = ["MENU [M] manual [P] approach [A] action [G] goals [R] robot/mag/mask [T] tune last run [F] reload [Q] quit"
              "   (Tab = live tuner sidebar)"]
def menu(cam, win, goals, scale, profile, note='', holder=None, ard=None):
    t_prev = time.perf_counter()
    while True:
        frame, t, res, ms = grab(cam)
        now = time.perf_counter()
        dt = max(now - t_prev, 1e-3)
        t_prev = now

        if holder is not None and (res is not None or not holder.needs_robot):
            send_vec(ard, holder.step(res['center'] if res is not None else None, dt), holder.cap)

        trk = get_tracker()
        pos = res['center'] if res is not None else trk.pos
        hud = MENU_LINES + [f"{scale.key}x = {scale.um_per_px:.3f} um/px | fluid {profile['fluid']} | "
                            f"{'robot OK' if res is not None else 'ROBOT NOT FOUND'}", note]
        img = draw_scene(frame, pos, trk.R, goals if goals is not None and len(goals) else None,
                         dict(hud=hud, lost=res is None), trk.last_contour)
        k = LIVE.show(win, img, ms=ms, frame=frame, consume_t=False)    # here T = tune last run, Tab = sidebar
        if k != 255 and chr(k).lower() in 'pagrfqmt':
            return chr(k).lower()

def reconfigure(cam, scale, tcfg, profile, ard=None, hold=False):
    """Magnification / robot / mask. Returns the tracker (or None if the user quit the set-up).
    hold=True: keep re-sending the held duty every frame while the user works (duty never drops to 0)."""
    tick = (lambda: currents(ard, HOLD['direction'], HOLD['magnitude'])) if hold else None
    tracker = setup_tracker(cam, WIN, scale, tcfg, get_tracker(), tick=tick, live=LIVE)
    if tracker is not None:
        set_tracker(tracker)
        profiles.apply_scale(profile, scale.um_per_px)
        display.set_scale(scale.um_per_px)
    return tracker

def after_manual(cam, scale, tcfg, profile, ard, exp, goals):
    """Manual -> setup screen (reselect robot / mask / tune) with the manual duty held.
    Returns (ok, goals). ok=False means the user quit the setup."""
    upp_before = scale.um_per_px
    if reconfigure(cam, scale, tcfg, profile, ard, hold=True) is None:
        return False, goals
    exp.update_meta(robot_geometry=robot_geometry(get_tracker()), magnification=scale.key,
                    um_per_px=scale.um_per_px)
    if abs(scale.um_per_px - upp_before) > 1e-9:         # zoom changed: old goals are meaningless
        goals = ask_goals(cam)
    return True, goals

def ask_goals(cam):
    frame, t, res, _ = wait_for_robot(cam)
    trk = get_tracker()
    pos = res['center'] if res is not None else trk.pos
    return select_goals(WIN, frame if frame is not None else cam.snapshot(), pos, trk.R, trk.last_contour)


def main():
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
    cv2.namedWindow(WIN)
    LIVE.install(WIN)

    tcfg = Cfg()
    tcfg.max_speed_um_s = profile['tracker_max_speed_um_s']
    tracker = None
    try:
        profiles.apply_scale(profile, scale.um_per_px)
        display.set_scale(scale.um_per_px)

        exp = Experiment(exp_name, answers=dict(fluid=fluid), geometry={},
                         settings=dict(profile=profile, tracker=asdict(tcfg), magnification=scale.key,
                                       um_per_px=scale.um_per_px),
                         root=getattr(C, 'EXPERIMENT_DIR', 'experiments'))

        holder = None
        while True:                                      # start screen: select robot OR go manual
            c = startup_choice(cam, ard, holder)
            if c == 'q':
                return
            if c == 'm':
                start_vec = holder.vec if holder is not None else None
                holder = manual_panel(cam, ard, exp, start_vec)
                continue
            break                                         # 's'

        tick = None
        if holder is not None:                            # duty keeps being re-sent during tracker set-up
            sync_hold(holder)
            tick = lambda: currents(ard, HOLD['direction'], HOLD['magnitude'])
        tracker = setup_tracker(cam, WIN, scale, tcfg, tick=tick, live=LIVE)
        if tracker is None:
            return
        set_tracker(tracker)
        print(profiles.summary(profile, scale.um_per_px))
        exp.update_meta(robot_geometry=robot_geometry(tracker), tracker=asdict(tcfg),
                        tracker_params=asdict(tracker.p))

        goals = ask_goals(cam)
        note = ''
        choice = 'p' if len(goals) else None
        resume = False

        while True:
            if choice is None:
                choice = menu(cam, WIN, goals, scale, profile, note, holder, ard)
            note = ''
            if holder is not None and choice != 'a':
                keep = isinstance(holder, ConstantHolder) and choice in ('p', 'm', 'g', 'f', 'r')
                if not keep:
                    motors_off(ard); HOLD['magnitude'] = 0.0; holder = None
            if choice == 'q':
                break
            elif choice == 'f':
                profile = profiles.load_profile(fluid)
                tcfg.max_speed_um_s = profile['tracker_max_speed_um_s']
                profiles.apply_scale(profile, scale.um_per_px)
                exp.update_meta(profile=profile)
                print('Reloaded profile.\n' + profiles.summary(profile, scale.um_per_px))
                note = 'profile reloaded'
            elif choice == 'g':
                goals = ask_goals(cam)
            elif choice == 'r':
                if isinstance(holder, ConstantHolder): sync_hold(holder)
                if reconfigure(cam, scale, tcfg, profile, ard, hold=isinstance(holder, ConstantHolder)) is None: break
                exp.update_meta(robot_geometry=robot_geometry(get_tracker()), magnification=scale.key,
                                um_per_px=scale.um_per_px)
                goals = ask_goals(cam)                        # old goals are meaningless after a zoom / move
            elif choice == 'p':
                if goals is None or len(goals) == 0:
                    goals = ask_goals(cam)
                    if len(goals) == 0:
                        choice = None
                        continue

                if isinstance(holder, ConstantHolder):       # coming from a manual hold
                    sync_hold(holder)
                    resume = True
                old_holder = holder
                holder = None
                log, path_pts, status = run_approach(cam, ard, exp, profile, scale, goals, WIN, resume=resume)
                resume = False

                if len(log.get('t', [])):
                    save_log(log, dict(profile=profile, um_per_px=scale.um_per_px, magnification=scale.key,
                                       raw_goals=goals, path_pts=path_pts, status=status,
                                       timestamp=datetime.now().strftime('%d-%b-%Y %H:%M:%S')), exp_name)

                if status == 'no_robot':                     # still holding, go drive it into view
                    holder = old_holder
                    note = 'robot not found - still holding, press [M] to drive'
                    choice = 'm'
                    continue

                if status == 'manual':                       # M pressed during approach
                    holder = manual_panel(cam, ard, exp, HOLD['direction'] * HOLD['magnitude'])
                    if holder is not None:                   # ENTER/P -> setup screen, NOT automatic
                        ok, goals = after_manual(cam, scale, tcfg, profile, ard, exp, goals)
                        if not ok:
                            break
                        note = 'holding manual duty - [P] continue automatic'
                    else:
                        note = 'manual stopped'
                    choice = None                            # back to the menu
                    continue

                if status == 'reconfigure':
                    if reconfigure(cam, scale, tcfg, profile, ard, hold=True) is None:
                        break
                    exp.update_meta(robot_geometry=robot_geometry(get_tracker()), magnification=scale.key,
                                    um_per_px=scale.um_per_px)
                    goals = ask_goals(cam)
                    if len(goals):
                        choice, resume = 'p', True
                    else:
                        motors_off(ard)
                        HOLD['magnitude'] = 0.0
                        HOLD['lat'] = np.zeros(2)
                        choice = None
                    continue

                if status == 'reached':
                    holder = PositionHolder(HOLD['pos'], HOLD['direction'] * HOLD['magnitude'],
                                            scale.um_per_px, profile['action'])
                note = f'approach {status}'

            elif choice == 'a':
                status = run_action(cam, ard, exp, profile, scale, WIN, holder)
                if status != 'cancelled':
                    holder = None                          # run_action already switched the motors off
                note = f'action {status}'
            elif choice == 't':
                note = tune_last_run()
            elif choice == 'm':
                start_vec = holder.vec if isinstance(holder, ConstantHolder) else None
                holder = manual_panel(cam, ard, exp, start_vec)
                if holder is not None:
                    note = 'holding manual duty - [P] continue automatic'
                else:
                    note = 'manual stopped'
            choice = None
    finally:
        print('Shutting down safely...')
        motors_off(ard)
        try:
            cam.release()
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == '__main__':
    main()