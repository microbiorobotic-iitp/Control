#!/usr/bin/env python3
"""
annotate_video.py (v2, for simple_tracker.SimpleTracker)
Track the micro-robot in a recorded video, BURN the analysis into a new video, and compute
control-performance numbers (speed + direction) that can be quoted in a paper.

Burned into every frame:
  * outer boundary of the robot (green) and its centre
  * MEASURED velocity vector (cyan arrow)   <- from the tracked positions
  * DESIRED  velocity vector (orange arrow) <- from your input (um/s)
  * text: time, measured/desired speed + direction, errors, scale bar
  * bottom panel: speed-vs-time and direction-vs-time, measured vs desired, moving cursor

Outputs:  <out>.mp4   <out>.csv (per frame)   <out>_metrics.json   <out>_metrics.txt (paper-ready)

CONVENTIONS
  * velocity vectors (vx, vy) are IMAGE axes: +x = right, +y = DOWN, um/s
  * angles are SCREEN angles in degrees: 0 = right, 90 = up, 180 = left, -90 = down
  * angle error = measured - desired, wrapped to [-180, 180]  (positive = counter-clockwise on screen)
  * speed error = measured speed - desired speed (signed)

EXAMPLES
  python annotate_video.py --video test.avi --mag 2 --init 615 577 50 50 --target-speed 150 --target-angle 45
  python annotate_video.py --video test.avi --init 615 577 50 50 --target-vel 100 50
  python annotate_video.py --video test.avi --init 615 577 50 50 --target-csv desired.csv
  python annotate_video.py --video test.avi --mag 2 --target-speed 150 --target-angle 45 --skip-s 1.0
"""
import argparse
import glob
import csv
import json
import os
import sys

import cv2
import numpy as np

from camera import VideoSource
from tracker_config import Cfg, Scale
from simple_tracker import SimpleTracker, Params

MEAS = (255, 255, 0)     # BGR cyan   - measured
GOAL = (0, 140, 255)     # BGR orange - desired
GREEN = (0, 255, 0)
RED = (0, 0, 255)


# ====================================================================== pass 1: tracking
def pick_roi(frame):
    h, w = frame.shape[:2]
    pv = min(1.0, 1280.0 / w)
    v = frame.copy() if pv == 1 else cv2.resize(frame, None, fx=pv, fy=pv)
    cv2.putText(v, "Draw a box around the robot, press ENTER", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2)
    r = cv2.selectROI("pick robot", v, showCrosshair=False)
    cv2.destroyWindow("pick robot")
    if r[2] <= 0 or r[3] <= 0:
        sys.exit("no box selected")
    return [x / pv for x in r]


def track_video(a, cfg, scale, params):
    src = VideoSource(a.video)
    first = src.read()
    if first is None:
        sys.exit("no frames in video")
    frame, t, _ = first
    scale.check_resolution(*src.size)

    tr = SimpleTracker(scale.um_per_px, cfg, params=params)
    if a.mask and os.path.exists(a.mask):
        tr.set_user_mask(cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE))
    rect = a.init if a.init else pick_roi(frame)
    ok, msg = tr.learn(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), rect, t)
    print("[learn]", msg)
    if not ok:
        sys.exit("learning failed")

    T, C, K, CON = [t], [tr.pos.copy()], ["init"], [tr.contour0]
    while True:
        if a.max_frames and len(T) >= a.max_frames:
            break
        item = src.read()
        if item is None:
            break
        frame, t, idx = item
        res = tr.step(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), t)
        T.append(t)
        if res is None:
            C.append(np.array([np.nan, np.nan]))
            K.append("lost")
            CON.append(None)
        else:
            C.append(res["center"].copy())
            K.append(res["kind"])
            CON.append(res["contour"])
        if idx % 200 == 0:
            print(f"  tracked frame {idx}")
    fps, size = src.fps, src.size
    src.release()
    return fps, size, np.array(T), np.array(C, float), K, CON


# ====================================================================== analysis
def velocity_from_positions(T, C, upp, smooth_s):
    """Local straight-line fit of x(t), y(t) in a centred window of ~smooth_s seconds -> um/s (image axes)."""
    n = len(T)
    fps = (n - 1) / (T[-1] - T[0]) if n > 1 and T[-1] > T[0] else 30.0
    h = max(1, int(round(smooth_s * fps / 2)))
    ok = np.isfinite(C[:, 0])
    V = np.full((n, 2), np.nan)
    for i in range(n):
        if not ok[i]:
            continue
        lo, hi = max(0, i - h), min(n, i + h + 1)
        m = ok[lo:hi]
        if m.sum() < 3:
            continue
        tt = T[lo:hi][m] - T[i]
        if np.ptp(tt) <= 0:
            continue
        V[i, 0] = np.polyfit(tt, C[lo:hi][m, 0], 1)[0]
        V[i, 1] = np.polyfit(tt, C[lo:hi][m, 1], 1)[0]
    return V * upp


def screen_angle(V, speed, min_speed):
    ang = np.degrees(np.arctan2(-V[:, 1], V[:, 0]))          # y is down in the image -> flip for screen angle
    ang[~(speed >= min_speed)] = np.nan                      # direction is meaningless when (almost) standing still
    return ang


def make_target(a, T):
    """-> (N,2) desired velocity in um/s, image axes, or None."""
    if a.target_csv:
        d = np.genfromtxt(a.target_csv, delimiter=",", names=True)
        names = d.dtype.names
        tt = d["t_s"]
        if "vx_um_s" in names and "vy_um_s" in names:
            vx, vy = d["vx_um_s"], d["vy_um_s"]
        elif "speed_um_s" in names and "angle_deg" in names:
            th = np.radians(d["angle_deg"])
            vx, vy = d["speed_um_s"] * np.cos(th), -d["speed_um_s"] * np.sin(th)
        else:
            sys.exit("target csv needs columns t_s + (vx_um_s, vy_um_s) or (speed_um_s, angle_deg)")
        return np.stack([np.interp(T - T[0], tt, vx), np.interp(T - T[0], tt, vy)], 1)
    if a.target_vel:
        return np.tile(np.array(a.target_vel, float), (len(T), 1))
    if a.target_speed is not None:
        th = np.radians(a.target_angle)
        return np.tile([a.target_speed * np.cos(th), -a.target_speed * np.sin(th)], (len(T), 1))
    return None


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0

def pick_video():
    """File dialog, used when --video is not given."""
    import tkinter as tk
    from tkinter import filedialog
    r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True)
    p = filedialog.askopenfilename(title="Select video",
                                   filetypes=[("Video", "*.avi *.mp4 *.mov *.mkv"), ("All files", "*.*")])
    r.destroy()
    if not p:
        sys.exit("no video selected")
    return p


def load_goals(a):
    """Goals (pixels, first-frame image coords). Order: --goals, then any *.json in the video's folder with 'goals_px'."""
    if a.goals:
        return np.array([[float(v) for v in s.split(",")] for s in a.goals], float), "command line"
    for fn in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.video)), "*.json"))):
        try:
            with open(fn) as f:
                d = json.load(f)
        except Exception:
            continue
        if isinstance(d, dict) and "goals_px" in d:
            return np.array(d["goals_px"], float).reshape(-1, 2), fn
    return None, None


def dist_to_polyline(P, path):
    """P (N,2) px, path (M,2) px -> unsigned dist, signed dist (+ = right of travel direction on screen), nearest point."""
    N = len(P)
    best = np.full(N, np.inf); sgn = np.zeros(N); near = np.full((N, 2), np.nan)
    for k in range(len(path) - 1):
        A, B = path[k], path[k + 1]
        AB = B - A; L2 = float(AB @ AB)
        if L2 < 1e-9:
            continue
        t = np.clip(((P - A) @ AB) / L2, 0, 1)
        Q = A + t[:, None] * AB
        d = np.hypot(*(P - Q).T)
        cross = AB[0] * (P[:, 1] - A[1]) - AB[1] * (P[:, 0] - A[0])
        m = d < best
        best[m], near[m], sgn[m] = d[m], Q[m], np.sign(cross[m])
    best[~np.isfinite(P[:, 0])] = np.nan
    return best, sgn * best, near


def path_metrics(T, C, upp, PATH, dev_um, a):
    """Deviation statistics in um. Window: after --skip-s, and (if --reach-um > 0) up to the first frame
    within --reach-um of the last goal. Returns (dict, window_mask)."""
    tt = T - T[0]
    ok = np.isfinite(dev_um) & (tt >= a.skip_s)
    end_i, t_reach = len(T) - 1, None
    dg = np.hypot(*(C - PATH[-1]).T) * upp
    if a.reach_um > 0:
        hit = np.nonzero(np.isfinite(dg) & (dg <= a.reach_um))[0]
        if hit.size:
            end_i, t_reach = int(hit[0]), float(tt[hit[0]])
    ok &= np.arange(len(T)) <= end_i
    PM = {"path_n_goals": int(len(PATH) - 1), "path_length_planned_um": float(np.sum(np.hypot(*np.diff(PATH, axis=0).T)) * upp),
          "path_n_frames": int(ok.sum()), "path_goal_reached_s": t_reach}
    if ok.any():
        d = dev_um[ok]
        last = np.nonzero(ok)[0][-1]
        PM.update(path_dev_mean_um=float(d.mean()), path_dev_std_um=float(d.std()),
                  path_dev_rms_um=float(np.sqrt((d ** 2).mean())), path_dev_median_um=float(np.median(d)),
                  path_dev_p95_um=float(np.percentile(d, 95)), path_dev_max_um=float(d.max()),
                  path_final_dist_to_goal_um=float(dg[last]))
    return PM, ok

# ====================================================================== control metrics (for the paper)
def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def circ_stats(err_deg):
    """Circular mean error and circular std (deg) of angle errors."""
    r = np.radians(err_deg)
    S, Cc = np.mean(np.sin(r)), np.mean(np.cos(r))
    R = float(np.hypot(S, Cc))
    return float(np.degrees(np.arctan2(S, Cc))), float(np.degrees(np.sqrt(-2.0 * np.log(max(R, 1e-12)))))


def compute_metrics(T, C, upp, V, speed, ang, G, g_speed, g_ang, e_spd, e_vec, e_ang, a, fps):
    """All numbers are computed on the 'analysis window': frames with a valid velocity estimate,
    after --skip-s seconds and --trim-end-s seconds, excluding half a smoothing window at both ends."""
    tt = T - T[0]
    h = a.smooth_s / 2.0
    win = (np.isfinite(V[:, 0]) & (tt >= a.skip_s + h) & (tt <= tt[-1] - a.trim_end_s - h))
    M = {"n_frames_total": int(len(T)), "n_frames_analysed": int(win.sum()),
         "analysis_window_s": [float(tt[win][0]), float(tt[win][-1])] if win.any() else None,
         "tracking_loss_pct": float(100.0 * np.mean(~np.isfinite(C[:, 0]))),
         "smooth_window_s": a.smooth_s, "min_dir_speed_um_s": a.min_dir_speed, "fps": float(fps)}
    if not win.any():
        return M

    M["measured_speed_mean_um_s"] = _f(np.mean(speed[win]))
    M["measured_speed_std_um_s"] = _f(np.std(speed[win]))
    if G is None:
        return M

    gm = G[win].mean(0)
    gs = float(np.mean(g_speed[win]))
    M["desired_speed_mean_um_s"] = gs

    # ---- speed
    e = e_spd[win]
    M["speed_error_bias_um_s"] = _f(np.mean(e))
    M["speed_error_std_um_s"] = _f(np.std(e))
    M["speed_error_mae_um_s"] = _f(np.mean(np.abs(e)))
    M["speed_error_rmse_um_s"] = _f(np.sqrt(np.mean(e ** 2)))
    M["speed_error_p95_abs_um_s"] = _f(np.percentile(np.abs(e), 95))
    if gs > 0:
        M["speed_error_bias_pct"] = _f(100 * np.mean(e) / gs)
        M["speed_error_rmse_pct"] = _f(100 * np.sqrt(np.mean(e ** 2)) / gs)
        rel = np.abs(e) / np.maximum(g_speed[win], 1e-9)
        M["speed_within_10pct_time_pct"] = _f(100 * np.mean(rel <= 0.10))
        M["speed_within_20pct_time_pct"] = _f(100 * np.mean(rel <= 0.20))
    # ---- velocity vector
    ev = e_vec[win]
    M["velocity_vector_error_mean_um_s"] = _f(np.mean(ev))
    M["velocity_vector_error_rmse_um_s"] = _f(np.sqrt(np.mean(ev ** 2)))

    # ---- direction (only frames where robot moves faster than --min-dir-speed and a goal direction exists)
    ea = e_ang[win]
    ea = ea[np.isfinite(ea)]
    M["direction_n_frames"] = int(ea.size)
    if ea.size:
        cm, cs = circ_stats(ea)
        M["direction_error_circ_mean_deg"] = cm          # systematic heading offset
        M["direction_error_circ_std_deg"] = cs           # heading scatter
        M["direction_error_mae_deg"] = _f(np.mean(np.abs(ea)))
        M["direction_error_rmse_deg"] = _f(np.sqrt(np.mean(ea ** 2)))
        M["direction_error_median_abs_deg"] = _f(np.median(np.abs(ea)))
        M["direction_error_p95_abs_deg"] = _f(np.percentile(np.abs(ea), 95))
        M["direction_within_10deg_time_pct"] = _f(100 * np.mean(np.abs(ea) <= 10))
        M["direction_within_20deg_time_pct"] = _f(100 * np.mean(np.abs(ea) <= 20))

    # ---- constant target: noise-free "net" numbers from ONE straight-line fit over the whole window
    const = np.all(np.hypot(*(G[win] - gm).T) <= 0.01 * max(np.hypot(*gm), 1e-9) + 1e-9)
    M["target_is_constant"] = bool(const)
    if const:
        ok = win & np.isfinite(C[:, 0])
        if ok.sum() >= 3:
            vx = np.polyfit(tt[ok], C[ok, 0], 1)[0] * upp
            vy = np.polyfit(tt[ok], C[ok, 1], 1)[0] * upp
            ns = float(np.hypot(vx, vy))
            na = float(np.degrees(np.arctan2(-vy, vx)))
            gang = float(np.degrees(np.arctan2(-gm[1], gm[0])))
            M["net_speed_um_s"] = ns
            M["net_speed_error_um_s"] = ns - gs
            M["net_speed_error_pct"] = _f(100 * (ns - gs) / gs) if gs > 0 else None
            M["net_heading_deg"] = na
            M["desired_heading_deg"] = gang
            M["net_heading_error_deg"] = float(wrap180(na - gang))
        # settling time of speed: after this time measured speed stays within +-10 % of desired
        fin = np.isfinite(speed)
        if gs > 0 and fin.any():
            inside = np.abs(speed - g_speed) <= 0.10 * g_speed
            bad = np.nonzero(fin & ~inside)[0]
            if bad.size == 0:
                M["speed_settling_time_10pct_s"] = float(tt[np.nonzero(fin)[0][0]])
            elif bad[-1] + 1 < len(tt):
                M["speed_settling_time_10pct_s"] = float(tt[bad[-1] + 1])
            else:
                M["speed_settling_time_10pct_s"] = None   # never settled
    return M


def write_metrics(M, path_json, path_txt, label):
    with open(path_json, "w") as f:
        json.dump(M, f, indent=1)
    g = lambda k, fmt="{:.1f}": (fmt.format(M[k]) if M.get(k) is not None else "--")
    lines = []
    lines.append(f"Control performance, {label}")
    lines.append(f"analysis window {g('analysis_window_s', '{}')} s, {M['n_frames_analysed']} frames, "
                 f"tracking loss {M['tracking_loss_pct']:.1f} %, velocity from {M['smooth_window_s']} s linear fit")
    if "speed_error_rmse_um_s" in M:
        lines += [
            "",
            "SPEED   desired {} um/s | measured {} +- {} um/s".format(
                g("desired_speed_mean_um_s"), g("measured_speed_mean_um_s"), g("measured_speed_std_um_s")),
            "  bias {} um/s ({} %) | std {} um/s | MAE {} | RMSE {} um/s ({} %) | 95th pct |err| {} um/s".format(
                g("speed_error_bias_um_s"), g("speed_error_bias_pct"), g("speed_error_std_um_s"),
                g("speed_error_mae_um_s"), g("speed_error_rmse_um_s"), g("speed_error_rmse_pct"),
                g("speed_error_p95_abs_um_s")),
            "  time within +-10 % of desired: {} %, within +-20 %: {} %".format(
                g("speed_within_10pct_time_pct"), g("speed_within_20pct_time_pct")),
            "DIRECTION  (frames with speed >= {} um/s: {})".format(M["min_dir_speed_um_s"], M.get("direction_n_frames")),
            "  circular mean error {} deg | circular std {} deg | MAE {} deg | RMSE {} deg | 95th pct |err| {} deg".format(
                g("direction_error_circ_mean_deg"), g("direction_error_circ_std_deg"), g("direction_error_mae_deg"),
                g("direction_error_rmse_deg"), g("direction_error_p95_abs_deg")),
            "  time within +-10 deg: {} %, within +-20 deg: {} %".format(
                g("direction_within_10deg_time_pct"), g("direction_within_20deg_time_pct")),
            "VELOCITY VECTOR error: mean {} um/s, RMSE {} um/s".format(
                g("velocity_vector_error_mean_um_s"), g("velocity_vector_error_rmse_um_s")),
        ]
        if M.get("target_is_constant") and "net_speed_um_s" in M:
            lines += [
                "NET (one straight-line fit over the whole window, constant target):",
                "  speed {} um/s (error {} um/s = {} %) | heading {} deg vs desired {} deg (error {} deg) | "
                "10 % settling time {} s".format(
                    g("net_speed_um_s"), g("net_speed_error_um_s"), g("net_speed_error_pct"), g("net_heading_deg"),
                    g("desired_heading_deg"), g("net_heading_error_deg"), g("speed_settling_time_10pct_s", "{:.2f}")),
            ]
        # paper-ready snippets
        lines += ["", "% ---- LaTeX table row (speed RMSE [um/s], speed bias [um/s], dir. MAE [deg], dir. circ. std [deg])",
                  "{} & {} & {} & {} & {} \\\\".format(label, g("speed_error_rmse_um_s"), g("speed_error_bias_um_s"),
                                                     g("direction_error_mae_deg"), g("direction_error_circ_std_deg")),
                  "% ---- sentence",
                  "The robot followed the commanded speed of {} um/s with a mean error of {} um/s ({} %) and an RMSE of "
                  "{} um/s; the heading error was {} deg (mean absolute) with a standard deviation of {} deg.".format(
                      g("desired_speed_mean_um_s", "{:.0f}"), g("speed_error_bias_um_s"), g("speed_error_bias_pct"),
                      g("speed_error_rmse_um_s"), g("direction_error_mae_deg"), g("direction_error_circ_std_deg"))]
    if "path_dev_mean_um" in M:
        lines += ["", "PATH FOLLOWING (distance of robot centre from the planned polyline start -> goals)",
                  "  mean {} um | std {} | RMS {} | median {} | 95th pct {} | max {} um  ({} frames)".format(
                      g("path_dev_mean_um"), g("path_dev_std_um"), g("path_dev_rms_um"), g("path_dev_median_um"),
                      g("path_dev_p95_um"), g("path_dev_max_um"), M["path_n_frames"]),
                  "  final distance to last goal {} um | goal reached at {} s | planned length {} um".format(
                      g("path_final_dist_to_goal_um"), g("path_goal_reached_s", "{:.2f}"), g("path_length_planned_um", "{:.0f}")),
                  "% ---- sentence",
                  "The robot deviated from the planned path by {} um on average (SD {} um, maximum {} um).".format(
                      g("path_dev_mean_um"), g("path_dev_std_um"), g("path_dev_max_um"))]
    txt = "\n".join(lines)
    with open(path_txt, "w") as f:
        f.write(txt + "\n")
    print("\n" + txt + "\n")


# ====================================================================== drawing helpers
def put(img, text, org, col, fs=0.55, th=1):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 4), (x + w + 4, y + b + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)


class Plot:
    """One small time-series plot burned into the bottom panel."""

    def __init__(self, rect, Tend, ymin, ymax, title, fs):
        self.x0, self.y0, self.w, self.h = rect
        self.Tend, self.ymin, self.ymax, self.title, self.fs = max(Tend, 1e-6), ymin, ymax, title, fs

    def px(self, t, y):
        x = self.x0 + t / self.Tend * self.w
        yy = self.y0 + self.h - (y - self.ymin) / (self.ymax - self.ymin) * self.h
        return int(round(x)), int(round(np.clip(yy, self.y0, self.y0 + self.h)))

    def base(self, img, series, break_jump=None):
        x0, y0, w, h, fs = self.x0, self.y0, self.w, self.h, self.fs
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (45, 45, 45), -1)
        for k in range(5):                                           # horizontal grid + y labels
            v = self.ymin + (self.ymax - self.ymin) * k / 4
            _, yy = self.px(0, v)
            cv2.line(img, (x0, yy), (x0 + w, yy), (80, 80, 80), 1)
            cv2.putText(img, f"{v:.0f}", (x0 - 44, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * fs, (200, 200, 200), 1,
                        cv2.LINE_AA)
        for k in range(5):                                           # x labels
            tt = self.Tend * k / 4
            xx, _ = self.px(tt, self.ymin)
            cv2.putText(img, f"{tt:.1f}", (xx - 10, y0 + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * fs,
                        (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, self.title, (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * fs, (255, 255, 255), 1,
                    cv2.LINE_AA)
        for (t, y, col) in series:
            seg, prev = [], None
            for ti, yi in zip(t, y):
                if not np.isfinite(yi) or (break_jump and prev is not None and abs(yi - prev) > break_jump):
                    if len(seg) > 1:
                        cv2.polylines(img, [np.array(seg, np.int32)], False, col, 1, cv2.LINE_AA)
                    seg = []
                if np.isfinite(yi):
                    seg.append(self.px(ti, yi))
                    prev = yi
                else:
                    prev = None
            if len(seg) > 1:
                cv2.polylines(img, [np.array(seg, np.int32)], False, col, 1, cv2.LINE_AA)

    def cursor(self, img, t, vals):
        x, _ = self.px(t, self.ymin)
        cv2.line(img, (x, self.y0), (x, self.y0 + self.h), (255, 255, 255), 1)
        for y, col in vals:
            if y is not None and np.isfinite(y):
                cv2.circle(img, self.px(t, y), 4, col, -1, cv2.LINE_AA)


def arrow(img, c, v_px, arrow_s, col, th=2):
    p0 = (int(round(c[0])), int(round(c[1])))
    p1 = (int(round(c[0] + v_px[0] * arrow_s)), int(round(c[1] + v_px[1] * arrow_s)))
    if p0 != p1:
        cv2.arrowedLine(img, p0, p1, col, th, cv2.LINE_AA, tipLength=0.25)


def scale_bar(img, upp, um=200.0, fs=1.0):
    """White bar of length `um` micrometres at the bottom-left of the video frame."""
    h = img.shape[0]
    L = int(round(um / upp))
    label = f"{um:.0f} um"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs, 1)
    x1, y = 16, h - 18
    x2 = x1 + L
    cv2.rectangle(img, (x1 - 8, y - th - 18), (max(x2, x1 + tw) + 8, y + 10), (0, 0, 0), -1)
    cv2.line(img, (x1, y), (x2, y), (255, 255, 255), 3)
    cv2.line(img, (x1, y - 5), (x1, y + 5), (255, 255, 255), 2)
    cv2.line(img, (x2, y - 5), (x2, y + 5), (255, 255, 255), 2)
    cv2.putText(img, label, (x1, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs, (255, 255, 255), 1, cv2.LINE_AA)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="burn robot boundary + measured/desired velocity into a new video "
                                             "and compute control-error metrics")
    ap.add_argument("--video", help="video file (omit to open a file dialog)")
    ap.add_argument("--goals", nargs="+", metavar="X,Y", help="goal points in pixels, e.g. --goals 800,400 900,600 "
                    "(default: read goals_px from the json in the video's folder)")
    ap.add_argument("--reach-um", type=float, default=0.0,
                    help="stop the path statistics when the robot is this close to the last goal (0 = use the whole video)")
    ap.add_argument("--out", help="output video (default: <video>_annotated.mp4)")
    ap.add_argument("--csv", help="analysis csv (default: <out>.csv)")
    ap.add_argument("--mag", default=None, help="key from magnification.json, e.g. 2")
    ap.add_argument("--init", nargs=4, type=float, metavar=("X", "Y", "W", "H"),
                    help="robot box on the FIRST frame (omit to pick with the mouse)")
    ap.add_argument("--mask", help="PNG mask (white = excluded)")
    ap.add_argument("--params", help="simple_params.json from the tuner (default: simple_params.json next to the tracker)")
    ap.add_argument("--max-speed", type=float, help="um/s, tracker search window")
    ap.add_argument("--max-frames", type=int, default=0)
    # desired velocity (any ONE of these)
    ap.add_argument("--target-speed", type=float, help="desired speed, um/s (use with --target-angle)")
    ap.add_argument("--target-angle", type=float, default=0.0,
                    help="desired direction, deg: 0=right, 90=up, 180=left, -90=down")
    ap.add_argument("--target-vel", nargs=2, type=float, metavar=("VX", "VY"),
                    help="desired velocity vector, um/s, image axes (+x right, +y DOWN)")
    ap.add_argument("--target-csv", help="time-varying desired velocity: t_s,vx_um_s,vy_um_s or t_s,speed_um_s,angle_deg "
                                         "(t_s measured from the first frame)")
    # metrics window
    ap.add_argument("--skip-s", type=float, default=0.0, help="ignore the first X s in the metrics (transient)")
    ap.add_argument("--trim-end-s", type=float, default=0.0, help="ignore the last X s in the metrics")
    ap.add_argument("--label", default=None, help="name of this experiment in the metrics table (default: video name)")
    # look
    ap.add_argument("--smooth-s", type=float, default=0.25, help="window (s) for the measured-velocity fit")
    ap.add_argument("--arrow-s", type=float, default=0.0, help="arrow length = velocity * this many seconds (0 = auto)")
    ap.add_argument("--min-dir-speed", type=float, default=5.0, help="um/s below which direction is not shown/evaluated")
    ap.add_argument("--panel-h", type=int, default=210, help="height of the plot panel under the video, px (0 = none)")
    ap.add_argument("--fourcc", default="mp4v", help="mp4v for .mp4, MJPG for .avi")
    a = ap.parse_args()

    if not a.video:
        a.video = pick_video()
    folder = os.path.dirname(os.path.abspath(a.video))
    if not a.init and os.path.exists(a.video + ".init.json"):           # written by navigate.start_run
        with open(a.video + ".init.json") as f:
            a.init = json.load(f)["rect"]
    if not a.params and os.path.exists(os.path.join(folder, "simple_params.json")):
        a.params = os.path.join(folder, "simple_params.json")           # the tracker parameters used in that run
    if not a.mask and os.path.exists(os.path.join(folder, "mask.png")):
        a.mask = os.path.join(folder, "mask.png")

    cfg = Cfg()
    if a.max_speed:
        cfg.max_speed_um_s = a.max_speed
    params = Params.load(a.params) if a.params else None      # None -> SimpleTracker loads its default
    scale = Scale(key=a.mag)
    upp = scale.um_per_px
    if not scale.verified:
        print(f"[warn] magnification {scale.key}x um/px={upp} is not marked verified in magnification.json")
    out_path = a.out or os.path.splitext(a.video)[0] + "_annotated.mp4"
    base_path = os.path.splitext(out_path)[0]
    csv_path = a.csv or base_path + ".csv"
    label = a.label or os.path.splitext(os.path.basename(a.video))[0]

    # ---------------- pass 1: track everything
    print(f"[pass 1] tracking {a.video}  ({scale.key}x = {upp:.4f} um/px)")
    fps, (W, H), T, C, K, CON = track_video(a, cfg, scale, params)
    N = len(T)
    n_lost = sum(k == "lost" for k in K)
    print(f"[pass 1] {N} frames, robot lost in {n_lost}")

    # ---------------- analysis
    V = velocity_from_positions(T, C, upp, a.smooth_s)                 # um/s, image axes
    speed = np.hypot(V[:, 0], V[:, 1])
    ang = screen_angle(V, speed, a.min_dir_speed)
    G = make_target(a, T)                                              # desired, or None
    if G is not None:
        g_speed = np.hypot(G[:, 0], G[:, 1])
        g_ang = screen_angle(G, g_speed, 1e-6)
        E = V - G
        e_vec = np.hypot(E[:, 0], E[:, 1])
        e_spd = speed - g_speed                                        # signed
        e_ang = wrap180(ang - g_ang)
    else:
        g_speed = g_ang = e_vec = e_spd = e_ang = None

    M = compute_metrics(T, C, upp, V, speed, ang, G, g_speed, g_ang, e_spd, e_vec, e_ang, a, fps)
    goals, gsrc = load_goals(a)
    PATH = None
    dev_um = dev_s_um = np.full(N, np.nan)
    near = np.full((N, 2), np.nan)
    win_ok = np.zeros(N, bool)
    if goals is not None:
        print(f"[goals] {len(goals)} goals from {gsrc}")
        PATH = np.vstack([C[np.isfinite(C[:, 0])][0], goals])         # start = first tracked position, like the controller
        dev, dev_s, near = dist_to_polyline(C, PATH)
        dev_um, dev_s_um = dev * upp, dev_s * upp
        PM, win_ok = path_metrics(T, C, upp, PATH, dev_um, a)
        M.update(PM)
        cnt = np.cumsum(win_ok)
        mean_sofar = np.cumsum(np.where(win_ok, dev_um, 0.0)) / np.maximum(cnt, 1)
    else:
        print("[goals] none found: no path analysis (give --goals X,Y ...)")
    write_metrics(M, base_path + "_metrics.json", base_path + "_metrics.txt", label)

    ref = np.nanmax(g_speed) if G is not None else (np.nanpercentile(speed, 95) if np.isfinite(speed).any() else 0)
    arrow_s = a.arrow_s or (0.15 * min(W, H) / (ref / upp) if ref and ref > 0 else 1.0)
    print(f"[look] arrow length = velocity * {arrow_s:.3f} s")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "kind", "x_px", "y_px", "x_um", "y_um", "vx_um_s", "vy_um_s", "speed_um_s",
                    "angle_deg", "goal_vx_um_s", "goal_vy_um_s", "goal_speed_um_s", "goal_angle_deg",
                    "speed_err_um_s", "vel_vec_err_um_s", "angle_err_deg","path_dev_um", "path_dev_signed_um"])
        nan = float("nan")
        for i in range(N):
            w.writerow([i, f"{T[i]:.4f}", K[i], C[i, 0], C[i, 1], C[i, 0] * upp, C[i, 1] * upp, V[i, 0], V[i, 1],
                        speed[i], ang[i],
                        *(([G[i, 0], G[i, 1], g_speed[i], g_ang[i], e_spd[i], e_vec[i], e_ang[i]]) if G is not None
                          else [nan] * 7), dev_um[i], dev_s_um[i]])
    print(f"[csv] {csv_path}")

    # ---------------- panel (static curves drawn once)
    PH = max(0, a.panel_h)
    fs = float(np.clip(W / 960.0, 0.7, 1.6))
    panel_base = p_speed = None
    if PH:
        panel_base = np.full((PH, W, 3), 25, np.uint8)
        Tend = T[-1] - T[0]
        t0 = T - T[0]
        ymax = np.nanpercentile(speed, 99) if np.isfinite(speed).any() else 1.0
        if G is not None:
            ymax = max(ymax, np.nanmax(g_speed))
        ymax = max(ymax * 1.15, 1.0)
        L, TOP, BOT = 52, 24, 22
        p_speed = Plot((L, TOP, W - L - 12, PH - TOP - BOT), Tend, 0, ymax,
                       "speed (um/s)  cyan=measured orange=desired", fs)
        p_speed.base(panel_base, [(t0, speed, MEAS)] + ([(t0, g_speed, GOAL)] if G is not None else []))

    # ---------------- pass 2: render
    src = VideoSource(a.video)
    wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*a.fourcc), fps, (W, H + PH))
    if not wr.isOpened():
        sys.exit(f"cannot open writer for {out_path} (try --fourcc MJPG with a .avi name)")
    print(f"[pass 2] writing {out_path}")
    for i in range(N):
        item = src.read()
        if item is None:
            break
        view = item[0].copy()
        if PATH is not None:
            cv2.polylines(view, [np.round(PATH).astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 2, cv2.LINE_AA)  # planned
            for gp in PATH[1:]:
                cv2.circle(view, (int(round(gp[0])), int(round(gp[1]))), 8, (0, 255, 255), 2, cv2.LINE_AA)
            tr = C[:i + 1]; tr = tr[np.isfinite(tr[:, 0])]
            if len(tr) > 1:                                                                                                  # actual trail
                cv2.polylines(view, [np.round(tr).astype(np.int32).reshape(-1, 1, 2)], False, (255, 0, 255), 2, cv2.LINE_AA)
        if CON[i] is not None:
            cv2.polylines(view, [CON[i].astype(np.int32)], True, GREEN, 2, cv2.LINE_AA)
        c = C[i]
        found = np.isfinite(c[0])
        if found:
            cv2.circle(view, (int(round(c[0])), int(round(c[1]))), 3, RED, -1, cv2.LINE_AA)
            if G is not None:
                arrow(view, c, G[i] / upp, arrow_s, GOAL, 2)
            if np.isfinite(V[i, 0]):
                arrow(view, c, V[i] / upp, arrow_s, MEAS, 2)
        if PATH is not None and found and np.isfinite(near[i, 0]):
            cv2.line(view, (int(round(c[0])), int(round(c[1]))), (int(round(near[i, 0])), int(round(near[i, 1]))),
                     (0, 0, 255), 2, cv2.LINE_AA)

        y = int(22 * fs)
        dy = int(22 * fs)
        put(view, f"t = {T[i] - T[0]:6.2f} s   frame {i}   {scale.key}x = {upp:.3f} um/px", (8, y), (0, 255, 255), 0.55 * fs)
        y += dy
        if not found:
            put(view, "ROBOT NOT FOUND", (8, y), RED, 0.55 * fs)
        else:
            ms = f"{speed[i]:.0f} um/s" if np.isfinite(speed[i]) else "--"
            ma_ = f"{ang[i]:+.0f} deg" if np.isfinite(ang[i]) else "--"
            put(view, f"measured: {ms} @ {ma_}", (8, y), MEAS, 0.55 * fs)
            if G is not None:
                y += dy
                put(view, f"desired : {g_speed[i]:.0f} um/s @ {g_ang[i]:+.0f} deg", (8, y), GOAL, 0.55 * fs)
                y += dy
                if np.isfinite(e_spd[i]):
                    ea = f"{e_ang[i]:+.0f} deg" if np.isfinite(e_ang[i]) else "--"
                    put(view, f"error   : speed {e_spd[i]:+.0f} um/s, dir {ea}", (8, y), (255, 255, 255), 0.55 * fs)
        if PATH is not None and found and np.isfinite(dev_um[i]):
            y += dy
            put(view, f"path dev: {dev_s_um[i]:+.0f} um   mean so far: {mean_sofar[i]:.0f} um", (8, y), (255, 0, 255), 0.55 * fs)
        scale_bar(view, upp, 200.0, fs)
        if PH:
            panel = panel_base.copy()
            t_now = T[i] - T[0]
            p_speed.cursor(panel, t_now, [(speed[i], MEAS)] + ([(g_speed[i], GOAL)] if G is not None else []))
            view = np.vstack([view, panel])
        wr.write(view)
        if i % 200 == 0:
            print(f"  rendered frame {i}/{N}")
    wr.release()
    src.release()
    print(f"[done] {out_path}")


if __name__ == "__main__":
    main()