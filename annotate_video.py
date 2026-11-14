#!/usr/bin/env python3
"""
annotate_video.py - track the micro-robot in a recorded video and BURN the analysis into a new video.

Burned into every frame:
  * outer boundary of the robot (green) and its centre
  * MEASURED velocity vector (cyan arrow)           <- from the tracked positions
  * DESIRED  velocity vector (orange arrow)         <- from your input (um/s)
  * text: time, measured speed + direction, desired speed + direction, errors
  * bottom panel: speed-vs-time and direction-vs-time, measured vs desired, with a moving cursor

CONVENTIONS
  * velocity vectors (vx, vy) are in IMAGE axes, same as track_out.csv:  +x = right, +y = DOWN, um/s
  * directions / angles are SCREEN angles in degrees: 0 = right, 90 = up, 180 = left, -90 = down
  * arrow lengths are velocity * --arrow-s seconds (same scale for both arrows, so they are comparable)

EXAMPLES
  # constant desired velocity: 150 um/s toward the upper-right (45 deg)
  python annotate_video.py --video test.avi --mag 2 --init 615 577 50 50 --target-speed 150 --target-angle 45

  # constant desired velocity as a vector (image axes, +y down): 100 um/s right, 50 um/s down
  python annotate_video.py --video test.avi --init 615 577 50 50 --target-vel 100 50

  # desired velocity changing in time, from a csv  (header: t_s,vx_um_s,vy_um_s   or   t_s,speed_um_s,angle_deg)
  python annotate_video.py --video test.avi --init 615 577 50 50 --target-csv desired.csv

  # no desired velocity, only the measurement; pick the robot with the mouse
  python annotate_video.py --video test.avi --mag 2
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

from camera import VideoSource
from config import Cfg, Scale
from fast_tracker import FastTracker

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


def track_video(a, cfg, scale):
    src = VideoSource(a.video)
    first = src.read()
    if first is None:
        sys.exit("no frames in video")
    frame, t, _ = first
    scale.check_resolution(*src.size)

    tr = FastTracker(scale.um_per_px, cfg)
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
        return np.stack([np.interp(T, tt, vx), np.interp(T, tt, vy)], 1)
    if a.target_vel:
        return np.tile(np.array(a.target_vel, float), (len(T), 1))
    if a.target_speed is not None:
        th = np.radians(a.target_angle)
        return np.tile([a.target_speed * np.cos(th), -a.target_speed * np.sin(th)], (len(T), 1))
    return None


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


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
    L = int(round(um / upp))                      # bar length in pixels
    label = f"{um:.0f} um"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs, 1)
    x1, y = 16, h - 18
    x2 = x1 + L
    cv2.rectangle(img, (x1 - 8, y - th - 18), (max(x2, x1 + tw) + 8, y + 10), (0, 0, 0), -1)   # backing
    cv2.line(img, (x1, y), (x2, y), (255, 255, 255), 3)
    cv2.line(img, (x1, y - 5), (x1, y + 5), (255, 255, 255), 2)                                 # end ticks
    cv2.line(img, (x2, y - 5), (x2, y + 5), (255, 255, 255), 2)
    cv2.putText(img, label, (x1, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * fs, (255, 255, 255), 1, cv2.LINE_AA)

# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="burn robot boundary + measured/desired velocity into a new video")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", help="output video (default: <video>_annotated.mp4)")
    ap.add_argument("--csv", help="analysis csv (default: <out>.csv)")
    ap.add_argument("--mag", default=None, help="key from magnification.json, e.g. 2")
    ap.add_argument("--init", nargs=4, type=float, metavar=("X", "Y", "W", "H"),
                    help="robot box on the FIRST frame (omit to pick with the mouse)")
    ap.add_argument("--mask", help="PNG mask (white = excluded), same as run_tracker")
    ap.add_argument("--no-auto-exclude", action="store_true")
    ap.add_argument("--max-speed", type=float, help="um/s, tracker search window")
    ap.add_argument("--max-frames", type=int, default=0)
    # desired velocity (any ONE of these)
    ap.add_argument("--target-speed", type=float, help="desired speed, um/s (use with --target-angle)")
    ap.add_argument("--target-angle", type=float, default=0.0,
                    help="desired direction, deg: 0=right, 90=up, 180=left, -90=down")
    ap.add_argument("--target-vel", nargs=2, type=float, metavar=("VX", "VY"),
                    help="desired velocity vector, um/s, image axes (+x right, +y DOWN)")
    ap.add_argument("--target-csv", help="time-varying desired velocity: t_s,vx_um_s,vy_um_s or t_s,speed_um_s,angle_deg")
    # look
    ap.add_argument("--smooth-s", type=float, default=0.25, help="window (s) for the measured-velocity fit")
    ap.add_argument("--arrow-s", type=float, default=0.0, help="arrow length = velocity * this many seconds (0 = auto)")
    ap.add_argument("--min-dir-speed", type=float, default=5.0, help="um/s below which direction is not shown")
    ap.add_argument("--panel-h", type=int, default=210, help="height of the plot panel under the video, px (0 = none)")
    ap.add_argument("--fourcc", default="mp4v", help="mp4v for .mp4, MJPG for .avi")
    a = ap.parse_args()

    cfg = Cfg()
    if a.max_speed:
        cfg.max_speed_um_s = a.max_speed
    if a.no_auto_exclude:
        cfg.auto_exclude = False
    scale = Scale(key=a.mag)
    upp = scale.um_per_px
    if not scale.verified:
        print(f"[warn] magnification {scale.key}x um/px={upp} is not marked verified in magnification.json")
    out_path = a.out or os.path.splitext(a.video)[0] + "_annotated.mp4"
    csv_path = a.csv or os.path.splitext(out_path)[0] + ".csv"

    # ---------------- pass 1: track everything
    print(f"[pass 1] tracking {a.video}  ({scale.key}x = {upp:.4f} um/px)")
    fps, (W, H), T, C, K, CON = track_video(a, cfg, scale)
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
        e_speed = np.hypot(E[:, 0], E[:, 1])
        e_ang = wrap180(ang - g_ang)
    else:
        g_speed = g_ang = e_speed = e_ang = None

    ref = np.nanmax(g_speed) if G is not None else (np.nanpercentile(speed, 95) if np.isfinite(speed).any() else 0)
    arrow_s = a.arrow_s or (0.15 * min(W, H) / (ref / upp) if ref and ref > 0 else 1.0)
    print(f"[look] arrow length = velocity * {arrow_s:.3f} s")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "kind", "x_px", "y_px", "x_um", "y_um", "vx_um_s", "vy_um_s", "speed_um_s",
                    "angle_deg", "goal_vx_um_s", "goal_vy_um_s", "goal_speed_um_s", "goal_angle_deg",
                    "vel_err_um_s", "angle_err_deg"])
        nan = float("nan")
        for i in range(N):
            w.writerow([i, f"{T[i]:.4f}", K[i], C[i, 0], C[i, 1], C[i, 0] * upp, C[i, 1] * upp, V[i, 0], V[i, 1],
                        speed[i], ang[i],
                        *(([G[i, 0], G[i, 1], g_speed[i], g_ang[i], e_speed[i], e_ang[i]]) if G is not None
                          else [nan] * 6)])
    print(f"[csv] {csv_path}")
    if G is not None:
        m = np.isfinite(e_speed)
        if m.any():
            print(f"[stats] measured speed mean {np.nanmean(speed):.1f} um/s | desired mean {np.nanmean(g_speed):.1f} um/s"
                  f" | velocity-vector error: mean {e_speed[m].mean():.1f}, rms {np.sqrt((e_speed[m] ** 2).mean()):.1f} um/s")
        ma = np.isfinite(e_ang)
        if ma.any():
            print(f"[stats] direction error: mean |err| {np.abs(e_ang[ma]).mean():.1f} deg, median {np.median(e_ang[ma]):+.1f} deg")

    # ---------------- panel (static curves drawn once)
    PH = max(0, a.panel_h)
    fs = float(np.clip(W / 960.0, 0.7, 1.6))
    panel_base = None
    
    if PH:
        panel_base = np.full((PH, W, 3), 25, np.uint8)
        Tend = T[-1] - T[0]
        t0 = T - T[0]
        ymax = np.nanpercentile(speed, 99) if np.isfinite(speed).any() else 1.0
        if G is not None:
            ymax = max(ymax, np.nanmax(g_speed))
        ymax = max(ymax * 1.15, 1.0)
        L, TOP, BOT = 52, 24, 22
        pw = W - L - 12                      # full width
        ph = PH - TOP - BOT
        p_speed = Plot((L, TOP, pw, ph), Tend, 0, ymax, "speed (um/s)   cyan = measured, orange = desired", fs)
        s_ser = [(t0, speed, MEAS)] + ([(t0, g_speed, GOAL)] if G is not None else [])
        p_speed.base(panel_base, s_ser)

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
                if np.isfinite(e_speed[i]):
                    ea = f"{e_ang[i]:+.0f} deg" if np.isfinite(e_ang[i]) else "--"
                    put(view, f"error   : {e_speed[i]:.0f} um/s (vector), {ea}", (8, y), (255, 255, 255), 0.55 * fs)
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