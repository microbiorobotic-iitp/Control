#!/usr/bin/env python3
"""
tuner.py - see every stage of the simple tracker pipeline and tune it over your benchmark videos.

  python tuner.py video1.avi video2.avi ...            (--upp 2.0 = um per pixel, --panel-width 360)

Windows: win (9 panels) + 4 slider windows A/B/C/D. Click a panel to enlarge it, click again to go back.
Hover the mouse over any panel: panel 9 prints the value of every stage at that pixel.

Keys (click the pipeline window first):
  SPACE play/pause      A / D previous / next frame (paused)     W / S  -30 / +30 frames
  N / P next / previous video      F toggle real-time pacing
  R pick robot (drag a box, ENTER) -> learns + remembers the box for this video (needed for the benchmark)
  U re-measure the robot area with the CURRENT parameters (do this after changing the threshold)
  B BENCHMARK all videos with the current parameters (found %, jumps, ms/frame)
  K save parameters to simple_params.json      O reload them      C save a snapshot PNG
  M mask editor (needs ui.edit_mask from your project)      T trail on/off      0 grid view, 1-9 enlarge a panel
  Q / ESC quit
"""
import argparse
import copy
import json
import os
import time
from collections import deque
import textwrap
import cv2
import numpy as np
import glob
from simple_tracker import Params, SimpleTracker, DEFAULT_PARAMS

pc = time.perf_counter
FONT = cv2.FONT_HERSHEY_SIMPLEX

# (key, label, max, min) - the slider shows exactly the value that is used. Kernel sliders: even values -> next odd.
GROUPS = [
    ("A preprocess", [
        ("blur_k", "blur kernel (0=off)", 15, 0),
        ("bg_mode", "background 0=off 1=black-hat", 1, 0),
        ("bh_k", "black-hat kernel px", 201, 5),
        ("bh_ds", "black-hat downscale", 4, 1)]),
    ("B threshold+morph", [
        ("thr_source", "level 0=slider 1=learned", 1, 0),
        ("level", "level (fixed)", 255, 0),
        ("margin", "margin over robot grey", 120, 0),
        ("bh_level", "black-hat level", 120, 1),
        ("bh_and_abs", "black-hat AND level", 1, 0),
        ("open_k", "open kernel (0=off)", 21, 0),
        ("close_k", "close kernel (0=off)", 21, 0),
        ("adapt_pct", "adapt robot grey pct (0=off)", 100, 0),
        ("adapt_max", "adapt max step/frame", 20, 1)]),
    ("C blobs+centre", [
        ("area_min_pct", "min area pct of A_ref", 200, 0),
        ("area_max_pct", "max area pct of A_ref", 600, 50),
        ("min_solid_pct", "min solidity pct", 100, 0),
        ("select", "pick 0=near 1=dark 2=big", 2, 0),
        ("centre_mode", "centre 0=mask 1=dark 2=disc", 2, 0),
        ("auto_dt", "auto disc when merged", 1, 0),
        ("dt_solid_pct", "disc if solidity below pct", 100, 50),
        ("dt_area_pct", "disc if area above pct", 400, 100)]),
    ("D motion+learn", [
        ("win_R", "search window (x R)", 10, 1),
        ("vmax_px_s", "max speed px/s (0=cfg)", 1000, 0),
        ("full_after", "lost frames -> full search", 30, 1),
        ("alpha_pct", "alpha pct", 100, 5),
        ("beta_pct", "beta pct", 100, 0),
        ("seed_pct", "learn seed pct (dark part)", 60, 5)]),
]
TITLES = ["1 input + search window", "2 blur", "3 background / darkness", "4 threshold", "5 morphology",
          "6 blobs", "7 result", "8 histogram of blurred window", "9 info"]
STATUS_COL = dict(small=(140, 140, 140), big=(255, 0, 255), clipped=(0, 165, 255), shape=(0, 255, 255),
                  ok=(0, 200, 0), minor=(90, 90, 90))

# ----------------------------------------------------------------------------- slider help
# key -> (what to watch, what it does)
HELP = {
    "blur_k": ("panel 2", "Gaussian blur size. Smooths camera noise so the threshold does not give speckles. "
               "Too big and small robots get blurry and merge with neighbours. 0 = off."),
    "bg_mode": ("panel 3", "Background handling. 0 = use only the absolute grey level. 1 = black-hat: also measures how much "
                "darker each pixel is than its local surroundings, which helps with uneven lighting."),
    "bh_k": ("panel 3", "Black-hat kernel size in px (only if background = 1). Must be LARGER than the robot diameter, "
             "otherwise the robot is not seen as 'darker than its surroundings'. Picking the robot with R sets it automatically."),
    "bh_ds": ("panel 3", "Black-hat is computed at 1/n resolution for speed. Higher = faster but coarser (only if background = 1)."),
    "thr_source": ("panels 4 + 8", "Where the threshold level comes from. 0 = the 'level (fixed)' slider. "
                   "1 = learned robot grey + margin (adapts to the robot you picked with R)."),
    "level": ("panel 4, red line in panel 8", "Fixed threshold: a blurred pixel darker than this counts as robot. "
              "Only used when level source = 0. Higher = bigger blob, but shadows start to join in."),
    "margin": ("panel 4, red line in panel 8", "Used when level source = 1: level = robot grey + margin. "
               "Higher = blob grows and tolerates brightness changes; too high swallows shadows and cells. Press U afterwards."),
    "bh_level": ("panel 3 + 4", "(background = 1) minimum darkness relative to the surroundings. Higher = stricter, fewer pixels pass."),
    "bh_and_abs": ("panel 4", "(background = 1) 1 = a pixel must pass BOTH black-hat and the absolute level (kills grey shadows). "
                   "0 = black-hat only."),
    "open_k": ("panel 5", "Morphological opening (erode then dilate): removes specks and thin bridges smaller than the kernel. 0 = off."),
    "close_k": ("panel 5", "Morphological closing (dilate then erode): fills small holes and gaps inside the robot blob. 0 = off."),
    "area_min_pct": ("panel 6 (grey)", "Blobs smaller than this % of the learned robot area are rejected as 'small'."),
    "area_max_pct": ("panel 6 (magenta)", "Blobs bigger than this % of the learned area are rejected as 'big' "
                     "(e.g. robot merged with a cell or dirt)."),
    "min_solid_pct": ("panel 6 (yellow)", "Solidity = blob area / convex-hull area. Blobs less convex than this are rejected as 'shape'. 0 = off."),
    "select": ("panel 6 (cyan outline)", "Which blob wins when several pass the gates: nearest to the predicted position, darkest, or largest."),
    "centre_mode": ("panel 7", "How the centre is computed. 0 = centroid of the mask. 1 = darkness-weighted centroid. "
                    "2 = inscribed disc (centre of the biggest circle inside the blob, robust when the robot touches a cell)."),
    "auto_dt": ("panel 7", "1 = use the inscribed disc only when the blob looks merged (see the next two sliders)."),
    "dt_solid_pct": ("panel 7", "(auto disc) switch to disc if the blob solidity is below this %."),
    "dt_area_pct": ("panel 7", "(auto disc) switch to disc if the blob area is above this % of the learned robot area."),
    "win_R": ("panel 1 (yellow box)", "Search window half-size = this x robot radius + speed x time. Bigger = copes with fast "
              "motion but is slower and meets more distractors."),
    "vmax_px_s": ("panel 1 (yellow box)", "Max robot speed (px/s) used to grow the search window and for the jump check in the "
                  "benchmark. 0 = take it from the config."),
    "full_after": ("panel 1", "After this many consecutive lost frames the tracker searches the whole frame."),
    "alpha_pct": ("panel 7 trail", "Position filter gain. 100 = trust each measurement fully (no smoothing); low = smooth but laggy."),
    "beta_pct": ("panel 1 (cyan +)", "Velocity filter gain. 0 = no velocity estimate, so the prediction is just the last position."),
    "seed_pct": ("press R again", "Learning only: the darkest X% of the grey range inside your box is taken as the robot seed. "
                 "Only takes effect when you pick the robot again with R."),
        "adapt_pct": ("panel 8: the green line moves", "Makes the robot grey follow the robot's CURRENT darkness while tracking, so the level "
                  "(robot grey + margin) moves with it into shadow. Each frame it closes this % of the gap. 0 = off (grey stays at the "
                  "learned value). Only works with level source = 1. Press G to go back to the learned grey."),
    "adapt_max": ("panel 8", "Safety limit: the robot grey may move at most this many grey levels per frame. "
                  "Lower = slower, steadier; higher = follows fast changes."),
}
CHOICES = dict(bg_mode=["off", "black-hat"], thr_source=["fixed slider level", "learned robot grey + margin"],
               select=["nearest to prediction", "darkest", "largest"],
               centre_mode=["mask centroid", "darkness-weighted centroid", "inscribed disc"],
               bh_and_abs=["black-hat only", "black-hat AND level"], auto_dt=["off", "on"])
LABEL_OF = {key: label for _, items in GROUPS for key, label, _, _ in items}

# ----------------------------------------------------------------------------- single-window UI
SIDE_W, ROW_H, HELP_H, TL_H = 420, 22, 140, 30
BX0, BX1 = 215, 365            # x-range of the slider track inside the sidebar


def pick_files():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        paths = filedialog.askopenfilenames(
            title="Open video(s)", filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv *.wmv *.m4v"), ("All files", "*.*")])
        root.destroy()
        return list(paths), ""
    except Exception as e:
        return [], f"file dialog not available: {e}"


def help_lines(key, value):
    if key is None:
        return [("Hover or drag a slider to see what it does.", (200, 200, 200)),
                ("Mouse wheel over a slider = +/-1 (fine tuning).", (200, 200, 200))]
    watch, text = HELP.get(key, ("", "no description yet"))
    out = [(f"{LABEL_OF.get(key, key)} = {value}", (0, 255, 255))]
    if key in CHOICES and 0 <= value < len(CHOICES[key]):
        out.append((f"now: {CHOICES[key][value]}", (0, 220, 0)))
    out.append((f"watch: {watch}", (255, 200, 100)))
    out += [(ln, (255, 255, 255)) for ln in textwrap.wrap(text, 58)]
    return out


class SliderPanel:
    """All parameter sliders drawn inside the main window (right-hand sidebar)."""

    def __init__(self, groups, params):
        self.params, self.rows, y = params, [], 6
        for gname, items in groups:
            self.rows.append(dict(kind="head", text=gname, y=y))
            y += 22
            for key, label, hi, lo in items:
                self.rows.append(dict(kind="slider", key=key, label=label, hi=hi, lo=lo, y=y))
                y += ROW_H
            y += 6
        self.height = y
        self.drag = None
        self.changed = []
        self.last_key = None

    def row_at(self, y):
        for r in self.rows:
            if r["kind"] == "slider" and r["y"] <= y < r["y"] + ROW_H:
                return r
        return None

    def _set(self, r, v):
        v = int(np.clip(v, r["lo"], r["hi"]))
        if getattr(self.params, r["key"]) != v:
            setattr(self.params, r["key"], v)
            self.changed.append(r["key"])
        self.last_key = r["key"]

    def _from_x(self, r, x):
        f = float(np.clip((x - BX0) / float(BX1 - BX0), 0.0, 1.0))
        self._set(r, round(r["lo"] + f * (r["hi"] - r["lo"])))

    def mouse(self, ev, x, y, flags):
        if ev == cv2.EVENT_LBUTTONDOWN:
            r = self.row_at(y)
            if r is not None and BX0 - 8 <= x <= BX1 + 8:
                self.drag = r
                self._from_x(r, x)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
            self._from_x(self.drag, x)
        elif ev == cv2.EVENT_MOUSEWHEEL:
            r = self.row_at(y)
            if r is not None:
                try:
                    d = 1 if cv2.getMouseWheelDelta(flags) > 0 else -1
                except Exception:
                    d = 1 if flags > 0 else -1
                self._set(r, getattr(self.params, r["key"]) + d)

    def pop_changed(self):
        ch, self.changed = self.changed, []
        return ch

    def render(self, height, hover_y=None):
        img = np.full((height, SIDE_W, 3), 28, np.uint8)
        hov = self.row_at(hover_y) if hover_y is not None else None
        if hov is not None:
            self.last_key = hov["key"]
        for r in self.rows:
            y = r["y"]
            if r["kind"] == "head":
                cv2.rectangle(img, (0, y), (SIDE_W, y + 18), (60, 50, 40), -1)
                cv2.putText(img, r["text"], (8, y + 13), FONT, 0.45, (255, 200, 100), 1, cv2.LINE_AA)
                continue
            key, lo, hi = r["key"], r["lo"], r["hi"]
            v = int(np.clip(getattr(self.params, key), lo, hi))
            active = self.last_key == key
            if active:
                cv2.rectangle(img, (0, y), (SIDE_W, y + ROW_H - 2), (55, 55, 35), -1)
            cv2.putText(img, r["label"], (8, y + 15), FONT, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
            xt = int(BX0 + (v - lo) / float(max(hi - lo, 1)) * (BX1 - BX0))
            cv2.line(img, (BX0, y + 11), (BX1, y + 11), (110, 110, 110), 2)
            cv2.line(img, (BX0, y + 11), (xt, y + 11), (0, 200, 255), 2)
            cv2.circle(img, (xt, y + 11), 5, (0, 255, 255) if active else (0, 170, 220), -1)
            cv2.putText(img, str(v), (BX1 + 10, y + 15), FONT, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        y0 = self.height + 4
        cv2.line(img, (0, y0 - 2), (SIDE_W, y0 - 2), (90, 90, 90), 1)
        val = None if self.last_key is None else getattr(self.params, self.last_key)
        for i, (txt, col) in enumerate(help_lines(self.last_key, val)):
            cv2.putText(img, txt, (8, y0 + 14 + 16 * i), FONT, 0.4, col, 1, cv2.LINE_AA)
        return img


def draw_timeline(canvas, y0, width, idx, n):
    cv2.rectangle(canvas, (0, y0), (width, y0 + TL_H), (35, 35, 35), -1)
    xt = int(np.clip(idx / float(max(n - 1, 1)), 0, 1) * (width - 1))
    cv2.rectangle(canvas, (0, y0 + 16), (width, y0 + 22), (90, 90, 90), -1)
    cv2.rectangle(canvas, (0, y0 + 16), (xt, y0 + 22), (0, 200, 255), -1)
    cv2.circle(canvas, (xt, y0 + 19), 7, (0, 255, 255), -1)
    put(canvas, f"frame {idx}/{n}   (drag here to scrub)", (6, y0 + 12), 0.38)

def to_gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def put(img, text, org, base=0.5, col=(0, 255, 255), s=1.0):
    fs, th = base / s, max(1, int(round(1.0 / s)))
    cv2.putText(img, text, org, FONT, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, fs, col, th, cv2.LINE_AA)


# ----------------------------------------------------------------------------- per-video robot box (for the benchmark)
def init_path(video):
    return video + ".init.json"


def load_init(video):
    try:
        with open(init_path(video)) as f:
            return json.load(f)
    except Exception:
        return None


def save_init(video, frame_idx, rect):
    with open(init_path(video), "w") as f:
        json.dump(dict(frame=int(frame_idx), rect=[float(v) for v in rect]), f)


class Clip:
    def __init__(self, path):
        self.path, self.cap = path, cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.idx = -1

    def read_next(self):
        ok, f = self.cap.read()
        if not ok:
            return None
        self.idx += 1
        return f

    def seek(self, i):
        i = int(np.clip(i, 0, max(0, self.n - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        self.idx = i - 1
        return self.read_next()


# ----------------------------------------------------------------------------- panels
def build_panels(bgr, gray, dbg, tr, trail, s, probe=None, extra=()):
    """9 full-resolution BGR panels. `s` = final display scale (so text stays readable after downscaling)."""
    H, W = gray.shape
    dim = np.repeat((gray // 4)[:, :, None], 3, axis=2)
    blank = [np.zeros((H, W, 3), np.uint8) for _ in range(9)]
    th = max(1, int(round(1.0 / s)))
    if not dbg:
        put(blank[0], "no data yet", (20, 40), 0.7, s=s)
        return blank
    x0, y0, x1, y1 = dbg["win"]
    b, dark, thr, mor, lab = dbg["b"], dbg["dark"], dbg["thr"], dbg["mor"], dbg["lab"]
    level, found, sel = dbg["level"], dbg["found"], dbg["sel"]
    P = []

    # 1 input + window + prediction + mask outline
    p1 = bgr.copy()
    cv2.rectangle(p1, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), th)
    r = dbg["ref"]
    cv2.drawMarker(p1, (int(r[0]), int(r[1])), (255, 255, 0), cv2.MARKER_CROSS, int(12 / s), th)
    if tr.excl_user is not None and tr.excl_user.any():
        cs, _ = cv2.findContours(tr.excl_user, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.polylines(p1, cs, True, (0, 0, 255), th)
    put(p1, "yellow: window | cyan +: prediction | red: mask", (8, int(H - 8)), 0.42, s=s)
    P.append(p1)

    # 2 blur
    p2 = dim.copy()
    p2[y0:y1, x0:x1] = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    P.append(p2)

    # 3 background / darkness map
    p3 = dim.copy()
    if dark is not None:
        mx = max(int(dark.max()), 1)
        p3[y0:y1, x0:x1] = cv2.applyColorMap(cv2.convertScaleAbs(dark, alpha=255.0 / mx), cv2.COLORMAP_JET)
        put(p3, f"black-hat: darker than surroundings (red = {mx})", (8, int(H - 8)), 0.42, s=s)
    else:
        p3[y0:y1, x0:x1] = cv2.applyColorMap(b, cv2.COLORMAP_JET)
        put(p3, "background OFF: blurred, false colour (blue = dark)", (8, int(H - 8)), 0.42, s=s)
    P.append(p3)

    # 4 threshold, 5 morphology
    for m_, txt in ((thr, f"pixels below level {level}" + ("  (+ black-hat)" if dark is not None else "")),
                    (mor, "after open / close")):
        pn = dim.copy() // 2
        roi = pn[y0:y1, x0:x1]
        roi[m_ > 0] = (255, 255, 255)
        put(pn, txt, (8, int(H - 8)), 0.45, s=s)
        P.append(pn)

    # 6 blobs
    p6 = dim.copy()
    roi = p6[y0:y1, x0:x1]
    for d in dbg["blobs"]:
        roi[lab == d["i"]] = STATUS_COL.get(d["status"], (255, 255, 255))
    for k_, d in enumerate(dbg["blobs"][:20]):
        pct = "" if dbg["A_ref"] is None else f" {100.0 * d['area'] / dbg['A_ref']:.0f}%"
        put(p6, f"{d['area']}{pct} {d['status']}", (int(x0 + d["cx"]) + 6, int(y0 + d["cy"])), 0.4, STATUS_COL.get(d["status"], (255, 255, 255)), s=s)
    if found is not None:
        cv2.polylines(p6, [found["contour"]], True, (255, 255, 0), th + 1)
    put(p6, "green ok | gray small | magenta big | orange cut | yellow shape", (8, int(H - 8)), 0.4, s=s)
    put(p6, "cyan outline = picked blob", (8, int(H - 8 - 18 / s)), 0.4, s=s)
    P.append(p6)

    # 7 result
    p7 = bgr.copy()
    if len(trail) > 1:
        cv2.polylines(p7, [np.round(np.array(trail)).astype(np.int32).reshape(-1, 1, 2)], False, (255, 200, 0), th)
    if found is not None:
        col = (0, 255, 0) if found["kind"] == "full" else (0, 200, 255)
        cv2.polylines(p7, [found["contour"]], True, col, th)
        c = found["center"]
        cv2.circle(p7, (int(round(c[0])), int(round(c[1]))), max(2, int(3 / s)), (0, 0, 255), -1)
        cv2.circle(p7, (int(round(c[0])), int(round(c[1]))), int(round(found["R"])), (255, 0, 255), th)
        put(p7, f"{found['kind']}/{found['mode']}  centre ({c[0]:.1f},{c[1]:.1f})  R {found['R']:.1f}px  area {found['area']:.0f}", (8, int(40 / s)), 0.45, (0, 255, 0), s=s)
    else:
        put(p7, "ROBOT NOT FOUND", (8, int(40 / s)), 0.6, (0, 0, 255), s=s)
    P.append(p7)

    # 8 histogram
    p8 = np.zeros((H, W, 3), np.uint8)
    hist = cv2.calcHist([b], [0], None, [256], [0, 256]).ravel()
    hl = np.log1p(hist)
    hl = hl / max(hl.max(), 1e-9)
    left, right, top, bot = int(0.04 * W), int(0.96 * W), int(0.1 * H), int(0.88 * H)
    xs = lambda g: int(left + (right - left) * g / 255.0)
    for g_ in range(256):
        cv2.line(p8, (xs(g_), bot), (xs(g_), int(bot - (bot - top) * hl[g_])), (200, 200, 200), max(1, int((right - left) / 256)))
    cv2.line(p8, (xs(level), top - 10), (xs(level), bot), (0, 0, 255), th + 1)
    put(p8, f"level {level}", (xs(level) + 6, top), 0.5, (0, 0, 255), s=s)
    if tr.robot_int is not None:
        cv2.line(p8, (xs(tr.robot_int), top + 20), (xs(tr.robot_int), bot), (0, 255, 0), th)
        put(p8, f"robot {tr.robot_int:.0f}", (xs(tr.robot_int) + 6, top + 30), 0.5, (0, 255, 0), s=s)
    if tr.robot_int0 is not None and tr.robot_int is not None and abs(tr.robot_int0 - tr.robot_int) >= 1:
        cv2.line(p8, (xs(tr.robot_int0), top + 20), (xs(tr.robot_int0), bot), (0, 120, 0), 1)
        put(p8, f"learned {tr.robot_int0:.0f}", (xs(tr.robot_int0) + 6, top + 50), 0.45, (0, 140, 0), s=s)
    for g_ in (0, 64, 128, 192, 255):
        put(p8, str(g_), (xs(g_) - int(14 / s), int(bot + 22 / s)), 0.42, (180, 180, 180), s=s)
    put(p8, "log pixel count: robot = separate bump left of level", (8, int(H - 8)), 0.4, s=s)
    P.append(p8)

    # 9 info
    p9 = np.zeros((H, W, 3), np.uint8)
    cnt = {}
    for d in dbg["blobs"]:
        cnt[d["status"]] = cnt.get(d["status"], 0) + 1
    ms = dbg["ms"]
    lines = list(extra) + [
        f"learned: {'yes' if tr.valid else 'NO - press R'}",
        "robot grey now " + (("%.1f" % tr.robot_int) if tr.robot_int is not None else "-")
        + "  (learned " + (("%.0f" % tr.robot_int0) if tr.robot_int0 is not None else "-") + ")",
        f"A_ref {('%.0f' % tr.A_ref) if tr.A_ref else '-'} px   R {('%.1f' % tr.R) if tr.R else '-'} px",
        f"level {level}  ({'robot grey + margin' if tr.p.thr_source == 1 and tr.robot_int is not None else 'slider'})",
        "blobs: " + (", ".join(f"{k} {v}" for k, v in cnt.items()) or "none") + f"   lost frames {tr.lost}",
        "ms: blur %.2f  bg %.2f  thr %.2f  morph %.2f" % tuple(ms[k] for k in ("blur", "background", "threshold", "morph")),
        "ms: blobs %.2f  centre %.2f   TOTAL %.2f" % tuple(ms[k] for k in ("blobs", "centre", "total")),
    ]
    if probe is not None:
        lines.append(probe)
    for i, ln in enumerate(lines):
        put(p9, ln, (8, int((22 + 20 * i) / s)), 0.4, (255, 255, 255), s=s)
    P.append(p9)
    return P


def compose(panels, pw, ph, cols=3):
    tiles = []
    for i, p in enumerate(panels):
        t = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (pw - 1, ph - 1), (70, 70, 70), 1)
        put(t, TITLES[i], (6, 16), 0.5)
        tiles.append(t)
    return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)])


# ----------------------------------------------------------------------------- batch benchmark
def benchmark(paths, params, upp, cfg=None, quiet=False):
    """Run the tracker over every video from the frame where you picked the robot. Returns a list of row dicts."""
    rows = []
    for path in paths:
        name = os.path.basename(path)
        box = load_init(path)
        if box is None:
            rows.append(dict(name=name, note="no robot box saved: open this video and press R"))
            continue
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, box["frame"])
        ok, f = cap.read()
        if not ok:
            rows.append(dict(name=name, note="cannot read the learn frame"))
            continue
        tr = SimpleTracker(upp, cfg, params=copy.deepcopy(params))
        ok, msg = tr.learn(to_gray(f), box["rect"], box["frame"] / fps)
        if not ok:
            rows.append(dict(name=name, note="learn failed: " + msg))
            continue
        jump_thr = max(2.0 * tr.R, 1.5 * tr._vmax() / fps)
        n = found = jumps = run = max_run = disc = 0
        prev, areas, times = None, [], []
        idx = box["frame"]
        while True:
            ok, f = cap.read()
            if not ok:
                break
            idx += 1
            g = to_gray(f)
            t0 = pc()
            res = tr.step(g, idx / fps)
            times.append((pc() - t0) * 1000.0)
            n += 1
            if res is None:
                run += 1
                max_run = max(max_run, run)
                prev = None
            else:
                found += 1
                run = 0
                areas.append(res["area"])
                disc += res["mode"] == "disc"
                if prev is not None and np.hypot(*(res["center"] - prev)) > jump_thr:
                    jumps += 1
                prev = res["center"]
        a = np.array(areas) if areas else np.zeros(1)
        rows.append(dict(name=name, frames=n, found_pct=100.0 * found / max(n, 1), longest_lost=max_run, jumps=jumps,
                         area_cv=float(a.std() / max(a.mean(), 1e-9)), disc_pct=100.0 * disc / max(found, 1),
                         ms_mean=float(np.mean(times)) if times else 0.0, ms_p95=float(np.percentile(times, 95)) if times else 0.0))
    if not quiet:
        print(f"\n{'video':28s} {'frames':>6s} {'found%':>7s} {'maxLost':>7s} {'jumps':>5s} {'areaCV':>6s} {'disc%':>6s} {'ms avg':>6s} {'ms p95':>6s}")
        for r in rows:
            if "note" in r:
                print(f"{r['name']:28s} {r['note']}")
            else:
                print(f"{r['name']:28s} {r['frames']:6d} {r['found_pct']:7.1f} {r['longest_lost']:7d} {r['jumps']:5d} "
                      f"{r['area_cv']:6.3f} {r['disc_pct']:6.1f} {r['ms_mean']:6.2f} {r['ms_p95']:6.2f}")
        print("found% = frames with a detection | maxLost = longest run without one | jumps = centre moved more than "
              "~2 radii in one frame | areaCV = blob-size wobble (low = steady outline)\n")
    return rows


# ----------------------------------------------------------------------------- GUI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", help="video files (wildcards work); none = open a file dialog")
    ap.add_argument("--upp", type=float, default=1.0, help="um per pixel (only used for um outputs / max speed)")
    ap.add_argument("--panel-width", type=int, default=360)
    ap.add_argument("--params", default=DEFAULT_PARAMS)
    ap.add_argument("--mask", help="PNG mask (white = never look here)")
    a = ap.parse_args()

    paths = []
    for v in a.videos:
        hits = sorted(glob.glob(v))
        paths += hits if hits else [v]
    if not paths:
        paths, err = pick_files()
        if not paths:
            print(err or "no video selected")
            return
    run_tuner(paths, upp=a.upp, panel_width=a.panel_width, params_path=a.params, mask=a.mask)


def run_tuner(paths, upp=1.0, panel_width=360, params=None, params_path=DEFAULT_PARAMS,
              mask=None, win="pipeline", live_params=None):

    cfg = None

    try:
        from tracker_config import Cfg
        cfg = Cfg()
    except Exception:
        pass
    if params is None:
        params = Params.load(params_path) if os.path.exists(params_path) else Params()
    tr = SimpleTracker(upp, cfg, params=params)
    if mask and os.path.exists(mask):
        tr.set_user_mask(cv2.imread(mask, cv2.IMREAD_GRAYSCALE))
    try:
        import ui
    except Exception:
        ui = None

    clips = [Clip(p) for p in paths]
    pw = panel_width
    GW = 3 * pw
    panel = SliderPanel(GROUPS, params)
    st = dict(v=0, playing=False, paced=True, view=0, trail=True, mouse=None, msg="", dirty=True, click=None,
              hover_y=None, tl_drag=False, seek_to=None, GH=10 ** 9)
    cur = dict(bgr=None, gray=None, idx=0)
    dbg, trail = {}, deque(maxlen=150)

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    if win == "pipeline":
        cv2.moveWindow(win, 0, 0)

    def frame_from_x(x):
        c = clips[st["v"]]
        last = max(c.n - 1, 0)
        return int(np.clip(x / float(GW) * last, 0, last))

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONUP:
            st["tl_drag"] = False
            panel.drag = None
        if panel.drag is not None:                      # a slider is being dragged: keep following the mouse
            if ev == cv2.EVENT_MOUSEMOVE:
                panel.mouse(ev, x - GW, y, flags)
            return
        if x >= GW:                                     # sidebar
            st["mouse"], st["hover_y"] = None, y
            panel.mouse(ev, x - GW, y, flags)
            return
        st["hover_y"] = None
        GH = st["GH"]
        if y >= GH:                                     # timeline strip
            st["mouse"] = None
            if y < GH + TL_H:
                if ev == cv2.EVENT_LBUTTONDOWN:
                    st["tl_drag"] = True
                if st["tl_drag"] and ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
                    st["seek_to"] = frame_from_x(x)
            return
        if st["tl_drag"] and ev == cv2.EVENT_MOUSEMOVE:
            st["seek_to"] = frame_from_x(x)
            return
        st["mouse"] = (x, y)                            # panel grid
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["click"] = (x, y)

    cv2.setMouseCallback(win, on_mouse)

    def show_frame(f, idx):
        cur["bgr"], cur["gray"], cur["idx"] = f, to_gray(f), idx

    def load_video(i):
        st["v"] = i % len(clips)
        c = clips[st["v"]]
        trail.clear()
        tr.invalidate("new video")
        box = load_init(c.path)
        f = c.seek(box["frame"] if box else 0)
        show_frame(f, c.idx)
        if box:
            ok, m = tr.learn(cur["gray"], box["rect"], c.idx / c.fps)
            st["msg"] = ("auto-learned from saved box: " if ok else "saved box failed: ") + m
        else:
            st["msg"] = "press R and drag a box around the robot"
        st["dirty"] = True

    def process(advance):
        """advance=True: tracker.step (state moves forward). advance=False: preview only."""
        c = clips[st["v"]]
        if tr.valid and advance:
            res = tr.step(cur["gray"], c.idx / c.fps, dbg)
            if res is not None:
                trail.append(res["center"])
        else:
            tr.preview(cur["gray"], dbg)

    def next_frame():
        c = clips[st["v"]]
        f = c.read_next()
        if f is None:                                   # end of video: loop
            f = c.seek(0)
            tr.force_full_search()
            tr.reset_grey()
            trail.clear()
        show_frame(f, c.idx)
        process(True)

    def goto_frame(i):
        """Jump to an absolute frame and run the pipeline on it (preview only, whole-frame search)."""
        c = clips[st["v"]]
        f = c.seek(i)
        if f is None:
            return
        show_frame(f, c.idx)
        tr.force_full_search()
        trail.clear()
        process(False)

    def jump(delta):
        goto_frame(clips[st["v"]].idx + delta)

    def open_videos():
        paths_new, err = pick_files()
        if err:
            st["msg"] = err
        first = None
        for p in paths_new:
            try:
                clips.append(Clip(p))
                if first is None:
                    first = len(clips) - 1
            except IOError as e:
                st["msg"] = str(e)
        if first is not None:
            st["playing"] = False
            load_video(first)

    def close_video():
        if len(clips) < 2:
            st["msg"] = "cannot close the only video - open another one first (L)"
            return
        c = clips.pop(st["v"])
        c.cap.release()
        st["playing"] = False
        load_video(st["v"])                             # index now points at the next video
    def reinstall():                                      # selectROI / edit_mask steal the mouse callback
        try:
            from live_tune import LIVE
            LIVE.reinstall()
        except Exception:
            pass

    def pick_robot():
        c = clips[st["v"]]
        sc = min(1.0, 1280.0 / cur["bgr"].shape[1])
        v = cur["bgr"] if sc == 1 else cv2.resize(cur["bgr"], None, fx=sc, fy=sc)
        v = v.copy()
        put(v, "Drag a box around the robot, ENTER to accept, c to cancel", (10, 25), 0.6)
        rect = cv2.selectROI(win, v, showCrosshair=False)
        reinstall()
        if rect[2] > 0 and rect[3] > 0:
            rect = [r_ / sc for r_ in rect]
            ok, m = tr.learn(cur["gray"], rect, c.idx / c.fps)
            st["msg"] = m
            print("[learn]", m)
            if ok:
                save_init(c.path, c.idx, rect)
                if params.bg_mode == 1:
                    params.bh_k = int(np.clip(tr.suggest_bh_k(), 5, 201))
                    st["msg"] += f" | black-hat kernel set to {params.bh_k}px (1.8 x diameter)"
                trail.clear()
        cv2.setMouseCallback(win, on_mouse)

    def panel_at(mx, my, W, H):
        if st["view"] == 0:
            ph = int(round(pw * H / W))
            col, row = mx // pw, my // ph
            if col > 2 or row > 2:
                return None
            return int(row * 3 + col), (mx % pw) / pw * W, (my % ph) / ph * H
        vs = min(3.0 * pw / W, 2.5)
        return st["view"] - 1, mx / vs, my / vs

    load_video(0)
    process(False)
    t_frame = pc()
    while True:
        c = clips[st["v"]]
        if st["seek_to"] is not None:                   # timeline was dragged
            tgt, st["seek_to"] = st["seek_to"], None
            if tgt != c.idx:
                goto_frame(tgt)
        changed = panel.pop_changed()                   # a slider was moved
        if changed or st["dirty"]:
            st["dirty"] = False
            if not st["playing"]:
                process(False)
        if st["playing"]:
            next_frame()

        c = clips[st["v"]]
        H, W = cur["gray"].shape
        ph = int(round(pw * H / W))
        GH = 3 * ph
        st["GH"] = GH
        s_grid = pw / W
        probe, mouse = None, st["mouse"]
        if mouse is not None and dbg:
            hit = panel_at(mouse[0], mouse[1], W, H)
            if hit is not None:
                _, fx, fy = hit
                fx, fy = int(np.clip(fx, 0, W - 1)), int(np.clip(fy, 0, H - 1))
                x0, y0, x1, y1 = dbg["win"]
                txt = f"probe ({fx},{fy}): gray {cur['gray'][fy, fx]}"
                if x0 <= fx < x1 and y0 <= fy < y1:
                    txt += f"  blur {dbg['b'][fy - y0, fx - x0]}"
                    if dbg["dark"] is not None:
                        txt += f"  dark {dbg['dark'][fy - y0, fx - x0]}"
                    txt += f"  thr {int(dbg['thr'][fy - y0, fx - x0] > 0)}  morph {int(dbg['mor'][fy - y0, fx - x0] > 0)}"
                else:
                    txt += "  (outside the search window)"
                probe = txt
        extra = [f"{os.path.basename(c.path)} ({st['v'] + 1}/{len(clips)})  frame {c.idx}/{c.n}  "
                 f"{'PLAY' if st['playing'] else 'PAUSED'}", st["msg"][:70], st["msg"][70:140]]
        s_draw = s_grid if st["view"] == 0 else min(3.0 * pw / W, 2.5)
        panels = build_panels(cur["bgr"], cur["gray"], dbg, tr, trail if st["trail"] else [], s_draw, probe, extra)
        if st["view"] == 0:
            img = compose(panels, pw, ph)
        else:
            vs = min(3.0 * pw / W, 2.5)
            img = cv2.resize(panels[st["view"] - 1], None, fx=vs, fy=vs, interpolation=cv2.INTER_LINEAR)
            put(img, TITLES[st["view"] - 1] + "   (click to go back)", (6, 18), 0.55)
        if st["click"] is not None:
            hit = panel_at(st["click"][0], st["click"][1], W, H)
            st["click"] = None
            st["view"] = 0 if st["view"] != 0 else (hit[0] + 1 if hit else 0)

        # one window: panels (left) + timeline (below them) + slider sidebar (right)
        CH = max(GH + TL_H, panel.height + HELP_H)
        canvas = np.full((CH, GW + SIDE_W, 3), 20, np.uint8)
        h_, w_ = min(img.shape[0], GH), min(img.shape[1], GW)
        canvas[:h_, :w_] = img[:h_, :w_]
        draw_timeline(canvas, GH, GW, c.idx, c.n)
        canvas[:, GW:] = panel.render(CH, st["hover_y"])
        cv2.imshow(win, canvas)

        delay = 1
        if not st["playing"]:
            delay = 30
        elif st["paced"]:
            delay = max(1, int(1000.0 / c.fps - (pc() - t_frame) * 1000.0))
        t_frame = pc()
        k = cv2.waitKey(delay) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord(" "):
            st["playing"] = not st["playing"]
        elif k == ord("d") and not st["playing"]:
            next_frame()
        elif k == ord("a") and not st["playing"]:
            jump(-1)
        elif k == ord("w"):
            jump(-30)
        elif k == ord("s"):
            jump(30)
        elif k == ord("g"):
            tr.reset_grey()
            st["msg"] = "robot grey reset to the learned value"
            process(False)
        elif k == ord("n"):
            load_video(st["v"] + 1)
        elif k == ord("p"):
            load_video(st["v"] - 1)
        elif k == ord("l"):
            open_videos()
            t_frame = pc()
        elif k == ord("x"):
            close_video()
        elif k == ord("f"):
            st["paced"] = not st["paced"]
        elif k == ord("r"):
            st["playing"] = False
            pick_robot()
            process(False)
        elif k == ord("u"):
            ok, m = tr.remeasure(cur["gray"])
            st["msg"] = m
            print("[remeasure]", m)
            process(False)
        elif k == ord("b"):
            st["playing"] = False
            print("[benchmark] running ...")
            benchmark([cl.path for cl in clips], params, upp, cfg)      # was a.upp
        elif k == ord("k"):
            params.save(params_path)
            st["msg"] = f"parameters saved to {params_path}"
            print(st["msg"], "\n", json.dumps(vars(params), indent=1))
        elif k == ord("o") and os.path.exists(params_path):
            loaded = Params.load(params_path)
            for key in vars(loaded):
                setattr(params, key, getattr(loaded, key))
            st["msg"] = "parameters reloaded"
            st["dirty"] = True
        elif k == ord("e") and live_params is not None:                 # NEW: export to the live tracker
            for key in vars(params):
                setattr(live_params, key, getattr(params, key))
            st["msg"] = "exported to the LIVE tracker"
        elif k == ord("c"):
            os.makedirs("tuner_snapshots", exist_ok=True)
            fn = os.path.join("tuner_snapshots", f"snap_{time.strftime('%H%M%S')}.png")
            cv2.imwrite(fn, canvas)
            st["msg"] = f"saved {fn}"
        elif k == ord("t"):
            st["trail"] = not st["trail"]
        elif k == ord("h"):
            for gname, items in GROUPS:
                print(f"\n== {gname} ==")
                for key, label, hi, lo in items:
                    print(f"{label:32s} [{HELP[key][0]}] {HELP[key][1]}")
        elif k == ord("m") and ui is not None:
            st["playing"] = False
            m_new = ui.edit_mask(win, cur["bgr"], tr.exclusion_total())
            reinstall()
            tr.set_user_mask(m_new)
            cv2.imwrite("tuner_mask.png", tr.exclusion_total())
            cv2.setMouseCallback(win, on_mouse)
            st["msg"] = "mask updated (saved to tuner_mask.png; load with --mask)"
            st["dirty"] = True
        elif ord("0") <= k <= ord("9"):
            st["view"] = k - ord("0")
    if win == "pipeline":
        cv2.destroyAllWindows()
    else:
        cv2.setMouseCallback(win, lambda *x: None)

if __name__ == "__main__":
    main()
