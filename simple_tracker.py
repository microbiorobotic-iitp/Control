"""
simple_tracker.py - minimal dark-blob tracker, built to be understood and tuned (see tuner.py).

PIPELINE (every frame, only inside the search window):

  1 blur        Gaussian blur                                   blur_k
  2 background  OPTIONAL black-hat = "how much darker than its local surroundings" (bg_mode=1)
  3 threshold   pixel is robot if blurred < level               level / margin / thr_source
                (bg_mode=1: also darker-than-surroundings > bh_level, and optionally AND with the level)
  4 morphology  OPTIONAL open (remove specks) / close (fill holes)
  5 blobs       connected components, gated by area (% of the learned robot area) and solidity
  6 pick        nearest to the prediction | darkest | largest
  7 centre      mask centroid | darkness-weighted centroid | inscribed disc (for robot touching a cell)

Everything after that (search window, alpha-beta velocity filter, lost handling, output dict) is the same
interface as FastTracker, so vision.py / navigate.py / tracker_setup.py can use it unchanged:
    in tracker_setup.py:  from simple_tracker import SimpleTracker as FastTracker
Tuned parameters are read from simple_params.json (written by tuner.py, key K) when no Params are passed.
"""
import json
import os
import time
from dataclasses import dataclass, asdict, fields

import cv2
import numpy as np

pc = time.perf_counter
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PARAMS = os.path.join(HERE, "simple_params.json")


@dataclass
class Params:
    # 1-2 pre-processing
    blur_k: int = 3            # Gaussian kernel, 0 = off (even numbers are rounded up to the next odd)
    bg_mode: int = 0           # 0 = none | 1 = black-hat (local darkness)
    bh_k: int = 61             # black-hat kernel in px: must be LARGER than the robot diameter
    bh_ds: int = 2             # black-hat is computed at 1/bh_ds resolution (speed)
    # 3-4 threshold + morphology
    thr_source: int = 1        # 0 = fixed 'level' slider | 1 = learned: robot grey + margin
    level: int = 40
    margin: int = 25
    adapt_pct: int = 10        # robot grey follows the robot's current darkness: 0 = off, else % of the gap closed per frame
    adapt_max: int = 2         # ... but never moves more than this many grey levels per frame
    bh_level: int = 40         # (bg_mode 1) min darkness relative to the local surroundings
    bh_and_abs: int = 1        # (bg_mode 1) ALSO require blurred < level (kills grey shadows)
    open_k: int = 0
    close_k: int = 0
    # 5-7 blobs + centre
    area_min_pct: int = 30     # of the learned robot area
    area_max_pct: int = 250
    min_solid_pct: int = 0     # solidity = area / convex hull area
    select: int = 0            # 0 nearest to prediction | 1 darkest | 2 largest
    centre_mode: int = 0       # 0 mask centroid | 1 darkness-weighted | 2 inscribed disc
    auto_dt: int = 0           # use the inscribed disc only when the blob looks merged
    dt_solid_pct: int = 85     # ... solidity below this
    dt_area_pct: int = 150     # ... or area above this
    # learn + motion
    seed_pct: int = 25         # learn: darkest X% of the box range is the robot seed
    win_R: int = 3             # search window half-size = win_R * R + vmax * time since last good
    vmax_px_s: int = 0         # 0 = use cfg.max_speed_um_s / um_per_px
    full_after: int = 5        # frames lost -> search the whole frame
    alpha_pct: int = 80
    beta_pct: int = 40

    def save(self, path=DEFAULT_PARAMS):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path=DEFAULT_PARAMS):
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        return cls(**{k: int(v) for k, v in d.items() if k in names})


def odd(n):
    n = int(n)
    return 0 if n < 2 else n | 1


class _FallbackCfg:
    thr_frac = 0.6
    max_speed_um_s = 500.0
    boundary_points = 12


class SimpleTracker:
    def __init__(self, um_per_px=1.0, cfg=None, timer=None, params=None):
        if cfg is None:
            try:
                from tracker_config import Cfg
                cfg = Cfg()
            except Exception:
                cfg = _FallbackCfg()
        if params is None:
            try:
                params = Params.load() if os.path.exists(DEFAULT_PARAMS) else Params()
            except Exception:
                params = Params()
        self.cfg, self.p = cfg, params
        self.um_per_px = float(um_per_px)
        self.excl_user = None
        self.excl_auto = None          # kept for API compatibility (never used)
        self.valid = False
        self.info = ""
        self.R = self.A_ref = self.robot_int = self.bg_robot = None
        self.robot_int0 = None         # grey measured at learn time (for reset / display)
        self.diameter_um = 0.0
        self.pos, self.vel, self.prev_meas = np.zeros(2), np.zeros(2), None
        self.lost = 0
        self.t_last = self.t_good = pc()
        self._sync = False
        self.contour0 = None
        self.bg_msg = None
        self.collect_ns = 0
        self._ker = {}

    # ------------------------------------------------------------ API-compatibility helpers
    @property
    def collecting(self):
        return False

    @property
    def bg_progress(self):
        return (0, 0)

    def start_bg_collect(self, n=45):
        self.bg_msg = (False, "background refine is not used by the simple tracker")

    def invalidate(self, why=""):
        self.valid = False
        self.info = why

    def set_scale(self, um_per_px):
        self.um_per_px = float(um_per_px)

    def reset_clock(self, now=None):
        now = pc() if now is None else now
        self._sync = True
        self.t_last = self.t_good = now

    def force_full_search(self):
        self.lost = max(self.lost, self.p.full_after)

    def time_lost(self, now=None):
        now = pc() if now is None else now
        return 0.0 if self.lost == 0 else now - self.t_good

    def set_user_mask(self, mask):
        self.excl_user = None if mask is None else (mask > 0).astype(np.uint8) * 255

    def exclusion_total(self):
        return self.excl_user

    # ------------------------------------------------------------ small helpers
    def _ellipse(self, k):
        if k not in self._ker:
            self._ker[k] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return self._ker[k]

    def _vmax(self):
        if self.p.vmax_px_s > 0:
            return float(self.p.vmax_px_s)
        return float(getattr(self.cfg, "max_speed_um_s", 500.0)) / self.um_per_px

    def level(self):
        """The grey level below which a (blurred) pixel counts as robot."""
        p = self.p
        if p.thr_source == 1 and self.robot_int is not None:
            return int(np.clip(round(self.robot_int + p.margin), 0, 255))
        return int(np.clip(p.level, 0, 255))

    def suggest_bh_k(self):
        return int(1.8 * 2 * self.R) | 1 if self.R else self.p.bh_k

    @staticmethod
    def _below(b, level):
        if level <= 0:
            return np.zeros_like(b)
        return cv2.threshold(b, level - 1, 255, cv2.THRESH_BINARY_INV)[1]      # 255 where b < level

    def _robot_grey(self, d, b, center_win, R, mode):
        """Median blurred grey of the robot's CORE (edges are brighter and would bias it). Window coordinates."""
        bx, by, bw, bh = d["bbox"]
        if mode == "disc":                                  # merged blob: only look inside the inscribed disc
            m = np.zeros(b.shape, np.uint8)
            cv2.circle(m, (int(round(center_win[0])), int(round(center_win[1]))), max(1, int(0.5 * R)), 255, -1)
            vals = b[m > 0]
        else:
            patch = d["patch"]
            core = cv2.erode(patch, self._ellipse(max(3, int(R * 0.5)) | 1))
            if not core.any():
                core = patch
            vals = b[by:by + bh, bx:bx + bw][core > 0]
        return float(np.median(vals)) if vals.size else None

    def reset_grey(self):
        """Go back to the grey measured when the robot was learned."""
        if self.robot_int0 is not None:
            self.robot_int = self.robot_int0

    # ------------------------------------------------------------ stages 1-2
    def _prepare(self, gray, win):
        p = self.p
        H, W = gray.shape
        x0, y0, x1, y1 = win
        k = odd(p.blur_k)
        pad = (p.bh_k // 2 + 2) if p.bg_mode == 1 else 0
        px0, py0, px1, py1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        crop = gray[py0:py1, px0:px1]
        t = pc()
        bp = cv2.GaussianBlur(crop, (k, k), 0) if k >= 3 else crop
        t_blur = pc() - t
        ox, oy = x0 - px0, y0 - py0
        b = bp[oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
        dark, t_bg = None, 0.0
        if p.bg_mode == 1:
            t = pc()
            ds = max(1, int(p.bh_ds))
            if min(bp.shape) < 4 * ds:
                ds = 1
            small = cv2.resize(bp, None, fx=1.0 / ds, fy=1.0 / ds, interpolation=cv2.INTER_AREA) if ds > 1 else bp
            kk = max(3, int(p.bh_k / ds) | 1)
            bh = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, self._ellipse(kk))
            if ds > 1:
                bh = cv2.resize(bh, (bp.shape[1], bp.shape[0]), interpolation=cv2.INTER_LINEAR)
            dark = bh[oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
            t_bg = pc() - t
        return b, dark, t_blur, t_bg

    # ------------------------------------------------------------ stages 3-7 (pure: no tracker state is changed)
    def _detect(self, gray, win, ref, dbg=None):
        p = self.p
        H, W = gray.shape
        x0, y0, x1, y1 = win

        if x1 - x0 < 4 or y1 - y0 < 4:
            if dbg is not None:
                dbg.clear()
            return None, False

        ms = {}
        t_all = pc()
        b, dark, ms["blur"], ms["background"] = self._prepare(gray, win)

        t = pc()
        level = self.level()
        thr_abs = self._below(b, level)
        if p.bg_mode == 1 and dark is not None:
            thr_bh = cv2.threshold(dark, max(0, p.bh_level - 1), 255, cv2.THRESH_BINARY)[1]
            binm = cv2.bitwise_and(thr_bh, thr_abs) if p.bh_and_abs else thr_bh
        else:
            binm = thr_abs
        if self.excl_user is not None:
            binm = binm.copy()
            binm[self.excl_user[y0:y1, x0:x1] > 0] = 0
        ms["threshold"] = pc() - t

        t = pc()
        m = binm
        ko, kc = odd(p.open_k), odd(p.close_k)
        if ko >= 3:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._ellipse(ko))
        if kc >= 3:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._ellipse(kc))
        ms["morph"] = pc() - t

        t = pc()
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        A = self.A_ref
        amin = 0.0 if A is None else p.area_min_pct / 100.0 * A
        amax = 1e18 if A is None else p.area_max_pct / 100.0 * A
        floor = 6.0 if A is None else max(6.0, 0.03 * A)
        wh, ww = m.shape
        blobs, clipped = [], False
        for i in range(1, n):
            a = int(st[i, cv2.CC_STAT_AREA])
            if a < floor:
                continue
            bx, by = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
            bw, bh = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
            d = dict(i=i, area=a, bbox=(bx, by, bw, bh), cx=float(cen[i, 0]), cy=float(cen[i, 1]),
                     status="ok", solidity=1.0, mean=0.0, patch=None, contour=None)
            d["edge_win"] = (bx == 0 and x0 > 0) or (by == 0 and y0 > 0) or (bx + bw >= ww and x1 < W) or (by + bh >= wh and y1 < H)
            d["partial"] = (bx == 0 and x0 == 0) or (by == 0 and y0 == 0) or (bx + bw >= ww and x1 == W) or (by + bh >= wh and y1 == H)
            if a < amin:
                d["status"] = "small"
            elif a > amax:
                d["status"] = "big"
            elif d["edge_win"]:
                d["status"] = "clipped"
                clipped = True
            blobs.append(d)
        blobs.sort(key=lambda d: -d["area"])
        for k_, d in enumerate(blobs):
            if d["status"] != "ok":
                continue
            if k_ >= 25:
                d["status"] = "minor"
                continue
            bx, by, bw, bh = d["bbox"]
            patch = (lab[by:by + bh, bx:bx + bw] == d["i"]).astype(np.uint8) * 255
            cs, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea)
            hull = cv2.contourArea(cv2.convexHull(c))
            d["solidity"] = float(cv2.contourArea(c) / hull) if hull > 0 else 1.0
            d["mean"] = float(cv2.mean(b[by:by + bh, bx:bx + bw], mask=patch)[0])
            d["patch"], d["contour"] = patch, c
            if d["solidity"] * 100.0 < p.min_solid_pct:
                d["status"] = "shape"
        ms["blobs"] = pc() - t

        t = pc()
        cands = [d for d in blobs if d["status"] == "ok"]
        sel, found = None, None
        if cands:
            if p.select == 1:
                sel = min(cands, key=lambda d: d["mean"])
            elif p.select == 2:
                sel = max(cands, key=lambda d: d["area"])
            else:
                sel = min(cands, key=lambda d: np.hypot(d["cx"] + x0 - ref[0], d["cy"] + y0 - ref[1]))
            center, contour, R, mode = self._centre(sel, b, dark, level, x0, y0)
            found = dict(kind="partial" if sel["partial"] else "full", contour=contour, center=center,
                         R=R, area=float(sel["area"]), mode=mode,
                         grey=self._robot_grey(sel, b, center - np.array([x0, y0]), R, mode))
        ms["centre"] = pc() - t
        ms["total"] = pc() - t_all
        if dbg is not None:
            dbg.clear()
            dbg.update(win=win, ref=np.asarray(ref, float), b=b, dark=dark, thr=binm, mor=m, lab=lab, level=level,
                       blobs=blobs, sel=sel, found=found, ms={k: v * 1000.0 for k, v in ms.items()}, A_ref=A)
        return found, clipped

    def _centre(self, d, b, dark, level, x0, y0):
        p, A = self.p, self.A_ref
        bx, by, bw, bh = d["bbox"]
        patch, c = d["patch"], d["contour"]
        use_dt = p.centre_mode == 2 or (p.auto_dt and (d["solidity"] < p.dt_solid_pct / 100.0 or
                                                       (A is not None and d["area"] > p.dt_area_pct / 100.0 * A)))
        if use_dt:
            pad = cv2.copyMakeBorder(patch, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            dt = cv2.distanceTransform(pad, cv2.DIST_L2, 5)
            r = float(dt.max())
            ys, xs = np.nonzero(dt >= 0.9 * r)
            cx, cy = xs.mean() - 1 + bx + x0, ys.mean() - 1 + by + y0
            poly = cv2.ellipse2Poly((int(round(cx)), int(round(cy))), (max(1, int(round(r))),) * 2, 0, 0, 360, 10)
            return np.array([cx, cy]), poly.reshape(-1, 1, 2).astype(np.int32), r, "disc"
        cx = cy = None
        if p.centre_mode == 1:
            if dark is not None and p.bg_mode == 1:
                w = dark[by:by + bh, bx:bx + bw].astype(np.float32)
            else:
                w = np.clip(level - b[by:by + bh, bx:bx + bw].astype(np.float32), 0, None)
            mm = cv2.moments(w * (patch > 0))
            if mm["m00"] > 0:
                cx, cy = mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]
        if cx is None:
            mm = cv2.moments(patch, binaryImage=True)
            cx, cy = mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]
        center = np.array([x0 + bx + cx, y0 + by + cy])
        contour = c + np.array([[[x0 + bx, y0 + by]]], dtype=c.dtype)
        return center, contour, float(np.sqrt(d["area"] / np.pi)), "mask" if p.centre_mode == 0 else "weighted"

    # ------------------------------------------------------------ search window + preview + learn
    def _window(self, shape, ref, now, dt):
        H, W = shape
        full = (0, 0, W, H)
        if not np.all(np.isfinite(ref)):
            return full
        ref = np.clip(ref, [0, 0], [W - 1, H - 1])             # prediction may never leave the frame
        elapsed = max(now - self.t_good, dt)
        vmax = max(self._vmax(), 2.0 * float(np.linalg.norm(self.vel)))
        half = int(self.p.win_R * self.R + vmax * elapsed)
        if self.lost >= self.p.full_after or 2 * half >= 0.8 * min(H, W):
            return full
        win = (max(0, int(ref[0]) - half), max(0, int(ref[1]) - half),
               min(W, int(ref[0]) + half), min(H, int(ref[1]) + half))
        if win[2] - win[0] < 8 or win[3] - win[1] < 8:
            return full
        return win

    def preview(self, gray, dbg):
        """Run the pipeline on a frame WITHOUT touching the tracker state (used by the tuner when paused)."""
        H, W = gray.shape
        if self.valid:
            win, ref = self._window(gray.shape, self.pos, self.t_last, 1 / 30.0), self.pos
        else:
            win, ref = (0, 0, W, H), np.array([W / 2.0, H / 2.0])
        found, clipped = self._detect(gray, win, ref, dbg)
        if found is None and clipped and win != (0, 0, W, H):
            found, _ = self._detect(gray, (0, 0, W, H), ref, dbg)
        return found

    def learn(self, gray, rect, now=None):
        """rect = (x, y, w, h) box drawn around the robot. Returns (ok, message)."""
        p = self.p
        H, W = gray.shape
        x, y, w, h = [int(round(v)) for v in rect]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w < 4 or h < 4:
            return False, "box too small"
        crop = gray[y:y + h, x:x + w]
        k = odd(p.blur_k)
        g = cv2.GaussianBlur(crop, (k, k), 0) if k >= 3 else crop
        lo, hi = np.percentile(g, (2, 90))
        seed = ((g < lo + p.seed_pct / 100.0 * (hi - lo)) * 255).astype(np.uint8)
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, self._ellipse(3))
        cs, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return False, "no dark blob found in the box"
        c = max(cs, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < 10:
            return False, "dark blob in the box is tiny - draw the box tighter around the robot"
        rmask = np.zeros_like(seed)
        cv2.drawContours(rmask, [c], -1, 255, -1)
        kk = max(3, int(np.sqrt(area / np.pi) * 0.5)) | 1
        core = cv2.erode(rmask, self._ellipse(kk))
        core = core if core.any() else rmask
        self.robot_int = float(np.median(g[core > 0]))
        self.robot_int0 = self.robot_int
        mc = cv2.moments(c)
        cen = np.array([mc["m10"] / mc["m00"] + x, mc["m01"] / mc["m00"] + y])
        ix0, iy0, ix1, iy1 = max(0, x - w), max(0, y - h), min(W, x + 2 * w), min(H, y + 2 * h)
        self.bg_robot = float(np.percentile(gray[iy0:iy1, ix0:ix1], 90))
        if self.bg_robot - self.robot_int < 20:
            return False, (f"robot (grey {self.robot_int:.0f}) is not much darker than its surroundings "
                           f"({self.bg_robot:.0f}) - more light / lower exposure")
        # measure the robot with the REAL pipeline, so A_ref matches what step() will see
        self.A_ref = None
        found, _ = self._detect(gray, (ix0, iy0, ix1, iy1), cen)
        note = ""
        if found is not None:
            self.A_ref, cen, cont = found["area"], found["center"], found["contour"]
        else:
            self.A_ref, cont = float(area), c + np.array([[[x, y]]], dtype=c.dtype)
            note = " [pipeline found nothing in the box: using the dark seed - check threshold]"
        self.R = float(np.sqrt(self.A_ref / np.pi))
        self.diameter_um = 2 * self.R * self.um_per_px
        self.contour0 = cont
        self.pos, self.vel, self.prev_meas, self.lost = cen.copy(), np.zeros(2), None, 0
        now = pc() if now is None else now
        self.t_last = self.t_good = now
        self.valid = True
        self.info = (f"learned: diameter={self.diameter_um:.0f} um ({2 * self.R:.1f} px), robot grey={self.robot_int:.0f}, "
                     f"level={self.level()}, area={self.A_ref:.0f}px{note}")
        return True, self.info

    def remeasure(self, gray):
        """Re-measure A_ref / R from the blob at the current position with the CURRENT parameters (area gates off)."""
        if not self.valid:
            return False, "learn the robot first"
        H, W = gray.shape
        r = int(3 * self.R) + 5
        win = (max(0, int(self.pos[0]) - r), max(0, int(self.pos[1]) - r), min(W, int(self.pos[0]) + r), min(H, int(self.pos[1]) + r))
        keep, self.A_ref = self.A_ref, None
        found, _ = self._detect(gray, win, self.pos)
        if found is None:
            self.A_ref = keep
            return False, "no blob at the current position with the current parameters"
        self.A_ref, self.R = found["area"], float(np.sqrt(found["area"] / np.pi))
        self.pos, self.contour0 = found["center"].copy(), found["contour"]
        return True, f"A_ref = {self.A_ref:.0f}px (R = {self.R:.1f}px)"

    # ------------------------------------------------------------ per frame
    def step(self, gray, now=None, dbg=None):
        """gray: uint8 grayscale frame -> result dict (same keys as FastTracker) or None."""
        if not self.valid:
            return None
        p = self.p
        now = pc() if now is None else now
        if self._sync:
            self.t_last = self.t_good = now
            self._sync = False
        H, W = gray.shape
        if now < self.t_last:
            self.t_last = self.t_good = now
        dt = float(np.clip(now - self.t_last, 1e-3, 0.5))
        ref = self.pos + self.vel * dt if self.lost == 0 else self.pos.copy()
        win = self._window(gray.shape, ref, now, dt)
        found, clipped = self._detect(gray, win, ref, dbg)
        if found is None and clipped and win != (0, 0, W, H):
            win = (0, 0, W, H)
            found, _ = self._detect(gray, win, ref, dbg)

        out = None
        if found is None:
            self.lost += 1
            self.vel = np.zeros(2)                     # never coast: stay at the last confirmed spot
        else:
            center = found["center"]
            if (p.adapt_pct > 0 and self.lost == 0 and found["kind"] == "full"
                    and found.get("grey") is not None and self.robot_int is not None):
                d_ = p.adapt_pct / 100.0 * (found["grey"] - self.robot_int)
                self.robot_int += float(np.clip(d_, -p.adapt_max, p.adapt_max))
            raw_v = np.zeros(2)
            if self.lost == 0:
                al, be = p.alpha_pct / 100.0, p.beta_pct / 100.0
                pred = self.pos + self.vel * dt
                resid = center - pred
                self.pos = pred + al * resid
                self.vel = self.vel + be * resid / dt
                vcap = 3.0 * self._vmax()
                sp = float(np.linalg.norm(self.vel))
                if sp > vcap:
                    self.vel *= vcap / sp
                if self.prev_meas is not None:
                    raw_v = (center - self.prev_meas) / dt
            else:
                self.pos, self.vel = center.copy(), np.zeros(2)
            self.prev_meas = center.copy()
            self.lost = 0
            self.t_good = now
            upp = self.um_per_px
            cc = found["contour"].reshape(-1, 2)
            n = int(getattr(self.cfg, "boundary_points", 12))
            boundary = cc[np.linspace(0, len(cc) - 1, n).astype(int)]
            v_um = self.vel * upp
            out = dict(kind=found["kind"], contour=found["contour"], center=center.copy(), R=found["R"],
                       center_um=center * upp, R_um=found["R"] * upp, boundary=boundary,
                       vel_um_s=v_um, speed_um_s=float(np.linalg.norm(v_um)), vel_raw_um_s=raw_v * upp,
                       window=win, t=now, drift=0, area=found["area"], mode=found["mode"])
        self.t_last = now
        return out
