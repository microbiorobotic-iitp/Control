"""
FastTracker - dark-blob tracker built for speed.

IDEA: do all the thinking ONCE (learn()), then every frame is just
        crop -> blur -> ONE per-pixel compare against a threshold map -> contour -> centroid.
learn() builds a uint8 threshold map T(x,y):
        T = local_background(x,y) * (1 - thr_frac*(1 - robot_dark/robot_bg))
  - local_background is estimated WITH THE ROBOT AND STATIC DARK THINGS MASKED OUT (normalised convolution),
    so the robot never has to be removed from the workspace.
  - excluded pixels (user mask + every other dark blob seen while learning = static) get T = 0, which can
    never be "darker than T", so they disappear from the frame without any per-frame masking cost.
  - the threshold sits half-way between background and robot darkness (half-max edge) => unbiased size.
Per frame there is no shape/circularity comparison, only an area sanity gate.

API compatible with the old tracker: step(gray) -> dict(kind, contour, center, R, ...) or None,
time_lost(), reset_clock().   center / R are in PIXELS; *_um keys are in micrometres.
"""
import time

import cv2
import numpy as np

from benchmark import NullTimer
from tracker_config import Cfg

pc = time.perf_counter


def fit_circle_fixed_radius(pts, R, c0, iters=20):
    c = np.array(c0, float)
    for _ in range(iters):
        d = pts - c
        r = np.linalg.norm(d, axis=1) + 1e-9
        J = -d / r[:, None]
        step, *_ = np.linalg.lstsq(J, -(r - R), rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-3:
            break
    rms = float(np.sqrt(np.mean((np.linalg.norm(pts - c, axis=1) - R) ** 2)))
    return c, rms


def _filled(shape, contour):
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, [contour], -1, 255, -1)
    return m


class FastTracker:
    def __init__(self, um_per_px, cfg=None, timer=None):
        self.cfg = cfg or Cfg()
        self.um_per_px = float(um_per_px)
        self.tm = timer or NullTimer()
        self.rng = np.random.default_rng(0)
        self.excl_user = None        # uint8 255 = excluded by the user
        self.excl_auto = None        # uint8 255 = excluded automatically (static dark blobs)
        self.T_base = self.T = None
        self.contour0 = None
        self.valid = False
        self.info = ""
        self.last_shift = 0.0
        self.drift = 0
        self.ref0 = None
        self._bgc = None
        self.bg_msg = None
        self.collect_ns = 0
        self._sync = False 

    # ------------------------------------------------------------------ state helpers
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
        self.lost = max(self.lost, self.cfg.full_search_after)

    def time_lost(self, now=None):
        now = pc() if now is None else now
        return 0.0 if self.lost == 0 else now - self.t_good

    def set_user_mask(self, mask):
        """mask: uint8, 255 = never look here. Cheap: can be changed any time, even while tracking."""
        self.excl_user = None if mask is None else (mask > 0).astype(np.uint8) * 255
        self._compose()

    def _compose(self):
        if self.T_base is None:
            return
        T = self.T_base.copy()
        for m in (self.excl_user, self.excl_auto):
            if m is not None:
                T[m > 0] = 0
        self.T = T

    def exclusion_total(self):
        parts = [m for m in (self.excl_user, self.excl_auto) if m is not None]
        return np.maximum.reduce(parts) if parts else None

    # ------------------------------------------------------------------ learning (slow part, once)
    def _robot_contour(self, g, rect):
        x, y, w, h = [int(v) for v in rect]
        crop = g[y:y + h, x:x + w]
        lo, hi = np.percentile(crop, (2, 90))
        m = ((crop < lo + self.cfg.seed_frac * (hi - lo)) * 255).astype(np.uint8)   # robot = darkest part only
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea) if cs else None
        if c is not None:
            a, p = cv2.contourArea(c), cv2.arcLength(c, True)
            if p > 0 and (not self.cfg.assume_disc or 4 * np.pi * a / p ** 2 >= 0.88):             # round enough: trust it
                return c + np.array([[[x, y]]], dtype=c.dtype)
        # not round (cell attached) -> robot is a disc: find it with a Hough circle inside the box
                # not round (cell attached) -> robot is the thickest part of the blob: largest inscribed circle
        if c is None:
            return None
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        _, r, _, (cx, cy) = cv2.minMaxLoc(dt)
        if r < 3:
            return c + np.array([[[x, y]]], dtype=c.dtype)
        poly = cv2.ellipse2Poly((int(cx + x), int(cy + y)), (int(round(r)),) * 2, 0, 0, 360, 5)
        return poly.reshape(-1, 1, 2).astype(np.int32)

    def _disc_refine(self, cf, ref):
        """cf: blob contour in full-frame coords. -> (center, rms, arc_fraction) or None."""
        R = self.R
        pts = cf.reshape(-1, 2).astype(np.float32)
        x0, y0 = (pts.min(0) - 2).astype(int)
        x1, y1 = (pts.max(0) + 3).astype(int)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(m, [cf], -1, 255, -1, offset=(-int(x0), -int(y0)))
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        ys, xs = np.nonzero(dt >= 0.8 * R)
        if len(xs) == 0:
            return None
        i = np.argmin((xs + x0 - ref[0]) ** 2 + (ys + y0 - ref[1]) ** 2)   # disc nearest the prediction
        cen = np.array([xs[i] + x0, ys[i] + y0], float)
        for _ in range(3):
            inl = np.abs(np.linalg.norm(pts - cen, axis=1) - R) < 0.12 * R   # contact edge = outliers
            if inl.sum() < 8:
                return None
            cen, rms = fit_circle_fixed_radius(pts[inl].astype(float), R, cen)
        ang = np.arctan2(pts[inl, 1] - cen[1], pts[inl, 0] - cen[0])
        arc = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 12).astype(int))) / 12.0
        return cen, rms, arc

    def _estimate_bg(self, g, excluded, R):
        """Smooth local background, ignoring `excluded` pixels (normalised convolution at reduced size)."""
        H, W = g.shape
        s = 4 if min(H, W) >= 480 else 2
        sw, sh = max(1, W // s), max(1, H // s)
        small = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ex = cv2.resize(excluded, (sw, sh), interpolation=cv2.INTER_AREA)
        valid = (ex < 100).astype(np.float32)
        sigma = float(np.clip(self.cfg.bg_sigma_diams * 2 * R / s, 4, 80))
        num = cv2.GaussianBlur(small * valid, (0, 0), sigma)
        den = cv2.GaussianBlur(valid, (0, 0), sigma)
        fallback = float(np.median(small[valid > 0])) if valid.any() else 128.0
        bg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fallback).astype(np.float32)
        return cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)

    def learn(self, gray, rect, now=None):
        """gray: raw grayscale frame; rect: (x, y, w, h) box the user drew around the robot.
        Returns (ok, message)."""
        cfg = self.cfg
        H, W = gray.shape
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        c = self._robot_contour(g, rect)
        if c is None:
            return False, "no dark blob found in the box"
        area = cv2.contourArea(c)
        if area < 12:
            return False, "blob in the box is tiny - draw the box tighter around the robot"
        R = float(np.sqrt(area / np.pi))
        self.R, self.A_ref = R, area                      # provisional values needed by the edge refinement
        mc = cv2.moments(c)
        e = self._edge_fit(gray, np.array([mc["m10"] / mc["m00"], mc["m01"] / mc["m00"]]), c, wide=True) if cfg.edge_fit else None
        if e is not None:
            c = e[1]
            area = cv2.contourArea(c)
            R = float(np.sqrt(area / np.pi))
        rmask = _filled(g.shape, c)
        k = max(3, int(R * 0.5)) | 1
        core = cv2.erode(rmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        core = core if core.any() else rmask
        robot_int = float(np.median(g[core > 0]))
        m = cv2.moments(c)
        cen = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        kd = int(2 * R * 0.6) | 1
        robot_dil = cv2.dilate(rmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
        user = self.excl_user if self.excl_user is not None else np.zeros_like(rmask)
        auto = np.zeros_like(rmask)

        for p in range(max(1, cfg.bg_passes)):
            bg = self._estimate_bg(g, np.maximum.reduce([user, auto, robot_dil]), R)
            bg_robot = float(np.median(bg[core > 0]))
            if bg_robot - robot_int < 1.5 * cfg.min_margin:
                return False, (f"robot is not dark enough vs. its surroundings "
                               f"({bg_robot - robot_int:.0f} grey levels). Increase light / lower exposure")
            ratio = max(robot_int, 1.0) / bg_robot
            T = bg * (1.0 - cfg.thr_frac * (1.0 - ratio))
            T = np.minimum(T, bg - cfg.min_margin)
            T = np.minimum(T, robot_int + cfg.abs_frac * (bg_robot - robot_int))   # absolute darkness cap
            if cfg.auto_exclude and p < cfg.bg_passes - 1:
                T_ex = np.minimum(bg * (1.0 - cfg.excl_frac * (1.0 - ratio)), bg - cfg.min_margin)
                dark = ((g < T_ex) & (user == 0)).astype(np.uint8)
                n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
                ids = np.bincount(lab[core > 0].ravel(), minlength=n)
                robot_lab = int(np.argmax(ids[1:]) + 1) if ids[1:].any() else -1
                keep = st[:, cv2.CC_STAT_AREA] >= 0.1 * area
                keep[0] = False
                if robot_lab > 0:
                    keep[robot_lab] = False
                auto = np.maximum(auto, (keep[lab]).astype(np.uint8) * 255)
                gk = cfg.auto_exclude_grow_px * 2 + 1
                auto = cv2.dilate(auto, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk)))
                auto[robot_dil > 0] = 0

        self.bg_smooth, self.ratio = bg, ratio
        self.excl_auto = auto if auto.any() else None
        self.T_base = np.clip(T, 0, 255).astype(np.uint8)
        self._compose()

        # reference pixels for global-brightness drift compensation
        ok = (self.T > 0) & (robot_dil == 0)
        ys, xs = np.nonzero(ok[::6, ::6])
        if len(ys) > 400:
            sel = self.rng.choice(len(ys), 400, replace=False)
            ys, xs = ys[sel], xs[sel]
        self.ref_ys, self.ref_xs = ys * 6, xs * 6
        self.ref0 = float(np.median(gray[self.ref_ys, self.ref_xs])) if len(ys) else None

        self.R, self.A_ref = R, area
        self.R_est = R
        self.robot_int, self.bg_robot = robot_int, bg_robot
        self.diameter_um = 2 * R * self.um_per_px
        self.contour0 = c
        self.pos, self.vel, self.prev_meas = cen, np.zeros(2), None
        self.lost = 0
        now = pc() if now is None else now
        self.t_last = self.t_good = now
        self.valid = True
        self.info = (f"learned: diameter={self.diameter_um:.0f} um ({2 * R:.1f} px), robot grey={robot_int:.0f}, "
                     f"threshold ~{float(np.median(T[core > 0])):.0f}, bg={bg_robot:.0f}, ratio={ratio:.2f}, ref0={self.ref0} "
                     f"| auto-excluded {'yes' if self.excl_auto is not None else 'none'}")
        return True, self.info

    # ------------------------------------------------------------------ optional: exact static background
    # The robot never has to be removed: while it MOVES for ~1.5 s, the per-pixel temporal median of the
    # frames is a robot-free background (walls and shadows exactly as they are). The threshold map is then
    # rebuilt from it, which also lets the robot cross shadows. Tracking keeps running while collecting.
    def start_bg_collect(self, n=45):
        self._bgc = dict(n=n, frames=[], contours=[], centers=[], steps=0)
        self.bg_msg = None

    @property
    def collecting(self):
        return self._bgc is not None

    @property
    def bg_progress(self):
        return (len(self._bgc["frames"]), self._bgc["n"]) if self._bgc else (0, 0)

    def _bg_collect(self, gray, out):
        b = self._bgc
        b["steps"] += 1
        if out is not None and out["kind"] == "full":
            k = self.cfg.blur_k          # MUST match the live path or sharp static edges leave residuals
            b["frames"].append(cv2.GaussianBlur(gray, (k, k), 0) if k >= 3 else gray.copy())
            b["contours"].append(out["contour"])
            b["centers"].append(out["center"])
        if len(b["frames"]) >= b["n"] or b["steps"] > 4 * b["n"]:
            self.bg_msg = self._finish_bg_collect()

    def _finish_bg_collect(self):
        b, self._bgc = self._bgc, None
        n = len(b["frames"])
        if n < 10:
            return False, "background refine: robot was found in too few frames"
        extent = float(np.ptp(np.array(b["centers"]), axis=0).max())
        if extent < 6 * self.R:
            return False, (f"background refine: robot only moved {extent:.0f}px (< 3 diameters) - "
                           f"move it around during collection and press B again")
        med = np.median(np.stack(b["frames"]), axis=0).astype(np.float32)
        cover = np.zeros(med.shape, np.uint16)
        for c in b["contours"]:
            bx, by, bw, bh = cv2.boundingRect(c)
            patch = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(patch, [c], -1, 1, -1, offset=(-bx, -by))
            cover[by:by + bh, bx:bx + bw] += patch
        contam = cv2.dilate((cover > 0.4 * n).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        med = np.where(contam, self.bg_smooth, med)          # pixels the robot sat on: use the smooth estimate
        T = med * (1.0 - self.cfg.thr_frac * (1.0 - self.ratio))
        T = np.minimum(T, self.robot_int + self.cfg.abs_frac * (self.bg_robot - self.robot_int))
        self.T_base = np.clip(T, 0, 255).astype(np.uint8)
        self.excl_auto = None                                # static things are now in the background itself
        self._compose()
        return True, (f"background refined from {n} frames (robot travelled {extent:.0f}px); "
                      f"{100 * contam.mean():.2f}% of pixels were robot-contaminated and filled")

    # ------------------------------------------------------------------ per frame (fast part)
    def _search(self, gray, x0, y0, x1, y1, shift, ref):
        cfg, tm = self.cfg, self.tm
        H, W = gray.shape
        crop = gray[y0:y1, x0:x1]
        b = cv2.GaussianBlur(crop, (cfg.blur_k, cfg.blur_k), 0) if cfg.blur_k >= 3 else crop
        if shift:
            b = cv2.add(b, shift)
        tm.lap("blur")
        Tc = self.T[y0:y1, x0:x1]
        m = cv2.compare(b, Tc, cv2.CMP_LT)
        tm.lap("threshold")
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        tm.lap("contours")
        wh, ww = crop.shape
        A = self.A_ref
        cands, clipped = [], False
        span = max(self.bg_robot - self.robot_int, 1.0)
        for c in cs:
            a = cv2.contourArea(c)
            if a < cfg.partial_min_frac * A or a > cfg.area_max_frac * A:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if (bx == 0 and x0 > 0) or (by == 0 and y0 > 0) or (bx + bw >= ww and x1 < W) or (by + bh >= wh and y1 < H):
                clipped = True                              # cut by the search window only
                continue
            frame_edge = (bx == 0 and x0 == 0) or (by == 0 and y0 == 0) or (bx + bw >= ww and x1 == W) or (by + bh >= wh and y1 == H)
            if not frame_edge and a < cfg.area_min_frac * A:
                continue

            m_c = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(m_c, [c], -1, 1, -1, offset=(-bx, -by))
            vals = b[by:by + bh, bx:bx + bw][m_c > 0]
            if vals.size == 0:
                continue
            core_v = float(np.percentile(vals, 10))
            bg_c = float(self.bg_smooth[y0 + by + bh // 2, x0 + bx + bw // 2])
            if (bg_c - core_v) / max(bg_c - self.robot_int, 1.0) < cfg.min_contrast:
                continue                                  # grey shadow, not the robot's dark core
            if core_v > self.robot_int + cfg.max_core_frac * span:
                continue                                  # NEW: not black enough in absolute terms
            cands.append((a, c, (bx, by, bw, bh), frame_edge, core_v))

        if not cands:
            tm.lap("select")
            return None, clipped
        if len(cands) > 1:                                  # several blobs: blend nearness and darkness
            def score(t):
                bx, by, bw, bh = t[2]
                d = np.hypot(x0 + bx + bw / 2 - ref[0], y0 + by + bh / 2 - ref[1]) / (4 * self.R)
                return d + 2.0 * (t[4] - self.robot_int) / span
            cands.sort(key=score)
        a, c, (bx, by, bw, bh), frame_edge, _ = cands[0]
        tm.lap("select")

        if not frame_edge:
            cf = c + np.array([[[x0, y0]]], dtype=c.dtype)
            hull = cv2.contourArea(cv2.convexHull(c))
            if cfg.assume_disc and (a > 1.15 * A or (hull > 0 and a / hull < 0.95)):   # merged / non-round blob          # merged / non-round blob
                r = self._disc_refine(cf, ref)
                if r is not None and r[1] < 0.08 * self.R and r[2] >= 0.4:
                    cx, cy = r[0]
                    poly = cv2.ellipse2Poly((int(round(cx)), int(round(cy))), (int(round(self.R)),) * 2, 0, 0, 360, 10)
                    return dict(kind="full", contour=poly.reshape(-1, 1, 2).astype(np.int32),
                                center=r[0], R=self.R), clipped

            # sub-pixel centre: darkness-weighted centroid inside the blob
            xa, ya, xb, yb = max(bx - 1, 0), max(by - 1, 0), min(bx + bw + 1, ww), min(by + bh + 1, wh)
            roi = b[ya:yb, xa:xb]
            buf = np.zeros(roi.shape, np.uint8)
            cv2.drawContours(buf, [c], -1, 1, -1, offset=(-xa, -ya))

            # shadow rejection: re-threshold at the robot's OWN current darkness
            dark_now = float(np.percentile(roi[buf > 0], 10))
            bg_loc = float(np.median(self.bg_smooth[y0 + ya:y0 + yb, x0 + xa:x0 + xb]))
            T_t = dark_now + cfg.tight_frac * (bg_loc - dark_now)
            T_t = min(T_t, self.robot_int + cfg.abs_frac * span)
            core = ((roi < T_t) & (buf > 0)).astype(np.uint8)
            n_c, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
            tight = None
            if n_c > 1:
                i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                if st[i, cv2.CC_STAT_AREA] >= cfg.tight_min_frac * A:
                    tight = (lab == i).astype(np.uint8)

            c_out = c
            if tight is not None:
                wt = np.clip(T_t - roi.astype(np.float32), 0, None) * tight
                mm = cv2.moments(wt)
                center = np.array([x0 + xa + mm["m10"] / mm["m00"], y0 + ya + mm["m01"] / mm["m00"]])
                tcs, _ = cv2.findContours(tight, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c_out = max(tcs, key=cv2.contourArea) + np.array([[[xa, ya]]], dtype=c.dtype)
                kind, R = "full", self.R
            else:                                            # fallback: old behaviour
                w = cv2.subtract(Tc[ya:yb, xa:xb], roi) * buf
                mm = cv2.moments(w)
                if mm["m00"] > 0:
                    center = np.array([x0 + xa + mm["m10"] / mm["m00"], y0 + ya + mm["m01"] / mm["m00"]])
                else:
                    mc = cv2.moments(c)
                    center = np.array([x0 + mc["m10"] / mc["m00"], y0 + mc["m01"] / mc["m00"]])
                kind, R = "full", float(np.sqrt(a / np.pi))
        else:
            c_out = c
            pts = c.reshape(-1, 2).astype(float) + [x0, y0]
            free = pts[(pts[:, 0] >= 2) & (pts[:, 0] <= W - 3) & (pts[:, 1] >= 2) & (pts[:, 1] <= H - 3)]
            if len(free) < 8:
                tm.lap("centroid")
                return None, clipped
            center, rms = fit_circle_fixed_radius(free, self.R, ref)
            if rms > 0.15 * self.R:
                tm.lap("centroid")
                return None, clipped
            kind, R = "partial", self.R
        tm.lap("centroid")
        return dict(kind=kind, contour=c_out + np.array([[[x0, y0]]], dtype=c.dtype), center=center, R=R), clipped

    def step(self, gray, now=None):
        """gray: raw uint8 grayscale frame.  Returns dict or None (robot not found)."""
        if not self.valid:
            return None
        cfg, tm = self.cfg, self.tm
        t_start = time.perf_counter_ns()
        now = pc() if now is None else now
        if self._sync:              # <-- add these 3 lines
            self.t_last = self.t_good = now
            self._sync = False
        H, W = gray.shape
        if now < self.t_last:                                # video looped / clock reset
            self.t_last = self.t_good = now
        dt = float(np.clip(now - self.t_last, 1e-3, 0.5))
        ref = self.pos + self.vel * dt if self.lost == 0 else self.pos.copy()
        elapsed = max(now - self.t_good, dt)
        vmax = max(cfg.max_speed_um_s / self.um_per_px, 2.0 * float(np.linalg.norm(self.vel)))
        half = int(cfg.win_R_factor * self.R + vmax * elapsed)
        full = self.lost >= cfg.full_search_after or 2 * half >= 0.8 * min(H, W)
        if full:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0 = max(0, int(ref[0]) - half), max(0, int(ref[1]) - half)
            x1, y1 = min(W, int(ref[0]) + half), min(H, int(ref[1]) + half)
        shift = 0
        if cfg.drift_comp and self.ref0 is not None:
            shift = int(np.clip(round(self.ref0 - float(np.median(gray[self.ref_ys, self.ref_xs]))), -60, 60))
            self.drift = shift
        tm.lap("drift")

        found, clipped = self._search(gray, x0, y0, x1, y1, shift, ref)
        if found is None and clipped and not full:           # robot is bigger than the window -> whole frame
            found, _ = self._search(gray, 0, 0, W, H, shift, ref)
            x0, y0, x1, y1 = 0, 0, W, H

        if found is not None and found["kind"] == "full" and cfg.edge_fit:
            t_e = time.perf_counter_ns()
            e = self._edge_fit(gray, found["center"], found["contour"])     # <-- only this line changes (added found["contour"])
            tm.add("edge_fit", time.perf_counter_ns() - t_e)
            found["edge"] = e is not None
            if e is not None:
                found["center"], found["contour"], found["R"] = e

        out = None
        if found is None:
            self.lost += 1
            self.vel = np.zeros(2)                           # never coast: stay at last confirmed spot
        else:
            center = found["center"]
            raw_v = np.zeros(2)
            if self.lost == 0:
                pred = self.pos + self.vel * dt
                resid = center - pred
                al, be = (cfg.alpha, cfg.beta) if found.get("edge") else (0.4, 0.1)
                self.pos = pred + al * resid
                self.vel = self.vel + be * resid / dt
                if self.prev_meas is not None:
                    raw_v = (center - self.prev_meas) / dt
            else:
                self.pos, self.vel = center.copy(), np.zeros(2)
            self.prev_meas = center.copy()
            self.lost = 0
            self.t_good = now
            upp = self.um_per_px
            n = cfg.boundary_points
            cc = found["contour"].reshape(-1, 2)
            boundary = cc[np.linspace(0, len(cc) - 1, n).astype(int)]
            v_um = self.vel * upp
            out = dict(kind=found["kind"], contour=found["contour"], center=center.copy(), R=found["R"],
                       center_um=center * upp, R_um=found["R"] * upp, boundary=boundary,
                       vel_um_s=v_um, speed_um_s=float(np.linalg.norm(v_um)),
                       vel_raw_um_s=raw_v * upp, window=(x0, y0, x1, y1), t=now, drift=shift)
        self.t_last = now
        tm.lap("update")
        tm.add("TRACKER_TOTAL", time.perf_counter_ns() - t_start)
        self.collect_ns = 0
        if self._bgc is not None:
            t_c = time.perf_counter_ns()
            self._bg_collect(gray, out)
            self.collect_ns = time.perf_counter_ns() - t_c
            tm.add("bg_collect", self.collect_ns)
        return out

    def diagnose(self, gray):
        cfg = self.cfg
        b = cv2.GaussianBlur(gray, (cfg.blur_k, cfg.blur_k), 0) if cfg.blur_k >= 3 else gray
        shift = 0
        if cfg.drift_comp and self.ref0 is not None:
            shift = int(np.clip(round(self.ref0 - float(np.median(gray[self.ref_ys, self.ref_xs]))), -60, 60))
            if shift:
                b = cv2.add(b, shift)
        d = np.where(self.T > 0, b.astype(np.int16), 999)
        y, x = np.unravel_index(np.argmin(d), d.shape)
        print(f"[diag] drift shift={shift:+d}  A_ref={self.A_ref:.0f}px  area gate {cfg.area_min_frac * self.A_ref:.0f}..{cfg.area_max_frac * self.A_ref:.0f}px")
        print(f"[diag] darkest non-excluded pixel at ({x},{y}): blurred={b[y, x]}  T={self.T[y, x]}  bg={self.bg_smooth[y, x]:.0f}")
        m = cv2.compare(b, self.T, cv2.CMP_LT)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        blobs = sorted(((int(st[i, cv2.CC_STAT_AREA]), tuple(cen[i].astype(int))) for i in range(1, n)), reverse=True)[:5]
        print("[diag] biggest blobs below T (area, centre):", blobs)


    def _edge_fit(self, gray, c0, cont, wide=False):
        """Shape-agnostic boundary: per ray, walk OUTWARD from the robot core and take the first rise above
        D + frac*(B-D) (D = robot darkness now, B = bright level now), refined to the steepest slope nearby.
        Grey shadow sits above that level, so it ends the robot instead of extending it.
        Returns (centroid, contour, equivalent_radius) or None."""
        cfg = self.cfg
        H, W = gray.shape
        n, step, R0 = cfg.edge_rays, 0.5, self.R
        h = int(2.6 * R0) + 4
        x0, y0 = int(round(c0[0])) - h, int(round(c0[1])) - h
        if x0 < 0 or y0 < 0 or x0 + 2 * h > W or y0 + 2 * h > H:
            return None
        roi = gray[y0:y0 + 2 * h, x0:x0 + 2 * h].astype(np.float32)
        if cfg.edge_blur >= 3:
            roi = cv2.GaussianBlur(roi, (cfg.edge_blur, cfg.edge_blur), 0)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        idx = np.arange(n)
        c0 = np.asarray(c0, np.float64)

        # prior radius per ray (only used to reject crossings that are clearly in the wrong place)
        d = cont.reshape(-1, 2).astype(np.float64) - c0
        bi = np.rint(np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi) / (2 * np.pi) * n).astype(int) % n
        r_p = np.zeros(n)
        np.maximum.at(r_p, bi, np.hypot(d[:, 0], d[:, 1]))
        have = r_p > 0
        if wide or have.sum() < n // 2:
            r_p[:] = R0
        else:
            r_p = np.interp(idx, idx[have], r_p[have], period=n)
        if wide:
            lo = np.full(n, 0.3 * R0); hi = np.full(n, 1.9 * R0)
        else:
            lo = r_p - max(2.5, cfg.edge_win_in * R0)
            hi = r_p + max(3.5, cfg.edge_win_out * R0)

        rr = np.arange(0.4 * R0, 2.4 * R0 + step, step, dtype=np.float32)
        prof = cv2.remap(roi, (c0[0] - x0 + ca[:, None] * rr[None, :]).astype(np.float32),
                         (c0[1] - y0 + sa[:, None] * rr[None, :]).astype(np.float32), cv2.INTER_LINEAR)

        # levels of THIS frame
        n_in = max(2, int(0.3 * R0 / step))
        D = float(np.percentile(prof[:, :n_in], 10))               # robot darkness now
        B = float(np.percentile(roi, 90))                          # bright level now
        C = B - D
        if C < 20:
            return None
        T = D + (cfg.learn_edge_frac if wide else cfg.edge_level_frac) * C
        above = prof > T
        a2 = above[:, :-1] & above[:, 1:]                          # sustained rise (2 samples)
        j = np.argmax(a2, axis=1)                                  # FIRST one walking outward
        has = a2[idx, j] & ~above[:, 0] & (j >= 1)
        jm = np.maximum(j - 1, 0)
        r_x = rr[jm] + (T - prof[idx, jm]) / (prof[idx, j] - prof[idx, jm] + 1e-6) * step
        has &= (r_x >= lo) & (r_x <= hi)

        # refine to the steepest slope within +-1.5 px of the crossing
        g = prof[:, 2:] - prof[:, :-2]
        r_mid = rr[1:-1]
        kc = np.clip(j - 1, 1, g.shape[1] - 2)
        ks = np.clip(kc[:, None] + np.arange(-3, 4)[None, :], 1, g.shape[1] - 2)
        kk = ks[idx, np.argmax(g[idx[:, None], ks], axis=1)]
        g0, g1, g2 = g[idx, kk - 1], g[idx, kk], g[idx, kk + 1]
        den = g0 - 2 * g1 + g2
        okd = np.abs(den) > 1e-6
        off = np.where(okd, np.clip(0.5 * (g0 - g2) / np.where(okd, den, 1.0), -1, 1), 0.0)
        r_e = r_mid[kk] + off * step
        good = has & (g1 > cfg.edge_min_frac * C)
        if good.sum() < 0.6 * n:
            return None
        r_e = np.interp(idx, idx[good], r_e[good], period=n)       # bridge rays with no edge
        med = np.median(np.stack([np.roll(r_e, s) for s in (-2, -1, 0, 1, 2)]), axis=0)
        r_e = np.where(np.abs(r_e - med) > max(2.0, 0.15 * R0), med, r_e)   # reject isolated outlier rays

        poly = np.stack([c0[0] + r_e * ca, c0[1] + r_e * sa], 1).astype(np.float32).reshape(-1, 1, 2)
        mm = cv2.moments(poly)
        area = abs(mm["m00"])
        if area < 1.0:
            return None
        cen = np.array([mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]])
        if not (0.4 * self.A_ref <= area <= 3.0 * self.A_ref) or np.linalg.norm(cen - c0) > 0.8 * R0:
            return None
        return cen, np.round(poly).astype(np.int32), float(np.sqrt(area / np.pi))