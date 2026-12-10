"""
live_tune.py - tuner sidebar drawn INSIDE the live window. Never locked.
  T / Tab  show or hide the sidebar (anywhere a tracker exists)
All edits go straight into tracker.p. Every change is returned by pop_log() so navigate.py can write it into events.csv.
CPU-heavy parameters (blur/open/close) are auto-reverted if the tracker gets clearly slower.
"""
import time
from collections import deque
from dataclasses import asdict, fields

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
pc = time.perf_counter

# (key, label, lo, hi, cpu_cost, choices)
TABS = [
    ("Detect", [
        ("margin", "Margin over robot grey", 0, 120, False, None),
        ("thr_source", "Threshold source", 0, 1, False, ["fixed level", "robot grey + margin"]),
        ("level", "Fixed level (source = fixed)", 0, 255, False, None),
        ("adapt_pct", "Grey adaptation  % per frame", 0, 100, False, None),
        ("adapt_max", "Adaptation max step / frame", 1, 20, False, None)]),
    ("Morph", [
        ("blur_k", "Blur kernel  (off / odd px)", 0, 15, True, None),
        ("open_k", "Open kernel  (removes specks)", 0, 25, True, None),
        ("close_k", "Close kernel  (fills holes)", 0, 25, True, None)]),
    ("Blobs", [
        ("area_min_pct", "Min area  % of learned", 0, 200, False, None),
        ("area_max_pct", "Max area  % of learned", 50, 600, False, None),
        ("min_solid_pct", "Min solidity  %", 0, 100, False, None),
        ("select", "Pick blob", 0, 2, False, ["nearest", "darkest", "largest"]),
        ("centre_mode", "Centre", 0, 2, False, ["mask", "weighted", "disc"]),
        ("auto_dt", "Auto disc when merged", 0, 1, False, ["off", "on"]),
        ("dt_solid_pct", "  disc if solidity below %", 50, 100, False, None),
        ("dt_area_pct", "  disc if area above %", 100, 400, False, None)]),
    ("Track", [
        ("alpha_pct", "Position gain alpha %", 5, 100, False, None),
        ("beta_pct", "Velocity gain beta %", 0, 100, False, None),
        ("full_after", "Lost frames -> full search", 1, 30, False, None)]),
]
BUTTONS = [("Re-measure area", "remeasure"), ("Reset grey", "grey"), ("Revert all", "revert"), ("Save JSON", "save")]
KERNEL_KEYS = ("blur_k", "open_k", "close_k")

C_BG, C_CARD, C_CARD2 = (30, 27, 25), (48, 43, 40), (66, 60, 56)
C_TXT, C_DIM = (235, 235, 235), (150, 150, 150)
C_ACC, C_OK, C_WARN, C_BAD = (235, 175, 70), (110, 205, 90), (60, 170, 255), (80, 80, 240)


def _txt(img, s, org, sc=0.45, col=C_TXT, th=1, right=False):
    x, y = org
    if right:
        x -= cv2.getTextSize(s, FONT, sc, th)[0][0]
    cv2.putText(img, s, (int(x), int(y)), FONT, sc, col, th, cv2.LINE_AA)


class LiveTuner:
    W, METER_H, TAB_H, ROW_H, BTN_H, MSG_H = 400, 96, 32, 36, 44, 26
    TX0, TX1 = 16, 320

    def __init__(self, ms_budget=8.0, guard=True):
        self.budget, self.guard = float(ms_budget), guard
        self.win = None
        self.tr = self.p = self.initial = None
        self.tab, self.drag = 0, None
        self.visible = False            # sidebar shown?
        self.passthrough = False        # True while the full tuner.py owns the window
        self.fw = 10 ** 9               # width of the camera image in the last composed frame
        self.user_cb, self._real = None, None
        self.dirty, self._img, self.t_draw = True, None, 0.0
        self.hist, self.ema = deque(maxlen=90), None
        self.pending = None
        self.log, self.req = [], set()
        self.msg, self.msg_t = "", 0.0
        rows = max(len(items) for _, items in TABS)
        self.H = self.METER_H + self.TAB_H + 8 + rows * self.ROW_H + 8 + self.BTN_H + self.MSG_H

    # ------------------------------------------------------------ window / mouse plumbing
    def install(self, win):
        """Call ONCE, right after cv2.namedWindow(win). From now on every cv2.setMouseCallback(win, f) made by
        display.py / navigate.py is stored as the 'user callback' and only receives clicks outside the sidebar."""
        self.win = win
        self._real = cv2.setMouseCallback

        def wrapped(name, cb, *args):
            if name == self.win:
                self.user_cb = cb
                return None
            return self._real(name, cb, *args)

        cv2.setMouseCallback = wrapped
        self._real(win, self._master)

    def reinstall(self):
        """cv2.selectROI replaces the C-level callback. Call this after it returns."""
        if self._real is not None:
            self._real(self.win, self._master)

    def _master(self, ev, x, y, flags, _):
        if self.passthrough or not self.visible or self.p is None:
            if self.user_cb:
                self.user_cb(ev, x, y, flags, None)
            return
        if self.drag is not None or x >= self.fw:
            self._mouse(ev, x - self.fw, y, flags)
        elif self.user_cb:
            self.user_cb(ev, x, y, flags, None)

    # ------------------------------------------------------------ public API
    def bind(self, tracker, carry=True):
        """Called by setup_tracker. carry=True: values tuned live survive a NEW tracker object."""
        if carry and self.p is not None and tracker.p is not self.p:
            for f in fields(tracker.p):
                setattr(tracker.p, f.name, getattr(self.p, f.name))
        self.tr, self.p = tracker, tracker.p
        if self.initial is None:
            self.initial = asdict(self.p)
        self.pending, self.dirty = None, True

    def pop_log(self):
        out, self.log = self.log, []
        return out

    def poll(self, ms=None, frame=None):
        if self.p is None:
            return
        if ms is not None and ms > 0:
            self.hist.append(ms)
            self.ema = ms if self.ema is None else 0.9 * self.ema + 0.1 * ms
            self._guard_check(ms)
        if "remeasure" in self.req and frame is not None:
            self.req.discard("remeasure")
            ok, m = self.tr.remeasure(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            self._say(("area re-measured: " if ok else "FAILED: ") + m)
        if self.msg and pc() - self.msg_t > 6.0:
            self.msg, self.dirty = "", True

    def compose(self, img):
        h, w = img.shape[:2]
        self.fw = w
        side = self._cached()
        H = max(h, side.shape[0])
        canvas = np.full((H, w + self.W, 3), 28, np.uint8)
        canvas[:h, :w] = img
        canvas[:side.shape[0], w:] = side
        return canvas

    def show(self, win, img=None, delay=1, ms=None, frame=None, consume_t=True):
        """THE display call: poll stats, draw frame (+ sidebar), read key.
        T / Tab toggle the sidebar and are swallowed (returns 255). consume_t=False: only Tab toggles (menu uses T itself)."""
        self.poll(ms, frame)
        if img is not None:
            if self.visible and self.p is not None:
                img = self.compose(img)
            cv2.imshow(win, img)
        k = cv2.waitKey(delay) & 0xFF
        if k == 9 or (k == ord('t') and consume_t):
            if self.p is not None:
                self.visible = not self.visible
                self.dirty = True
            return 255
        return k

    # ------------------------------------------------------------ internals
    def _cached(self):
        now = pc()
        if self._img is None or self.dirty or now - self.t_draw > 0.25:
            self._img, self.t_draw, self.dirty = self._draw(), now, False
        return self._img

    def _say(self, s):
        self.msg, self.msg_t, self.dirty = s, pc(), True

    def _set(self, it, v):
        key, lo, hi, cpu = it[0], it[2], it[3], it[4]
        v = int(np.clip(v, lo, hi))
        old = getattr(self.p, key)
        if v == old:
            return
        setattr(self.p, key, v)
        self.log.append((key, old, v))
        self.dirty = True
        if cpu and self.guard and self.hist:
            if self.pending and self.pending["key"] == key:
                self.pending["got"] = []
            else:
                self.pending = dict(key=key, old=old, base=float(np.median(self.hist)), got=[])

    def _guard_check(self, ms):
        pd = self.pending
        if pd is None:
            return
        pd["got"].append(ms)
        if len(pd["got"]) < 25:
            return
        m = float(np.median(pd["got"]))
        if m > max(pd["base"] * 1.6, pd["base"] + 2.0):
            cur = getattr(self.p, pd["key"])
            setattr(self.p, pd["key"], pd["old"])
            self.log.append((pd["key"], cur, pd["old"]))
            self._say(f"{pd['key']} reverted: tracker {pd['base']:.1f} -> {m:.1f} ms (too slow for live)")
        self.pending = None
        self.dirty = True

    def _from_x(self, it, x):
        f = float(np.clip((x - self.TX0) / float(self.TX1 - self.TX0), 0, 1))
        self._set(it, round(it[2] + f * (it[3] - it[2])))

    def _item_at(self, y):
        i = (y - (self.METER_H + self.TAB_H + 8)) // self.ROW_H
        items = TABS[self.tab][1]
        return items[i] if 0 <= i < len(items) else None

    def _button(self, name):
        if name == "remeasure":
            self.req.add("remeasure")
            self._say("re-measure queued (robot must NOT touch a cell)")
        elif name == "grey":
            self.tr.reset_grey()
            self._say("robot grey reset to the learned value")
        elif name == "revert":
            for k, v in self.initial.items():
                cur = getattr(self.p, k)
                if cur != v:
                    setattr(self.p, k, v)
                    self.log.append((k, cur, v))
            self._say("all parameters reverted to session start")
        elif name == "save":
            try:
                self.p.save()
                self._say("saved to simple_params.json")
            except Exception as e:
                self._say(f"save failed: {e}")

    def _mouse(self, ev, x, y, flags):
        """x is already relative to the sidebar."""
        if ev == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif ev == cv2.EVENT_LBUTTONDOWN:
            by0 = self.H - self.MSG_H - self.BTN_H
            if self.METER_H <= y < self.METER_H + self.TAB_H:
                self.tab, self.dirty = int(np.clip(x * len(TABS) // self.W, 0, len(TABS) - 1)), True
            elif by0 <= y < self.H - self.MSG_H:
                self._button(BUTTONS[int(np.clip(x * len(BUTTONS) // self.W, 0, len(BUTTONS) - 1))][1])
            else:
                it = self._item_at(y)
                if it is None:
                    return
                if it[5]:
                    f = (x - 16) / float(self.W - 32)
                    if 0 <= f <= 1:
                        self._set(it, int(min(len(it[5]) - 1, f * len(it[5]))))
                elif self.TX0 - 8 <= x <= self.TX1 + 8:
                    self.drag = it
                    self._from_x(it, x)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
            self._from_x(self.drag, x)
        elif ev == cv2.EVENT_MOUSEWHEEL:
            it = self._item_at(y)
            if it is not None and not it[5]:
                try:
                    d = 1 if cv2.getMouseWheelDelta(flags) > 0 else -1
                except Exception:
                    d = 1 if flags > 0 else -1
                self._set(it, getattr(self.p, it[0]) + d)

    # ------------------------------------------------------------ drawing
    def _draw(self):
        W, H, p, tr = self.W, self.H, self.p, self.tr
        img = np.full((H, W, 3), C_BG, np.uint8)
        cv2.rectangle(img, (0, 0), (W, self.METER_H), C_CARD, -1)
        _txt(img, "LIVE TUNE", (14, 26), 0.65, C_ACC, 2)
        _txt(img, "T / Tab = hide", (W - 14, 26), 0.45, C_DIM, 1, right=True)
        ema = self.ema if self.ema is not None else 0.0
        ratio = ema / self.budget if self.budget > 0 else 0.0
        col = C_OK if ratio < 0.6 else C_WARN if ratio < 1.0 else C_BAD
        _txt(img, f"tracker {ema:4.1f} ms", (14, 56), 0.55, C_TXT, 1)
        cv2.rectangle(img, (170, 44), (W - 14, 58), C_CARD2, -1)
        cv2.rectangle(img, (170, 44), (int(170 + (W - 184) * min(ratio, 1.0)), 58), col, -1)
        pk = max(self.hist) if self.hist else 0.0
        _txt(img, f"peak {pk:.1f} ms   budget {self.budget:.0f} ms   lost frames {tr.lost}", (14, 78), 0.42, C_DIM)
        g = f"{tr.robot_int:.0f}" if tr.robot_int is not None else "-"
        a = f"{tr.A_ref:.0f}" if tr.A_ref else "-"
        _txt(img, f"level {tr.level()}   robot grey {g}   A_ref {a} px", (14, 92), 0.42, C_DIM)

        n = len(TABS)
        for i, (name, _) in enumerate(TABS):
            x0, x1 = i * W // n, (i + 1) * W // n
            on = i == self.tab
            cv2.rectangle(img, (x0, self.METER_H), (x1, self.METER_H + self.TAB_H), C_CARD2 if on else C_BG, -1)
            if on:
                cv2.rectangle(img, (x0, self.METER_H + self.TAB_H - 3), (x1, self.METER_H + self.TAB_H), C_ACC, -1)
            _txt(img, name, ((x0 + x1) // 2 - 22, self.METER_H + 21), 0.5, C_TXT if on else C_DIM)

        y0 = self.METER_H + self.TAB_H + 8
        for i, (key, label, lo, hi, cpu, choices) in enumerate(TABS[self.tab][1]):
            y = y0 + i * self.ROW_H
            v = int(np.clip(getattr(p, key), lo, hi))
            _txt(img, label, (16, y + 13), 0.45, C_TXT)
            if cpu:
                lw = cv2.getTextSize(label, FONT, 0.45, 1)[0][0]
                cv2.rectangle(img, (16 + lw + 8, y + 3), (16 + lw + 38, y + 16), C_WARN, -1)
                _txt(img, "CPU", (16 + lw + 11, y + 14), 0.35, (20, 20, 20), 1)
            if choices:
                nn = len(choices)
                for j, c in enumerate(choices):
                    sx0, sx1 = 16 + j * (W - 32) // nn, 16 + (j + 1) * (W - 32) // nn
                    cv2.rectangle(img, (sx0, y + 19), (sx1 - 2, y + 33), C_ACC if j == v else C_CARD2, -1)
                    _txt(img, c, ((sx0 + sx1) // 2 - 4 * len(c), y + 30), 0.38, (20, 20, 20) if j == v else C_DIM)
                continue
            shown = ("off" if v < 2 else str(v | 1)) if key in KERNEL_KEYS else str(v)
            _txt(img, shown, (W - 14, y + 15), 0.5, C_ACC, 1, right=True)
            f = (v - lo) / float(max(hi - lo, 1))
            xt = int(self.TX0 + f * (self.TX1 - self.TX0))
            cv2.line(img, (self.TX0, y + 26), (self.TX1, y + 26), C_CARD2, 4)
            cv2.line(img, (self.TX0, y + 26), (xt, y + 26), C_ACC, 4)
            vi = self.initial.get(key) if self.initial else None
            if vi is not None:
                xi = int(self.TX0 + (np.clip(vi, lo, hi) - lo) / float(max(hi - lo, 1)) * (self.TX1 - self.TX0))
                cv2.line(img, (xi, y + 20), (xi, y + 32), C_DIM, 1)
            cv2.circle(img, (xt, y + 26), 7, C_TXT, -1)
            cv2.circle(img, (xt, y + 26), 7, C_ACC, 2)

        by0 = H - self.MSG_H - self.BTN_H
        for i, (label, _) in enumerate(BUTTONS):
            x0, x1 = i * W // len(BUTTONS), (i + 1) * W // len(BUTTONS)
            cv2.rectangle(img, (x0 + 4, by0 + 6), (x1 - 4, by0 + self.BTN_H - 6), C_CARD2, -1)
            _txt(img, label, ((x0 + x1) // 2 - 4 * len(label), by0 + 28), 0.4, C_TXT)
        pd = self.pending
        note = self.msg or (("guard watching " + pd["key"] + " ...") if pd else
                            "drag / wheel = +-1 | grey tick = value at start | CPU = auto-guarded")
        _txt(img, note[:62], (10, H - 8), 0.4, C_WARN if self.msg else C_DIM)
        return img


LIVE = LiveTuner(ms_budget=8.0)       # single shared instance: navigate.py, display.py ... all import this one