"""
Scripted hardware experiments (open-loop duty steps / closed-loop velocity steps) with the real rig.

    python hwtest.py sweep --duties 0.04 0.06 0.08          # open-loop: duty steps toward --dir, logs each
    python hwtest.py step  --controller pid --vref 60        # closed-loop velocity step with one controller
    python hwtest.py step  --controller adrc --estimator eso --vref 60 --repeat 3

Every run: auto-locate the robot (darkest solid blob clear of the frame edge), lock tracker.py's
RobotTracker, open the Arduino, run the command through microctl.runtime.ControlRuntime (same path as
drive.py), log a CSV per pulse into --out, cut the coils, and print the summary.  Watchdog: e-stop if the
robot is lost > 0.3 s or within --margin px of any frame edge.  Between pulses the script waits until the
robot is nearly still (meniscus drift-back) and, if it is too far from the start side, nudges it back.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

import config as C
from hardware import Camera
from tracker import RobotTracker, init_from_roi, prep
from microctl.plant import ArduinoCoilDriver, TrackerFeedback
from microctl.runtime import ControlRuntime
from microctl.commands import Command


def locate_robot(cam, tries=3, thresh=110, roi=None, min_area=200, max_area=6000):
    """Auto: largest blob darker than ``thresh`` that is clear of the frame edge (or an explicit --roi box)."""
    for _ in range(tries):
        f = cam.snapshot()
        g = prep(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        H, W = g.shape
        if roi is not None:
            rect = tuple(roi)
        else:
            _, m = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY_INV)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ok = []
            for c in cs:
                a = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)
                if min_area <= a <= max_area and x > 5 and y > 5 and x + w < W - 5 and y + h < H - 5:
                    ok.append((a, c))
            if not ok:
                time.sleep(0.3)
                continue
            a, c = max(ok, key=lambda t: t[0])
            x, y, w, h = cv2.boundingRect(c)
            rect = (max(0, x - 15), max(0, y - 15), w + 30, h + 30)
            print(f'auto-selected blob area {a:.0f} px at {(x, y, w, h)}')
        tr = RobotTracker(g, init_from_roi(g, rect), C.TRACK_MAX_SPEED, C.TRACK_DARK_MARGIN)
        for _ in range(C.TRACK_LEARN_FRAMES):
            tr.step(cv2.cvtColor(cam.snapshot(), cv2.COLOR_BGR2GRAY))
        if len(tr.hist) >= 15:
            tr.lock()
            tr.reset_clock()
            return tr
    raise SystemExit('could not lock the tracker on the robot')


class Rig:
    def __init__(self, out, controller=None, estimator=None, margin=50, thresh=110, roi=None):
        self.out, self.margin = out, margin
        os.makedirs(out, exist_ok=True)
        self.cam = Camera()
        self.cam.warmup()
        self.tr = locate_robot(self.cam, thresh=thresh, roi=roi)
        print(f'tracker locked: R {self.tr.R:.1f} px, darkness {self.tr.robot_int:.0f}, bg {self.tr.bg:.0f}')
        self.driver = ArduinoCoilDriver(C.ARDUINO_PORT, C.PINS)
        from storage import load_calibration
        self.rt = ControlRuntime(self.driver, TrackerFeedback(self.cam, self.tr), calib=load_calibration(),
                                 controller=controller, estimator=estimator)
        self.rt.start()
        self.W, self.H = C.FRAME_SIZE

    def send(self, kind, value=None):
        d = self.rt.submit(Command.make(kind, value, 'cli'))
        if not d.enabled:
            print(f'  !! {kind} {value}: {d.reason}')
        return d

    def pos(self):
        s = self.rt.status()
        return None if s.pos_img is None else np.array(s.pos_img)

    def wait_still(self, timeout=6.0, speed=6.0, hold=0.5):
        t0 = time.time()
        still_since = None
        while time.time() - t0 < timeout:
            s = self.rt.status()
            v = np.hypot(*s.vel) if s.vel else 999
            if s.pos_img is not None and v < speed:
                still_since = still_since or time.time()
                if time.time() - still_since > hold:
                    return True
            else:
                still_since = None
            time.sleep(0.05)
        return False

    def nudge(self, direction_deg, duty=0.25, seconds=0.5):
        """Short open-loop push (used only to bring the robot back to the start side)."""
        self.send('set_mode', 'pwm'); self.send('set_direction', direction_deg); self.send('arm')
        self.send('set_duty', duty); time.sleep(seconds); self.send('stop')
        self.wait_still()

    def ensure_start(self, x_min, back_dir):
        for _ in range(4):
            p = self.pos()
            if p is not None and p[0] >= x_min:
                return True
            print(f'  robot at x={"?" if p is None else round(p[0])} < {x_min}: nudging {back_dir:.0f} deg')
            self.nudge(back_dir)
        return False

    def watchdog(self, seconds):
        """Poll status during a pulse; e-stop on lost robot or near-edge.  Returns the event or None."""
        t0 = time.time(); lost_since = None
        while time.time() - t0 < seconds:
            s = self.rt.status()
            if not s.robot_visible:
                lost_since = lost_since or time.time()
                if time.time() - lost_since > 0.3:
                    self.send('estop'); return 'robot lost'
            else:
                lost_since = None
                px, py = s.pos_img
                if px < self.margin or px > self.W - self.margin or py < self.margin or py > self.H - self.margin:
                    self.send('estop'); return f'near edge at ({px:.0f},{py:.0f})'
            time.sleep(0.02)
        return None

    def pulse(self, name, mode, direction_deg, value, seconds, pre=0.7, post=1.5, limits=None):
        path = os.path.join(self.out, f'{name}_{time.strftime("%Y%m%d_%H%M%S")}.csv')
        self.rt.start_log(path)
        self.send('set_mode', mode)
        for k, v in (limits or {}).items():
            self.send(k, v)
        self.send('set_direction', direction_deg)
        self.send('arm')
        time.sleep(pre)
        self.send('set_duty' if mode == 'pwm' else 'set_speed', value)
        ev = self.watchdog(seconds)
        self.send('stop')
        time.sleep(post)
        self.send('disarm')
        self.rt.stop_log()
        return path, ev

    def close(self):
        self.rt.close()


def analyse(path, direction_deg, ref=None):
    rows = list(csv.DictReader(open(path)))
    fl = lambda v: float(v) if v not in ('', None) else np.nan
    t = np.array([fl(r['t']) for r in rows]); t -= t[0]
    x = np.array([fl(r['x_px']) for r in rows]); y = np.array([fl(r['y_px']) for r in rows])
    mag = np.nan_to_num(np.array([fl(r['pwm_mag']) for r in rows]))
    cmd = np.nan_to_num(np.array([fl(r['mag_sp']) for r in rows]))
    on = cmd != 0
    if not on.any():
        return dict(path=path, note='never commanded')
    i0, i1 = int(np.argmax(on)), len(on) - 1 - int(np.argmax(on[::-1]))
    # speed along the commanded direction from positions (image y is down -> control y = -image y)
    d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])
    pc = np.c_[x, -y]
    v_along = np.gradient(pc @ d, t)
    v_s = np.convolve(np.nan_to_num(v_along), np.ones(3) / 3, 'same')
    seg = slice(i0, i1 + 1)
    valid = ~np.isnan(x[seg])
    out = dict(path=path, n=len(rows), hz=len(rows) / t[-1], lost=int(np.isnan(x[seg]).sum()), steps=int(i1 - i0 + 1),
               t_on=float(t[i0]), t_off=float(t[i1]), pwm_max=float(mag.max()), pwm_mean=float(mag[seg].mean()))
    # breakaway: first time |v_along| > 15 px/s after switch-on
    mv = np.where(np.abs(v_s[seg]) > 15)[0]
    out['breakaway_s'] = float(t[i0 + mv[0]] - t[i0]) if len(mv) else None
    tail = v_s[seg][-int(0.5 * out['hz']):]          # last 0.5 s of the pulse
    out['v_tail_mean'] = float(np.nanmean(tail)); out['v_peak'] = float(np.nanmax(np.abs(v_s[seg])))
    if ref is not None:
        # settle: first time within 20% of ref, RMSE from there to switch-off
        k = np.where(np.abs(v_s[seg] - ref) < 0.2 * abs(ref))[0]
        if len(k):
            ks = i0 + k[0]
            out['settle_s'] = float(t[ks] - t[i0])
            e = v_s[ks:i1 + 1] - ref
            out['rmse_after_settle'] = float(np.sqrt(np.nanmean(e ** 2)))
        else:
            out['settle_s'] = None; out['rmse_after_settle'] = None
        e_all = v_s[seg] - ref
        out['rmse_whole'] = float(np.sqrt(np.nanmean(e_all ** 2)))
    xs = x[:i0]; out['x_start'] = float(np.nanmean(xs)) if len(xs) else None
    return out


def fmt(d):
    return '  '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in d.items() if k != 'path')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('sweep', 'step'):
        p = sub.add_parser(name)
        p.add_argument('--dir', default='auto', help="commanded direction in deg, or 'auto' = toward the far side of the frame (180 if the robot is right of centre, else 0)")
        p.add_argument('--seconds', type=float, default=1.2)
        p.add_argument('--x-min', type=float, default=380, help='robot must start right of this x (px)')
        p.add_argument('--out', default=os.path.join(C.LOG_DIR, 'hwtest'))
        p.add_argument('--margin', type=int, default=50)
        p.add_argument('--yes', action='store_true')
        p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='override a config value for this run (e.g. ESO_OMEGA=8)')
        p.add_argument('--thresh', type=int, default=110, help='gray level below which a blob counts as the robot (auto-locate)')
        p.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'), help='box around the robot instead of auto-locate')
    sub.choices['sweep'].add_argument('--duties', type=float, nargs='+', default=[0.04, 0.06, 0.08])
    sub.choices['step'].add_argument('--controller', default=None)
    sub.choices['step'].add_argument('--estimator', default=None)
    sub.choices['step'].add_argument('--vref', type=float, default=60.0)
    sub.choices['step'].add_argument('--repeat', type=int, default=1)
    sub.choices['step'].add_argument('--duty-limit', type=float, default=0.15)
    sub.choices['step'].add_argument('--speed-limit', type=float, default=150.0)
    a = ap.parse_args(argv)

    if not a.yes:
        print(f'This energises the coils on {C.ARDUINO_PORT}. Type yes to continue: ', end='')
        if input().strip().lower() != 'yes':
            return 1
    for kv in a.set:
        k, v = kv.split('=', 1)
        from microctl.cli import parse_value
        print(f'config {k} = {parse_value(v)!r} (was {getattr(C, k)!r})'); setattr(C, k, parse_value(v))
    rig = Rig(a.out, controller=getattr(a, 'controller', None), estimator=getattr(a, 'estimator', None), margin=a.margin, thresh=a.thresh, roi=a.roi)
    def prepare():
        rig.wait_still()
        p = rig.pos()
        if a.dir == 'auto':
            d = 180.0 if (p is None or p[0] >= rig.W / 2) else 0.0
            return d
        d = float(a.dir)
        rig.ensure_start(a.x_min, (d + 180.0) % 360.0)
        return d
    results = []
    try:
        if a.cmd == 'sweep':
            for duty in a.duties:
                d = prepare()
                print(f'-- open-loop duty {duty:.3f} toward {d:.0f} deg for {a.seconds} s  (start x={rig.pos()[0]:.0f})')
                path, ev = rig.pulse(f'sweep_d{duty:.3f}', 'pwm', d, duty, a.seconds, limits={'set_duty_limit': max(duty, 0.05)})
                r = analyse(path, d); r['event'] = ev; r['dir'] = d; results.append(r); print('   ', fmt(r))
        else:
            for i in range(a.repeat):
                d = prepare()
                print(f'-- closed-loop {rig.rt.controller.name}/{rig.rt.estimator.name} v_ref {a.vref} px/s toward {d:.0f} deg for {a.seconds} s  (start x={rig.pos()[0]:.0f})')
                path, ev = rig.pulse(f'step_{rig.rt.controller.name}_{rig.rt.estimator.name}_v{a.vref:.0f}', 'velocity', d, a.vref, a.seconds,
                                     limits={'set_duty_limit': a.duty_limit, 'set_speed_limit': a.speed_limit})
                r = analyse(path, d, ref=a.vref); r['event'] = ev; r['dir'] = d; results.append(r); print('   ', fmt(r))
    finally:
        rig.close()
        print('coils off, closed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
