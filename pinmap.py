"""
Coil pin-mapping check: which physical direction does each configured coil actually push the robot?

    python pinmap.py                 # asks for confirmation, auto-locates the robot
    python pinmap.py --roi X Y W H   # box around the robot instead of auto-locate
    python pinmap.py --duties 0.1 0.2 0.3 --seconds 1.0 --yes

For every coil name in config.PINS (xplus, xminus, yplus, yminus) the tool energises ONLY that coil's PWM
pin (direction pin as hardware.currents sets it), tracks the robot, and reports the displacement direction
in the control frame (x right, y up).  Duty is escalated through --duties until the robot moves at least
--min-move px.  It then flips the first coil's direction pin and repeats once, to see whether polarity
changes the push (permanent moment) or not (induced moment).  Finally it prints the mapping that matches
the observed directions and the config.PINS lines to use.  Nothing is written to config.py.
"""
import argparse
import math
import sys
import time

import cv2
import numpy as np

import config as C
from hardware import Camera
from tracker import RobotTracker, init_from_roi, prep

NAMES = ('xplus', 'xminus', 'yplus', 'yminus')
EXPECTED = {'xplus': 0.0, 'xminus': 180.0, 'yplus': 90.0, 'yminus': 270.0}      # control frame, deg CCW from +x (image right)
CARDINAL = {0.0: 'xplus', 180.0: 'xminus', 90.0: 'yplus', 270.0: 'yminus'}


def locate(cam, roi=None, thresh=120, tries=3):
    for _ in range(tries):
        f = cam.snapshot()
        g = prep(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        H, W = g.shape
        if roi is None:
            _, m = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY_INV)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ok = []
            for c in cs:
                a = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)
                if 150 <= a <= 6000 and x > 5 and y > 5 and x + w < W - 5 and y + h < H - 5:
                    ok.append((a, c))
            if not ok:
                time.sleep(0.3)
                continue
            a, c = max(ok, key=lambda t: t[0])
            x, y, w, h = cv2.boundingRect(c)
            rect = (max(0, x - 15), max(0, y - 15), w + 30, h + 30)
            print(f'auto-selected blob area {a:.0f} at {(x, y, w, h)}')
        else:
            rect = tuple(roi)
        c0 = init_from_roi(g, rect)
        if c0 is None:
            continue
        tr = RobotTracker(g, c0, C.TRACK_MAX_SPEED, C.TRACK_DARK_MARGIN)
        for _ in range(C.TRACK_LEARN_FRAMES):
            tr.step(cv2.cvtColor(cam.snapshot(), cv2.COLOR_BGR2GRAY))
        if len(tr.hist) >= 15:
            tr.lock()
            tr.reset_clock()
            return tr
    raise SystemExit('could not lock the tracker on the robot (use --roi)')


class Coils:
    """Direct per-pin access (same convention as hardware.currents: dir pin 0 except yminus = 1)."""

    def __init__(self, port, pins):
        from hardware import Arduino
        self.board = Arduino(port, pins)
        self.all_off()

    def all_off(self):
        for n in NAMES:
            self.board.write_pwm(n, 0.0)

    def one(self, name, duty, dir_value=None):
        self.all_off()
        self.board.write_dir(name, (1 if name == 'yminus' else 0) if dir_value is None else int(dir_value))
        self.board.write_pwm(name, float(duty))

    def close(self):
        self.all_off()
        self.board.close()


def track_for(cam, tr, seconds, margin, W, H):
    """Track for `seconds`; returns (positions list, lost count, aborted_reason)."""
    pts, lost, t0 = [], 0, time.time()
    while time.time() - t0 < seconds:
        res = tr.step(cv2.cvtColor(cam.snapshot(), cv2.COLOR_BGR2GRAY))
        if res is None:
            lost += 1
            if tr.time_lost() > 0.3:
                return pts, lost, 'robot lost'
            continue
        x, y = res['center']
        pts.append((time.time() - t0, float(x), float(y)))
        if x < margin or x > W - margin or y < margin or y > H - margin:
            return pts, lost, f'near edge at ({x:.0f},{y:.0f})'
    return pts, lost, None


def wait_still(cam, tr, timeout=5.0, speed=4.0, hold=0.6):
    t0, still = time.time(), None
    while time.time() - t0 < timeout:
        res = tr.step(cv2.cvtColor(cam.snapshot(), cv2.COLOR_BGR2GRAY))
        v = float(np.linalg.norm(tr.vel)) if res is not None else 999
        if v < speed:
            still = still or time.time()
            if time.time() - still > hold:
                return True
        else:
            still = None
    return False


def pulse(cam, tr, coils, name, duty, seconds, margin, W, H, dir_value=None):
    wait_still(cam, tr)
    p0 = tr.pos.copy()
    coils.one(name, duty, dir_value)
    try:
        pts, lost, abort = track_for(cam, tr, seconds, margin, W, H)
    finally:
        coils.all_off()
    p1 = np.array(pts[-1][1:]) if pts else tr.pos.copy()
    d_img = p1 - p0
    d_ctrl = np.array([d_img[0], -d_img[1]])                                  # image y down -> control y up
    ang = math.degrees(math.atan2(d_ctrl[1], d_ctrl[0])) % 360.0
    return dict(name=name, duty=duty, dir=dir_value, start=p0, end=p1, move_px=float(np.linalg.norm(d_ctrl)), angle_deg=ang,
                lost=lost, abort=abort, n=len(pts))


def nearest_cardinal(angle):
    best = min(CARDINAL, key=lambda a: abs((angle - a + 180) % 360 - 180))
    return CARDINAL[best], abs((angle - best + 180) % 360 - 180)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'))
    ap.add_argument('--duties', type=float, nargs='+', default=[0.1, 0.2, 0.3])
    ap.add_argument('--seconds', type=float, default=1.0)
    ap.add_argument('--min-move', type=float, default=8.0)
    ap.add_argument('--margin', type=int, default=40)
    ap.add_argument('--yes', action='store_true')
    ap.add_argument('--names', nargs='+', default=list(NAMES), choices=NAMES, help='coils to test (default all)')
    a = ap.parse_args(argv)
    print(f'config.PINS = {C.PINS}')
    if not a.yes:
        print(f'This energises the coils on {C.ARDUINO_PORT}, one at a time, up to duty {max(a.duties)}. Type yes: ', end='')
        if input().strip().lower() != 'yes':
            return 1
    cam = Camera()
    cam.warmup()
    W, H = C.FRAME_SIZE
    tr = locate(cam, a.roi)
    print(f'robot at {tr.pos.round(1)}, R {tr.R:.1f} px, darkness {tr.robot_int:.0f}, bg {tr.bg:.0f}')
    coils = Coils(C.ARDUINO_PORT, C.PINS)
    results = {}
    try:
        for name in a.names:
            for duty in a.duties:
                r = pulse(cam, tr, coils, name, duty, a.seconds, a.margin, W, H)
                card, err = nearest_cardinal(r['angle_deg'])
                print(f"{name:7s} pin {C.PINS[name]:4s} duty {duty:.2f}: moved {r['move_px']:5.1f} px at {r['angle_deg']:5.1f} deg "
                      f"(nearest {card}, off by {err:.0f} deg){'  ABORT: ' + r['abort'] if r['abort'] else ''}")
                if r['abort']:
                    break
                if r['move_px'] >= a.min_move:
                    results[name] = r
                    break
            else:
                print(f'{name:7s}: no clear motion up to duty {max(a.duties)}')
            if r['abort'] == 'robot lost':
                print('tracker lost the robot; re-locating ...')
                tr = locate(cam, a.roi)
        # polarity check on the first coil that moved
        first = next((n for n in a.names if n in results), None) if len(a.names) == 4 else None
        if first is not None:
            r0 = results[first]
            flip = 1 - (1 if first == 'yminus' else 0)
            r1 = pulse(cam, tr, coils, first, r0['duty'], a.seconds, a.margin, W, H, dir_value=flip)
            diff = abs((r1['angle_deg'] - r0['angle_deg'] + 180) % 360 - 180)
            print(f"polarity check on {first}: dir pin {1 - flip} -> {r0['angle_deg']:.0f} deg, dir pin {flip} -> {r1['angle_deg']:.0f} deg "
                  f"({r1['move_px']:.1f} px): {'REVERSES (permanent moment: direction pins matter)' if diff > 120 and r1['move_px'] >= a.min_move else 'same direction (induced moment: polarity irrelevant)' if r1['move_px'] >= a.min_move else 'no motion with flipped polarity'}")
    finally:
        coils.close()
        cam.release()
        print('coils off, closed')
    # ---- proposed mapping
    print('\n=== observed: configured name -> actual push direction ===')
    actual = {}
    for name in NAMES:
        if name in results:
            card, err = nearest_cardinal(results[name]['angle_deg'])
            actual[name] = (card, err, results[name]['angle_deg'])
            print(f"  {name:7s} (pwm {C.PINS[name]}, dir {C.PINS[name + '_dir']}) pushes toward {card:7s} ({results[name]['angle_deg']:.0f} deg, {err:.0f} deg off axis)")
        else:
            print(f'  {name:7s}: not determined')
    if len(actual) == 4 and len({v[0] for v in actual.values()}) == 4:
        if all(actual[n][0] == n for n in NAMES):
            print('\nMapping is correct: config.PINS needs no change.')
        else:
            print('\nPINS is mixed up. Corrected mapping (actual direction -> pins that produce it):')
            new = {}
            for cfg_name, (card, _, _) in actual.items():
                new[card] = C.PINS[cfg_name]
                new[card + '_dir'] = C.PINS[cfg_name + '_dir']
            print('PINS = dict(')
            for n in NAMES:
                print(f"    {n}_dir='{new[n + '_dir']}', {n}='{new[n]}',")
            print(')')
    else:
        print('\nCould not determine a full one-to-one mapping (see above); repeat with a higher duty or a cleaner workspace.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
