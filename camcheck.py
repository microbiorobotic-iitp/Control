"""
Non-interactive camera / tracker check (no coils are touched).

    python camcheck.py                 # grab frames, Hough-detect the robot, try to lock the RobotTracker, track N seconds
    python camcheck.py --roi x y w h   # force the robot box instead of auto-detecting it
    python camcheck.py --seconds 10 --out logs

Prints what it sees and writes an annotated frame (camcheck_<timestamp>.png).  Exit code 0 only if the
tracker locks and holds the robot for the whole run.
"""
import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

import config as C
from hardware import Camera
from tracker import RobotTracker, contour_stats, init_from_roi, prep


def hough(g):
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1, 30, param1=C.HOUGH_PARAM1, param2=C.HOUGH_PARAM2,
                         minRadius=C.RMIN, maxRadius=C.RMAX)
    return [] if c is None else [tuple(map(float, v)) for v in c[0]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roi', nargs=4, type=int, metavar=('X', 'Y', 'W', 'H'))
    ap.add_argument('--seconds', type=float, default=5.0)
    ap.add_argument('--out', default=C.LOG_DIR)
    ap.add_argument('--index', type=int, default=C.CAMERA_INDEX)
    a = ap.parse_args(argv)

    cam = Camera(index=a.index)
    cam.warmup()
    frame = cam.snapshot()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = prep(gray)
    print(f'frame {frame.shape[1]}x{frame.shape[0]}  gray mean {gray.mean():.0f}  min {gray.min()}  max {gray.max()}')

    circles = hough(g)
    print('HoughCircles candidates (x, y, R):', [tuple(round(v, 1) for v in c) for c in circles[:5]] or 'none')
    if circles:
        x, y, r = circles[0]
        ring = g[int(y), max(0, int(x - r)):int(x + r)]
        print(f'  first candidate: rim/centre gray  rim~{np.percentile(ring, 10):.0f}  centre~{g[int(y), int(x)]}  '
              f'bg~{np.median(g):.0f}  -> {"HOLLOW ring" if g[int(y), int(x)] > np.median(g) - 30 else "solid disc"}')

    if a.roi:
        rect = tuple(a.roi)
    elif circles:
        x, y, r = circles[0]
        pad = int(r * 0.5)
        rect = (max(0, int(x - r - pad)), max(0, int(y - r - pad)), int(2 * r + 2 * pad), int(2 * r + 2 * pad))
    else:
        print('no robot candidate: give --roi')
        cam.release()
        return 2

    c0 = init_from_roi(g, rect)
    if c0 is None:
        print('no dark blob inside the box', rect)
        cam.release()
        return 2
    tr = RobotTracker(g, c0, C.TRACK_MAX_SPEED, C.TRACK_DARK_MARGIN)
    a0, circ0, sol0, cen0 = contour_stats(c0)
    print(f'blob in box {rect}: area {a0:.0f} px  R {tr.R:.1f}  circ {circ0:.2f}  solidity {sol0:.2f}  '
          f'core gray {tr.robot_int:.0f}  ring bg {tr.bg:.0f}')
    for _ in range(C.TRACK_LEARN_FRAMES):
        tr.step(cv2.cvtColor(cam.snapshot(), cv2.COLOR_BGR2GRAY))
    if len(tr.hist) < max(5, C.TRACK_LEARN_FRAMES // 2):
        print(f'tracker could not learn the robot ({len(tr.hist)} good frames of {C.TRACK_LEARN_FRAMES})')
        cam.release()
        return 1
    tr.lock()

    pos, kinds, last, n = [], {}, None, 0
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        fr = cam.snapshot()
        res = tr.step(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        n += 1
        k = res['kind'] if res else 'LOST'
        kinds[k] = kinds.get(k, 0) + 1
        if res:
            pos.append(res['center'])
            last = (fr, res)
    cam.release()
    print(f'{n} frames in {a.seconds:.0f} s ({n / a.seconds:.1f} fps)  detections: {kinds}')
    if not pos:
        print('robot never detected after lock')
        return 1
    p = np.array(pos)
    print(f'centre mean ({p[:, 0].mean():.1f}, {p[:, 1].mean():.1f}) px  jitter std ({p[:, 0].std():.2f}, {p[:, 1].std():.2f}) px  '
          f'vel {tr.vel.round(1)} px/s')

    os.makedirs(a.out, exist_ok=True)
    fr, res = last
    view = fr.copy()
    cv2.drawContours(view, [res['contour']], -1, (0, 255, 0), 1)
    cx, cy = res['center']
    cv2.circle(view, (int(cx), int(cy)), int(res['R']), (0, 0, 255), 1)
    for x, y, r in circles[:3]:
        cv2.circle(view, (int(x), int(y)), int(r), (255, 0, 0), 1)
    path = os.path.join(a.out, f'camcheck_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
    cv2.imwrite(path, view)
    print('annotated frame:', path)
    return 0 if kinds.get('LOST', 0) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
