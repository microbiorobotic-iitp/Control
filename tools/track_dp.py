"""Globally consistent particle track for a moving-view recording (dynamic programming over all candidates).

Step 1 (candidates): in every frame, Hough circles of the particle's size (two sensitivities), each scored by its similarity to an
appearance bank (templates of the particle cut from verified detections of a first pass, plus the seed).
Step 2 (path): Viterbi search for the path that minimises
    sum over chosen detections of  w_app * max(0, app_good - app)          (looks like the particle)
  + sum over steps of  d^2 / (2 sigma^2 gap)                              (random-walk motion in dish coordinates)
  + miss * (frames without a detection)
with a hard speed gate d <= slack + vmax * gap and restarts allowed after long absences (particle out of view).
Dish coordinates use the view motion (cam_x, cam_y) already estimated by tools/track_moving_view.py.

    python tools/track_dp.py Experiments/20261204_125331_1 --seed 140.5 260.5 --bank-from analysis/track_pass1.csv

Writes analysis/track_dp.csv (one row per frame) and track_dp.json; raw files are not modified.
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_moving_view import clean, crop  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment')
    ap.add_argument('--seed', type=float, nargs=2, required=True)
    ap.add_argument('--radius', type=float, default=16.0)
    ap.add_argument('--bank-from', required=True, help='first-pass track csv (relative to the experiment dir) to cut appearance templates from')
    ap.add_argument('--bank', type=int, default=60)
    ap.add_argument('--view', default='analysis/track_moving_view.csv', help='csv with cam_x / cam_y per frame')
    ap.add_argument('--hough', type=float, nargs='+', default=[18.0, 12.0])
    ap.add_argument('--min-app', type=float, default=0.35)
    ap.add_argument('--app-good', type=float, default=0.85)
    ap.add_argument('--w-app', type=float, default=3.0)
    ap.add_argument('--sigma', type=float, default=4.0, help='random-walk step sd, px/frame (measured median step 2 px)')
    ap.add_argument('--vmax', type=float, default=12.0)
    ap.add_argument('--slack', type=float, default=15.0)
    ap.add_argument('--miss', type=float, default=1.0, help='cost of a frame without a detection')
    ap.add_argument('--window', type=int, default=90, help='longest gap bridged by a motion-constrained step (frames)')
    ap.add_argument('--restart', type=float, default=40.0, help='extra cost of restarting after an absence longer than the window')
    ap.add_argument('--max-interp', type=int, default=10)
    a = ap.parse_args(argv)
    t0 = time.time()
    exp = a.experiment
    view = pd.read_csv(os.path.join(exp, a.view))[['frame_index', 'cam_x', 'cam_y', 'cam_dx', 'cam_dy', 'cam_resp']]
    cap = cv2.VideoCapture(os.path.join(exp, 'video.mkv'))
    n = len(view)
    half = int(round(a.radius * 1.4))

    # ---- appearance bank
    ok, f0 = cap.read()
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    bank = [crop(g0, a.seed[0], a.seed[1], half)]
    p1 = pd.read_csv(os.path.join(exp, a.bank_from))
    ok_rows = p1[(p1.status == 'tracked') & (p1.method == 'hough') & (p1.score >= 0.6)]
    for _, r in ok_rows.iloc[np.linspace(0, len(ok_rows) - 1, min(a.bank, len(ok_rows))).astype(int)].iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame_index)); okb, fb = cap.read()
        t = crop(cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY), r.img_x, r.img_y, half) if okb else None
        if t is not None:
            bank.append(t)
    print(f'bank {len(bank)} templates', flush=True)

    # ---- step 1: candidates
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cands = []                      # (frame, x_img, y_img, app, source)
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        gb = cv2.GaussianBlur(g, (5, 5), 1)
        gp = cv2.copyMakeBorder(g, half, half, half, half, cv2.BORDER_REFLECT)
        pts = []
        for acc in a.hough:
            hc = cv2.HoughCircles(gb, cv2.HOUGH_GRADIENT, dp=1, minDist=2 * a.radius, param1=80, param2=acc,
                                  minRadius=int(a.radius * 0.75), maxRadius=int(a.radius * 1.3))
            if hc is not None:
                for x, y, _ in hc[0]:
                    if all(np.hypot(x - px, y - py) > 6 for px, py in pts):
                        pts.append((float(x), float(y)))
        for x, y in pts:
            p = crop(gp, x + half, y + half, half)
            if p is None:
                continue
            app = max(float(cv2.matchTemplate(p, T, cv2.TM_CCOEFF_NORMED)[0, 0]) for T in bank)
            if app >= a.min_app:
                cands.append((i, x, y, app))
        if i % 1000 == 0:
            print(f'candidates: frame {i}/{n}, {len(cands)} so far, {time.time() - t0:.0f}s', flush=True)
    C = pd.DataFrame(cands, columns=['frame_index', 'x', 'y', 'app'])
    C = C.merge(view[['frame_index', 'cam_x', 'cam_y']], on='frame_index')
    C['dx'] = C.x - C.cam_x; C['dy'] = C.y - C.cam_y
    # the seed is a certain detection at frame 0
    C = pd.concat([pd.DataFrame([dict(frame_index=0, x=a.seed[0], y=a.seed[1], app=1.0, cam_x=0.0, cam_y=0.0, dx=a.seed[0], dy=a.seed[1])]),
                   C[C.frame_index > 0]], ignore_index=True).sort_values('frame_index', kind='stable').reset_index(drop=True)
    F = C.frame_index.values; X = C.dx.values; Y = C.dy.values
    node = a.w_app * np.clip(a.app_good - C.app.values, 0, None)
    m = len(C)
    print(f'{m} candidates over {n} frames; step 2 (path search)', flush=True)

    # ---- step 2: Viterbi over candidates with gaps
    D = np.full(m, np.inf); back = np.full(m, -1)
    D[0] = node[0]
    start_of = np.searchsorted(F, np.arange(n + 1))          # index range of candidates per frame
    # running minimum of D - miss*frame over nodes at least `window` frames earlier (for restarts)
    best_old = np.inf; best_old_idx = -1; old_ptr = 0
    for k in range(1, m):
        t = F[k]
        if k > 0 and F[k - 1] != t:
            pass
        while old_ptr < m and F[old_ptr] <= t - a.window:
            v = D[old_ptr] - a.miss * F[old_ptr]
            if v < best_old:
                best_old, best_old_idx = v, old_ptr
            old_ptr += 1
        lo = start_of[max(0, t - a.window)]; hi = start_of[t]
        cost, arg = np.inf, -1
        if hi > lo:
            gap = (t - F[lo:hi]).astype(float)
            d = np.hypot(X[k] - X[lo:hi], Y[k] - Y[lo:hi])
            c = D[lo:hi] + d ** 2 / (2 * a.sigma ** 2 * gap) + a.miss * (gap - 1)
            c[d > a.slack + a.vmax * gap] = np.inf
            j = int(np.argmin(c))
            cost, arg = c[j], lo + j
        if best_old_idx >= 0:
            rc = best_old + a.miss * t + a.restart
            if rc < cost:
                cost, arg = rc, best_old_idx
        D[k] = cost + node[k]; back[k] = arg
    end = int(np.argmin(D + a.miss * (n - 1 - F)))
    path = []
    k = end
    while k >= 0:
        path.append(k); k = back[k]
    path = path[::-1]
    P = C.iloc[path]
    print(f'path: {len(P)} detections, cost {D[end]:.1f}, {time.time() - t0:.0f}s', flush=True)

    # ---- per-frame output (same columns as track_moving_view.csv so the same cleaning / analysis applies)
    out = view.copy()
    out['status'] = 'absent'; out['method'] = ''; out['score'] = 0.0
    out['img_x'] = np.nan; out['img_y'] = np.nan; out['dish_x'] = np.nan; out['dish_y'] = np.nan
    idx = P.frame_index.values
    out.loc[idx, 'status'] = 'tracked'; out.loc[idx, 'method'] = 'dp'; out.loc[idx, 'score'] = P.app.values
    out.loc[idx, 'img_x'] = P.x.values; out.loc[idx, 'img_y'] = P.y.values
    out.loc[idx, 'dish_x'] = P.dx.values; out.loc[idx, 'dish_y'] = P.dy.values
    # restarts (jumps across long absences) are kept; isolated-outlier cleaning is then a no-op safety net
    out = clean(out, outlier_px=30.0, max_interp=a.max_interp)
    fr = pd.read_csv(os.path.join(exp, 'frames.csv'))
    out = out.merge(fr[['frame_index', 'source_frame_index', 't_mono']], on='frame_index', how='left')
    os.makedirs(os.path.join(exp, 'analysis'), exist_ok=True)
    out.to_csv(os.path.join(exp, 'analysis', 'track_dp.csv'), index=False)
    C.to_csv(os.path.join(exp, 'analysis', 'track_dp_candidates.csv'), index=False)
    meta = dict(vars(a), candidates=int(m), detections=int(len(P)), frames=int(n), with_position=int(out.x_dish.notna().sum()),
                interpolated=int(out.interpolated.sum()), method=__doc__.split('\n')[0])
    json.dump(meta, open(os.path.join(exp, 'analysis', 'track_dp.json'), 'w'), indent=1)
    print(json.dumps({k: meta[k] for k in ('candidates', 'detections', 'frames', 'with_position', 'interpolated')}), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    sys.exit(main())
