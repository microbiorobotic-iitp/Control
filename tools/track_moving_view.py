"""Offline tracking for recordings where the field of view moves (dish / stage moved by hand) and the particle is low-contrast.

Two independent measurements per frame:
  1. camera (view) motion: phase correlation of the whole grey frame against the previous frame (background texture, channel walls)
  2. particle position in the image: Hough circles of the particle's size, the one nearest the prediction (previous position + view
     shift) that also looks like the particle (template similarity) wins; template matching is the fallback when Hough misses

Particle position in dish coordinates = image position - cumulative view shift (the first frame defines the dish frame).
Writes <experiment>/analysis/track_moving_view.csv (+ json with parameters); raw files are not modified.

    python tools/track_moving_view.py Experiments/20261204_125331_1 --seed 140 258 [--radius 16]
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
import pandas as pd


def crop(img, cx, cy, half):
    h, w = img.shape[:2]
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    if x0 < 0 or y0 < 0 or x0 + 2 * half + 1 > w or y0 + 2 * half + 1 > h:
        return None
    return img[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1]


def refine_centre(g, cx, cy, r):
    """Sub-pixel centre: fit a circle to the strongest edge ring near radius r (falls back to the input)."""
    half = int(r * 1.8)
    p = crop(g, cx, cy, half)
    if p is None:
        return cx, cy
    e = cv2.Canny(cv2.GaussianBlur(p, (3, 3), 0), 30, 90)
    ys, xs = np.nonzero(e)
    if len(xs) < 12:
        return cx, cy
    d = np.hypot(xs - half, ys - half)
    m = np.abs(d - r) < 0.35 * r
    if m.sum() < 12:
        return cx, cy
    xs, ys = xs[m].astype(float), ys[m].astype(float)
    A = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
    b = xs ** 2 + ys ** 2
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    if np.hypot(a - half, bb - half) > 0.4 * r:
        return cx, cy
    return cx - half + a, cy - half + bb


def clean(df, outlier_px=20.0, max_interp=10):
    """Remove isolated false detections (dish-frame position far from the rolling median of its neighbours) and linearly
    interpolate gaps of at most max_interp frames in dish coordinates.  Adds columns outlier, interpolated, x_dish, y_dish
    (cleaned), x_img, y_img (cleaned, back-projected with the view shift)."""
    df = df.copy()
    tr = df['status'] == 'tracked'
    df['outlier'] = 0
    for _ in range(2):
        s = df.loc[tr, ['dish_x', 'dish_y']]
        med = s.rolling(9, center=True, min_periods=3).median()
        dev = np.hypot(s['dish_x'] - med['dish_x'], s['dish_y'] - med['dish_y'])
        bad = dev[dev > outlier_px].index
        df.loc[bad, 'outlier'] = 1
        tr = tr & (df['outlier'] == 0)
    x = df['dish_x'].where(tr); y = df['dish_y'].where(tr)
    gap = x.isna()
    run_id = (gap != gap.shift()).cumsum()
    run_len = gap.groupby(run_id).transform('sum')
    fill = gap & (run_len <= max_interp)
    xi, yi = x.interpolate(limit_area='inside'), y.interpolate(limit_area='inside')
    df['x_dish'] = x.where(~fill, xi); df['y_dish'] = y.where(~fill, yi)
    df['interpolated'] = (fill & df['x_dish'].notna()).astype(int)
    df['x_img'] = df['x_dish'] + df['cam_x']; df['y_img'] = df['y_dish'] + df['cam_y']
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment')
    ap.add_argument('--seed', type=float, nargs=2, required=True, metavar=('X', 'Y'), help='particle centre on the start frame (px)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--radius', type=float, default=16.0)
    ap.add_argument('--search', type=int, default=45, help='search half-size around the prediction (px)')
    ap.add_argument('--min-score', type=float, default=0.75, help='template-fallback acceptance score')
    ap.add_argument('--max-template-run', type=int, default=5, help='max consecutive frames accepted on the template fallback alone')
    ap.add_argument('--end', type=int, default=None)
    ap.add_argument('--hough-acc', type=float, default=18.0, help='Hough accumulator threshold (lower finds fainter circles)')
    ap.add_argument('--hough-acc-lost', type=float, default=14.0, help='more sensitive Hough threshold while the particle is lost')
    ap.add_argument('--min-app', type=float, default=0.50, help='minimum similarity to the seed template for a Hough candidate')
    ap.add_argument('--vmax', type=float, default=12.0, help='max particle speed in dish coordinates, px/frame (measured max 11.6)')
    ap.add_argument('--gate-slack', type=float, default=15.0)
    ap.add_argument('--outlier-px', type=float, default=20.0, help='dish-frame deviation from the rolling median that marks a false detection')
    ap.add_argument('--max-interp', type=int, default=10, help='longest gap (frames) filled by linear interpolation')
    ap.add_argument('--bank', type=int, default=0, help='pass 2: number of appearance templates sampled from the previous pass')
    ap.add_argument('--bank-min-score', type=float, default=0.60)
    ap.add_argument('--min-app-near', type=float, default=0.42, help='similarity threshold for candidates close to the prediction')
    ap.add_argument('--reacquire-after', type=int, default=5, help='frames lost before candidates anywhere in the frame are accepted')
    a = ap.parse_args(argv)

    vid = os.path.join(a.experiment, 'video.mkv')
    cap = cv2.VideoCapture(vid)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n if a.end is None else min(n, a.end)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    half = int(round(a.radius * 1.4))
    rows = []
    prev = win = None
    templates = []
    if a.bank:                                   # pass 2: appearance bank from a previous (verified) pass
        prevtrack = os.path.join(a.experiment, 'analysis', 'track_moving_view.csv')
        pt = pd.read_csv(prevtrack)
        ok_rows = pt[(pt.status == 'tracked') & (pt.method == 'hough') & (pt.score >= a.bank_min_score)]
        pick = ok_rows.iloc[np.linspace(0, len(ok_rows) - 1, min(a.bank, len(ok_rows))).astype(int)]
        bcap = cv2.VideoCapture(vid)
        for _, r in pick.iterrows():
            bcap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame_index)); okb, fb = bcap.read()
            if okb:
                t = crop(cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY), r.img_x, r.img_y, half)
                if t is not None:
                    templates.append(t.copy())
        bcap.release()
        print(f'appearance bank: {len(templates)} templates from the previous pass ({len(ok_rows)} eligible frames)')
    pos = np.array(a.seed, float)
    cam = np.zeros(2)            # cumulative content shift (image coords of the dish origin)
    vel = np.zeros(2)            # particle velocity in dish coords, px/frame (for prediction through misses)
    lost = 0
    last_dish, last_frame = None, a.start
    tmpl_run = 0                 # frames since the last Hough confirmation (template-only or lost)
    t0 = time.time()
    for i in range(a.start, end):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        gf = g.astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is None:
            dx = dy = 0.0; resp = 1.0
        else:
            (dx, dy), resp = cv2.phaseCorrelate(prev, gf, win)
        prev = gf
        cam += (dx, dy)
        if not templates or (a.bank and i == a.start):
            t = crop(g, pos[0], pos[1], half)
            if t is None:
                raise SystemExit('seed too close to the frame edge')
            templates.append(t.copy())
        pred = pos + (dx, dy) + vel
        search = a.search * (1 + min(lost, 10) * 0.5) if lost else a.search      # widen the search while lost
        # (1) candidates: Hough circles of the particle's size anywhere in the frame
        hc = cv2.HoughCircles(cv2.GaussianBlur(g, (5, 5), 1), cv2.HOUGH_GRADIENT, dp=1, minDist=2 * a.radius,
                              param1=80, param2=(a.hough_acc if lost == 0 else a.hough_acc_lost), minRadius=int(a.radius * 0.75), maxRadius=int(a.radius * 1.3))
        cands = [] if hc is None else [(float(x), float(y)) for x, y, _ in hc[0]]
        gp = cv2.copyMakeBorder(g, half, half, half, half, cv2.BORDER_REFLECT)     # patches near the frame edge still compare
        def appearance(x, y):
            p = crop(gp, x + half, y + half, half)
            if p is None:
                return -1.0
            return max(float(cv2.matchTemplate(p, T, cv2.TM_CCOEFF_NORMED)[0, 0]) for T in templates)
        best = None
        for (x, y) in cands:
            dist = float(np.hypot(x - pred[0], y - pred[1]))
            if last_dish is not None:                       # physical speed gate in dish coordinates
                jump = float(np.hypot(x - cam[0] - last_dish[0], y - cam[1] - last_dish[1]))
                if jump > a.gate_slack + a.vmax * (i - last_frame):
                    continue
            if lost <= a.reacquire_after and dist > search:
                continue
            app = appearance(x, y)
            near = dist <= search
            if app < (a.min_app_near if near else a.min_app):
                continue
            cost = dist / search - app                      # near the prediction and particle-like
            if best is None or cost < best[0]:
                best = (cost, x, y, app, 'hough')
        # (2) fallback: template matching around the prediction (particle partly hidden by a wall edge, Hough misses)
        if best is None and tmpl_run < a.max_template_run:
            sx0c, sy0c = max(0, int(pred[0] - search - half)), max(0, int(pred[1] - search - half))
            sx1, sy1 = min(g.shape[1], int(pred[0] + search + half + 1)), min(g.shape[0], int(pred[1] + search + half + 1))
            region = g[sy0c:sy1, sx0c:sx1]
            for T in templates:
                if region.shape[0] <= T.shape[0] or region.shape[1] <= T.shape[1]:
                    continue
                res = cv2.matchTemplate(region, T, cv2.TM_CCOEFF_NORMED)
                _, mx, _, ml = cv2.minMaxLoc(res)
                cx_, cy_ = sx0c + ml[0] + half, sy0c + ml[1] + half
                if last_dish is not None and np.hypot(cx_ - cam[0] - last_dish[0], cy_ - cam[1] - last_dish[1]) > a.gate_slack + a.vmax * (i - last_frame):
                    continue
                if mx >= a.min_score and (best is None or -mx < best[0]):
                    best = (-mx, sx0c + ml[0] + half, sy0c + ml[1] + half, mx, 'template')
        status, score, method = 'absent', (best[3] if best else 0.0), (best[4] if best else '')
        if best is not None:
            newpos = np.array([best[1], best[2]])
            dish_new, dish_old = newpos - cam, pos - (cam - (dx, dy))
            vel = (0.7 * vel + 0.3 * (dish_new - dish_old)) if lost == 0 else np.zeros(2)
            pos = newpos
            status = 'tracked'
            lost = 0
            last_dish, last_frame = newpos - cam, i
            tmpl_run = tmpl_run + 1 if method == 'template' else 0
        else:
            pos = pred
            lost += 1
            tmpl_run += 1            # frames since the last Hough confirmation keep counting through losses
            vel *= 0.5
        h, w = g.shape
        in_frame = 0 <= pos[0] < w and 0 <= pos[1] < h
        rows.append(dict(frame_index=i, cam_dx=dx, cam_dy=dy, cam_resp=resp, cam_x=cam[0], cam_y=cam[1], img_x=pos[0] if status == 'tracked' else np.nan, method=method,
                         img_y=pos[1] if status == 'tracked' else np.nan, dish_x=(pos[0] - cam[0]) if status == 'tracked' else np.nan,
                         dish_y=(pos[1] - cam[1]) if status == 'tracked' else np.nan, score=score, status=status, pred_in_frame=int(in_frame)))
        if i % 1000 == 0:
            print(f'frame {i}/{end}  status {status}  score {score:.2f}  {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    fr = pd.read_csv(os.path.join(a.experiment, 'frames.csv'))
    df = df.merge(fr[['frame_index', 'source_frame_index', 't_mono']], on='frame_index', how='left')
    df = clean(df, a.outlier_px, a.max_interp)
    out = os.path.join(a.experiment, 'analysis'); os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'track_moving_view.csv'), index=False)
    json.dump(dict(vars(a), method='phase-correlation view motion; particle = Hough circle candidates ranked by distance to prediction and template similarity, template-matching fallback',
                   frames=len(df), tracked=int((df.status == 'tracked').sum()), outliers=int(df.outlier.sum()), interpolated=int(df.interpolated.sum()), with_position=int(df.x_dish.notna().sum())), open(os.path.join(out, 'track_moving_view.json'), 'w'), indent=1)
    print('tracked', int((df.status == 'tracked').sum()), 'of', len(df), 'frames; outliers removed', int(df.outlier.sum()),
          '; interpolated', int(df.interpolated.sum()), '; frames with a position', int(df.x_dish.notna().sum()), f'; {time.time() - t0:.0f}s')


if __name__ == '__main__':
    sys.exit(main())
