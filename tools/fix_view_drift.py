"""Remove accumulated drift from frame-to-frame view motion (cam_x, cam_y) by registering frames to a reference mosaic.

The reference mosaic is built from the first --ref-frames frames (first lap), placed with the frame-to-frame estimate (little
drift yet).  Every --step-th later frame is phase-correlated against the mosaic patch where it is predicted to sit; the measured
offsets are smoothed and interpolated to every frame and subtracted.  Outputs analysis/view_corrected.csv
(frame_index, cam_x, cam_y, correction_x, correction_y, ref_resp) and analysis/mosaic_corrected.png.

    python tools/fix_view_drift.py Experiments/20261204_125331_1 --track analysis/track_dp.csv
"""
import argparse, os, sys
import cv2
import numpy as np
import pandas as pd


def place(cam_x, cam_y, x0, y0):
    return int(round(-cam_x - x0)), int(round(-cam_y - y0))


def build_mosaic(cap, cam, frames, x0, y0, W, H):
    acc = np.zeros((H, W), np.float64); cnt = np.zeros((H, W), np.float64)
    for i in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float64)
        ox, oy = place(cam[i, 0], cam[i, 1], x0, y0)
        acc[oy:oy + 480, ox:ox + 640] += g; cnt[oy:oy + 480, ox:ox + 640] += 1
    return acc / np.maximum(cnt, 1), cnt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment')
    ap.add_argument('--track', default='analysis/track_dp.csv')
    ap.add_argument('--ref-frames', type=int, default=1800)
    ap.add_argument('--step', type=int, default=10)
    ap.add_argument('--min-coverage', type=float, default=0.7, help='fraction of the frame the reference must cover')
    ap.add_argument('--smooth', type=int, default=9, help='median window (in measured samples) for the corrections')
    a = ap.parse_args(argv)
    exp = a.experiment
    d = pd.read_csv(os.path.join(exp, a.track))
    cam = d[['cam_x', 'cam_y']].values
    n = len(d)
    pad = 80
    x0 = int(np.floor(-cam[:, 0].max())) - pad; x1 = int(np.ceil(640 - cam[:, 0].min())) + pad
    y0 = int(np.floor(-cam[:, 1].max())) - pad; y1 = int(np.ceil(480 - cam[:, 1].min())) + pad
    W, H = x1 - x0, y1 - y0
    cap = cv2.VideoCapture(os.path.join(exp, 'video.mkv'))
    ref, cnt = build_mosaic(cap, cam, range(0, min(a.ref_frames, n), 5), x0, y0, W, H)
    win = cv2.createHanningWindow((640, 480), cv2.CV_32F)
    meas = []
    for i in range(0, n, a.step):
        ox, oy = place(cam[i, 0], cam[i, 1], x0, y0)
        cov = (cnt[oy:oy + 480, ox:ox + 640] > 0).mean()
        if cov < a.min_coverage:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        patch = ref[oy:oy + 480, ox:ox + 640].astype(np.float32)
        patch = np.where(cnt[oy:oy + 480, ox:ox + 640] > 0, patch, g.mean())
        (sx, sy), r = cv2.phaseCorrelate(patch, g, win)     # content of g sits (sx, sy) further than predicted
        if r > 0.15 and np.hypot(sx, sy) < 120:
            meas.append((i, sx, sy, r))
    M = pd.DataFrame(meas, columns=['frame_index', 'sx', 'sy', 'resp'])
    M['sx_s'] = M.sx.rolling(a.smooth, center=True, min_periods=1).median()
    M['sy_s'] = M.sy.rolling(a.smooth, center=True, min_periods=1).median()
    fi = np.arange(n)
    corr_x = np.interp(fi, M.frame_index, M.sx_s); corr_y = np.interp(fi, M.frame_index, M.sy_s)
    out = pd.DataFrame(dict(frame_index=fi, cam_x=cam[:, 0] + corr_x, cam_y=cam[:, 1] + corr_y, correction_x=corr_x, correction_y=corr_y))
    out = out.merge(M[['frame_index', 'resp']].rename(columns={'resp': 'ref_resp'}), on='frame_index', how='left')
    out.to_csv(os.path.join(exp, 'analysis', 'view_corrected.csv'), index=False)
    mos, mc = build_mosaic(cap, out[['cam_x', 'cam_y']].values, range(0, n, 10), x0, y0, W, H)
    img = np.where(mc > 0, mos, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(exp, 'analysis', 'mosaic_corrected.png'), img)
    np.save(os.path.join(exp, 'analysis', 'mosaic_origin.npy'), np.array([x0, y0]))
    print(f'{len(M)} reference registrations; correction |max| x {np.abs(corr_x).max():.1f} px, y {np.abs(corr_y).max():.1f} px; '
          f'median response {M.resp.median():.2f}')


if __name__ == '__main__':
    sys.exit(main())
