"""Measure the microchannel width in pixels from the raw frames, to calibrate the image scale against a known channel width.

Cross-sections are cut through the drift-corrected stitched view (mosaic_corrected.png, a mean of many frames, so the particle is
not in it) every few px along the particle's path, at angles within +-24 deg of the path normal; the angle giving the narrowest
lumen is taken as perpendicular to the walls.  Each wall is the darkest feature on its side; the lumen edge is the half level
between that minimum and the lumen plateau, so a thick graded wall and a thin wall line are treated the same way.  The 2 mm is
taken as the median lumen width around the track.  Particle diameter: fine Hough search on raw-frame crops.

Inputs: <exp>/video.mkv, <exp>/analysis/particle_track_final.csv, mosaic_corrected.png, mosaic_origin.npy
Outputs: <exp>/analysis/channel_width_samples.csv, channel_width.json, figures/channel_width_*.png
"""
import argparse, json, os, sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates


def mosaic_profiles(an, tr, step_px, half):
    """Cross-sections of the stitched mosaic along the particle's path (no particle in the mosaic: it is a mean of many frames)."""
    mos = cv2.imread(os.path.join(an, 'mosaic_corrected.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    valid = cv2.erode((mos < 254).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    mos = cv2.GaussianBlur(mos, (0, 0), 1.0)
    x0, y0 = np.load(os.path.join(an, 'mosaic_origin.npy'))
    v = tr.dropna(subset=['x'])
    xs = v.x.rolling(31, center=True, min_periods=15).mean().values - x0
    ys = v.y.rolling(31, center=True, min_periods=15).mean().values - y0
    ok = ~np.isnan(xs); xs, ys = xs[ok], ys[ok]
    seg = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    # one pass over the track is enough; take the longest lap-length stretch at constant spacing
    targets = np.arange(0, seg[-1], step_px)
    cx = np.interp(targets, seg, xs); cy = np.interp(targets, seg, ys)
    tx = np.gradient(cx); ty = np.gradient(cy)
    tx = pd.Series(tx).rolling(9, center=True, min_periods=1).mean().values; ty = pd.Series(ty).rolling(9, center=True, min_periods=1).mean().values
    s = np.arange(-half, half + 0.5, 0.5)
    rows = []
    for k in range(len(cx)):
        ang0 = np.degrees(np.arctan2(ty[k], tx[k])) + 90
        best = None
        for dth in range(-24, 25, 3):
            th = np.radians(ang0 + dth)
            X = cx[k] + s * np.cos(th); Y = cy[k] + s * np.sin(th)
            inside = (X >= 0) & (X <= mos.shape[1] - 1) & (Y >= 0) & (Y <= mos.shape[0] - 1)
            if not inside.all() or not valid[Y.astype(int), X.astype(int)].all():
                continue
            p = map_coordinates(mos, [Y, X], order=1)
            m = two_wall_width(s, p)
            if m and (best is None or m['w_inner'] < best['w_inner']):
                best = dict(m, theta=float(np.degrees(th)), prof=p, cx=cx[k], cy=cy[k])
        if best:
            rows.append(best)
    return rows, mos, s


def two_wall_width(s, p):
    """Two darkest wall features on either side of the lumen; lumen edges at the half level between each wall minimum and the
    lumen plateau.  Returns None unless both walls are clearly darker than the lumen."""
    c = len(s) // 2
    out = {}
    for side, sgn in (('L', -1), ('R', 1)):
        idx = np.where((sgn * s > 15) & (sgn * s < np.abs(s).max() - 5))[0]
        imin = idx[np.argmin(p[idx])]
        out[side] = imin
    iL, iR = out['L'], out['R']
    lum = p[iL:iR + 1]
    Lp = np.percentile(lum, 80)
    res = {}
    for side, imin, sgn in (('L', iL, 1), ('R', iR, -1)):
        depth = Lp - p[imin]
        if depth < 30:
            return None
        level = p[imin] + 0.5 * depth
        e = np.nan; j = imin
        while (j < iR if sgn > 0 else j > iL):
            if p[j] < level <= p[j + sgn]:
                f = (level - p[j]) / (p[j + sgn] - p[j]); e = s[j] + f * (s[j + sgn] - s[j]); break
            j += sgn
        if np.isnan(e):
            return None
        res[side] = (e, s[imin], depth)
    return dict(w_inner=res['R'][0] - res['L'][0], w_min=res['R'][1] - res['L'][1], eL=res['L'][0], eR=res['R'][0], lumen=Lp,
                depth_L=res['L'][2], depth_R=res['R'][2])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('experiment')
    ap.add_argument('--width-mm', type=float, default=2.0, help='known channel (lumen) width')
    ap.add_argument('--step-px', type=float, default=6.0, help='spacing of cross-sections along the path [px]')
    ap.add_argument('--half', type=float, default=110.0, help='half length of each cross-section [px]')
    a = ap.parse_args(argv)
    exp = a.experiment; an = os.path.join(exp, 'analysis'); figd = os.path.join(an, 'figures'); os.makedirs(figd, exist_ok=True)
    tr = pd.read_csv(os.path.join(an, 'particle_track_final.csv'))
    rows, mos, s = mosaic_profiles(an, tr, a.step_px, a.half)
    W = pd.DataFrame([{k: r[k] for k in ('cx', 'cy', 'theta', 'w_inner', 'w_min', 'eL', 'eR', 'lumen', 'depth_L', 'depth_R')} for r in rows])
    W = W.rename(columns={'w_inner': 'w_inner_px', 'w_min': 'w_wallmin_px'})
    # a cross-section is used once: the path passes each place ~3 times, keep one per 6 px cell of channel
    W['cell'] = (W.cx // 6).astype(int).astype(str) + '_' + (W.cy // 6).astype(int).astype(str)
    W['dup'] = W.duplicated('cell').astype(int)
    med = W.w_inner_px.median(); mad = 1.4826 * np.median(np.abs(W.w_inner_px - med))
    W['inlier'] = ((np.abs(W.w_inner_px - med) < 3 * mad) & (W.dup == 0)).astype(int)
    W.to_csv(os.path.join(an, 'channel_width_samples.csv'), index=False)
    I = W[W.inlier == 1]; w = I.w_inner_px; n = len(w)
    um = a.width_mm * 1000 / w.median()
    rng = np.random.default_rng(0)
    boot = np.array([np.median(rng.choice(w.values, n)) for _ in range(2000)])

    # particle diameter: fine Hough search on frame crops around the tracked particle
    radii = []
    cap = cv2.VideoCapture(os.path.join(exp, 'video.mkv'))
    pick = set(tr.index[(tr.status == 'tracked')].values[::6])
    for fi in range(len(tr)):
        okf, fr = cap.read()
        if not okf:
            break
        if fi not in pick:
            continue
        px, py = tr.img_x[fi], tr.img_y[fi]
        x0, y0 = int(round(px)) - 32, int(round(py)) - 32
        if x0 < 0 or y0 < 0 or x0 + 64 > fr.shape[1] or y0 + 64 > fr.shape[0]:
            continue
        crop = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[y0:y0 + 64, x0:x0 + 64]
        cs = cv2.HoughCircles(cv2.medianBlur(crop, 3), cv2.HOUGH_GRADIENT, dp=0.5, minDist=50, param1=100, param2=10, minRadius=10, maxRadius=26)
        if cs is not None:
            cx_, cy_, r = cs[0][0]
            if np.hypot(cx_ - 32, cy_ - 32) < 6:
                radii.append(float(r))
    cap.release()
    rp = float(np.median(radii))

    R = dict(known_width_mm=a.width_mm, method='stitched mosaic cross-sections along the track, perpendicular to the walls',
             edge_definition='lumen edge = half level between the wall minimum and the lumen plateau (80th percentile between the walls)',
             cross_sections=int(len(W)), unique_inliers=int(n),
             lumen_width_px_median=round(float(w.median()), 2), lumen_width_px_mean=round(float(w.mean()), 2),
             lumen_width_px_std=round(float(w.std()), 2),
             lumen_width_px_p10_p90=[round(float(w.quantile(.1)), 1), round(float(w.quantile(.9)), 1)],
             lumen_width_px_median_95ci=[round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)],
             wall_minimum_to_minimum_px_median=round(float(I.w_wallmin_px.median()), 2),
             scale_um_per_px=round(float(um), 3),
             scale_um_per_px_95ci_of_median=[round(a.width_mm * 1000 / float(np.percentile(boot, 97.5)), 3),
                                             round(a.width_mm * 1000 / float(np.percentile(boot, 2.5)), 3)],
             scale_note='the channel width varies around the track (p10-p90 above); the 2 mm is taken as the track-average lumen width',
             field_of_view_mm=[round(640 * um / 1000, 2), round(480 * um / 1000, 2)],
             previous_scale_um_per_px=round(14000 / 640, 3), previous_scale_source='operator-stated 14 mm field of view',
             particle_radius_px_median=round(rp, 2), particle_radius_px_iqr=[round(float(np.percentile(radii, 25)), 2), round(float(np.percentile(radii, 75)), 2)],
             particle_radius_samples=len(radii), particle_diameter_um=round(2 * rp * um, 0),
             particle_to_channel_width=round(2 * rp / float(w.median()), 3))
    json.dump(R, open(os.path.join(an, 'channel_width.json'), 'w'), indent=1)
    print(json.dumps(R, indent=1))

    plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axs[0]; ax.imshow(mos, cmap='gray', vmin=0, vmax=255)
    for _, r in I.iterrows():
        th = np.radians(r.theta)
        ax.plot([r.cx + r.eL * np.cos(th), r.cx + r.eR * np.cos(th)], [r.cy + r.eL * np.sin(th), r.cy + r.eR * np.sin(th)],
                '-', lw=0.6, color=plt.cm.viridis((r.w_inner_px - w.quantile(.05)) / (w.quantile(.95) - w.quantile(.05))))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'{n} lumen cross-sections on the stitched view\n(colour: width, dark = narrow, yellow = wide)')
    ax = axs[1]
    ax.hist(w, bins=np.arange(np.floor(w.min()), np.ceil(w.max()) + 2, 2), color='#2f6fdb', alpha=0.85)
    ax.axvline(w.median(), color='k', lw=1.2)
    ax.text(w.median() + 1, ax.get_ylim()[1] * 0.92, f'median {w.median():.1f} px = 2 mm\n-> {um:.2f} um/px\n(95 % CI {R["scale_um_per_px_95ci_of_median"][0]:.2f} to {R["scale_um_per_px_95ci_of_median"][1]:.2f})', va='top')
    ax.axvline(2000 / (14000 / 640), color='#c8463d', ls='--', lw=1)
    ax.text(2000 / (14000 / 640) + 1, ax.get_ylim()[1] * 0.55, f'old scale (14 mm FOV)\nwould need {2000 / (14000 / 640):.0f} px', color='#c8463d', fontsize=8)
    ax.set_xlabel('lumen width [px]'); ax.set_ylabel('cross-sections')
    ax.set_title('Channel width around the track')
    fig.tight_layout(); fig.savefig(os.path.join(figd, 'channel_width_calibration.png'), bbox_inches='tight'); plt.close(fig)

    ex = I.iloc[np.linspace(0, n - 1, 6).astype(int)]
    fig, axs = plt.subplots(1, 6, figsize=(18, 2.8), sharey=True)
    byk = {(round(r['cx'], 3), round(r['cy'], 3)): r for r in rows}
    for ax, (_, r) in zip(axs, ex.iterrows()):
        p = byk[(round(r.cx, 3), round(r.cy, 3))]['prof']
        ax.plot(s, p, 'k-', lw=0.8); ax.axvline(r.eL, color='r', lw=0.8); ax.axvline(r.eR, color='r', lw=0.8)
        ax.set_title(f'{r.w_inner_px:.1f} px', fontsize=9); ax.set_xlabel('across channel [px]', fontsize=8)
    axs[0].set_ylabel('grey level')
    fig.suptitle('Example cross-sections (red: lumen edges at the half level of each wall)', fontsize=10, y=1.04)
    fig.savefig(os.path.join(figd, 'channel_width_examples.png'), bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    sys.exit(main())
