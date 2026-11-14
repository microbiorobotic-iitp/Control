"""
analyze_run.py - quantify how well the controller did, from a run's log.csv (written by recording.py).

Use 1: after a run (add to navigate.py, right after `summary = rec.close()`):
        from analyze_run import report
        report(run_dir)                       # prints the table + writes metrics.json (+ analysis.png if plot=True)

Use 2: on old experiments from the terminal:
        python analyze_run.py experiments/myexp            # every run inside (recursive), + metrics_summary.csv
        python analyze_run.py experiments/myexp/run_003    # one run
        python analyze_run.py path/to/log.csv --plot
        python analyze_run.py experiments --win 0.2        # shorter velocity window (to see faster stick-slip)

All lengths are in um, speeds in um/s. "R" = robot radius, used as a scale-free yardstick for position errors.
Thresholds (WARN, BAD) are in TH below - they are my starting guesses, tune them to your system.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# (warn, bad): higher is worse
TH = {
    'speed_cv': (0.25, 0.50),          # std/mean of speed in steady state
    'speed_bias_pct': (10, 25),        # |mean speed - target| / target
    'speed_rmse_pct': (25, 50),
    'stuck_frac': (0.10, 0.25),        # fraction of "should be moving" time with speed < 25 % of target
    'osc_ratio': (0.30, 0.60),         # share of speed-fluctuation power in ONE frequency (periodic stick-slip)
    'ct_rms_R': (0.25, 0.50),          # cross-track RMS / robot radius
    'ct_max_R': (0.75, 1.50),
    'ct_jumps_per_min': (2, 6),        # sudden cross-track changes (> 0.5 R within 0.5 s)
    'e_pos_rms_R': (0.5, 1.0),         # action: reference-position error
    'lag_frac': (0.05, 0.20),          # action: reference clock paused because robot lagged
    'sat_frac': (0.10, 0.30),          # time at the PWM maximum of the run
    'lost_frac': (0.02, 0.10),
    'loop_p95_ms': (50, 80),
}


# ------------------------------------------------------------------ helpers
def mov_avg(x, n):
    n = max(int(n), 1)
    if n == 1:
        return np.asarray(x, float).copy()
    pad = n // 2
    xp = np.pad(np.asarray(x, float), (pad, n - 1 - pad), mode='edge')
    return np.convolve(xp, np.ones(n) / n, mode='valid')


def central_diff(t, P, win):
    """Derivative over a +-win/2 time window (works for 1-D and (n,2) signals, robust to jittery timestamps)."""
    P = np.asarray(P, float)
    i0 = np.searchsorted(t, t - win / 2, 'left')
    i1 = np.clip(np.searchsorted(t, t + win / 2, 'right') - 1, 0, len(t) - 1)
    dt = t[i1] - t[i0]
    dt = np.where(dt <= 1e-6, np.nan, dt)
    d = P[i1] - P[i0]
    return d / (dt[:, None] if P.ndim == 2 else dt)


def runs(mask):
    d = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def pull_axis(P, info):
    """Unit pull direction u and its normal n (image coordinates, um)."""
    u = None
    if info and info.get('pull_dir_img') is not None:
        u = np.asarray(info['pull_dir_img'], float)
        u = u / np.linalg.norm(u)
    if u is None:
        _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
        u = Vt[0]
        s = (P - P[:5].mean(0)) @ u
        if abs(s.min()) > abs(s.max()):
            u = -u
    return u, np.array([-u[1], u[0]])


def oscillation(t, x, steady):
    """Dominant frequency of the speed fluctuation inside the longest steady stretch -> (Hz, amplitude, power ratio)."""
    best = max(runs(steady), key=lambda r: t[r[1] - 1] - t[r[0]], default=None)
    if best is None or t[best[1] - 1] - t[best[0]] < 3.0:
        return None, None, None
    tt, xx = t[best[0]:best[1]], x[best[0]:best[1]]
    good = np.isfinite(xx)
    if good.sum() < 20:
        return None, None, None
    fs = 1 / np.median(np.diff(tt))
    tg = np.arange(tt[0], tt[-1], 1 / fs)
    xg = np.interp(tg, tt[good], xx[good])
    xg = xg - mov_avg(xg, round(2 * fs))                       # remove slow trend
    w = np.hanning(len(xg))
    X = np.fft.rfft(xg * w)
    f = np.fft.rfftfreq(len(xg), 1 / fs)
    band = (f >= 0.1) & (f <= min(5.0, fs / 2))
    pw = np.abs(X) ** 2
    if not band.any() or pw[band].sum() <= 0:
        return None, None, None
    k = np.argmax(np.where(band, pw, 0))
    return float(f[k]), float(2 * np.abs(X[k]) / w.sum()), float(pw[k] / pw[band].sum())


def pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else None


def rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else None


# ------------------------------------------------------------------ core analysis
def analyze(df, info=None, win=0.3):
    info = info or {}
    df = df.copy()
    df['phase'] = df['phase'].fillna('').astype(str) if 'phase' in df else ''
    mode = str(df['mode'].dropna().iloc[0]) if 'mode' in df and df['mode'].notna().any() else 'approach'
    m = {'mode': mode, 'n_frames': int(len(df)), 'duration_s': float(df['t_s'].iloc[-1] - df['t_s'].iloc[0])}

    # ---- timing / tracking health
    dts = np.diff(df['t_s'].to_numpy(float))
    m['fps'] = float(1 / np.median(dts)) if len(dts) else None
    m['dt_p95_ms'] = pct(dts * 1000, 95)
    lost = (df['kind'] == 'lost').to_numpy()
    m['lost_frac'] = float(lost.mean())
    m['longest_lost_s'] = max([df['t_s'].iloc[b - 1] - df['t_s'].iloc[a] for a, b in runs(lost)], default=0.0)
    for c in ('loop_ms', 'tracker_ms'):
        if c in df:
            m[c.replace('_ms', '') + '_mean_ms'] = float(df[c].mean())
            m[c.replace('_ms', '') + '_p95_ms'] = pct(df[c], 95)
    m['loop_p95_ms'] = m.get('loop_p95_ms')

    v = df[~lost & df['x_um'].notna()].reset_index(drop=True)
    if len(v) < 20:
        m['error'] = 'too few valid frames'
        return m, None
    t = v['t_s'].to_numpy(float)
    P = v[['x_um', 'y_um']].to_numpy(float)
    fs = 1 / np.median(np.diff(t))
    R = float(np.nanmedian(v['R_um'])) if 'R_um' in v else np.nan
    m['um_per_px'] = float(np.nanmedian(v['um_per_px'])) if 'um_per_px' in v else None
    m['robot_R_um'] = R

    # ---- velocity from POSITION over a window (not the noisy per-frame velocity)
    vel = central_diff(t, P, win)
    if mode == 'action':
        u, n = pull_axis(P, info)
        P0 = P[:5].mean(0)
        s = (P - P0) @ u
        ct = (P - P0) @ n                                  # signed distance from the pull line
        ref = v['target_speed_um_s'].to_numpy(float)       # signed
        sg = np.where(np.sign(ref) == 0, 1.0, np.sign(ref))
        sp = central_diff(t, s, win) * sg
    else:
        s = None
        ct = v['cross_track_um'].to_numpy(float)
        ref = v['target_speed_um_s'].to_numpy(float)
        sp = np.linalg.norm(vel, axis=1)
    aref = np.abs(ref)
    mx = np.nanmax(aref) if np.isfinite(aref).any() else 0.0
    steady = np.isfinite(aref) & (aref >= 0.9 * mx) & (mx > 0)
    if steady.sum() < 10:
        steady = np.isfinite(sp) & (aref > 0)
    cmd = np.isfinite(aref) & (aref >= 0.5 * mx)          # "should be moving" mask
    vref = float(np.nanmedian(aref[steady])) if steady.any() else np.nan
    m['target_speed_um_s'] = vref

    # ---- 1) does it reach the commanded speed?
    vs = sp[steady]
    vs = vs[np.isfinite(vs)]
    if len(vs) > 5 and vref > 0:
        m['speed_mean_um_s'] = float(vs.mean())
        m['speed_bias_pct'] = float((vs.mean() - vref) / vref * 100)
        m['speed_rmse_pct'] = float(np.sqrt(np.mean((vs - vref) ** 2)) / vref * 100)
        m['speed_cv'] = float(vs.std() / max(abs(vs.mean()), 1e-9))
        sm = mov_avg(np.nan_to_num(sp), round(fs))
        hit = np.where(sm >= 0.9 * vref)[0]
        m['rise_time_s'] = float(t[hit[0]] - t[0]) if len(hit) else None
        m['overshoot_pct'] = float((np.max(sm[steady]) - vref) / vref * 100)
    m['track_rmse_all_pct'] = (rms((aref - sp)[cmd]) / mx * 100) if cmd.any() and mx > 0 else None

    # ---- 2) stick-slip: stuck while commanded, then sudden slip
    stuck = cmd & np.isfinite(sp) & (sp < 0.25 * aref)
    m['stuck_frac'] = float(stuck[cmd].mean()) if cmd.any() else None
    slips, ratios = 0, []
    for a, b in runs(stuck):
        if t[b - 1] - t[a] < 0.3:
            continue
        w = (t >= t[b - 1]) & (t <= t[b - 1] + 0.5)
        pk = np.nanmax(sp[w]) if w.any() else 0
        if pk >= 2 * aref[b - 1]:
            slips += 1
            ratios.append(pk / aref[b - 1])
    m['slip_events'] = slips
    m['slips_per_min'] = float(slips / (m['duration_s'] / 60)) if m['duration_s'] > 0 else None
    m['slip_peak_over_target'] = float(np.mean(ratios)) if ratios else None
    f, amp, ratio = oscillation(t, sp, steady)
    m['osc_freq_hz'], m['osc_amp_um_s'], m['osc_ratio'] = f, amp, ratio

    # ---- 3) smoothness of position / velocity
    n_ma = round(0.5 * fs)
    res = P - np.column_stack([mov_avg(P[:, 0], n_ma), mov_avg(P[:, 1], n_ma)])
    k = max(n_ma, 1)
    m['pos_jitter_rms_um'] = rms(np.linalg.norm(res[k:-k], axis=1)) if len(res) > 2 * k + 5 else None
    acc = central_diff(t, np.nan_to_num(sp), win)
    jerk = central_diff(t, np.nan_to_num(acc), win)
    m['accel_rms_um_s2'] = rms(acc[steady]) if steady.any() else None
    m['jerk_rms_um_s3'] = rms(jerk[steady]) if steady.any() else None

    # ---- 4) cross-track (error perpendicular to the intended motion)
    ctv = ct[np.isfinite(ct)]
    if len(ctv):
        m['ct_mean_um'] = float(ctv.mean())
        m['ct_rms_um'] = rms(ctv)
        m['ct_p95_um'] = pct(np.abs(ctv), 95)
        m['ct_max_um'] = float(np.max(np.abs(ctv)))
        m['ct_rms_R'] = m['ct_rms_um'] / R if R > 0 else None
        m['ct_max_R'] = m['ct_max_um'] / R if R > 0 else None
        m['ct_within_quarterR_frac'] = float((np.abs(ctv) < 0.25 * R).mean()) if R > 0 else None
        i1 = np.clip(np.searchsorted(t, t + 0.5), 0, len(t) - 1)
        jump = np.abs(np.nan_to_num(ct[i1] - ct)) > 0.5 * R
        njump = len(runs(jump))
        m['ct_jumps'] = njump
        m['ct_jumps_per_min'] = float(njump / (m['duration_s'] / 60)) if m['duration_s'] > 0 else None
        m['ct_max_rate_um_s'] = float(np.nanmax(np.abs(central_diff(t, np.nan_to_num(ct), win))))

    # ---- 5) controller effort
    if 'pwm' in v:
        pw = v['pwm'].to_numpy(float)
        m['pwm_mean'] = float(np.nanmean(pw))
        m['pwm_max'] = float(np.nanmax(pw))
        m['sat_frac'] = float(np.mean(pw >= 0.98 * np.nanmax(pw))) if np.nanmax(pw) > 0 else None
        m['pwm_variation_per_s'] = float(np.nansum(np.abs(np.diff(pw))) / max(t[-1] - t[0], 1e-9))
    if {'dir_x', 'dir_y'} <= set(v.columns):
        mk = (v['pwm'].to_numpy(float) > 1e-3) & np.isfinite(v['dir_x']) & np.isfinite(v['dir_y'])
        if mk.sum() > 5:
            ang = np.degrees(np.unwrap(np.arctan2(v['dir_y'][mk], v['dir_x'][mk])))
            m['dir_rate_rms_deg_s'] = rms(np.diff(ang) / np.maximum(np.diff(t[mk]), 1e-3))

    if mode == 'approach':
        m['goal_reached'] = bool((df['phase'] == 'goal').any())
        d = df['dist_goal_um'].dropna()
        m['final_dist_goal_um'] = float(d.iloc[-1]) if len(d) else None
        path = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        m['path_length_um'] = path
        m['straightness'] = float(np.linalg.norm(P[-1] - P[0]) / path) if path > 0 else None
        if 'I' in v:
            Iv = v['I'].to_numpy(float)
            m['I_start'], m['I_end'], m['I_max'] = float(Iv[0]), float(Iv[-1]), float(np.nanmax(Iv))
        if 'P' in v:
            m['P_rms'] = rms(v['P'])
    else:
        e = v['e_pos_um'].to_numpy(float)
        m['e_pos_rms_um'] = rms(e)
        m['e_pos_rms_R'] = m['e_pos_rms_um'] / R if R > 0 else None
        m['e_pos_max_um'] = float(np.nanmax(np.abs(e)))
        m['e_pos_final_um'] = float(e[np.isfinite(e)][-1]) if np.isfinite(e).any() else None
        m['lag_frac'] = float(df['phase'].str.contains('lag').mean())
        m['s_ref_max_um'] = float(np.nanmax(v['s_ref_um']))
        m['s_meas_max_um'] = float(np.max(s))
        m['s_meas_final_um'] = float(s[-1])

    series = dict(t=t, speed=sp, ref=ref, ct=ct, pwm=v['pwm'].to_numpy(float) if 'pwm' in v else None,
                  s=s, s_ref=v['s_ref_um'].to_numpy(float) if mode == 'action' else None, R=R, steady=steady)
    return m, series


# ------------------------------------------------------------------ printing
def _g(key, val):
    if val is None or key not in TH or not np.isfinite(val):
        return '   '
    w, b = TH[key]
    return 'BAD' if abs(val) >= b else 'WARN' if abs(val) >= w else ' OK'


def _row(m, label, key, fmt='{:.2f}', th=None):
    val = m.get(key)
    if val is None:
        return None
    s = fmt.format(val) if isinstance(val, (int, float, np.floating)) and not isinstance(val, bool) else str(val)
    return f"  {_g(th or key, val) if (th or key) in TH else '   '}  {label:<38}{s}"


def format_report(m, name=''):
    L = [f"=== CONTROLLER REPORT  {name}  [{m['mode']}]  {m['duration_s']:.1f} s, {m['n_frames']} frames ==="]
    if 'error' in m:
        return '\n'.join(L + ['  ' + m['error']])

    def sec(title, rows):
        rows = [r for r in rows if r]
        if rows:
            L.append(f"-- {title}")
            L.extend(rows)

    r = lambda *a, **k: _row(m, *a, **k)
    sec('Speed tracking (steady state)', [
        r('target speed [um/s]', 'target_speed_um_s', '{:.1f}'),
        r('mean speed [um/s]', 'speed_mean_um_s', '{:.1f}'),
        r('bias vs target [%]', 'speed_bias_pct', '{:+.1f}'),
        r('RMS error vs target [%]', 'speed_rmse_pct', '{:.1f}'),
        r('speed CV (std/mean)', 'speed_cv', '{:.2f}'),
        r('rise time to 90 % [s]', 'rise_time_s', '{:.2f}'),
        r('overshoot [%]', 'overshoot_pct', '{:.1f}'),
        r('RMS error whole run vs ref [%]', 'track_rmse_all_pct', '{:.1f}')])
    sec('Stick-slip', [
        r('stuck while commanded (frac)', 'stuck_frac', '{:.3f}'),
        r('slip events', 'slip_events', '{:d}'),
        r('slip events / min', 'slips_per_min', '{:.1f}'),
        r('slip peak / target (mean)', 'slip_peak_over_target', '{:.1f}'),
        r('dominant speed oscillation [Hz]', 'osc_freq_hz', '{:.2f}'),
        r('  amplitude [um/s]', 'osc_amp_um_s', '{:.1f}'),
        r('  power share of that peak', 'osc_ratio', '{:.2f}')])
    sec('Smoothness', [
        r('position jitter RMS [um]', 'pos_jitter_rms_um', '{:.2f}'),
        r('accel RMS [um/s^2]', 'accel_rms_um_s2', '{:.0f}'),
        r('jerk RMS [um/s^3]', 'jerk_rms_um_s3', '{:.0f}')])
    sec('Cross-track (perpendicular to motion)', [
        r('mean (bias) [um]', 'ct_mean_um', '{:+.2f}'),
        r('RMS [um]', 'ct_rms_um', '{:.2f}'),
        r('RMS / R', 'ct_rms_R', '{:.2f}'),
        r('95th pct |ct| [um]', 'ct_p95_um', '{:.2f}'),
        r('max |ct| / R', 'ct_max_R', '{:.2f}'),
        r('time within 0.25 R (frac)', 'ct_within_quarterR_frac', '{:.2f}'),
        r('sudden jumps (>0.5R in 0.5s)', 'ct_jumps', '{:d}'),
        r('  per min', 'ct_jumps_per_min', '{:.1f}'),
        r('max cross-track rate [um/s]', 'ct_max_rate_um_s', '{:.1f}')])
    if m['mode'] == 'approach':
        sec('Goal', [
            r('goal reached', 'goal_reached'), r('final distance to goal [um]', 'final_dist_goal_um', '{:.1f}'),
            r('path length [um]', 'path_length_um', '{:.0f}'),
            r('straightness (1 = straight; 1 goal only)', 'straightness', '{:.2f}')])
        sec('PID internals', [r('I start / end / max', 'I_end', '{:.4f}'), r('P RMS', 'P_rms', '{:.4f}')])
    else:
        sec('Position reference (action)', [
            r('e_pos RMS [um]', 'e_pos_rms_um', '{:.2f}'), r('e_pos RMS / R', 'e_pos_rms_R', '{:.2f}'),
            r('e_pos max [um]', 'e_pos_max_um', '{:.1f}'), r('e_pos final [um]', 'e_pos_final_um', '{:.1f}'),
            r('reference paused (lag) frac', 'lag_frac', '{:.3f}'),
            r('s_ref max / s_meas max [um]', 's_ref_max_um', '{:.1f}'), r('  s_meas max [um]', 's_meas_max_um', '{:.1f}')])
    sec('Controller effort', [
        r('PWM mean', 'pwm_mean', '{:.4f}'), r('PWM max', 'pwm_max', '{:.4f}'),
        r('time at PWM max (frac)', 'sat_frac', '{:.2f}'),
        r('PWM total variation [1/s]', 'pwm_variation_per_s', '{:.3f}'),
        r('direction change RMS [deg/s]', 'dir_rate_rms_deg_s', '{:.1f}')])
    sec('Tracker / loop health', [
        r('camera fps', 'fps', '{:.1f}'), r('lost frames (frac)', 'lost_frac', '{:.3f}'),
        r('longest lost gap [s]', 'longest_lost_s', '{:.2f}'),
        r('loop p95 [ms]', 'loop_p95_ms', '{:.1f}'), r('tracker mean [ms]', 'tracker_mean_ms', '{:.1f}')])
    L.append('  (OK / WARN / BAD use the thresholds in TH at the top of analyze_run.py)')
    return '\n'.join(L)


def make_plot(series, out, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = series['t']
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(t, series['speed'], lw=0.8, label='measured (window)')
    ax[0].plot(t, np.abs(series['ref']) if series['s'] is None else series['ref'], 'r--', label='target')
    ax[0].set_ylabel('speed [um/s]'); ax[0].legend()
    ax[1].plot(t, series['ct'], lw=0.8)
    for sgn in (-1, 1):
        ax[1].axhline(sgn * 0.25 * series['R'], color='g', ls=':')
    ax[1].set_ylabel('cross-track [um]')
    if series['s'] is not None:
        ax[2].plot(t, series['s'], label='s_meas'); ax[2].plot(t, series['s_ref'], 'r--', label='s_ref')
        ax[2].legend(); ax[2].set_ylabel('along [um]')
    else:
        ax[2].plot(t, np.cumsum(np.nan_to_num(series['speed'])) * np.median(np.diff(t)))
        ax[2].set_ylabel('distance travelled [um]')
    if series['pwm'] is not None:
        ax[3].plot(t, series['pwm'], lw=0.8)
    ax[3].set_ylabel('PWM'); ax[3].set_xlabel('t [s]')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ entry points
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(x) for k, x in o.items()}
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def load_run(path):
    log = path if path.endswith('.csv') else os.path.join(path, 'log.csv')
    run_dir = os.path.dirname(log)
    info = {}
    for j in glob.glob(os.path.join(run_dir, '*.json')):
        try:
            with open(j) as f:
                d = json.load(f)
            if isinstance(d, dict):
                info.update(d)
                if isinstance(d.get('info'), dict):
                    info.update(d['info'])
        except Exception:
            pass
    return pd.read_csv(log), info, run_dir


def report(run_path, win=0.3, plot=False, quiet=False):
    """Analyse one run folder / log.csv, print the table, save metrics.json (+ analysis.png). Returns metrics dict."""
    df, info, run_dir = load_run(run_path)
    m, series = analyze(df, info, win)
    if not quiet:
        print(format_report(m, os.path.basename(run_dir)))
    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(_clean(m), f, indent=1)
    if plot and series is not None:
        make_plot(series, os.path.join(run_dir, 'analysis.png'), os.path.basename(run_dir))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', help='log.csv, a run folder, or any folder containing runs (recursive)')
    ap.add_argument('--win', type=float, default=0.3, help='velocity window in s (smaller = sees faster stick-slip)')
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    if a.path.endswith('.csv'):
        logs = [a.path]
    elif os.path.exists(os.path.join(a.path, 'log.csv')):
        logs = [os.path.join(a.path, 'log.csv')]
    else:
        logs = sorted(glob.glob(os.path.join(a.path, '**', 'log.csv'), recursive=True))
    rows = []
    for lg in logs:
        try:
            m = report(lg, a.win, a.plot)
            rows.append(dict(run=os.path.relpath(os.path.dirname(lg), os.path.dirname(a.path.rstrip('/\\')) or '.'), **m))
            print()
        except Exception as e:
            print(f'[skip] {lg}: {e}')
    if len(rows) > 1:
        out = os.path.join(a.path if os.path.isdir(a.path) else os.path.dirname(a.path), 'metrics_summary.csv')
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f'wrote {out} ({len(rows)} runs) - open it to compare runs / fluids / gains side by side')


if __name__ == '__main__':
    main()