"""run_metrics.py - performance numbers for a control_tuner run.

    python run_metrics.py <run_dir> [<run_dir> ...]    -> writes results.json and summary.png into each run

Path error : signed distance (um) from the PLANNED line (start -> goal 1 -> goal 2 ...).
Speed      : 'speed_pos' (smoothed, from position change) compared with 'speed_tgt'.
'steady'   : leaves out the first speed_ramp_s of every segment.
Statistics are weighted by frame time.
"""
import csv
import json
import os
import sys

import numpy as np


def _json(d, name):
    try:
        with open(os.path.join(d, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _stats(x, w):
    ok = np.isfinite(x) & np.isfinite(w)
    x, w = x[ok], w[ok]
    if not len(x) or w.sum() <= 0:
        return None
    mean = np.average(x, weights=w)
    return dict(mean=float(mean), std=float(np.sqrt(np.average((x - mean) ** 2, weights=w))),
                rms=float(np.sqrt(np.average(x ** 2, weights=w))),
                p95_abs=float(np.percentile(np.abs(x), 95)), max_abs=float(np.abs(x).max()))


def compute(run_dir):
    with open(os.path.join(run_dir, 'tuner_terms.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError('not enough data in tuner_terms.csv')

    def col(k):
        return np.array([float(r[k]) if r[k] else np.nan for r in rows])

    meta = _json(run_dir, 'tuner_meta.json')
    info = _json(run_dir, 'run_info.json')
    params = _json(run_dir, 'approach_params_end.json') or meta.get('params_start') or info.get('settings', {})
    upp = float(meta.get('um_per_px') or info['um_per_px'])
    if meta.get('path_pts'):
        path = np.array(meta['path_pts'], float)
    else:                                    # rebuild the planned path from the terms file
        first = {}
        for r in rows:
            first.setdefault(int(float(r['seg'])), r)
        path = np.array([[float(rows[0]['sx']), float(rows[0]['sy'])]] +
                        [[float(first[s]['ex']), float(first[s]['ey'])] for s in sorted(first)])
    t, seg = col('t'), col('seg').astype(int)
    pos = np.c_[col('bot_x'), col('bot_y')]
    v, vt = col('speed_pos'), col('speed_tgt')
    dt = np.clip(np.diff(t, prepend=t[0] - (t[1] - t[0])), 0, 0.2)

    ct = np.zeros(len(t))
    steady = np.zeros(len(t), bool)
    for s in np.unique(seg):
        m = seg == s
        a, b = path[s - 1], path[s]
        u = (b - a) / np.linalg.norm(b - a)
        ct[m] = (pos[m] - a) @ np.array([-u[1], u[0]]) * upp
        steady[m] = t[m] - t[m][0] >= params['speed_ramp_s']

    def block(m):
        if not m.any():
            return None
        within = np.abs(v - vt) <= 0.2 * vt
        return dict(duration_s=float(dt[m].sum()),
                    path_error_um=_stats(ct[m], dt[m]),
                    speed_um_s=_stats(v[m], dt[m]),
                    target_speed_um_s=_stats(vt[m], dt[m]),
                    speed_error_um_s=_stats((v - vt)[m], dt[m]),
                    pct_time_speed_within_20=float(100 * np.average(within[m], weights=dt[m])))

    status = 'unknown'
    try:
        with open(os.path.join(run_dir, 'events.csv'), newline='') as f:
            for r in csv.DictReader(f):
                if r['event'].startswith('run end:'):
                    status = r['event'].split(':', 1)[1].strip()
    except OSError:
        pass

    planned = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() * upp)
    travelled = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum() * upp)
    every = np.ones(len(t), bool)
    result = dict(
        run=os.path.basename(os.path.normpath(run_dir)), status=status,
        desired=dict(cruise_um_s=params['cruise_um_s'], min_speed_um_s=params['min_speed_um_s'],
                     path_error_um=0.0, roa_um=params['roa_um'], goals_px=path[1:].tolist(),
                     planned_length_um=planned),
        achieved=dict(travelled_length_um=travelled,
                      final_distance_to_goal_um=float(np.linalg.norm(pos[-1] - path[-1]) * upp),
                      overall=block(every), steady=block(steady),
                      segments={str(s): block(seg == s) for s in np.unique(seg)}),
        params_end=params)
    return result, dict(t=t, pos=pos, path=path, ct=ct, v=v, vt=vt)


def table(result):
    """Rows of text, shared by the replay window and the PNG."""
    a = result['achieved']
    out = [('part', 'error mean', 'std', 'RMS', 'max', 'speed mean', 'std', 'target', 'in 20%')]
    parts = [('overall', a['overall']), ('steady', a['steady'])]
    parts += [(f'seg {k}', b) for k, b in a['segments'].items()]
    for name, b in parts:
        if b is None or b['path_error_um'] is None or b['speed_um_s'] is None:
            out.append((name,) + ('--',) * 8)
            continue
        e, s = b['path_error_um'], b['speed_um_s']
        out.append((name, f"{e['mean']:+.1f}", f"{e['std']:.1f}", f"{e['rms']:.1f}", f"{e['max_abs']:.0f}",
                    f"{s['mean']:.1f}", f"{s['std']:.1f}", f"{b['target_speed_um_s']['mean']:.1f}",
                    f"{b['pct_time_speed_within_20']:.0f}%"))
    return out


def headline(result):
    a = result['achieved']
    return (f"{result['status']} | final miss {a['final_distance_to_goal_um']:.0f} um | travelled "
            f"{a['travelled_length_um']:.0f} of {result['desired']['planned_length_um']:.0f} um planned")


def save_png(result, data, file):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 11))
    ax = fig.subplots(4, 1, gridspec_kw=dict(height_ratios=[2, 1.3, 1.3, 1.2]))
    fig.suptitle(f"{result['run']}\n{headline(result)}")
    ax[0].plot(*data['path'].T, 'k--', label='planned')
    ax[0].plot(*data['pos'].T, label='actual')
    ax[0].set_aspect('equal', adjustable='datalim')
    ax[0].invert_yaxis()
    ax[0].set_xlabel('x (px)')
    ax[0].set_ylabel('y (px)')
    ax[0].legend()
    ax[1].plot(data['t'], data['ct'])
    ax[1].axhline(0, color='k', ls='--')
    ax[1].set_ylabel('path error (um)')
    ax[2].plot(data['t'], data['v'], label='actual')
    ax[2].plot(data['t'], data['vt'], 'k--', label='target')
    ax[2].set_ylabel('speed (um/s)')
    ax[2].set_xlabel('time (s)')
    ax[2].legend()
    ax[3].axis('off')
    rows = table(result)
    tb = ax[3].table(cellText=rows[1:], colLabels=rows[0], loc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(file, dpi=110)


def export(run_dir):
    result, data = compute(run_dir)
    with open(os.path.join(run_dir, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)
    try:
        save_png(result, data, os.path.join(run_dir, 'summary.png'))
    except Exception as e:
        print('summary.png not written:', e)
    return result


if __name__ == '__main__':
    for d in sys.argv[1:]:
        r = export(d)
        print(d, '\n ', headline(r))
        for row in table(r):
            print('  ' + ''.join(f'{c:>12}' for c in row))