"""Comparison of several experiments: one summary row per experiment (or per pulse episode), grouped statistics.

Each row carries the identity (experiment, particle, shape), the protocol case parameters when the
experiment was recorded by protocol.py (type, direction, duty), the excitation estimates during the
pulses (duty, current, |B|, |grad B|) and the response (mean / peak speed, net displacement, direction
error) plus geometry means when a track exists.  ``group_stats`` gives mean, standard deviation, standard
error (uncertainty of the mean) and n per group.
"""
from __future__ import annotations

import json
import os
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from ..magnetic_analysis import episodes, frame_table
from ..particle_tracking import OfflineTracker

METRICS = ['mean_speed_px_s', 'peak_speed_px_s', 'net_displacement_px', 'mean_accel_px_s2', 'direction_error_deg',
           'mean_speed_um_s', 'peak_speed_um_s', 'net_displacement_um', 'eccentricity', 'aspect_ratio', 'equiv_diameter_px']
GROUP_KEYS = ['particle_id', 'particle_shape', 'case_type', 'case_direction_deg', 'case_duty', 'ctl_pwm_mag', 'est_i_total_a', 'est_b_mag_mT',
              'est_grad_bmag_mT_mm', 'experiment_id']


def _protocol_case(exp) -> dict:
    p = os.path.join(exp.path, 'protocol.json')
    if not os.path.isfile(p):
        return {}
    try:
        c = json.load(open(p)).get('case', {})
        return dict(case_type=c.get('type'), case_direction_deg=c.get('direction_deg'), case_duty=c.get('duty', c.get('duty_max')),
                    case_coil=c.get('coil'), case_rep=c.get('rep'))
    except Exception:
        return {}


def experiment_table(exps: Iterable, per_episode: bool = False, positions_source: str = 'auto', um_per_px: Optional[float] = None) -> pd.DataFrame:
    rows: List[dict] = []
    for e in exps:
        base = dict(experiment_id=e.meta.experiment_id, experiment_dir=e.name, particle_id=e.meta.particle_id, sample_id=e.meta.sample_id,
                    particle_shape=e.meta.particle_shape, created_utc=e.meta.created_utc, valid=(e.report.ok if e.report else None),
                    field_method=(e.meta.field_model or {}).get('method') if e.meta.field_model else None)
        base.update(_protocol_case(e))
        tr = OfflineTracker.load_csv(e.path)
        if tr is not None:
            full = tr[tr['status'] != 'absent']
            for k in ('eccentricity', 'aspect_ratio', 'equiv_diameter_px', 'major_axis_px', 'minor_axis_px', 'area_px2'):
                if k in full and full[k].notna().any():
                    base[k] = float(full[k].mean())
        m = frame_table(e, positions_source, um_per_px=um_per_px)
        if m is None:
            rows.append(dict(base, episodes=0))
            continue
        ep = episodes(m)
        base['episodes'] = int(len(ep))
        base['frames'] = int(len(m)); base['detected'] = int(m['detected'].sum())
        if len(ep) == 0:
            rows.append(base)
            continue
        if per_episode:
            for _, r in ep.iterrows():
                rows.append(dict(base, **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()}))
        else:
            agg = {}
            for k in ('ctl_pwm_mag', 'est_i_total_a', 'est_b_mag_mT', 'est_grad_bmag_mT_mm', 'mean_speed_px_s', 'peak_speed_px_s',
                      'net_displacement_px', 'mean_accel_px_s2', 'direction_error_deg', 'mean_speed_um_s', 'peak_speed_um_s', 'net_displacement_um', 'duration_s'):
                if k in ep and ep[k].notna().any():
                    agg[k] = float(pd.to_numeric(ep[k], errors='coerce').mean())
            if 'ctl_dir_sp' in ep:
                agg['ctl_dir_sp'] = float(ep['ctl_dir_sp'].iloc[0])
            rows.append(dict(base, **agg))
    return pd.DataFrame(rows)


def group_stats(table: pd.DataFrame, by: str, metric: str, decimals_key: int = 3) -> pd.DataFrame:
    """mean / std / sem / n of ``metric`` per value of ``by`` (numeric keys are rounded for grouping)."""
    if table.empty or by not in table or metric not in table:
        return pd.DataFrame()
    t = table[[by, metric]].copy()
    t[metric] = pd.to_numeric(t[metric], errors='coerce')
    if pd.api.types.is_numeric_dtype(t[by]):
        t[by] = t[by].round(decimals_key)
    g = t.dropna(subset=[metric]).groupby(by)[metric]
    out = g.agg(['mean', 'std', 'count']).rename(columns={'count': 'n'})
    out['sem'] = out['std'] / np.sqrt(out['n'])
    out['ci95_halfwidth'] = np.nan
    try:
        from scipy import stats
        ok = out['n'] > 1
        out.loc[ok, 'ci95_halfwidth'] = stats.t.ppf(0.975, out.loc[ok, 'n'] - 1) * out.loc[ok, 'sem']
    except Exception:
        pass
    return out.reset_index()
