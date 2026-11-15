"""Magnetic-field / excitation versus particle-response analysis.

Data: the per-frame table of phase 7 (kinematics + excitation estimates aligned by camera frame), and an
EPISODE table with one row per contiguous coils-on interval (a pulse): mean duty, estimated current, |B|,
|grad B|, commanded direction, and the response over that pulse (net displacement, mean / peak speed, mean
acceleration, direction of motion).  Regressions on episodes are usually the physically meaningful ones
(steady response vs excitation); per-frame regressions are dominated by the transient and by tracker noise,
but are offered as well.

Fits: ordinary least squares, linear (y = a + b x), proportional (y = b x), quadratic (y = a + b x + c x^2),
power law (log y = log k + n log x, x, y > 0).  Each returns coefficients with 95 % confidence intervals
(t distribution), R^2, RMSE, residuals and n.  Every result carries the sentence
``"empirical fit to this dataset; the coefficients are not physical constants"`` and the method / version
of the field estimate it was computed against, because |B| and grad B here are model estimates.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..motion_analysis import align_excitation, kinematics, positions_from_experiment

DISCLAIMER = 'empirical fit to this dataset; the coefficients are not physical constants'

# variable key -> (label, unit)  (um variants are used automatically when present)
VARIABLES = {
    'est_b_mag_mT': ('estimated field strength |B|', 'mT'),
    'est_grad_bmag_mT_mm': ('estimated field gradient |grad B|', 'mT/mm'),
    'est_i_total_a': ('estimated coil current (sum of coils)', 'A'),
    'ctl_pwm_mag': ('PWM duty cycle', ''),
    'ctl_dir_sp': ('commanded direction', 'deg'),
    'speed_px_s': ('particle speed', 'px/s'),
    'speed_um_s': ('particle speed', 'um/s'),
    'displacement_px': ('frame displacement', 'px'),
    'displacement_um': ('frame displacement', 'um'),
    'accel_px_s2': ('acceleration magnitude', 'px/s^2'),
    'accel_um_s2': ('acceleration magnitude', 'um/s^2'),
    'direction_deg': ('direction of motion', 'deg'),
    # episode-level
    'net_displacement_px': ('net displacement per pulse', 'px'),
    'net_displacement_um': ('net displacement per pulse', 'um'),
    'mean_speed_px_s': ('mean speed during pulse', 'px/s'),
    'mean_speed_um_s': ('mean speed during pulse', 'um/s'),
    'peak_speed_px_s': ('peak speed during pulse', 'px/s'),
    'peak_speed_um_s': ('peak speed during pulse', 'um/s'),
    'mean_accel_px_s2': ('mean acceleration during pulse', 'px/s^2'),
    'mean_accel_um_s2': ('mean acceleration during pulse', 'um/s^2'),
    'motion_direction_deg': ('net direction of motion', 'deg'),
    'duration_s': ('pulse duration', 's'),
}

# the brief's analyses A..H: (x, y, level)  ('angular' and 'sequence' are special)
ANALYSES = {
    'A field strength vs velocity': ('est_b_mag_mT', 'mean_speed_px_s', 'episodes'),
    'B field strength vs displacement': ('est_b_mag_mT', 'net_displacement_px', 'episodes'),
    'C field strength vs acceleration': ('est_b_mag_mT', 'mean_accel_px_s2', 'episodes'),
    'D field gradient vs acceleration': ('est_grad_bmag_mT_mm', 'mean_accel_px_s2', 'episodes'),
    'E coil current vs velocity': ('est_i_total_a', 'mean_speed_px_s', 'episodes'),
    'F PWM duty vs response (speed)': ('ctl_pwm_mag', 'mean_speed_px_s', 'episodes'),
    'G field direction vs trajectory': ('ctl_dir_sp', 'motion_direction_deg', 'angular'),
    'H response under excitation sequences': ('episode', 'mean_speed_px_s', 'sequence'),
}


def frame_table(exp, positions_source: str = 'auto', smooth_frames: int = 3, um_per_px: Optional[float] = None) -> Optional[pd.DataFrame]:
    pos = positions_from_experiment(exp, positions_source)
    if pos is None:
        return None
    m = align_excitation(exp, kinematics(pos, um_per_px=um_per_px, smooth_frames=smooth_frames))
    m.attrs['positions_source'] = pos.attrs.get('source', '')
    m.attrs['field_method'] = (exp.meta.field_model or {}).get('method') if exp.meta.field_model else None
    m.attrs['field_model_version'] = (exp.meta.field_model or {}).get('model_version') if exp.meta.field_model else None
    return m


def episodes(m: pd.DataFrame, min_frames: int = 3, settle_fraction: float = 0.5) -> pd.DataFrame:
    """One row per contiguous coils-on interval.  'mean_*' response values are taken over the second half of the
    pulse (settle_fraction) so that the breakaway transient does not dominate; 'peak' over the whole pulse."""
    if 'excited' not in m or m['excited'].sum() == 0:
        return pd.DataFrame()
    ex = m['excited'].to_numpy(int)
    seg = m['segment'].to_numpy(int) if 'segment' in m else np.zeros(len(m), int)
    rows = []
    i = 0
    n = len(m)
    um = 'speed_um_s' in m
    while i < n:
        if ex[i] == 1:
            j = i
            while j + 1 < n and ex[j + 1] == 1 and seg[j + 1] == seg[i]:
                j += 1
            w = m.iloc[i:j + 1]
            if len(w) >= min_frames:
                k0 = i + int(len(w) * settle_fraction)
                tail = m.iloc[k0:j + 1]
                det = w[w['detected'] == 1]
                r = dict(episode=len(rows) + 1, frame_start=int(m['frame_index'].iloc[i]), frame_end=int(m['frame_index'].iloc[j]),
                         t_start=float(w['t_mono'].iloc[0]), t_end=float(w['t_mono'].iloc[-1]), duration_s=float(w['t_mono'].iloc[-1] - w['t_mono'].iloc[0]),
                         frames=int(len(w)), detected=int(len(det)),
                         ctl_pwm_mag=float(w['ctl_pwm_mag'].mean()), ctl_pwm_max=float(w['ctl_pwm_mag'].max()),
                         ctl_dir_sp=float(w['ctl_dir_sp'].iloc[0]) if 'ctl_dir_sp' in w else np.nan)
                for col in ('duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus'):
                    if 'ctl_' + col in w:
                        r[col] = float(w['ctl_' + col].mean())
                for col in ('est_b_mag_mT', 'est_grad_bmag_mT_mm', 'est_i_total_a'):
                    if col in w:
                        r[col] = float(pd.to_numeric(w[col], errors='coerce').mean())
                if len(det) >= 2:
                    dx = float(det['x_px'].iloc[-1] - det['x_px'].iloc[0]); dy = -float(det['y_px'].iloc[-1] - det['y_px'].iloc[0])
                    r.update(net_displacement_px=math.hypot(dx, dy), motion_direction_deg=math.degrees(math.atan2(dy, dx)) % 360.0)
                else:
                    r.update(net_displacement_px=np.nan, motion_direction_deg=np.nan)
                r.update(mean_speed_px_s=float(np.nanmean(tail['speed_px_s'])) if tail['speed_px_s'].notna().any() else np.nan,
                         peak_speed_px_s=float(np.nanmax(w['speed_px_s'])) if w['speed_px_s'].notna().any() else np.nan,
                         mean_accel_px_s2=float(np.nanmean(w['accel_px_s2'])) if w['accel_px_s2'].notna().any() else np.nan)
                if 'ctl_dir_sp' in w and r['motion_direction_deg'] == r['motion_direction_deg']:
                    r['direction_error_deg'] = float((r['motion_direction_deg'] - r['ctl_dir_sp'] + 180) % 360 - 180)
                if um:
                    s = float((m['speed_um_s'] / m['speed_px_s']).dropna().iloc[0]) if (m['speed_um_s'] / m['speed_px_s']).notna().any() else None
                    if s:
                        r.update(net_displacement_um=r['net_displacement_px'] * s, mean_speed_um_s=r['mean_speed_px_s'] * s,
                                 peak_speed_um_s=r['peak_speed_px_s'] * s, mean_accel_um_s2=r['mean_accel_px_s2'] * s)
                rows.append(r)
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- fitting
def _ols(X: np.ndarray, y: np.ndarray):
    """OLS with covariance; X includes the intercept column if wanted."""
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(n - p, 1)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    from scipy import stats
    tcrit = float(stats.t.ppf(0.975, dof)) if n > p else float('nan')
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float('nan')
    return beta, se, tcrit, resid, r2, math.sqrt(s2), dof


def fit(x, y, model: str = 'linear') -> dict:
    """model: 'linear' | 'proportional' | 'quadratic' | 'power'.  Returns a dict with coefficients, 95 % CI, R2, RMSE, n,
    residuals, a prediction function sample (x_grid, y_fit, y_lo, y_hi) and the disclaimer."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if model == 'power':
        ok &= (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    out = dict(model=model, n=int(len(x)), disclaimer=DISCLAIMER)
    need = {'linear': 3, 'proportional': 2, 'quadratic': 4, 'power': 3}[model]
    if len(x) < need:
        out['error'] = f'need at least {need} points, have {len(x)}'
        return out
    if model == 'linear':
        X = np.c_[np.ones_like(x), x]; names = ['a (intercept)', 'b (slope)']
    elif model == 'proportional':
        X = x[:, None]; names = ['b (slope through origin)']
    elif model == 'quadratic':
        X = np.c_[np.ones_like(x), x, x ** 2]; names = ['a', 'b', 'c (x^2)']
    else:
        X = np.c_[np.ones_like(x), np.log(x)]; names = ['log k', 'n (exponent)']
    yy = np.log(y) if model == 'power' else y
    beta, se, tcrit, resid, r2, rmse, dof = _ols(X, yy)
    out.update(coefficients={nm: dict(value=float(b), se=float(s), ci95=[float(b - tcrit * s), float(b + tcrit * s)]) for nm, b, s in zip(names, beta, se)},
               r2=r2, rmse=rmse, dof=dof, residuals=resid.tolist(), x=x.tolist(), y=y.tolist())
    if model == 'power':
        k = math.exp(beta[0]); out['coefficients']['k'] = dict(value=k, ci95=[math.exp(beta[0] - tcrit * se[0]), math.exp(beta[0] + tcrit * se[0])])
        out['equation'] = f'y = {k:.4g} * x^{beta[1]:.3g}'
        out['rmse_note'] = 'RMSE and residuals are in log(y)'
    elif model == 'linear':
        out['equation'] = f'y = {beta[0]:.4g} + {beta[1]:.4g} * x'
    elif model == 'proportional':
        out['equation'] = f'y = {beta[0]:.4g} * x'
    else:
        out['equation'] = f'y = {beta[0]:.4g} + {beta[1]:.4g} * x + {beta[2]:.4g} * x^2'
    # prediction band (mean response CI)
    xg = np.linspace(x.min(), x.max(), 60)
    if model == 'power':
        Xg = np.c_[np.ones_like(xg), np.log(xg)]
    elif model == 'proportional':
        Xg = xg[:, None]
    elif model == 'quadratic':
        Xg = np.c_[np.ones_like(xg), xg, xg ** 2]
    else:
        Xg = np.c_[np.ones_like(xg), xg]
    try:
        cov = (rmse ** 2) * np.linalg.inv(X.T @ X)
        se_fit = np.sqrt(np.einsum('ij,jk,ik->i', Xg, cov, Xg))
    except np.linalg.LinAlgError:
        se_fit = np.zeros_like(xg)
    yf = Xg @ beta
    lo, hi = yf - tcrit * se_fit, yf + tcrit * se_fit
    if model == 'power':
        yf, lo, hi = np.exp(yf), np.exp(lo), np.exp(hi)
    out['band'] = dict(x=xg.tolist(), y=yf.tolist(), lo=lo.tolist(), hi=hi.tolist())
    return out


def angular_comparison(commanded_deg, motion_deg) -> dict:
    """Field / commanded direction vs trajectory direction: signed error per sample (deg, -180..180), circular mean error,
    circular standard deviation and the fraction within 30 deg."""
    c = np.asarray(commanded_deg, float); mdeg = np.asarray(motion_deg, float)
    ok = np.isfinite(c) & np.isfinite(mdeg)
    e = (mdeg[ok] - c[ok] + 180) % 360 - 180
    if len(e) == 0:
        return dict(n=0)
    a = np.radians(e)
    R = float(np.hypot(np.sin(a).mean(), np.cos(a).mean()))
    return dict(n=int(len(e)), mean_error_deg=float(np.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean()))),
                circular_std_deg=float(np.degrees(math.sqrt(max(0.0, -2 * math.log(max(R, 1e-12)))))), within_30deg=float(np.mean(np.abs(e) <= 30)),
                errors_deg=e.tolist(), commanded=c[ok].tolist(), motion=mdeg[ok].tolist())


def run_analysis(name: str, m: pd.DataFrame, ep: Optional[pd.DataFrame] = None, model: str = 'linear', x: Optional[str] = None,
                 y: Optional[str] = None, level: Optional[str] = None) -> dict:
    """Run one of ANALYSES (or a custom x / y / level).  Returns dict(kind, x, y, level, data, result)."""
    if name in ANALYSES:
        ax, ay, lvl = ANALYSES[name]
        x, y, level = x or ax, y or ay, level or lvl
    level = level or 'episodes'
    if ep is None:
        ep = episodes(m)
    if level == 'angular':
        src = ep if len(ep) else m
        xx = src['ctl_dir_sp'] if 'ctl_dir_sp' in src else pd.Series(dtype=float)
        yy = src['motion_direction_deg'] if 'motion_direction_deg' in src else src.get('direction_deg', pd.Series(dtype=float))
        return dict(kind='angular', x='ctl_dir_sp', y=('motion_direction_deg' if 'motion_direction_deg' in src else 'direction_deg'),
                    level='episodes' if len(ep) else 'frames', data=src, result=angular_comparison(xx, yy))
    if level == 'sequence':
        return dict(kind='sequence', x='episode', y=y, level='episodes', data=ep, result=dict(n=int(len(ep)), table=ep.to_dict('records')))
    src = ep if level == 'episodes' else m
    # prefer um columns when present
    for key in ('x', 'y'):
        v = locals()[key]
        if v and v.endswith('_px_s') and v.replace('_px_s', '_um_s') in src:
            if key == 'x': x = v.replace('_px_s', '_um_s')
            else: y = v.replace('_px_s', '_um_s')
        elif v and v.endswith('_px') and v.replace('_px', '_um') in src:
            if key == 'x': x = v.replace('_px', '_um')
            else: y = v.replace('_px', '_um')
        elif v and v.endswith('_px_s2') and v.replace('_px_s2', '_um_s2') in src:
            if key == 'x': x = v.replace('_px_s2', '_um_s2')
            else: y = v.replace('_px_s2', '_um_s2')
    if x not in src or y not in src:
        return dict(kind='xy', x=x, y=y, level=level, data=src, result=dict(error=f'variable missing: {x if x not in src else y}', n=0))
    res = fit(pd.to_numeric(src[x], errors='coerce'), pd.to_numeric(src[y], errors='coerce'), model)
    res['field_method'] = m.attrs.get('field_method'); res['field_model_version'] = m.attrs.get('field_model_version')
    return dict(kind='xy', x=x, y=y, level=level, data=src, result=res)
