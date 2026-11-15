"""Motion analysis of one tracked particle from recorded timestamps.

Inputs: a per-frame position table (from ``analysis/track.csv`` written by the tracking tab, or the live
tracker's positions in ``control.csv`` as a fallback) with ``frame_index``, ``source_frame_index``,
``segment``, ``t_mono``, ``cx_px``, ``cy_px`` (NaN where the particle was not detected) and, when a
calibration exists, ``cx_um`` / ``cy_um``.

Rules (the brief asks for real timestamps, irregular intervals and missing detections to be respected):
  * all time differences come from ``t_mono`` (frame arrival time), never from a nominal frame rate;
  * derivatives are taken only between consecutive DETECTED frames of the same segment whose interval is
    at most ``max_gap`` x the median frame interval; across a gap or a pause the derivative is NaN;
  * nothing is interpolated into the raw table; smoothing is optional, explicit (window in frames) and
    applied to the velocity, never to the positions written out;
  * image y points down; the control frame (y up) is used for direction angles so that they match the
    commanded directions (0 = +x right, 90 = +y up, CCW).
Columns written (``MOTION_COLUMNS``) are in px, plus um / um/s when calibrated.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

MOTION_COLUMNS = ['frame_index', 'source_frame_index', 'segment', 't_mono', 'detected', 'x_px', 'y_px', 'dt_s', 'dx_px', 'dy_px',
                  'displacement_px', 'distance_px', 'vx_px_s', 'vy_px_s', 'speed_px_s', 'direction_deg', 'ax_px_s2', 'ay_px_s2',
                  'accel_px_s2', 'gap']


def positions_from_experiment(exp, source: str = 'auto') -> Optional[pd.DataFrame]:
    """Per-frame positions.  source: 'track' (analysis/track.csv), 'control' (live tracker, control.csv rows mapped to
    frames by source_frame_index) or 'auto' (track if present, else control).  Returns None if neither exists."""
    frames = exp.frames
    if frames is None:
        return None
    if source in ('auto', 'track'):
        from ..particle_tracking import OfflineTracker
        tr = OfflineTracker.load_csv(exp.path)
        if tr is not None:
            df = tr[['frame_index', 'source_frame_index', 'segment', 't_mono', 'cx_px', 'cy_px']].copy()
            df['status'] = tr['status']
            if 'cx_um' in tr:
                df['cx_um'], df['cy_um'] = tr['cx_um'], tr['cy_um']
            df.attrs['source'] = 'analysis/track.csv (offline tracker)'
            return df
        if source == 'track':
            return None
    c = exp.control
    if c is None:
        return None
    last = c.dropna(subset=['source_frame_index']).groupby('source_frame_index').last()
    df = frames[['frame_index', 'source_frame_index', 'segment', 't_mono']].copy()
    df['cx_px'] = df['source_frame_index'].map(last['x_px'])
    df['cy_px'] = df['source_frame_index'].map(last['y_px'])
    df['status'] = np.where(df['cx_px'].notna(), 'live', 'absent')
    df.attrs['source'] = 'control.csv (live tracker during the recording)'
    return df


def kinematics(pos: pd.DataFrame, um_per_px: Optional[float] = None, smooth_frames: int = 1, max_gap: float = 3.0) -> pd.DataFrame:
    """Frame-by-frame kinematics; see module doc for the rules."""
    df = pos.sort_values('frame_index').reset_index(drop=True)
    t = df['t_mono'].to_numpy(float)
    x = df['cx_px'].to_numpy(float)
    y = df['cy_px'].to_numpy(float)
    seg = df['segment'].to_numpy(int) if 'segment' in df else np.zeros(len(df), int)
    det = ~(np.isnan(x) | np.isnan(y))
    n = len(df)
    dt = np.full(n, np.nan); dx = np.full(n, np.nan); dy = np.full(n, np.nan); gap = np.zeros(n, bool)
    med = float(np.median(np.diff(t))) if n > 1 else float('nan')
    for i in range(1, n):
        if det[i] and det[i - 1] and seg[i] == seg[i - 1] and (t[i] - t[i - 1]) <= max_gap * med:
            dt[i] = t[i] - t[i - 1]
            dx[i] = x[i] - x[i - 1]
            dy[i] = -(y[i] - y[i - 1])                     # control frame: y up
        elif det[i]:
            gap[i] = True                                  # detected again after a gap / pause: no derivative here
    vx = dx / dt
    vy = dy / dt
    if smooth_frames and smooth_frames > 1:
        k = int(smooth_frames)
        vx = pd.Series(vx).rolling(k, center=True, min_periods=1).mean().to_numpy()
        vy = pd.Series(vy).rolling(k, center=True, min_periods=1).mean().to_numpy()
        vx[np.isnan(dt)] = np.nan
        vy[np.isnan(dt)] = np.nan
    speed = np.hypot(vx, vy)
    direction = (np.degrees(np.arctan2(vy, vx)) % 360.0)
    direction[speed < 1e-9] = np.nan
    # acceleration between consecutive valid velocities (same conditions)
    ax = np.full(n, np.nan); ay = np.full(n, np.nan)
    for i in range(1, n):
        if not np.isnan(vx[i]) and not np.isnan(vx[i - 1]) and not np.isnan(dt[i]):
            ax[i] = (vx[i] - vx[i - 1]) / dt[i]
            ay[i] = (vy[i] - vy[i - 1]) / dt[i]
    disp = np.hypot(dx, dy)
    dist = np.nancumsum(np.nan_to_num(disp))
    out = pd.DataFrame(dict(frame_index=df['frame_index'], source_frame_index=df['source_frame_index'], segment=seg, t_mono=t,
                            detected=det.astype(int), x_px=x, y_px=y, dt_s=dt, dx_px=dx, dy_px=dy, displacement_px=disp,
                            distance_px=dist, vx_px_s=vx, vy_px_s=vy, speed_px_s=speed, direction_deg=direction,
                            ax_px_s2=ax, ay_px_s2=ay, accel_px_s2=np.hypot(ax, ay), gap=gap.astype(int)))
    if um_per_px:
        s = float(um_per_px)
        for c in ('x', 'y'):
            out[f'{c}_um'] = out[f'{c}_px'] * s
        out['displacement_um'] = out['displacement_px'] * s
        out['distance_um'] = out['distance_px'] * s
        out['speed_um_s'] = out['speed_px_s'] * s
        out['vx_um_s'], out['vy_um_s'] = out['vx_px_s'] * s, out['vy_px_s'] * s
        out['accel_um_s2'] = out['accel_px_s2'] * s
    out.attrs['median_frame_interval_s'] = med
    out.attrs['smooth_frames'] = int(smooth_frames)
    out.attrs['max_gap_frames'] = float(max_gap)
    out.attrs['um_per_px'] = um_per_px
    return out


def summarise_motion(m: pd.DataFrame, t0: Optional[float] = None, t1: Optional[float] = None) -> dict:
    """Averages over a window [t0, t1] (whole record by default).  Average velocity = net displacement / elapsed time
    between the first and last detection in the window (direction included); mean speed = mean of instantaneous speeds."""
    w = m if (t0 is None and t1 is None) else m[(m['t_mono'] >= (t0 if t0 is not None else -np.inf)) & (m['t_mono'] <= (t1 if t1 is not None else np.inf))]
    d = w[w['detected'] == 1]
    out = dict(frames=int(len(w)), detected=int(len(d)), gaps=int(w['gap'].sum()))
    if len(d) >= 2:
        T = float(d['t_mono'].iloc[-1] - d['t_mono'].iloc[0])
        ddx = float(d['x_px'].iloc[-1] - d['x_px'].iloc[0]); ddy = -float(d['y_px'].iloc[-1] - d['y_px'].iloc[0])
        out.update(elapsed_s=T, net_displacement_px=math.hypot(ddx, ddy), net_direction_deg=(math.degrees(math.atan2(ddy, ddx)) % 360.0),
                   avg_velocity_px_s=(math.hypot(ddx, ddy) / T if T > 0 else float('nan')),
                   distance_px=float(np.nansum(w['displacement_px'])), mean_speed_px_s=float(np.nanmean(w['speed_px_s'])),
                   max_speed_px_s=float(np.nanmax(w['speed_px_s'])) if w['speed_px_s'].notna().any() else float('nan'),
                   mean_accel_px_s2=float(np.nanmean(w['accel_px_s2'])) if w['accel_px_s2'].notna().any() else float('nan'))
        if 'speed_um_s' in w:
            s = w['speed_um_s'] / w['speed_px_s']
            k = float(s.dropna().iloc[0]) if s.notna().any() else None
            if k:
                for key in ('net_displacement', 'avg_velocity', 'distance', 'mean_speed', 'max_speed'):
                    unit = '_um_s' if 'velocity' in key or 'speed' in key else '_um'
                    out[key + unit] = out[key + ('_px_s' if 'velocity' in key or 'speed' in key else '_px')] * k
    return out


def align_excitation(exp, m: pd.DataFrame) -> pd.DataFrame:
    """Join the coil excitation (control.csv duties / pwm; electrical currents; field |B| and gradient) to each frame by
    the camera frame the controller used (source_frame_index).  Missing streams simply add no columns."""
    out = m.copy()
    c = exp.control
    if c is None:
        return out
    c = c.dropna(subset=['source_frame_index'])
    last = c.groupby('source_frame_index').last()
    for col in ('mode', 'dir_sp', 'mag_sp', 'pwm_mag', 'duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus'):
        if col in last:
            out['ctl_' + col] = out['source_frame_index'].map(last[col])
    out['excited'] = (out.get('ctl_pwm_mag', pd.Series(0, index=out.index)).fillna(0) > 1e-6).astype(int)
    e = exp.electrical
    if e is not None and len(e) == len(exp.control):
        et = exp.control[['source_frame_index']].copy()
        for col in ('i_xplus_a', 'i_xminus_a', 'i_yplus_a', 'i_yminus_a'):
            et[col] = e[col].to_numpy()
        et = et.dropna(subset=['source_frame_index']).groupby('source_frame_index').last()
        for col in ('i_xplus_a', 'i_xminus_a', 'i_yplus_a', 'i_yminus_a'):
            out['est_' + col] = out['source_frame_index'].map(et[col])
        out['est_i_total_a'] = out[[f'est_{c}' for c in ('i_xplus_a', 'i_xminus_a', 'i_yplus_a', 'i_yminus_a')]].sum(axis=1)
    f = exp.field
    if f is not None and len(f) == len(exp.control):
        ft = exp.control[['source_frame_index']].copy()
        for col in ('b_mag_mT', 'bx_mT', 'by_mT', 'grad_bmag_x', 'grad_bmag_y', 'method'):
            ft[col] = f[col].to_numpy()
        ft = ft.dropna(subset=['source_frame_index']).groupby('source_frame_index').last()
        for col in ('b_mag_mT', 'bx_mT', 'by_mT', 'grad_bmag_x', 'grad_bmag_y', 'method'):
            out['est_' + col] = out['source_frame_index'].map(ft[col])
        out['est_grad_bmag_mT_mm'] = np.hypot(out['est_grad_bmag_x'].astype(float), out['est_grad_bmag_y'].astype(float))
    return out
