"""Particle geometry versus time (from analysis/track.csv) and its relation to the excitation.

Series: eccentricity, aspect ratio, major / minor axis, projected area, orientation, circularity, solidity,
equivalent diameter and Feret diameters per frame, with the coil excitation of the same frame joined in so
that changes can be compared with the magnetic excitation (e.g. an elongated particle aligning with the
field: orientation vs commanded direction).  Orientation is handled as an axial quantity (0 - 180 deg);
``orientation_unwrapped_deg`` removes the 180 deg jumps for plotting.  Nothing is smoothed or interpolated.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

GEOMETRY_TIME_COLUMNS = ['frame_index', 'source_frame_index', 'segment', 't_mono', 'status', 'eccentricity', 'aspect_ratio', 'major_axis_px',
                         'minor_axis_px', 'area_px2', 'perimeter_px', 'equiv_diameter_px', 'circularity', 'solidity', 'orientation_deg',
                         'orientation_unwrapped_deg', 'feret_max_px', 'feret_min_px']


def geometry_time_series(track: pd.DataFrame, um_per_px: Optional[float] = None) -> pd.DataFrame:
    df = track.sort_values('frame_index').reset_index(drop=True)
    cols = [c for c in GEOMETRY_TIME_COLUMNS if c in df.columns]
    out = df[cols].copy()
    o = out['orientation_deg'].to_numpy(float)
    unw = o.copy()
    for i in range(1, len(unw)):
        if np.isnan(unw[i]) or np.isnan(unw[i - 1]):
            continue
        d = unw[i] - unw[i - 1]
        while d > 90:
            unw[i] -= 180; d -= 180
        while d < -90:
            unw[i] += 180; d += 180
    out['orientation_unwrapped_deg'] = unw
    if um_per_px:
        s = float(um_per_px)
        for c in ('major_axis', 'minor_axis', 'equiv_diameter', 'feret_max', 'feret_min', 'perimeter'):
            if f'{c}_px' in out:
                out[f'{c}_um'] = out[f'{c}_px'] * s
        if 'area_px2' in out:
            out['area_um2'] = out['area_px2'] * s * s
    return out


def summarise_geometry(g: pd.DataFrame, excited: Optional[pd.Series] = None) -> dict:
    """Mean / std / min / max of each shape measure over detected frames; if an ``excited`` 0/1 series aligned to g is given,
    also separately for coils-on and coils-off frames (comparison of geometrical changes with excitation)."""
    keys = ['eccentricity', 'aspect_ratio', 'major_axis_px', 'minor_axis_px', 'area_px2', 'circularity', 'solidity', 'equiv_diameter_px',
            'feret_max_px', 'feret_min_px', 'orientation_deg']
    det = g[g['status'] != 'absent'] if 'status' in g else g

    def stats(d):
        out = {}
        for k in keys:
            if k in d and d[k].notna().any():
                v = d[k].astype(float)
                if k == 'orientation_deg':                 # axial mean via the doubled angle
                    a = np.radians(2 * v.dropna().to_numpy())
                    mean = (np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180.0
                    R = float(np.hypot(np.sin(a).mean(), np.cos(a).mean()))
                    out[k] = dict(axial_mean=float(mean), alignment=R, n=int(len(a)))
                else:
                    out[k] = dict(mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()), n=int(v.notna().sum()))
        return out
    res = dict(all=stats(det))
    if excited is not None:
        ex = excited.reindex(det.index).fillna(0).astype(int)
        res['coils_on'] = stats(det[ex == 1])
        res['coils_off'] = stats(det[ex == 0])
    return res
