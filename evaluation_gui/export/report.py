"""Export: CSVs, publication figures (PNG 300 dpi + SVG) and Markdown reports.  Everything goes under
<experiment>/analysis/ (or a chosen folder for comparisons); the raw experiment files are never touched."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ..geometry_analysis import geometry_time_series, summarise_geometry
from ..magnetic_analysis import ANALYSES, episodes, frame_table, run_analysis
from ..motion_analysis import summarise_motion
from ..particle_tracking import OfflineTracker


def save_figure(fig, path_base: str, dpi: int = 300) -> List[str]:
    os.makedirs(os.path.dirname(path_base), exist_ok=True)
    out = []
    for ext in ('png', 'svg'):
        p = f'{path_base}.{ext}'
        fig.savefig(p, dpi=dpi, bbox_inches='tight')
        out.append(p)
    return out


def _fmt(v, nd=3):
    if v is None:
        return '-'
    if isinstance(v, float):
        return '-' if v != v else f'{v:.{nd}g}'
    return str(v)


def export_experiment_csvs(exp, um_per_px: Optional[float] = None, positions_source: str = 'auto') -> Dict[str, str]:
    """motion.csv, episodes.csv, geometry.csv (if a track exists) and correlation_<A..F>.csv into analysis/."""
    d = os.path.join(exp.path, 'analysis')
    os.makedirs(d, exist_ok=True)
    out = {}
    m = frame_table(exp, positions_source, um_per_px=um_per_px)
    if m is None:
        return out
    m.to_csv(os.path.join(d, 'motion.csv'), index=False, float_format='%.5f'); out['motion'] = os.path.join(d, 'motion.csv')
    ep = episodes(m)
    ep.to_csv(os.path.join(d, 'episodes.csv'), index=False, float_format='%.5f'); out['episodes'] = os.path.join(d, 'episodes.csv')
    tr = OfflineTracker.load_csv(exp.path)
    if tr is not None:
        g = geometry_time_series(tr, um_per_px=um_per_px)
        g.to_csv(os.path.join(d, 'geometry.csv'), index=False, float_format='%.5f'); out['geometry'] = os.path.join(d, 'geometry.csv')
    fits = {}
    for name in ANALYSES:
        r = run_analysis(name, m, ep)
        key = name.split()[0]
        fits[name] = {k: v for k, v in r['result'].items() if k not in ('residuals', 'x', 'y', 'band', 'errors_deg', 'commanded', 'motion', 'table')}
        if r['kind'] == 'xy' and 'x' in r['result']:
            pd.DataFrame(dict(x=r['result']['x'], y=r['result']['y'], residual=r['result']['residuals'])).to_csv(
                os.path.join(d, f'correlation_{key}.csv'), index=False, float_format='%.6g')
            out[f'correlation_{key}'] = os.path.join(d, f'correlation_{key}.csv')
    with open(os.path.join(d, 'correlation_fits.json'), 'w', encoding='utf-8') as f:
        json.dump(fits, f, indent=2, default=str)
    out['fits'] = os.path.join(d, 'correlation_fits.json')
    return out


def write_experiment_report(exp, um_per_px: Optional[float] = None, positions_source: str = 'auto', figures: Optional[Dict[str, str]] = None) -> str:
    """Markdown report in analysis/report.md (figures referenced relatively if given as {title: path})."""
    d = os.path.join(exp.path, 'analysis')
    os.makedirs(d, exist_ok=True)
    meta = exp.meta
    ri = exp.recording_info or {}
    L = [f'# Experiment report: {meta.experiment_id}', '',
         f'Generated {datetime.now(timezone.utc).isoformat(timespec="seconds")} by the Evaluation GUI from `{exp.path}`.', '',
         '## Identity', '',
         f'- sample `{meta.sample_id}`, particle `{meta.particle_id}`, shape (manual) **{meta.particle_shape}**, operator {meta.operator or "-"}',
         f'- recorded {meta.created_utc}; control mode {meta.control_mode}, controller {meta.velocity_controller} / {meta.velocity_estimator}',
         f'- software: git {((meta.software or {}).get("git") or {}).get("commit")}, dirty={((meta.software or {}).get("git") or {}).get("dirty")}',
         f'- notes: {meta.notes}' if meta.notes else '',
         '', '## Dataset integrity', '']
    if exp.report is not None:
        L.append(f"**{'VALID' if exp.report.ok else 'INVALID'}** ({len(exp.report.errors)} errors, {len(exp.report.warnings)} warnings)")
        L += [f'- ERROR {e}' for e in exp.report.errors] + [f'- warning {w}' for w in exp.report.warnings]
    L += ['', '## Recording', '',
          f"- video {ri.get('video_file')} ({ri.get('codec')}, lossless={ri.get('lossless')}), {ri.get('frames_written')} frames, {ri.get('frames_dropped')} dropped, "
          f"{ri.get('recorded_seconds', 0) or 0:.2f} s in {len(ri.get('segments') or [])} segment(s)",
          f"- time reference t0_utc {(meta.timebase or {}).get('t0_utc')}; frame times from frames.csv",
          f"- estimates: {(meta.field_model or {}).get('method')} ({(meta.field_model or {}).get('model_version')}); all electrical / field values are model estimates, not measurements"]
    p = os.path.join(exp.path, 'protocol.json')
    if os.path.isfile(p):
        case = json.load(open(p)).get('case', {})
        L += ['', '## Protocol case', '', '```', json.dumps(case, indent=2), '```']
    L += ['', '## Calibration', '', f'- {um_per_px:.4f} um/px' if um_per_px else '- none: all lengths in pixels']
    tr = OfflineTracker.load_csv(exp.path)
    m = frame_table(exp, positions_source, um_per_px=um_per_px)
    if m is not None:
        s = summarise_motion(m)
        L += ['', '## Motion', '', f"- positions: {m.attrs.get('positions_source')}",
              f"- {s.get('detected')}/{s.get('frames')} frames detected, {s.get('gaps')} gaps; distance {_fmt(s.get('distance_px'))} px; net displacement {_fmt(s.get('net_displacement_px'))} px at {_fmt(s.get('net_direction_deg'), 3)} deg; "
              f"average velocity {_fmt(s.get('avg_velocity_px_s'))} px/s; mean speed {_fmt(s.get('mean_speed_px_s'))} px/s; max {_fmt(s.get('max_speed_px_s'))} px/s"]
        ep = episodes(m)
        if len(ep):
            L += ['', '### Pulses (coils-on episodes)', '', '| # | duty | direction cmd | est. I [A] | est. |B| [mT] | est. |grad B| [mT/mm] | duration [s] | mean speed [px/s] | peak [px/s] | net disp [px] | motion dir [deg] | dir error [deg] |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
            for _, r in ep.iterrows():
                L.append(f"| {int(r['episode'])} | {_fmt(r.get('ctl_pwm_mag'))} | {_fmt(r.get('ctl_dir_sp'))} | {_fmt(r.get('est_i_total_a'))} | {_fmt(r.get('est_b_mag_mT'))} | "
                         f"{_fmt(r.get('est_grad_bmag_mT_mm'))} | {_fmt(r.get('duration_s'))} | {_fmt(r.get('mean_speed_px_s'))} | {_fmt(r.get('peak_speed_px_s'))} | "
                         f"{_fmt(r.get('net_displacement_px'))} | {_fmt(r.get('motion_direction_deg'))} | {_fmt(r.get('direction_error_deg'))} |")
        L += ['', '## Field / excitation vs response (empirical fits, coefficients are not physical constants)', '']
        for name in ANALYSES:
            r = run_analysis(name, m, ep)
            res = r['result']
            if r['kind'] == 'xy':
                if 'error' in res:
                    L.append(f'- {name}: not available ({res["error"]})')
                else:
                    co = ', '.join(f"{k} = {v['value']:.4g} [{v['ci95'][0]:.4g}, {v['ci95'][1]:.4g}]" for k, v in res['coefficients'].items())
                    L.append(f"- {name} ({r['level']}, n={res['n']}): {res['equation']}; R^2 = {res['r2']:.3f}; 95 % CI: {co}")
            elif r['kind'] == 'angular' and res.get('n'):
                L.append(f"- {name} (n={res['n']}): mean direction error {res['mean_error_deg']:.1f} deg, circular std {res['circular_std_deg']:.1f} deg, within 30 deg: {res['within_30deg'] * 100:.0f} %")
            elif r['kind'] == 'sequence':
                L.append(f"- {name}: {res['n']} pulses, see the table above")
    if tr is not None:
        g = geometry_time_series(tr, um_per_px=um_per_px)
        gs = summarise_geometry(g)['all']
        L += ['', '## Geometry (projected, over detected frames)', '', '| measure | mean | std | n |', '|---|---|---|---|']
        for k, v in gs.items():
            if 'mean' in v:
                L.append(f"| {k} | {v['mean']:.4g} | {v['std']:.3g} | {v['n']} |")
            else:
                L.append(f"| {k} | axial mean {v['axial_mean']:.1f} deg | alignment {v['alignment']:.2f} | {v['n']} |")
        shape = meta.particle_shape
        L.append('')
        L.append({'spherical': '- spherical: equivalent projected diameter reported; any volume is a sphere-model estimate.',
                  'ellipsoidal': '- ellipsoidal: projected axes only; the axis along the optical path is not measured.',
                  'irregular': '- irregular: contour-based measures only.'}[shape])
    if figures:
        L += ['', '## Figures', '']
        for title, path in figures.items():
            L.append(f'![{title}]({os.path.relpath(path, d)})')
            L.append('')
    out = os.path.join(d, 'report.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(x for x in L if x is not None))
    return out


def write_comparison_report(table: pd.DataFrame, stats: Optional[pd.DataFrame], by: str, metric: str, out_dir: str,
                            figures: Optional[Dict[str, str]] = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, 'comparison_table.csv'), index=False, float_format='%.5f')
    L = ['# Comparison report', '', f'Generated {datetime.now(timezone.utc).isoformat(timespec="seconds")}; {len(table)} rows (experiments or pulses).', '',
         f'Grouped by `{by}`, metric `{metric}`.', '']
    if stats is not None and len(stats):
        stats.to_csv(os.path.join(out_dir, 'comparison_stats.csv'), index=False, float_format='%.5f')
        L += [f'| {by} | mean | std | sem | 95 % CI half-width | n |', '|---|---|---|---|---|---|']
        for _, r in stats.iterrows():
            L.append(f"| {_fmt(r[by])} | {_fmt(r['mean'])} | {_fmt(r['std'])} | {_fmt(r['sem'])} | {_fmt(r['ci95_halfwidth'])} | {int(r['n'])} |")
    L += ['', '## Rows', '', '| experiment | particle | shape | case | duty | dir | est. |B| [mT] | est. I [A] | mean speed [px/s] | peak [px/s] | net disp [px] | dir error [deg] |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in table.iterrows():
        L.append(f"| {r.get('experiment_id')} | {r.get('particle_id')} | {r.get('particle_shape')} | {r.get('case_type', '-')} | {_fmt(r.get('ctl_pwm_mag', r.get('case_duty')))} | "
                 f"{_fmt(r.get('ctl_dir_sp', r.get('case_direction_deg')))} | {_fmt(r.get('est_b_mag_mT'))} | {_fmt(r.get('est_i_total_a'))} | {_fmt(r.get('mean_speed_px_s'))} | "
                 f"{_fmt(r.get('peak_speed_px_s'))} | {_fmt(r.get('net_displacement_px'))} | {_fmt(r.get('direction_error_deg'))} |")
    L += ['', 'Field and current columns are model estimates (see each experiment.json field_model); fitted or averaged values are empirical for these datasets.']
    if figures:
        L += ['', '## Figures', '']
        for title, path in figures.items():
            L.append(f'![{title}]({os.path.relpath(path, out_dir)})')
            L.append('')
    out = os.path.join(out_dir, 'comparison_report.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    return out
