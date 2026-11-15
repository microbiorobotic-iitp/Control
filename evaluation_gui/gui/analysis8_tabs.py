"""Phase 8 tabs: Correlation (excitation vs response with regression), Comparison (several experiments), Export."""
from __future__ import annotations

import json
import os
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget, QSizePolicy, QCheckBox)

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..comparison import GROUP_KEYS, METRICS, experiment_table, group_stats
from ..export import export_experiment_csvs, save_figure, write_comparison_report, write_experiment_report
from ..magnetic_analysis import ANALYSES, VARIABLES, episodes, frame_table, run_analysis


def _label(key):
    lab, unit = VARIABLES.get(key, (key, ''))
    return f'{lab} [{unit}]' if unit else lab


# ============================================================================ correlation
class CorrelationTab(QWidget):
    def __init__(self, log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.log = log
        self.exp = None
        self.cal = None
        self.m = None
        self.ep = None
        self.last = None
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        self.analysis = QComboBox()
        for name in ANALYSES:
            self.analysis.addItem(name)
        self.analysis.addItem('custom')
        self.analysis.currentTextChanged.connect(self._preset)
        self.level = QComboBox(); self.level.addItems(['episodes', 'frames'])
        self.xvar = QComboBox(); self.yvar = QComboBox()
        for k in VARIABLES:
            self.xvar.addItem(_label(k), k); self.yvar.addItem(_label(k), k)
        self.model = QComboBox(); self.model.addItems(['linear', 'proportional', 'power', 'quadratic'])
        self.positions = QComboBox()
        for txt, val in (('auto', 'auto'), ('offline track', 'track'), ('live tracker', 'control')):
            self.positions.addItem(txt, val)
        self.fit_btn = QPushButton('Fit'); self.fit_btn.clicked.connect(self.run)
        self.export_btn = QPushButton('Export data + figure'); self.export_btn.clicked.connect(self.export); self.export_btn.setEnabled(False)
        for w in (QLabel('analysis'), self.analysis, QLabel('level'), self.level, QLabel('x'), self.xvar, QLabel('y'), self.yvar, QLabel('model'), self.model,
                  QLabel('positions'), self.positions, self.fit_btn, self.export_btn):
            h.addWidget(w)
        v.addLayout(h)
        self.result = QPlainTextEdit(); self.result.setReadOnly(True); self.result.setMaximumHeight(130)
        v.addWidget(self.result)
        self.fig = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvas(self.fig); self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.canvas, 1)
        self._preset(self.analysis.currentText())

    def _preset(self, name):
        if name in ANALYSES:
            x, y, lvl = ANALYSES[name]
            self.xvar.setCurrentIndex(max(0, self.xvar.findData(x))); self.yvar.setCurrentIndex(max(0, self.yvar.findData(y)))
            self.level.setCurrentText('episodes' if lvl != 'frames' else 'frames')

    def set_experiment(self, exp):
        self.exp, self.m, self.ep, self.last = exp, None, None, None
        self.export_btn.setEnabled(False)
        self.result.setPlainText('' if exp is None else 'press Fit')
        self.fig.clear(); self.canvas.draw_idle()

    def set_calibration(self, cal):
        self.cal = cal
        self.m = None

    def run(self):
        if self.exp is None:
            return None
        if self.m is None:
            self.m = frame_table(self.exp, self.positions.currentData(), um_per_px=self.cal.um_per_px if self.cal else None)
            if self.m is None:
                self.result.setPlainText('no positions (track the particle or record with the live tracker)')
                return None
            self.ep = episodes(self.m)
        name = self.analysis.currentText()
        kw = dict(model=self.model.currentText())
        if name == 'custom':
            kw.update(x=self.xvar.currentData(), y=self.yvar.currentData(), level=self.level.currentText())
            name = 'A field strength vs velocity'      # placeholder key; x/y/level override
            r = run_analysis(name, self.m, self.ep, **kw)
            r['name'] = 'custom'
        else:
            r = run_analysis(name, self.m, self.ep, **kw)
            r['name'] = name
        self.last = r
        self.show(r)
        self.export_btn.setEnabled(True)
        return r

    def show(self, r):
        res = r['result']
        self.fig.clear()
        lines = [f"{r['name']}  ({r['level']}; positions: {self.m.attrs.get('positions_source')}; field estimate: {self.m.attrs.get('field_method')})"]
        if r['kind'] == 'xy':
            if 'error' in res:
                lines.append(res['error'])
            else:
                co = '; '.join(f"{k} = {v['value']:.4g} (95 % CI {v['ci95'][0]:.4g} .. {v['ci95'][1]:.4g})" for k, v in res['coefficients'].items())
                lines += [f"{res['equation']}    R^2 = {res['r2']:.3f}   RMSE = {res['rmse']:.4g}   n = {res['n']}   dof = {res['dof']}", co, res['disclaimer']]
                ax = self.fig.add_subplot(2, 1, 1)
                ax.scatter(res['x'], res['y'], s=14, c='C0', label='data')
                b = res['band']
                ax.plot(b['x'], b['y'], 'C3', label=f"{res['model']} fit")
                ax.fill_between(b['x'], b['lo'], b['hi'], color='C3', alpha=0.15, label='95 % CI of the mean')
                ax.set_xlabel(_label(r['x'])); ax.set_ylabel(_label(r['y'])); ax.grid(alpha=0.3); ax.legend(fontsize=8)
                ax.set_title(f"{r['name']}  (R^2 {res['r2']:.3f}, n {res['n']})", fontsize=10)
                ax2 = self.fig.add_subplot(2, 1, 2, sharex=ax)
                ax2.axhline(0, color='k', lw=0.8); ax2.scatter(res['x'], res['residuals'], s=12, c='C2')
                ax2.set_xlabel(_label(r['x'])); ax2.set_ylabel('residual' + (' (log y)' if res['model'] == 'power' else '')); ax2.grid(alpha=0.3)
        elif r['kind'] == 'angular':
            if res.get('n'):
                lines.append(f"n = {res['n']}: mean direction error {res['mean_error_deg']:.1f} deg, circular std {res['circular_std_deg']:.1f} deg, within 30 deg {res['within_30deg'] * 100:.0f} %")
                ax = self.fig.add_subplot(1, 2, 1)
                ax.scatter(res['commanded'], res['motion'], s=14); ax.plot([0, 360], [0, 360], 'k--', lw=0.8)
                ax.set_xlabel('commanded / field direction [deg]'); ax.set_ylabel('direction of motion [deg]'); ax.set_xlim(0, 360); ax.set_ylim(0, 360); ax.grid(alpha=0.3)
                ax2 = self.fig.add_subplot(1, 2, 2)
                ax2.hist(res['errors_deg'], bins=np.arange(-180, 181, 15), color='C1'); ax2.set_xlabel('direction error [deg]'); ax2.set_ylabel('count'); ax2.grid(alpha=0.3)
            else:
                lines.append('no pulses with a measurable direction')
        else:
            t = r['data']
            if len(t):
                lines.append(f"{len(t)} pulses; table of per-pulse excitation and response below (export writes episodes.csv)")
                ax = self.fig.add_subplot(1, 1, 1)
                ax.bar(t['episode'], t['mean_speed_px_s'], color='C0', label='mean speed [px/s]')
                ax2 = ax.twinx(); ax2.plot(t['episode'], t['ctl_pwm_mag'], 'C3o-', label='duty'); ax2.set_ylabel('duty', color='C3')
                ax.set_xlabel('pulse #'); ax.set_ylabel('mean speed [px/s]'); ax.set_title('response per excitation episode'); ax.grid(alpha=0.3)
                for _, row in t.iterrows():
                    lines.append(f"  pulse {int(row['episode'])}: duty {row['ctl_pwm_mag']:.3f} dir {row.get('ctl_dir_sp', float('nan')):.0f} deg -> mean {row['mean_speed_px_s']:.1f} px/s, peak {row['peak_speed_px_s']:.1f}, net {row['net_displacement_px']:.1f} px")
            else:
                lines.append('no coils-on episodes in this recording')
        self.result.setPlainText('\n'.join(lines))
        self.canvas.draw_idle()

    def export(self):
        if self.last is None or self.exp is None:
            return None
        d = os.path.join(self.exp.path, 'analysis')
        os.makedirs(d, exist_ok=True)
        key = self.last['name'].split()[0] if self.last['name'] != 'custom' else f"custom_{self.last['x']}_vs_{self.last['y']}"
        res = self.last['result']
        with open(os.path.join(d, f'correlation_{key}.json'), 'w', encoding='utf-8') as f:
            json.dump({k: v for k, v in res.items() if k not in ('band',)}, f, indent=2, default=str)
        if self.last['kind'] == 'xy' and 'x' in res:
            pd.DataFrame(dict(x=res['x'], y=res['y'], residual=res['residuals'])).to_csv(os.path.join(d, f'correlation_{key}.csv'), index=False)
        figs = save_figure(self.fig, os.path.join(d, 'figures', f'correlation_{key}'))
        self.log(f'correlation exported: analysis/correlation_{key}.json, {figs[0]}')
        return figs


# ============================================================================ comparison
class ComparisonTab(QWidget):
    def __init__(self, get_experiments: Callable[[], list], log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.get_experiments, self.log = get_experiments, log
        self.cal = None
        self.table_df = None
        self.stats_df = None
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        self.per_episode = QCheckBox('one row per pulse'); self.per_episode.setChecked(False)
        self.group = QComboBox(); self.group.addItems(GROUP_KEYS)
        self.group.setCurrentText('ctl_pwm_mag')
        self.metric = QComboBox(); self.metric.addItems(METRICS)
        self.xaxis = QComboBox(); self.xaxis.addItems(['ctl_pwm_mag', 'est_i_total_a', 'est_b_mag_mT', 'est_grad_bmag_mT_mm', 'case_duty'])
        self.series = QComboBox(); self.series.addItems(['particle_id', 'particle_shape', 'ctl_dir_sp', 'case_direction_deg', 'experiment_id'])
        self.series.setCurrentText('ctl_dir_sp')
        self.build_btn = QPushButton('Build table'); self.build_btn.clicked.connect(self.build)
        self.plot_btn = QPushButton('Plot'); self.plot_btn.clicked.connect(self.plot); self.plot_btn.setEnabled(False)
        self.export_btn = QPushButton('Export comparison ...'); self.export_btn.clicked.connect(self.export); self.export_btn.setEnabled(False)
        for w in (self.per_episode, QLabel('group by'), self.group, QLabel('metric'), self.metric, QLabel('x axis'), self.xaxis, QLabel('series'), self.series,
                  self.build_btn, self.plot_btn, self.export_btn):
            h.addWidget(w)
        v.addLayout(h)
        self.table = QTableWidget(0, 0)
        self.table.setMaximumHeight(220)
        v.addWidget(self.table)
        self.stats_text = QPlainTextEdit(); self.stats_text.setReadOnly(True); self.stats_text.setMaximumHeight(110)
        v.addWidget(self.stats_text)
        self.fig = Figure(figsize=(7, 4), tight_layout=True)
        self.canvas = FigureCanvas(self.fig); self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.canvas, 1)

    def set_calibration(self, cal):
        self.cal = cal

    def build(self):
        exps = list(self.get_experiments())
        if not exps:
            self.stats_text.setPlainText('load experiments first')
            return None
        t = experiment_table(exps, per_episode=self.per_episode.isChecked(), um_per_px=self.cal.um_per_px if self.cal else None)
        self.table_df = t
        cols = [c for c in ('experiment_id', 'particle_id', 'particle_shape', 'case_type', 'case_direction_deg', 'case_duty', 'ctl_pwm_mag', 'ctl_dir_sp',
                            'est_i_total_a', 'est_b_mag_mT', 'est_grad_bmag_mT_mm', 'mean_speed_px_s', 'peak_speed_px_s', 'net_displacement_px',
                            'direction_error_deg', 'eccentricity', 'aspect_ratio', 'valid') if c in t.columns]
        self.table.setRowCount(len(t)); self.table.setColumnCount(len(cols)); self.table.setHorizontalHeaderLabels(cols)
        for i, (_, r) in enumerate(t.iterrows()):
            for j, c in enumerate(cols):
                v = r[c]
                self.table.setItem(i, j, QTableWidgetItem('' if (isinstance(v, float) and v != v) else (f'{v:.4g}' if isinstance(v, float) else str(v))))
        self.stats()
        self.plot_btn.setEnabled(True); self.export_btn.setEnabled(True)
        return t

    def stats(self):
        if self.table_df is None:
            return None
        s = group_stats(self.table_df, self.group.currentText(), self.metric.currentText())
        self.stats_df = s
        if s is None or not len(s):
            self.stats_text.setPlainText('no data for this grouping / metric')
            return s
        lines = [f"{self.metric.currentText()} grouped by {self.group.currentText()}  (mean +/- std, sem, 95 % CI half-width, n)"]
        for _, r in s.iterrows():
            lines.append(f"  {r[self.group.currentText()]!s:>10}: {r['mean']:.4g} +/- {r['std']:.3g}  sem {r['sem']:.3g}  ci95 {r['ci95_halfwidth']:.3g}  n={int(r['n'])}")
        self.stats_text.setPlainText('\n'.join(lines))
        return s

    def plot(self):
        if self.table_df is None:
            return
        self.stats()
        t = self.table_df
        x, y, ser = self.xaxis.currentText(), self.metric.currentText(), self.series.currentText()
        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        if x not in t or y not in t:
            ax.text(0.5, 0.5, f'missing column ({x} or {y})', ha='center', transform=ax.transAxes)
            self.canvas.draw_idle(); return
        keys = t[ser].unique() if ser in t else [None]
        for k in keys:
            sub = t if k is None else t[t[ser] == k]
            sub = sub.dropna(subset=[x, y]).sort_values(x)
            if len(sub) == 0:
                continue
            g = group_stats(sub, x, y)
            if len(g) and g['n'].max() > 1:
                ax.errorbar(g[x], g['mean'], yerr=g['std'].fillna(0), fmt='o-', capsize=3, label=f'{ser}={k}' if k is not None else 'all')
            else:
                ax.plot(sub[x], sub[y], 'o-', label=f'{ser}={k}' if k is not None else 'all')
        ax.set_xlabel(_label(x) if x in VARIABLES else x); ax.set_ylabel(_label(y) if y in VARIABLES else y)
        ax.set_title(f'{y} vs {x} (mean +/- std where repeated)', fontsize=10); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        self.canvas.draw_idle()

    def export(self, out_dir: Optional[str] = None):
        if self.table_df is None:
            return None
        if out_dir is None:
            out_dir = QFileDialog.getExistingDirectory(self, 'Folder for the comparison export')
            if not out_dir:
                return None
        self.plot()
        figs = save_figure(self.fig, os.path.join(out_dir, 'figures', f"comparison_{self.metric.currentText()}_vs_{self.xaxis.currentText()}"))
        p = write_comparison_report(self.table_df, self.stats_df, self.group.currentText(), self.metric.currentText(), out_dir,
                                    figures={'comparison': figs[0]})
        self.log(f'comparison exported: {p}')
        return p


# ============================================================================ export
class ExportTab(QWidget):
    def __init__(self, window, log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.win, self.log = window, log
        v = QVBoxLayout(self)
        v.addWidget(QLabel('Everything is written under <experiment>/analysis/; raw recordings are never modified.'))
        self.csv_btn = QPushButton('Export all CSVs for the current experiment (motion, episodes, geometry, correlation A-H)')
        self.csv_btn.clicked.connect(self.export_csvs)
        self.fig_btn = QPushButton('Export figures of the current experiment (motion, geometry, correlation A-H) as PNG + SVG')
        self.fig_btn.clicked.connect(self.export_figures)
        self.rep_btn = QPushButton('Write experiment report (analysis/report.md, with figures)')
        self.rep_btn.clicked.connect(self.write_report)
        self.cmp_btn = QPushButton('Write comparison report for all loaded experiments ...')
        self.cmp_btn.clicked.connect(lambda: self.win.comparison.build() is not None and self.win.comparison.export())
        for b in (self.csv_btn, self.fig_btn, self.rep_btn, self.cmp_btn):
            v.addWidget(b)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True)
        v.addWidget(self.out, 1)

    def _um(self):
        return self.win.calibration.cal.um_per_px if self.win.calibration.cal else None

    def export_csvs(self):
        exp = self.win.current
        if exp is None:
            return None
        out = export_experiment_csvs(exp, um_per_px=self._um())
        self.out.appendPlainText('\n'.join(f'{k}: {v}' for k, v in out.items()) or 'nothing to export (no positions)')
        return out

    def export_figures(self):
        exp = self.win.current
        if exp is None:
            return None
        d = os.path.join(exp.path, 'analysis', 'figures')
        figs = {}
        if self.win.motion.compute() is not None:
            figs['motion'] = save_figure(self.win.motion.fig, os.path.join(d, 'motion'))[0]
        if self.win.geometry.compute() is not None:
            figs['geometry'] = save_figure(self.win.geometry.fig, os.path.join(d, 'geometry'))[0]
        for name in ANALYSES:
            self.win.correlation.analysis.setCurrentText(name)
            if self.win.correlation.run() is not None:
                figs[name] = save_figure(self.win.correlation.fig, os.path.join(d, f"correlation_{name.split()[0]}"))[0]
        self.out.appendPlainText('\n'.join(f'{k}: {v}' for k, v in figs.items()))
        return figs

    def write_report(self):
        exp = self.win.current
        if exp is None:
            return None
        figs = self.export_figures()
        p = write_experiment_report(exp, um_per_px=self._um(), figures=figs)
        self.out.appendPlainText(f'report: {p}')
        self.log(f'report written: {p}')
        return p
