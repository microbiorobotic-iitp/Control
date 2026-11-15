"""Phase 7 tabs: Motion (trajectory, speed / acceleration / direction vs time with excitation) and Geometry (shape vs time
with excitation).  Both export CSV into <experiment>/analysis/."""
from __future__ import annotations

import json
import os
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
                             QSizePolicy, QDoubleSpinBox)

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..geometry_analysis import geometry_time_series, summarise_geometry
from ..motion_analysis import align_excitation, kinematics, positions_from_experiment, summarise_motion
from ..particle_tracking import OfflineTracker


def _unit(df, px_col, um_col):
    return (um_col, um_col.replace('_um', ' [um').replace('_s', '/s') + ']') if um_col in df else (px_col, px_col.replace('_px', ' [px').replace('_s', '/s') + ']')


class MotionTab(QWidget):
    def __init__(self, log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.log = log
        self.exp = None
        self.cal = None
        self.motion: Optional[pd.DataFrame] = None
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        self.source = QComboBox()
        for txt, val in (('auto (offline track if present, else live tracker)', 'auto'), ('offline track (analysis/track.csv)', 'track'),
                         ('live tracker positions (control.csv)', 'control')):
            self.source.addItem(txt, val)
        self.smooth = QSpinBox(); self.smooth.setRange(1, 31); self.smooth.setValue(1); self.smooth.setPrefix('smooth '); self.smooth.setSuffix(' frames')
        self.max_gap = QDoubleSpinBox(); self.max_gap.setRange(1.5, 20); self.max_gap.setValue(3.0); self.max_gap.setPrefix('gap > '); self.max_gap.setSuffix(' x median dt')
        self.compute_btn = QPushButton('Compute')
        self.compute_btn.clicked.connect(self.compute)
        self.export_btn = QPushButton('Export analysis/motion.csv')
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        for w in (QLabel('positions'), self.source, self.smooth, self.max_gap, self.compute_btn, self.export_btn):
            h.addWidget(w)
        h.addStretch(1)
        v.addLayout(h)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(120)
        v.addWidget(self.summary)
        self.fig = Figure(figsize=(7, 6), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.canvas, 1)

    def set_experiment(self, exp):
        self.exp = exp
        self.motion = None
        self.export_btn.setEnabled(False)
        self.summary.setPlainText('' if exp is None else 'press Compute')
        self.fig.clear()
        self.canvas.draw_idle()

    def set_calibration(self, cal):
        self.cal = cal

    def compute(self):
        if self.exp is None:
            return None
        pos = positions_from_experiment(self.exp, self.source.currentData())
        if pos is None:
            self.summary.setPlainText('no positions: track the particle (Tracking tab) or record with the live tracker')
            return None
        um = self.cal.um_per_px if self.cal else None
        m = kinematics(pos, um_per_px=um, smooth_frames=self.smooth.value(), max_gap=self.max_gap.value())
        m = align_excitation(self.exp, m)
        m.attrs['positions_source'] = pos.attrs.get('source', '')
        self.motion = m
        s = summarise_motion(m)
        on = m[m['excited'] == 1] if 'excited' in m else m.iloc[0:0]
        s_on = summarise_motion(on) if len(on) > 1 else {}
        lines = [f"positions: {m.attrs['positions_source']}   median frame interval {m.attrs['median_frame_interval_s'] * 1000:.1f} ms   "
                 f"units: {'um (' + f'{um:.4f} um/px)' if um else 'px (no calibration)'}",
                 f"whole record: {s.get('detected')}/{s.get('frames')} frames detected, {s.get('gaps')} gaps; distance {s.get('distance_px', float('nan')):.1f} px, "
                 f"net displacement {s.get('net_displacement_px', float('nan')):.1f} px at {s.get('net_direction_deg', float('nan')):.0f} deg, "
                 f"average velocity {s.get('avg_velocity_px_s', float('nan')):.1f} px/s, mean speed {s.get('mean_speed_px_s', float('nan')):.1f}, max {s.get('max_speed_px_s', float('nan')):.1f} px/s"]
        if s_on:
            lines.append(f"coils on ({s_on.get('frames')} frames): mean speed {s_on.get('mean_speed_px_s', float('nan')):.1f} px/s, max {s_on.get('max_speed_px_s', float('nan')):.1f}, "
                         f"net displacement {s_on.get('net_displacement_px', float('nan')):.1f} px at {s_on.get('net_direction_deg', float('nan')):.0f} deg")
        self.summary.setPlainText('\n'.join(lines))
        self.plot(m)
        self.export_btn.setEnabled(True)
        return m

    def plot(self, m):
        self.fig.clear()
        t = m['t_mono'].to_numpy(float)
        xc, xl = _unit(m, 'x_px', 'x_um'); yc, yl = _unit(m, 'y_px', 'y_um')
        ax1 = self.fig.add_subplot(2, 2, 1)
        ex = m['excited'].to_numpy(bool) if 'excited' in m else np.zeros(len(m), bool)
        ax1.plot(m[xc], m[yc], '-', color='0.6', lw=1)
        ax1.scatter(m[xc][~ex], m[yc][~ex], s=6, c='C0', label='coils off')
        ax1.scatter(m[xc][ex], m[yc][ex], s=6, c='C3', label='coils on')
        ax1.invert_yaxis(); ax1.set_aspect('equal', adjustable='datalim'); ax1.set_xlabel(xl); ax1.set_ylabel(yl + ' (image y down)'); ax1.set_title('trajectory'); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
        sc, sl = _unit(m, 'speed_px_s', 'speed_um_s')
        ax2 = self.fig.add_subplot(2, 2, 2)
        ax2.plot(t, m[sc], 'C0', lw=1)
        ax2.set_ylabel(sl); ax2.set_title('speed'); ax2.grid(alpha=0.3)
        if 'ctl_pwm_mag' in m:
            ax2b = ax2.twinx(); ax2b.fill_between(t, 0, m['ctl_pwm_mag'].fillna(0), color='C3', alpha=0.2, step='post'); ax2b.set_ylabel('pwm duty', color='C3')
        ac, al = _unit(m, 'accel_px_s2', 'accel_um_s2')
        ax3 = self.fig.add_subplot(2, 2, 3, sharex=ax2)
        ax3.plot(t, m[ac], 'C2', lw=1); ax3.set_ylabel(al); ax3.set_xlabel('t_mono [s]'); ax3.set_title('acceleration magnitude'); ax3.grid(alpha=0.3)
        ax4 = self.fig.add_subplot(2, 2, 4, sharex=ax2)
        ax4.plot(t, m['direction_deg'], '.', ms=3, color='C1', label='motion')
        if 'ctl_dir_sp' in m:
            d = m['ctl_dir_sp'].where(ex)
            ax4.plot(t, d, 'k--', lw=1, label='commanded (coils on)')
        ax4.set_ylim(0, 360); ax4.set_ylabel('direction [deg, CCW from +x]'); ax4.set_xlabel('t_mono [s]'); ax4.set_title('direction of motion'); ax4.legend(fontsize=8); ax4.grid(alpha=0.3)
        self.canvas.draw_idle()

    def export(self):
        if self.motion is None or self.exp is None:
            return None
        d = os.path.join(self.exp.path, 'analysis')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, 'motion.csv')
        self.motion.to_csv(p, index=False, float_format='%.5f')
        with open(os.path.join(d, 'motion_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(summary=summarise_motion(self.motion), params=dict(self.motion.attrs)), f, indent=2, default=str)
        self.log(f'motion exported: {p}')
        return p


class GeometryTab(QWidget):
    def __init__(self, log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.log = log
        self.exp = None
        self.cal = None
        self.geom: Optional[pd.DataFrame] = None
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        self.compute_btn = QPushButton('Compute from analysis/track.csv')
        self.compute_btn.clicked.connect(self.compute)
        self.export_btn = QPushButton('Export analysis/geometry.csv')
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        h.addWidget(self.compute_btn); h.addWidget(self.export_btn); h.addStretch(1)
        v.addLayout(h)
        self.summary = QPlainTextEdit(); self.summary.setReadOnly(True); self.summary.setMaximumHeight(130)
        v.addWidget(self.summary)
        self.fig = Figure(figsize=(7, 6), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.canvas, 1)

    def set_experiment(self, exp):
        self.exp = exp
        self.geom = None
        self.export_btn.setEnabled(False)
        self.summary.setPlainText('' if exp is None else 'press Compute (needs a saved track)')
        self.fig.clear(); self.canvas.draw_idle()

    def set_calibration(self, cal):
        self.cal = cal

    def compute(self):
        if self.exp is None:
            return None
        tr = OfflineTracker.load_csv(self.exp.path)
        if tr is None:
            self.summary.setPlainText('no analysis/track.csv: track the particle first (Tracking tab, Save track)')
            return None
        um = self.cal.um_per_px if self.cal else None
        g = geometry_time_series(tr, um_per_px=um)
        pos = positions_from_experiment(self.exp, 'track')
        m = align_excitation(self.exp, kinematics(pos))
        g['excited'] = m['excited'].to_numpy() if 'excited' in m else 0
        g['ctl_dir_sp'] = m['ctl_dir_sp'].to_numpy() if 'ctl_dir_sp' in m else np.nan
        self.geom = g
        s = summarise_geometry(g, g['excited'])
        shape = self.exp.meta.particle_shape
        lines = [f"shape class (manual, initial): {shape}   frames {len(g)}   units: {'um' if um else 'px'}"]
        for key in ('eccentricity', 'aspect_ratio', 'major_axis_px', 'area_px2', 'circularity'):
            a = s['all'].get(key)
            if a:
                on, off = s.get('coils_on', {}).get(key), s.get('coils_off', {}).get(key)
                lines.append(f"{key:14s} mean {a['mean']:.3f} +/- {a['std']:.3f}" + (f"   coils on {on['mean']:.3f}  off {off['mean']:.3f}" if on and off else ''))
        o = s['all'].get('orientation_deg')
        if o:
            lines.append(f"orientation axial mean {o['axial_mean']:.1f} deg, alignment {o['alignment']:.2f} (1 = all frames parallel)")
        self.summary.setPlainText('\n'.join(lines))
        self.plot(g)
        self.export_btn.setEnabled(True)
        return g

    def plot(self, g):
        self.fig.clear()
        t = g['t_mono'].to_numpy(float)
        ex = g['excited'].to_numpy(bool) if 'excited' in g else np.zeros(len(g), bool)
        def shade(ax):
            if ex.any():
                ax.fill_between(t, 0, 1, where=ex, transform=ax.get_xaxis_transform(), color='C3', alpha=0.12, step='post')
        panels = [('eccentricity', 'eccentricity'), ('aspect_ratio', 'aspect ratio'), (('major_axis_px', 'minor_axis_px'), 'major / minor axis [px]'),
                  ('area_px2', 'projected area [px^2]'), ('orientation_unwrapped_deg', 'orientation [deg, unwrapped]'), ('circularity', 'circularity')]
        for i, (col, label) in enumerate(panels):
            ax = self.fig.add_subplot(3, 2, i + 1)
            if isinstance(col, tuple):
                for c in col:
                    ax.plot(t, g[c], lw=1, label=c.replace('_px', ''))
                ax.legend(fontsize=7)
            else:
                ax.plot(t, g[col], lw=1)
                if col == 'orientation_unwrapped_deg' and 'ctl_dir_sp' in g:
                    ax.plot(t, g['ctl_dir_sp'].where(ex), 'k--', lw=1, label='commanded dir'); ax.legend(fontsize=7)
            shade(ax)
            ax.set_ylabel(label, fontsize=8); ax.grid(alpha=0.3)
            if i >= 4:
                ax.set_xlabel('t_mono [s]')
        self.canvas.draw_idle()

    def export(self):
        if self.geom is None or self.exp is None:
            return None
        d = os.path.join(self.exp.path, 'analysis')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, 'geometry.csv')
        self.geom.to_csv(p, index=False, float_format='%.5f')
        with open(os.path.join(d, 'geometry_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summarise_geometry(self.geom, self.geom['excited']), f, indent=2, default=str)
        self.log(f'geometry exported: {p}')
        return p
