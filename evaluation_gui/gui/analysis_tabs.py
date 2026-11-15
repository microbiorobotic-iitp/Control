"""Phase 6 tabs of the Evaluation GUI: pixel calibration and particle tracking.  Both act on the frame currently
shown in the VideoPlayer (pause, pick a frame, click / drag on it)."""
from __future__ import annotations

import math
import os
from typing import Callable, Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                             QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QCheckBox)

from ..calibration import CalibrationLibrary, PixelCalibration
from ..particle_detection import GEOMETRY_KEYS, classify_notes, detect_contours, geometry, prep_gray
from ..particle_tracking import OfflineTracker


def _spin(lo, hi, step, dec=2, suffix='', value=0.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    s.setValue(value)
    return s


# ====================================================================================== calibration
class CalibrationTab(QWidget):
    """Two clicks on the paused frame + the physical distance -> um/px with uncertainty; save with the experiment and/or in the library."""
    calibrationChanged = pyqtSignal(object)      # PixelCalibration or None

    def __init__(self, player, library_root: str, log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.player, self.log = player, log
        self.library = CalibrationLibrary(library_root)
        self.exp = None
        self.points = []
        self.cal: Optional[PixelCalibration] = None
        v = QVBoxLayout(self)
        g = QGroupBox('1. Pause the video at a frame with a known distance, 2. click two points, 3. enter the distance')
        f = QFormLayout(g)
        self.pick_btn = QPushButton('Pick two points on the frame')
        self.pick_btn.setCheckable(True)
        self.pick_btn.toggled.connect(self._pick)
        self.pts_label = QLabel('no points')
        self.dist = _spin(0.001, 1e6, 1.0, 3, ' um', 100.0)
        self.dist_sigma = _spin(0.0, 1e6, 0.1, 3, ' um', 0.0)
        self.optics = QLineEdit()
        self.optics.setPlaceholderText('optical configuration, e.g. 4x objective / USB microscope / 640x480')
        self.compute_btn = QPushButton('Compute calibration')
        self.compute_btn.clicked.connect(self.compute)
        f.addRow(self.pick_btn, self.pts_label)
        f.addRow('Physical distance', self.dist)
        f.addRow('Distance uncertainty (1 sigma)', self.dist_sigma)
        f.addRow('Optical configuration', self.optics)
        f.addRow(self.compute_btn)
        v.addWidget(g)
        self.result = QLabel('no calibration')
        self.result.setWordWrap(True)
        v.addWidget(self.result)
        g2 = QGroupBox('Save / reuse')
        h = QHBoxLayout(g2)
        self.save_exp_btn = QPushButton('Save with this experiment')
        self.save_exp_btn.clicked.connect(self.save_to_experiment)
        self.lib_name = QLineEdit()
        self.lib_name.setPlaceholderText('library name')
        self.save_lib_btn = QPushButton('Save to library')
        self.save_lib_btn.clicked.connect(self.save_to_library)
        self.lib_combo = QComboBox()
        self.load_lib_btn = QPushButton('Load from library')
        self.load_lib_btn.clicked.connect(self.load_from_library)
        for w in (self.save_exp_btn, self.lib_name, self.save_lib_btn, self.lib_combo, self.load_lib_btn):
            h.addWidget(w)
        v.addWidget(g2)
        v.addStretch(1)
        self.refresh_library()

    def set_experiment(self, exp):
        self.exp = exp
        self.points = []
        self.pts_label.setText('no points')
        self.pick_btn.setChecked(False)
        self.cal = None
        if exp is not None:
            p = os.path.join(exp.path, 'analysis', 'calibration.json')
            if os.path.isfile(p):
                try:
                    self.cal = PixelCalibration.load(p)
                except Exception as e:
                    self.log(f'calibration.json unreadable: {e}')
            if self.cal is None and exp.meta.camera.pixel_size_um:
                self.result.setText(f'metadata pixel size {exp.meta.camera.pixel_size_um} um/px (no calibration file)')
        self._show()
        self.calibrationChanged.emit(self.cal)

    def _pick(self, on):
        self.player.set_select_mode('point' if on else 'none')
        if on:
            self.points = []
            self.pts_label.setText('click point 1')

    def on_point(self, x, y):
        if not self.pick_btn.isChecked():
            return
        self.points.append((x, y))
        if len(self.points) == 1:
            self.pts_label.setText(f'p1 = ({x:.1f}, {y:.1f}) px, click point 2')
        else:
            self.pts_label.setText(f'p1 = ({self.points[0][0]:.1f}, {self.points[0][1]:.1f})  p2 = ({x:.1f}, {y:.1f})  '
                                   f'd = {math.hypot(x - self.points[0][0], y - self.points[0][1]):.1f} px')
            self.pick_btn.setChecked(False)
        self.player.refresh()

    def compute(self):
        if len(self.points) != 2:
            self.log('pick two points first')
            return None
        try:
            self.cal = PixelCalibration.from_points(self.points[0], self.points[1], self.dist.value(), self.dist_sigma.value(),
                                                    optical_config=self.optics.text().strip(), source_experiment=self.exp.name if self.exp else '',
                                                    frame_index=self.player.index)
        except ValueError as e:
            self.log(f'calibration: {e}')
            return None
        self._show()
        self.calibrationChanged.emit(self.cal)
        return self.cal

    def _show(self):
        if self.cal is None:
            self.result.setText('no calibration (geometry will be reported in pixels only)')
        else:
            self.result.setText('calibration: ' + self.cal.describe() + f'\nfrom {self.cal.source_experiment or "?"} frame {self.cal.frame_index}, {self.cal.created_utc}')

    def save_to_experiment(self):
        if self.cal is None or self.exp is None:
            return
        p = os.path.join(self.exp.path, 'analysis', 'calibration.json')
        self.cal.save(p)
        self.log(f'calibration saved: {p}')

    def save_to_library(self):
        if self.cal is None:
            return
        name = self.lib_name.text().strip() or (self.cal.optical_config or 'calibration')
        p = self.library.save(name, self.cal)
        self.log(f'calibration saved to library: {p}')
        self.refresh_library()

    def refresh_library(self):
        self.lib_combo.clear()
        self.lib_combo.addItems(self.library.names())

    def load_from_library(self):
        name = self.lib_combo.currentText()
        if not name:
            return
        self.cal = self.library.load(name)
        self.log(f'calibration loaded from library "{name}": {self.cal.describe()} (reuse only for the same, validated optics)')
        self._show()
        self.calibrationChanged.emit(self.cal)

    def overlay(self, img, index):
        for i, (x, y) in enumerate(self.points):
            cv2.drawMarker(img, (int(x), int(y)), (0, 200, 255), cv2.MARKER_CROSS, 16, 1)
        if len(self.points) == 2:
            cv2.line(img, tuple(int(v) for v in self.points[0]), tuple(int(v) for v in self.points[1]), (0, 200, 255), 1)


# ====================================================================================== tracking
class _TrackWorker(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(int, str)

    def __init__(self, tracker: OfflineTracker, frame: int, roi, end: Optional[int]):
        super().__init__()
        self.tracker, self.frame, self.roi, self.end = tracker, frame, roi, end
        self._stop = False

    def run(self):
        try:
            n = self.tracker.reseed(self.frame, self.roi, self.end, progress=lambda i, e: (self.progress.emit(i, e), not self._stop)[1])
            self.done.emit(n, '')
        except Exception as e:
            self.done.emit(0, f'{type(e).__name__}: {e}')

    def stop(self):
        self._stop = True


class TrackingTab(QWidget):
    """Manual selection -> automatic tracking forward -> correction -> save analysis/track.csv.  Shows the geometry of the current frame."""
    trackChanged = pyqtSignal()

    def __init__(self, player, log: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.player, self.log = player, log
        self.exp = None
        self.tracker: Optional[OfflineTracker] = None
        self.cal: Optional[PixelCalibration] = None
        self.worker: Optional[_TrackWorker] = None
        v = QVBoxLayout(self)
        g = QGroupBox('Selection and tracking')
        f = QFormLayout(g)
        self.shape_label = QLabel('-')
        f.addRow('Shape class (from experiment metadata, initial)', self.shape_label)
        self.select_btn = QPushButton('Select particle: drag a box on the current frame')
        self.select_btn.setCheckable(True)
        self.select_btn.toggled.connect(lambda on: self.player.set_select_mode('box' if on else 'none'))
        self.roi_label = QLabel('no box')
        f.addRow(self.select_btn, self.roi_label)
        h = QHBoxLayout()
        self.learn = QSpinBox(); self.learn.setRange(3, 60); self.learn.setValue(15)
        self.margin = _spin(0, 100, 1, 0, '', 12.0)
        self.end_frame = QSpinBox(); self.end_frame.setRange(-1, 10 ** 7); self.end_frame.setValue(-1); self.end_frame.setSpecialValueText('end')
        for lab, w in (('learn frames', self.learn), ('dark margin', self.margin), ('track until frame', self.end_frame)):
            h.addWidget(QLabel(lab)); h.addWidget(w)
        f.addRow('Parameters', h)
        h2 = QHBoxLayout()
        self.track_btn = QPushButton('Track forward from this frame')
        self.track_btn.clicked.connect(self.track_forward)
        self.correct_btn = QPushButton('Correct here (box on this frame, re-track)')
        self.correct_btn.clicked.connect(self.track_forward)
        self.clear_btn = QPushButton('Clear from this frame')
        self.clear_btn.clicked.connect(self.clear_from_here)
        self.stop_btn = QPushButton('Stop')
        self.stop_btn.clicked.connect(self.stop)
        for b in (self.track_btn, self.correct_btn, self.clear_btn, self.stop_btn):
            h2.addWidget(b)
        f.addRow(h2)
        self.progress = QProgressBar()
        f.addRow(self.progress)
        v.addWidget(g)
        h3 = QHBoxLayout()
        self.cov_label = QLabel('no track')
        self.save_btn = QPushButton('Save track (analysis/track.csv)')
        self.save_btn.clicked.connect(self.save)
        self.show_trail = QCheckBox('show trajectory'); self.show_trail.setChecked(True)
        self.show_trail.toggled.connect(lambda _: self.player.refresh())
        h3.addWidget(self.cov_label, 1); h3.addWidget(self.show_trail); h3.addWidget(self.save_btn)
        v.addLayout(h3)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(['measure (current frame)', 'value'])
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)
        self._roi = None

    def set_experiment(self, exp):
        self.stop()
        self.exp = exp
        self._roi = None
        self.roi_label.setText('no box')
        self.select_btn.setChecked(False)
        self.tracker = OfflineTracker(exp, um_per_px=self.cal.um_per_px if self.cal else None) if (exp is not None and exp.frames is not None) else None
        if exp is not None:
            self.shape_label.setText(exp.meta.particle_shape)
            prev = OfflineTracker.load_csv(exp.path)
            if prev is not None and self.tracker is not None:
                for _, r in prev.iterrows():
                    if r['status'] != 'absent':
                        self.tracker.rows[int(r['frame_index'])] = r.to_dict()
                self.log(f'loaded existing track: {len(prev)} rows')
        self._update_coverage()
        self.table.setRowCount(0)

    def set_calibration(self, cal):
        self.cal = cal
        if self.tracker is not None:
            self.tracker.um_per_px = cal.um_per_px if cal else None

    def on_box(self, x, y, w, h):
        if not self.select_btn.isChecked():
            return
        self._roi = (x, y, w, h)
        self.roi_label.setText(f'box ({x}, {y}, {w}, {h}) on frame {self.player.index}')
        self.select_btn.setChecked(False)
        self.player.refresh()

    def track_forward(self):
        if self.tracker is None or self._roi is None:
            self.log('select the particle with a box first')
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.tracker.learn_frames = int(self.learn.value())
        self.tracker.dark_margin = float(self.margin.value())
        end = None if self.end_frame.value() < 0 else int(self.end_frame.value())
        self.worker = _TrackWorker(self.tracker, self.player.index, self._roi, end)
        self.worker.progress.connect(self._progress)
        self.worker.done.connect(self._done)
        self.progress.setRange(self.player.index, self.tracker.n - 1 if end is None else end)
        self.worker.start()

    def _progress(self, i, e):
        self.progress.setValue(i)

    def _done(self, n, err):
        if err:
            self.log(f'tracking failed: {err}')
        else:
            self.log(f'tracked {n} frames; coverage {self.tracker.coverage()}')
        self._update_coverage()
        self.player.refresh()
        self.trackChanged.emit()

    def stop(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)

    def clear_from_here(self):
        if self.tracker is not None:
            self.tracker.clear_from(self.player.index)
            self._update_coverage()
            self.player.refresh()
            self.trackChanged.emit()

    def save(self):
        if self.tracker is None or self.exp is None:
            return None
        p = self.tracker.save(calibration=self.cal.to_dict() if self.cal else None, shape=self.exp.meta.particle_shape)
        self.log(f'track saved: {p}')
        return p

    def _update_coverage(self):
        if self.tracker is None:
            self.cov_label.setText('no track')
            return
        c = self.tracker.coverage()
        self.cov_label.setText(f"tracked {c['tracked']} / {c['frames']} frames  (full {c['full']}, partial {c['partial']}, absent {c['absent']}, seeds {c['manual_seeds']})")

    # ---- per-frame display ---------------------------------------------------------------------------
    def show_frame_geometry(self, index: int):
        self.table.setRowCount(0)
        if self.tracker is None:
            return
        r = self.tracker.rows.get(index)
        if r is None:
            return
        items = [('status', r['status']), ('confidence', r['confidence']), ('t_mono [s]', f"{r['t_mono']:.3f}")]
        for k in GEOMETRY_KEYS:
            v = r.get(k, float('nan'))
            if v == v:
                items.append((k, f'{v:.3f}'))
        if self.cal is not None:
            for k in ('cx_um', 'cy_um', 'equiv_diameter_um', 'major_axis_um', 'minor_axis_um', 'feret_max_um', 'feret_min_um', 'area_um2'):
                v = r.get(k, float('nan'))
                if v == v:
                    items.append((k, f'{v:.3f}'))
        if self.exp is not None and r['status'] != 'absent':
            for k, v in classify_notes(self.exp.meta.particle_shape, r).items():
                items.append((k, v if isinstance(v, str) else f'{v:.3f}'))
        self.table.setRowCount(len(items))
        for i, (k, v) in enumerate(items):
            self.table.setItem(i, 0, QTableWidgetItem(str(k)))
            self.table.setItem(i, 1, QTableWidgetItem(str(v)))

    def overlay(self, img, index):
        if self._roi is not None and self.select_btn.isChecked() is False and index == self.player.index:
            x, y, w, h = self._roi
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 200, 0), 1)
        if self.tracker is None:
            return
        if self.show_trail.isChecked():
            pts = []
            for i in range(max(0, index - 300), index + 1):
                r = self.tracker.rows.get(i)
                if r is not None and r['cx_px'] == r['cx_px']:
                    pts.append((int(r['cx_px']), int(r['cy_px'])))
                elif pts:
                    pts.append(None)
            prev = None
            for p in pts:
                if p is not None and prev is not None:
                    cv2.line(img, prev, p, (0, 0, 255), 2)
                prev = p
        r = self.tracker.rows.get(index)
        if r is not None and r['cx_px'] == r['cx_px']:
            c = (int(r['cx_px']), int(r['cy_px']))
            colour = (0, 255, 0) if r['status'] in ('full', 'manual') else (0, 255, 255)
            cont = self.tracker.contours.get(index)
            if cont is not None:
                cv2.drawContours(img, [cont], -1, colour, 1)
            cv2.circle(img, c, 3, (0, 0, 255), -1)
            if r.get('major_axis_px', 0) == r.get('major_axis_px', 0) and r['major_axis_px'] > 0:
                ang = -r['orientation_deg']
                cv2.ellipse(img, c, (int(r['major_axis_px'] / 2), int(max(1, r['minor_axis_px'] / 2))), ang, 0, 360, (255, 0, 255), 1)
            cv2.putText(img, f"{r['status']} conf {r['confidence']:.1f}", (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
