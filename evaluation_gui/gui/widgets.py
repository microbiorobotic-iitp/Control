"""Widgets of the Evaluation GUI shell: experiment list, metadata tree, recording panel (plots), integrity
panel, frame-accurate video player.  Plots use matplotlib embedded in Qt."""
from __future__ import annotations

import json
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QSlider, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget, QComboBox, QSizePolicy)

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


# ------------------------------------------------------------------------------- experiment list
class ExperimentList(QWidget):
    selected = pyqtSignal(object)          # Experiment or None

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._changed)
        v.addWidget(QLabel('Loaded experiments'))
        v.addWidget(self.list, 1)
        self._exps = []

    def set_experiments(self, exps):
        self._exps = list(exps)
        cur = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for e in self._exps:
            s = e.summary()
            badge = 'OK' if s['valid'] else ('INVALID' if s['valid'] is False else '?')
            it = QListWidgetItem(f"[{badge}] {s['experiment_id'] or e.name}   {s['particle_shape']}   {s['frames'] or 0} frames")
            it.setToolTip(e.path)
            if s['valid'] is False:
                it.setForeground(Qt.red)
            self.list.addItem(it)
        self.list.blockSignals(False)
        if self._exps:
            self.list.setCurrentRow(min(max(cur, 0), len(self._exps) - 1))
        else:
            self.selected.emit(None)

    def _changed(self, row):
        self.selected.emit(self._exps[row] if 0 <= row < len(self._exps) else None)

    def current(self):
        r = self.list.currentRow()
        return self._exps[r] if 0 <= r < len(self._exps) else None


# ------------------------------------------------------------------------------- metadata tree
class MetadataTree(QTreeWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(['key', 'value'])
        self.setColumnWidth(0, 260)

    def show_dict(self, d: dict):
        self.clear()
        self._add(self.invisibleRootItem(), d)
        self.expandToDepth(0)

    def _add(self, parent, value):
        if isinstance(value, dict):
            for k, v in value.items():
                it = QTreeWidgetItem(parent, [str(k), '' if isinstance(v, (dict, list)) else str(v)])
                self._add(it, v)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                it = QTreeWidgetItem(parent, [f'[{i}]', '' if isinstance(v, (dict, list)) else str(v)])
                self._add(it, v)


# ------------------------------------------------------------------------------- recording panel
class RecordingPanel(QWidget):
    """Recording information + two plots: frame intervals over time, and duties / robot position over time."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(170)
        v.addWidget(self.info)
        self.fig = Figure(figsize=(6, 5), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.canvas, 1)

    def show_experiment(self, exp):
        self.fig.clear()
        if exp is None:
            self.info.setPlainText('')
            self.canvas.draw_idle()
            return
        s = exp.summary()
        ri = exp.recording_info or {}
        lines = [f"experiment {s['experiment_id']}  ({exp.path})",
                 f"video {s['video']}  codec {ri.get('codec')}  lossless {ri.get('lossless')}  size {ri.get('frame_size')}  container fps (nominal) {ri.get('container_fps_nominal')}",
                 f"frames written {ri.get('frames_written')}  dropped {ri.get('frames_dropped')}  recorded {ri.get('recorded_seconds', 0) or 0:.2f} s  segments {s['segments']}",
                 f"rows {ri.get('rows')}", f"streams present: {', '.join(s['streams']) or 'none'}",
                 f"time reference: t0_utc {((exp.meta.timebase or {}).get('t0_utc'))}  (t_mono seconds on perf_counter)",
                 f"estimates: {s['field_method'] or 'none'}   pixel size: {s['pixel_size_um'] or 'not calibrated'}"]
        self.info.setPlainText('\n'.join(lines))
        f, c = exp.frames, exp.control
        ax1 = self.fig.add_subplot(2, 1, 1)
        if f is not None and len(f) > 1:
            t = f['t_mono'].to_numpy(float)
            seg = f['segment'].to_numpy(int)
            dt = np.diff(t) * 1000
            same = seg[1:] == seg[:-1]
            ax1.plot(t[1:][same], dt[same], '.', ms=3, label='within segment')
            if (~same).any():
                ax1.plot(t[1:][~same], dt[~same], 'rx', label='pause gap')
            ax1.set_ylabel('frame interval [ms]')
            ax1.set_title('camera frame intervals (from frames.csv)')
            ax1.legend(loc='upper right', fontsize=8)
            ax1.grid(alpha=0.3)
        else:
            ax1.text(0.5, 0.5, 'no frames.csv', ha='center', transform=ax1.transAxes)
        ax2 = self.fig.add_subplot(2, 1, 2, sharex=ax1)
        if c is not None and len(c):
            t = c['t_mono'].to_numpy(float)
            for k, col in (('duty_xplus', 'C0'), ('duty_xminus', 'C1'), ('duty_yplus', 'C2'), ('duty_yminus', 'C3')):
                if k in c:
                    ax2.plot(t, c[k].to_numpy(float), col, lw=1, label=k.replace('duty_', ''))
            ax2.set_ylabel('coil duty')
            ax2.set_xlabel('t_mono [s]')
            ax2.grid(alpha=0.3)
            if 'x_px' in c and c['x_px'].notna().any():
                ax3 = ax2.twinx()
                ax3.plot(t, c['x_px'].to_numpy(float), 'k', lw=0.8, alpha=0.6, label='x_px')
                ax3.plot(t, c['y_px'].to_numpy(float), 'k--', lw=0.8, alpha=0.6, label='y_px')
                ax3.set_ylabel('robot position [px]')
            ax2.legend(loc='upper left', fontsize=8)
            ax2.set_title('commanded duties and tracked position (control.csv)')
        else:
            ax2.text(0.5, 0.5, 'no control.csv', ha='center', transform=ax2.transAxes)
        self.canvas.draw_idle()


# ------------------------------------------------------------------------------- integrity panel
class IntegrityPanel(QWidget):
    def __init__(self, revalidate: Callable[[], None], parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        self.btn = QPushButton('Re-validate (with hashes)')
        self.btn.clicked.connect(revalidate)
        self.status = QLabel('-')
        h.addWidget(self.btn)
        h.addWidget(self.status, 1)
        v.addLayout(h)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        v.addWidget(self.text, 1)

    def show_report(self, rep):
        if rep is None:
            self.status.setText('-')
            self.text.setPlainText('')
            return
        self.status.setText(('VALID' if rep.ok else 'INVALID') + f'  ({len(rep.errors)} errors, {len(rep.warnings)} warnings)')
        self.status.setStyleSheet('color: #2e7d32; font-weight: bold;' if rep.ok else 'color: #b00020; font-weight: bold;')
        self.text.setPlainText(rep.text())


# ------------------------------------------------------------------------------- selectable image
class SelectableImage(QLabel):
    """QLabel showing a scaled frame; in mode 'box' a drag emits boxSelected(x, y, w, h) and in mode 'point' a click
    emits pointClicked(x, y), both in image pixel coordinates."""
    boxSelected = pyqtSignal(int, int, int, int)
    pointClicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        from PyQt5.QtWidgets import QRubberBand
        self._band_cls = QRubberBand
        self.mode = 'none'
        self._img_w, self._img_h = 1, 1
        self._draw = None
        self._band = None
        self._origin = None

    def show_bgr(self, bgr):
        h, w = bgr.shape[:2]
        self._img_w, self._img_h = w, h
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pix)
        from PyQt5.QtCore import QRect
        self._draw = QRect((self.width() - pix.width()) // 2, (self.height() - pix.height()) // 2, pix.width(), pix.height())

    def to_image(self, pt):
        if self._draw is None or self._draw.isEmpty():
            return None
        return ((pt.x() - self._draw.x()) * self._img_w / self._draw.width(), (pt.y() - self._draw.y()) * self._img_h / self._draw.height())

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self._draw is not None:
            if self.mode == 'point':
                p = self.to_image(ev.pos())
                if p is not None and 0 <= p[0] < self._img_w and 0 <= p[1] < self._img_h:
                    self.pointClicked.emit(float(p[0]), float(p[1]))
            elif self.mode == 'box':
                from PyQt5.QtCore import QRect, QSize
                self._origin = ev.pos()
                if self._band is None:
                    self._band = self._band_cls(self._band_cls.Rectangle, self)
                self._band.setGeometry(QRect(self._origin, QSize()))
                self._band.show()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._band is not None and self._origin is not None:
            from PyQt5.QtCore import QRect
            self._band.setGeometry(QRect(self._origin, ev.pos()).normalized())
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._band is not None and self._origin is not None and ev.button() == Qt.LeftButton:
            from PyQt5.QtCore import QRect
            r = QRect(self._origin, ev.pos()).normalized()
            self._band.hide()
            self._origin = None
            a, b = self.to_image(r.topLeft()), self.to_image(r.bottomRight())
            if a is not None and b is not None:
                x0, y0 = max(0, int(a[0])), max(0, int(a[1]))
                x1, y1 = min(self._img_w, int(b[0])), min(self._img_h, int(b[1]))
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    self.boxSelected.emit(x0, y0, x1 - x0, y1 - y0)
        super().mouseReleaseEvent(ev)


# ------------------------------------------------------------------------------- video player
class VideoPlayer(QWidget):
    """Frame-accurate playback: slider = video frame index; shows t_mono / t_utc from frames.csv and the control
    row that used the frame.  ``overlay`` (set by later phases) draws on the BGR frame before display."""
    frameChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.exp = None
        self.reader = None
        self.overlay: Optional[Callable] = None
        self.frame_bgr = None
        v = QVBoxLayout(self)
        self.view = SelectableImage()
        self.view.setText('open an experiment with a video')
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(320, 240)
        self.view.setStyleSheet('background: #202020; color: #cccccc;')
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.view, 1)
        h = QHBoxLayout()
        self.play_btn = QPushButton('Play')
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(self._toggle)
        self.prev_btn = QPushButton('<')
        self.next_btn = QPushButton('>')
        self.prev_btn.clicked.connect(lambda: self.goto(self.index - 1))
        self.next_btn.clicked.connect(lambda: self.goto(self.index + 1))
        self.speed = QComboBox()
        for s in ('0.25x', '0.5x', '1x', '2x'):
            self.speed.addItem(s)
        self.speed.setCurrentIndex(2)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.goto)
        self.time_label = QLabel('-')
        for w in (self.play_btn, self.prev_btn, self.next_btn, self.speed):
            h.addWidget(w)
        h.addWidget(self.slider, 1)
        v.addLayout(h)
        v.addWidget(self.time_label)
        self.index = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.goto(self.index + 1) if self.index + 1 < self.n else self.play_btn.setChecked(False))

    @property
    def n(self):
        return self.reader.n if self.reader else 0

    def set_experiment(self, exp):
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.exp = exp
        self.play_btn.setChecked(False)
        if exp is None or not exp.has_video:
            self.view.setPixmap(QPixmap())                       # clear the pixmap first: setPixmap() wipes the text
            self.view.setText('no video in this experiment' if exp is not None else 'open an experiment with a video')
            self.slider.setRange(0, 0)
            self.time_label.setText('-')
            return
        self.reader = exp.open_video()
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.reader.n - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.goto(0)

    def _toggle(self, on):
        if on and self.reader is not None:
            fps = 30.0
            if self.exp is not None and len(self.exp.frame_times) > 1:
                fps = 1.0 / float(np.median(np.diff(self.exp.frame_times)))
            mult = float(self.speed.currentText().rstrip('x'))
            self.timer.start(max(1, int(1000 / (fps * mult))))
            self.play_btn.setText('Pause')
        else:
            self.timer.stop()
            self.play_btn.setText('Play')

    def goto(self, index: int):
        if self.reader is None:
            return
        index = max(0, min(int(index), self.reader.n - 1))
        frame = self.reader.read(index)
        if frame is None:
            return
        self.index = index
        self.frame_bgr = frame
        if self.slider.value() != index:
            self.slider.blockSignals(True)
            self.slider.setValue(index)
            self.slider.blockSignals(False)
        img = frame.copy()
        if self.overlay is not None:
            try:
                self.overlay(img, index)
            except Exception:
                pass
        self._show(img)
        t = self.exp.time_of_frame(index) if self.exp is not None else None
        txt = f'frame {index} / {self.reader.n - 1}'
        if t is not None:
            f = self.exp.frames.iloc[index]
            txt += f"   t_mono {t:.3f} s   {f['t_utc']}   segment {int(f['segment'])}   camera frame {int(f['source_frame_index'])}"
            c = self.exp.control_at_frame(index)
            if c is not None:
                txt += f"   | control: mode {c['mode']} dir {c['dir_sp']:.0f} mag {c['mag_sp']:.3g} pwm {c['pwm_mag']:.3f}"
                if c.get('x_px') == c.get('x_px'):
                    txt += f" robot ({c['x_px']:.0f}, {c['y_px']:.0f}) px"
        self.time_label.setText(txt)
        self.frameChanged.emit(index)

    def refresh(self):
        self.goto(self.index)

    def _show(self, bgr):
        self.view.show_bgr(bgr)

    def set_select_mode(self, mode: str):
        self.view.mode = mode
        self.view.setCursor(Qt.CrossCursor if mode != 'none' else Qt.ArrowCursor)

    def close(self):
        self.timer.stop()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
