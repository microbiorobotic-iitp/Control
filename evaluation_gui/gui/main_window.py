"""Evaluation GUI main window (phase 5 shell): open / load several experiments, metadata, recording info and
plots, integrity report, frame-accurate video.  Later phases add tabs (calibration, tracking, analysis)."""
from __future__ import annotations

import os
from typing import List, Optional

from PyQt5.QtWidgets import (QAction, QFileDialog, QMainWindow, QMessageBox, QSplitter, QTabWidget, QVBoxLayout, QWidget, QPushButton,
                             QHBoxLayout, QLabel, QPlainTextEdit)

from ..experiment_loader import Experiment, ExperimentSet
from .widgets import ExperimentList, IntegrityPanel, MetadataTree, RecordingPanel, VideoPlayer
from .analysis_tabs import CalibrationTab, TrackingTab
from .motion_tabs import GeometryTab, MotionTab
from .analysis8_tabs import ComparisonTab, CorrelationTab, ExportTab

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'Experiments')


class EvalMainWindow(QMainWindow):
    def __init__(self, paths: Optional[List[str]] = None, root: str = DEFAULT_ROOT):
        super().__init__()
        self.setWindowTitle('Microrobot experiment evaluation')
        self.resize(1380, 820)
        self.root = root
        self.exps = ExperimentSet()
        self.current: Optional[Experiment] = None

        self.exp_list = ExperimentList()
        self.exp_list.selected.connect(self.show_experiment)
        left = QWidget()
        lv = QVBoxLayout(left)
        row = QHBoxLayout()
        self.open_btn = QPushButton('Open experiment ...')
        self.open_btn.clicked.connect(self.open_dialog)
        self.multi_btn = QPushButton('Load multiple ...')
        self.multi_btn.clicked.connect(self.open_multiple_dialog)
        self.remove_btn = QPushButton('Remove')
        self.remove_btn.clicked.connect(self.remove_current)
        for b in (self.open_btn, self.multi_btn, self.remove_btn):
            row.addWidget(b)
        lv.addLayout(row)
        lv.addWidget(self.exp_list, 1)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        lv.addWidget(QLabel('log'))
        lv.addWidget(self.log)

        self.tabs = QTabWidget()
        self.video = VideoPlayer()
        self.metadata = MetadataTree()
        self.recording = RecordingPanel()
        self.integrity = IntegrityPanel(self.revalidate)
        self.calibration = CalibrationTab(self.video, self.root, self.log.appendPlainText)
        self.tracking = TrackingTab(self.video, self.log.appendPlainText)
        self.video.view.pointClicked.connect(self.calibration.on_point)
        self.video.view.boxSelected.connect(self.tracking.on_box)
        self.video.frameChanged.connect(self.tracking.show_frame_geometry)
        self.calibration.calibrationChanged.connect(self.tracking.set_calibration)
        self.video.overlay = self._overlay
        self.motion = MotionTab(self.log.appendPlainText)
        self.geometry = GeometryTab(self.log.appendPlainText)
        self.calibration.calibrationChanged.connect(self.motion.set_calibration)
        self.calibration.calibrationChanged.connect(self.geometry.set_calibration)
        self.tabs.addTab(self.video, 'Video')
        self.tabs.addTab(self.calibration, 'Calibration')
        self.tabs.addTab(self.tracking, 'Tracking')
        self.correlation = CorrelationTab(self.log.appendPlainText)
        self.comparison = ComparisonTab(lambda: list(self.exps), self.log.appendPlainText)
        self.export_tab = ExportTab(self, self.log.appendPlainText)
        self.calibration.calibrationChanged.connect(self.correlation.set_calibration)
        self.calibration.calibrationChanged.connect(self.comparison.set_calibration)
        self.tabs.addTab(self.motion, 'Motion')
        self.tabs.addTab(self.geometry, 'Geometry')
        self.tabs.addTab(self.correlation, 'Correlation')
        self.tabs.addTab(self.comparison, 'Comparison')
        self.tabs.addTab(self.export_tab, 'Export')
        self.tabs.addTab(self.recording, 'Recording')
        self.tabs.addTab(self.metadata, 'Metadata')
        self.tabs.addTab(self.integrity, 'Integrity')

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 4)
        self.setCentralWidget(split)

        m = self.menuBar().addMenu('File')
        for text, fn in (('Open experiment ...', self.open_dialog), ('Load multiple ...', self.open_multiple_dialog)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            m.addAction(a)
        for p in paths or []:
            self.load(p)

    # ---- loading --------------------------------------------------------------------------------------
    def load(self, path: str) -> Optional[Experiment]:
        try:
            e = self.exps.add(path)
        except Exception as ex:
            self.log.appendPlainText(f'cannot open {path}: {ex}')
            return None
        s = e.summary()
        self.log.appendPlainText(f"loaded {e.name}: {s['frames'] or 0} frames, streams {s['streams']}, "
                                 f"{'VALID' if s['valid'] else 'INVALID'} ({s['errors']} errors, {s['warnings']} warnings)")
        self.exp_list.set_experiments(self.exps)
        self.exp_list.list.setCurrentRow(len(self.exps) - 1)
        return e

    def open_dialog(self):
        d = QFileDialog.getExistingDirectory(self, 'Open experiment directory', self.root)
        if d:
            self.load(d)

    def open_multiple_dialog(self):
        root = QFileDialog.getExistingDirectory(self, 'Choose the Experiments folder (every experiment inside is loaded)', self.root)
        if not root:
            return
        n = 0
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if os.path.isfile(os.path.join(p, 'experiment.json')):
                if self.load(p) is not None:
                    n += 1
        if n == 0:
            QMessageBox.information(self, 'Nothing loaded', 'no experiment.json found in the sub-directories of that folder')

    def remove_current(self):
        e = self.exp_list.current()
        if e is not None:
            self.exps.remove(e)
            self.exp_list.set_experiments(self.exps)

    # ---- display --------------------------------------------------------------------------------------
    def _overlay(self, img, index):
        self.tracking.overlay(img, index)
        self.calibration.overlay(img, index)

    def show_experiment(self, exp):
        self.current = exp
        self.calibration.set_experiment(exp)
        self.tracking.set_experiment(exp)
        self.motion.set_experiment(exp)
        self.geometry.set_experiment(exp)
        self.correlation.set_experiment(exp)
        self.video.set_experiment(exp)
        self.recording.show_experiment(exp)
        self.metadata.show_dict(exp.meta_raw if exp is not None else {})
        self.integrity.show_report(exp.report if exp is not None else None)

    def revalidate(self):
        if self.current is None:
            return
        from shared.data_schema.validate import validate_experiment
        self.current.report = validate_experiment(self.current.path, check_hashes=True)
        self.integrity.show_report(self.current.report)
        self.exp_list.set_experiments(self.exps)
        self.log.appendPlainText(f"re-validated {self.current.name}: {'VALID' if self.current.report.ok else 'INVALID'}")

    def closeEvent(self, ev):
        self.tracking.stop()
        self.video.close()
        ev.accept()
