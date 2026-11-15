"""Main window: live view + HUD on the left, Control / Coils / Experiment / Status tabs on the right, event
log at the bottom.  A 30 Hz timer paints the latest frame, mirrors the runtime status into the panels and
sends the GUI heartbeat; a frozen GUI therefore stops the outputs after INPUT_TIMEOUT_S['gui']."""
from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QApplication, QHBoxLayout, QLineEdit, QMainWindow, QPlainTextEdit, QSplitter, QTabWidget,
                             QVBoxLayout, QWidget, QAbstractSpinBox, QPushButton, QLabel)

import config as C
from microctl.inputs.keymap import key_to_commands
from shared.utilities import TimeBase

from .live_view import LiveView
from .panels import CoilPanel, ControlPanel, ExperimentForm, LogPanel, RecordBar, StatusPanel
from ..recording import Recorder
from ..magnetic_field import FieldEstimator, ComsolGrid
from shared.metadata import default_metadata

QT_KEY_NAMES = {Qt.Key_Up: 'up', Qt.Key_Down: 'down', Qt.Key_Left: 'left', Qt.Key_Right: 'right',
                Qt.Key_Space: 'space', Qt.Key_Escape: 'esc', Qt.Key_Plus: '+', Qt.Key_Equal: '=',
                Qt.Key_Minus: '-', Qt.Key_Underscore: '_'}


def draw_hud(img, lines, x=10, y=22, dy=20, scale=0.55):
    """Text on a translucent dark box.  (An outline drawn with a thicker stroke misaligns in OpenCV 5.0: glyph
    advance depends on thickness there, so the classic two-pass outline is not used.)"""
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t in lines]
    if not widths:
        return
    x1, y1 = x + max(widths) + 6, y + dy * (len(lines) - 1) + 8
    box = img[max(0, y - 18):y1, max(0, x - 6):x1]
    box[:] = (box * 0.35).astype(img.dtype)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x, y + dy * i), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), 1, cv2.LINE_AA)


class MainWindow(QMainWindow):
    def __init__(self, rt, plant, src, manager, timebase: Optional[TimeBase] = None, refresh_hz: float = 30.0, codec: str = 'ffv1'):
        super().__init__()
        self.rt, self.plant, self.src, self.manager = rt, plant, src, manager
        self.tb = timebase or TimeBase.start()
        self.gamepad = None
        self.recorder: Optional[Recorder] = None
        self.codec = codec
        self.estimator: Optional[FieldEstimator] = None
        self._estimator_error = None
        self._seen_events = set()
        self._loop_count_prev, self._loop_t_prev, self.loop_hz = 0, time.perf_counter(), 0.0
        self.setWindowTitle(f'Microrobot experiment GUI  [{plant.kind}]')
        self.resize(1280, 760)

        # ---- widgets
        self.live_view = LiveView()
        self.live_view.boxSelected.connect(self.on_box_selected)
        self.record_bar = RecordBar()
        sel_row = QHBoxLayout()
        self.select_hint = QLabel('Drag a box around the robot on the live view to start the tracker.')
        self.clear_btn = QPushButton('Deselect robot')
        self.clear_btn.clicked.connect(self.on_clear_robot)
        sel_row.addWidget(self.select_hint, 1)
        sel_row.addWidget(self.clear_btn)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(self.live_view, 1)
        lv.addLayout(sel_row)
        lv.addWidget(self.record_bar)

        self.log = LogPanel(self.tb)
        self.control = ControlPanel(src, self.on_source_change)
        self.coils = CoilPanel(src)
        self.status = StatusPanel()
        self.experiment = ExperimentForm(manager, self.runtime_info, plant.camera_info, self.log.append, on_created=self.on_experiment_created)
        tabs = QTabWidget()
        tabs.addTab(self.control, 'Control')
        tabs.addTab(self.coils, 'Coils')
        tabs.addTab(self.experiment, 'Experiment')
        tabs.addTab(self.status, 'Status')
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(tabs, 3)
        rv.addWidget(self.log, 1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.setCentralWidget(split)
        self.setFocusPolicy(Qt.StrongFocus)

        src.on_result = self.on_command_result
        self.log.append(plant.description)
        self.rebuild_estimator(default_metadata())
        self.log.append(self.src.take_control())
        self.log.append("outputs stay OFF until you ARM.  Hard limits (MAX_PWM, timeouts, wall margin) are not changeable here.")

        rb = self.record_bar
        rb.record_btn.clicked.connect(self.on_record)
        rb.pause_btn.clicked.connect(lambda: self.recorder and self.recorder.pause())
        rb.resume_btn.clicked.connect(lambda: self.recorder and self.recorder.resume())
        rb.stop_btn.clicked.connect(self.on_stop_recording)
        rb.note_btn.clicked.connect(self.on_note)
        rb.note_edit.returnPressed.connect(self.on_note)
        rb.supply_btn.clicked.connect(self.on_supply_reading)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(int(1000 / refresh_hz))

    # ---- estimates (electrical / field) ------------------------------------------------------------
    def rebuild_estimator(self, meta):
        """Estimator from the experiment metadata (coil geometry, core, pixel size, supply observation)."""
        try:
            comsol = None
            if C.FIELD_METHOD == 'comsol':
                comsol = {n: ComsolGrid(path, cur, C.COMSOL_LENGTH_UNIT, C.COMSOL_FIELD_UNIT, n) for n, (path, cur) in C.COMSOL_GRIDS.items()}
            self.estimator = FieldEstimator(meta.coil_config, method=C.FIELD_METHOD, pixel_size_um=meta.camera.pixel_size_um,
                                            frame_size=(meta.camera.width or 640, meta.camera.height or 480), comsol=comsol,
                                            supply_voltage_v=meta.limits.supply_voltage_v_observed)
            self._estimator_error = None
            if self.estimator.bench.anomalies:
                for a in self.estimator.bench.anomalies:
                    self.log.append(f'[bench table] {a}')
        except Exception as e:
            self.estimator, self._estimator_error = None, f'{type(e).__name__}: {e}'
            self.log.append(f'field estimator unavailable: {self._estimator_error}')

    def estimate_text(self, s):
        if self.estimator is None:
            return f'unavailable ({self._estimator_error})', 'unavailable'
        e = self.estimator.electrical_record(s.duties)
        i = e['currents_a']
        el = (f"ESTIMATE (bench table, {'with' if self.estimator.core else 'without'} core): I x+ {i['xplus']:.2f}  x- {i['xminus']:.2f}  "
              f"y+ {i['yplus']:.2f}  y- {i['yminus']:.2f} A" + (f"; V ~ {max(e['voltages_v'].values()):.1f} V (supply x duty)" if e['voltages_v'] else '; V: no observation'))
        f = self.estimator.field_record(s.duties, s.pos_img)
        g = f['grad_bmag_mT_per_mm']
        fl = (f"ESTIMATE ({f['method']}) at {f['point']}: B = ({f['bx_mT']:+.2f}, {f['by_mT']:+.2f}) mT, |B| {f['b_mag_mT']:.2f} mT, "
              f"grad|B| = ({g[0]:+.3f}, {g[1]:+.3f}) mT/mm")
        return el, fl

    # ---- recording -------------------------------------------------------------------------------
    def new_recorder(self) -> Recorder:
        fps = float(self.plant.camera_info.get('nominal_fps') or 30.0)
        return Recorder(self.rt, self.plant.camera, self.rt.supervisor, self.tb, codec=self.codec, container_fps=fps,
                        on_event=lambda m: self.log.append(f'[rec] {m}'), field_estimator=self.estimator)

    def on_record(self):
        if self.manager.current_dir is None:
            self.log.append('create an experiment first (Experiment tab)')
            return
        if self.plant.camera is None:
            self.log.append('no camera in this mode: nothing to record')
            return
        if self.recorder is not None and self.recorder.state != 'idle':
            self.log.append('one recording per experiment: create a new experiment to record again')
            return
        try:
            self.recorder = self.new_recorder()
            self.recorder.start(self.manager.current_dir, self.manager)
        except Exception as e:
            self.log.append(f'cannot start recording: {e!r}')
            self.recorder = None

    def on_stop_recording(self):
        if self.recorder is not None:
            st = self.recorder.stop()
            self.log.append(f"saved {st['frames']} frames ({st['dropped']} dropped), {st['rows']['control']} control rows, "
                            f"{st['size_mb']:.1f} MB in {self.manager.current_dir}")

    def on_note(self):
        text = self.record_bar.note_edit.text().strip()
        if text and self.recorder is not None:
            self.recorder.note(text)
            self.record_bar.note_edit.clear()

    def on_supply_reading(self):
        if self.recorder is not None:
            v, a = self.record_bar.supply_v.value(), self.record_bar.supply_a.value()
            self.recorder.supply_observation(v or None, a or None)

    def on_experiment_created(self):
        """A new experiment directory resets the recorder (one recording per experiment) and the estimator."""
        if self.recorder is not None and self.recorder.state in ('recording', 'paused'):
            self.on_stop_recording()
        self.recorder = None
        if self.manager.meta is not None:
            self.rebuild_estimator(self.manager.meta)

    # ---- helpers ----------------------------------------------------------------------------------
    def runtime_info(self) -> dict:
        s = self.rt.status()
        return dict(duty_limit=s.duty_limit, speed_limit=s.speed_limit, source=s.active_source, mode=s.mode,
                    controller=s.controller, estimator=s.estimator)

    def on_command_result(self, text: str, ok: bool, reason: str):
        if not ok:
            self.log.append(f'rejected: {text}: {reason}')

    def gui_active(self) -> bool:
        return self.rt.status().active_source == 'gui'

    # ---- robot selection --------------------------------------------------------------------------
    def on_box_selected(self, x, y, w, h):
        fb = self.plant.feedback
        if hasattr(fb, 'select'):
            fb.select((x, y, w, h))
            self.log.append(f'robot box ({x}, {y}, {w}, {h}) px: learning ...')
        else:
            self.log.append('no camera feedback in this mode')

    def on_clear_robot(self):
        fb = self.plant.feedback
        if hasattr(fb, 'clear'):
            if self.rt.status().mode == 'velocity':
                self.src.stop()
                self.src.set_mode('pwm')
            fb.clear()
            self.log.append('robot deselected (velocity mode unavailable until a new box is drawn)')

    # ---- control source -----------------------------------------------------------------------------
    def on_source_change(self, source: str):
        if source == 'xbox':
            if self.gamepad is None:
                try:
                    from microctl.inputs.gamepad import GamepadSource
                    self.gamepad = GamepadSource(self.rt, on_message=lambda m: self.log.append(f'[gamepad] {m}'))
                    self.gamepad.start()
                except Exception as e:
                    self.log.append(f'cannot start the gamepad backend: {e!r} (pip install pygame)')
                    self.control.source_combo.blockSignals(True)
                    self.control.source_combo.setCurrentIndex(0)
                    self.control.source_combo.blockSignals(False)
                    return
            self.log.append(self.rt.set_source('xbox'))
            self.log.append('pad: Start = arm/disarm, B = stop, Back = e-stop, left stick = magnitude/steer, RT/LT = limit')
        else:
            if self.gamepad is not None:
                self.gamepad.stop()
                self.gamepad = None
            self.log.append(self.src.take_control())
        self.control.set_enabled_for_source(source == 'gui')

    # ---- keyboard (same key map as the terminal / OpenCV window) --------------------------------------
    def keyPressEvent(self, ev):
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QPlainTextEdit, QAbstractSpinBox)):
            return super().keyPressEvent(ev)
        if not self.gui_active():
            if ev.key() in (Qt.Key_Space, Qt.Key_X):          # stop / e-stop work from any source
                (self.src.estop if ev.key() == Qt.Key_X else self.src.stop)()
            return
        name = QT_KEY_NAMES.get(ev.key())
        if name is None:
            t = ev.text()
            name = t.lower() if len(t) == 1 and t.isprintable() else None
        if name == 'esc':
            self.src.stop()
            return
        s = self.rt.status()
        out = key_to_commands(name, s.mode, s.armed, source='gui')
        if isinstance(out, list):
            for cmd in out:
                d = self.rt.submit(cmd)
                if not d.enabled:
                    self.log.append(f'rejected: {cmd.kind} {cmd.value if cmd.value is not None else ""}: {d.reason}')
        elif out == 'help':
            self.log.append(self.control.hint.text())
        else:
            super().keyPressEvent(ev)

    # ---- periodic refresh ----------------------------------------------------------------------------
    def refresh(self):
        s = self.rt.status()
        if s.active_source == 'gui':
            self.src.heartbeat()
        now = time.perf_counter()
        if now - self._loop_t_prev >= 1.0:
            self.loop_hz = (s.loop_count - self._loop_count_prev) / (now - self._loop_t_prev)
            self._loop_count_prev, self._loop_t_prev = s.loop_count, now
        # frame + overlay
        tracker_state, tracker_msg = 'n/a', 'no camera in this mode'
        fb = self.plant.feedback
        if hasattr(fb, 'latest'):
            frame, t_perf, idx, res, tracker_state, tracker_msg, R = fb.latest()
            if frame is not None:
                img = frame.copy()
                colour = {'locked': (0, 255, 0), 'learning': (0, 255, 255), 'failed': (0, 0, 255)}.get(tracker_state, (200, 200, 200))
                if res is not None:
                    c = (int(res['center'][0]), int(res['center'][1]))
                    cv2.circle(img, c, int((R or 12) + 4), colour, 2)
                    r = np.radians(s.shaped_direction_deg)
                    end = (int(c[0] + 40 * np.cos(r)), int(c[1] - 40 * np.sin(r)))
                    cv2.arrowedLine(img, c, end, (0, 255, 255), 2, tipLength=0.3)
                hud = [f"{'RUN' if s.enabled else 'OFF'} {s.reason} | src {s.active_source} | mode {s.mode}",
                       f"dir {s.direction_deg:.0f} deg  mag {s.magnitude:+.3g} {s.units} (lim {s.limit:.3g})  pwm {s.pwm_magnitude:.3f}",
                       f"frame {idx}  t {self.tb.elapsed(t_perf):.2f} s  tracker {tracker_state}"]
                draw_hud(img, hud)
                self.live_view.show_frame(img)
        self.select_hint.setText(f'tracker {tracker_state}: {tracker_msg}')
        # recording bar
        rstate = self.recorder.state if self.recorder is not None else 'idle'
        self.record_bar.set_state(rstate, self.manager.current_dir is not None, self.plant.camera is not None)
        if self.recorder is not None and rstate != 'idle':
            r = self.recorder.status()
            self.record_bar.label.setText(f"recording: {r['state']}  {r['recorded_s']:.1f} s  frames {r['frames']} (dropped {r['dropped']}, queued {r['queued']})  "
                                          f"control rows {r['rows']['control']}  {r['size_mb']:.1f} MB" + (f"  ERROR {r['error']}" if r['error'] else ''))
        else:
            self.record_bar.label.setText('recording: idle' if self.manager.current_dir else 'recording: create an experiment first')
        # panels
        self.control.sync(s)
        self.coils.sync(s)
        gp = self.gamepad.diagnostics() if self.gamepad is not None else 'not started'
        el, fl = self.estimate_text(s)
        self.status.sync(s, self.plant.description, self.loop_hz, tracker_state, tracker_msg, gp, el, fl)
        for ev in s.events:
            if ev not in self._seen_events:
                self._seen_events.add(ev)
                self.log.append(ev[1], self.tb.elapsed(ev[0]))
        if len(self._seen_events) > 500:
            self._seen_events = set(s.events)

    # ---- shutdown -------------------------------------------------------------------------------------
    def closeEvent(self, ev):
        self.timer.stop()
        try:
            if self.recorder is not None and self.recorder.state in ('recording', 'paused'):
                self.on_stop_recording()                      # never lose a recording on close
            if self.gamepad is not None:
                self.gamepad.stop()
                self.gamepad = None
        finally:
            self.rt.close()
        ev.accept()
