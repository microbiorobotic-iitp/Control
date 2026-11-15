"""Side panels of the Experiment GUI.  Panels only (a) send commands through GuiSource and (b) display the
runtime Status they are handed in sync(); they never touch hardware or runtime internals."""
from __future__ import annotations

import time
from typing import Callable, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QComboBox, QDial, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

import config as C
from microctl.commands import COILS
from shared.metadata import PARTICLE_SHAPES, ExperimentMetadata, default_metadata

COIL_LABELS = dict(xplus='X+ (right)', xminus='X- (left)', yplus='Y+ (up)', yminus='Y- (down)')


def _spin(lo, hi, step, decimals=2, suffix='', value=0.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(decimals)
    s.setSuffix(suffix)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


def _focused(w) -> bool:
    return w.hasFocus()


# ============================================================================== control panel
class ControlPanel(QWidget):
    """Source selection, mode, independent direction / magnitude setpoints, limits, arm / stop / e-stop."""

    def __init__(self, src, on_source_change: Callable[[str], None], parent=None):
        super().__init__(parent)
        self.src = src
        self.on_source_change = on_source_change
        self._syncing = False
        lay = QVBoxLayout(self)

        g = QGroupBox('Control source')
        h = QHBoxLayout(g)
        self.source_combo = QComboBox()
        self.source_combo.addItem('GUI (buttons / keyboard in this window)', 'gui')
        self.source_combo.addItem('Xbox controller', 'xbox')
        self.source_combo.currentIndexChanged.connect(lambda i: self.on_source_change(self.source_combo.itemData(i)))
        h.addWidget(self.source_combo)
        lay.addWidget(g)

        g = QGroupBox('Arm / stop')
        h = QHBoxLayout(g)
        self.arm_btn = QPushButton('ARM')
        self.disarm_btn = QPushButton('Disarm')
        self.stop_btn = QPushButton('STOP (space)')
        self.estop_btn = QPushButton('E-STOP (x)')
        self.estop_btn.setStyleSheet('background: #b00020; color: white; font-weight: bold;')
        self.stop_btn.setStyleSheet('font-weight: bold;')
        self.arm_btn.clicked.connect(lambda: self.src.arm())
        self.disarm_btn.clicked.connect(lambda: self.src.disarm())
        self.stop_btn.clicked.connect(lambda: self.src.stop())
        self.estop_btn.clicked.connect(lambda: self.src.estop())
        for b in (self.arm_btn, self.disarm_btn, self.stop_btn, self.estop_btn):
            h.addWidget(b)
        lay.addWidget(g)

        g = QGroupBox('Setpoints (direction and magnitude are independent)')
        f = QFormLayout(g)
        self.mode_combo = QComboBox()
        for m, label in (('pwm', 'pwm: open loop, duty'), ('velocity', 'velocity: closed loop, px/s (needs tracker)'), ('coils', 'coils: per-coil manual duties')):
            self.mode_combo.addItem(label, m)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        f.addRow('Mode', self.mode_combo)

        dir_row = QHBoxLayout()
        self.dial = QDial()
        self.dial.setRange(0, 359)
        self.dial.setWrapping(True)
        self.dial.setNotchesVisible(True)
        self.dial.setFixedSize(90, 90)
        self.dir_spin = _spin(0.0, 359.9, 5.0, 1, ' deg')
        self.dial.valueChanged.connect(self._dial_changed)
        self.dir_spin.editingFinished.connect(lambda: self.src.set_direction(self.dir_spin.value()))
        dir_row.addWidget(self.dial)
        col = QVBoxLayout()
        col.addWidget(self.dir_spin)
        presets = QGridLayout()
        for i, (txt, deg) in enumerate((('+X 0', 0), ('+Y 90', 90), ('-X 180', 180), ('-Y 270', 270))):
            b = QPushButton(txt)
            b.clicked.connect(lambda _, d=deg: self.src.set_direction(d))
            presets.addWidget(b, i // 2, i % 2)
        col.addLayout(presets)
        dir_row.addLayout(col)
        f.addRow('Direction', dir_row)

        self.mag_spin = _spin(-1.0, 1.0, 0.01, 3, ' duty')
        self.mag_spin.editingFinished.connect(lambda: self.src.set_magnitude(self.mag_spin.value()))
        mag_row = QHBoxLayout()
        mag_row.addWidget(self.mag_spin)
        zero = QPushButton('0')
        zero.clicked.connect(lambda: self.src.set_magnitude(0.0))
        mag_row.addWidget(zero)
        f.addRow('Magnitude (negative = reverse)', mag_row)

        self.limit_spin = _spin(0.01, float(C.TELEOP_DUTY_MAX), 0.01, 3, ' duty', float(C.TELEOP_DUTY_LIMIT))
        self.limit_spin.editingFinished.connect(self._limit_changed)
        f.addRow('Limit (this mode)', self.limit_spin)
        self.hint = QLabel('keys: W/S magnitude, A/D direction, arrows fine, +/- limit, Space stop, X e-stop, E arm, M mode')
        self.hint.setWordWrap(True)
        f.addRow(self.hint)
        lay.addWidget(g)
        lay.addStretch(1)

    # ---- widget -> commands
    def _mode_changed(self, i):
        if self._syncing:
            return
        self.src.set_mode(self.mode_combo.itemData(i))

    def _dial_changed(self, v):
        if self._syncing:
            return
        self.src.set_direction(float(v))

    def _limit_changed(self):
        if self._syncing:
            return
        mode = self.mode_combo.currentData()
        if mode == 'velocity':
            self.src.set_speed_limit(self.limit_spin.value())
        else:
            self.src.set_duty_limit(self.limit_spin.value())

    def set_enabled_for_source(self, gui_active: bool):
        for w in (self.arm_btn, self.mode_combo, self.dial, self.dir_spin, self.mag_spin, self.limit_spin):
            w.setEnabled(gui_active)

    # ---- status -> widgets (never fights the user: skips focused widgets)
    def sync(self, s):
        self._syncing = True
        try:
            i = self.mode_combo.findData(s.mode)
            if i >= 0 and i != self.mode_combo.currentIndex():
                self.mode_combo.setCurrentIndex(i)
            if not self.dial.isSliderDown() and int(round(s.direction_deg)) % 360 != self.dial.value():
                self.dial.setValue(int(round(s.direction_deg)) % 360)
            if not _focused(self.dir_spin):
                self.dir_spin.setValue(s.direction_deg)
            vel = s.mode == 'velocity'
            self.mag_spin.setSuffix(' px/s' if vel else ' duty')
            self.mag_spin.setDecimals(1 if vel else 3)
            self.mag_spin.setSingleStep(float(C.SPEED_STEP) if vel else float(C.DUTY_STEP))
            self.mag_spin.setRange(-s.limit, s.limit)
            if not _focused(self.mag_spin):
                self.mag_spin.setValue(s.magnitude)
            self.limit_spin.setSuffix(' px/s' if vel else ' duty')
            self.limit_spin.setDecimals(0 if vel else 3)
            self.limit_spin.setRange(1.0 if vel else 0.01, float(C.TELEOP_SPEED_MAX) if vel else float(C.TELEOP_DUTY_MAX))
            if not _focused(self.limit_spin):
                self.limit_spin.setValue(s.limit)
            self.arm_btn.setText('ARMED' if s.armed else 'ARM')
            self.arm_btn.setStyleSheet('background: #2e7d32; color: white; font-weight: bold;' if s.armed else '')
        finally:
            self._syncing = False


# ============================================================================== coil panel
class CoilPanel(QWidget):
    """Per-coil manual duties ('coils' mode).  Sliders act on release; the actual duty written is shown."""

    def __init__(self, src, parent=None):
        super().__init__(parent)
        self.src = src
        self._syncing = False
        lay = QVBoxLayout(self)
        self.note = QLabel("Per-coil control is active in mode 'coils' (Control tab). Each duty is capped by the duty limit.")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        grid = QGridLayout()
        self.sliders, self.spins, self.actual = {}, {}, {}
        for r, name in enumerate(COILS):
            grid.addWidget(QLabel(COIL_LABELS[name]), r, 0)
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 1000)
            sl.setTracking(False)
            sl.valueChanged.connect(lambda v, n=name: self._slider(n, v))
            sp = _spin(0.0, float(C.TELEOP_DUTY_MAX), 0.01, 3, '')
            sp.editingFinished.connect(lambda n=name: self._spin(n))
            act = QLabel('0.000')
            act.setMinimumWidth(60)
            grid.addWidget(sl, r, 1)
            grid.addWidget(sp, r, 2)
            grid.addWidget(QLabel('actual'), r, 3)
            grid.addWidget(act, r, 4)
            self.sliders[name], self.spins[name], self.actual[name] = sl, sp, act
        lay.addLayout(grid)
        h = QHBoxLayout()
        self.off_btn = QPushButton('All coils off')
        self.off_btn.clicked.connect(self.all_off)
        self.mode_btn = QPushButton("Switch to 'coils' mode")
        self.mode_btn.clicked.connect(lambda: self.src.set_mode('coils'))
        h.addWidget(self.mode_btn)
        h.addWidget(self.off_btn)
        lay.addLayout(h)
        lay.addStretch(1)

    def _slider(self, name, v):
        if not self._syncing:
            self.set_coil(name, v / 1000.0 * float(C.TELEOP_DUTY_MAX))

    def _spin(self, name):
        if not self._syncing:
            self.set_coil(name, self.spins[name].value())

    def set_coil(self, name, duty):
        return self.src.set_coil_duty(name, float(duty))

    def all_off(self):
        for n in COILS:
            self.src.set_coil_duty(n, 0.0)

    def sync(self, s):
        self._syncing = True
        try:
            active = s.mode == 'coils'
            for n in COILS:
                self.sliders[n].setEnabled(active)
                self.spins[n].setEnabled(active)
                self.actual[n].setText(f"{s.duties.get(n, 0.0):.3f}")
                if not active or (not self.sliders[n].isSliderDown() and not _focused(self.spins[n])):
                    v = s.duties.get(n, 0.0) if s.enabled or not active else self.spins[n].value()
                    if not active:
                        v = 0.0
                    self.sliders[n].setValue(int(round(v / float(C.TELEOP_DUTY_MAX) * 1000)))
                    self.spins[n].setValue(v)
            self.mode_btn.setEnabled(not active)
        finally:
            self._syncing = False


# ============================================================================== status panel
class StatusPanel(QWidget):
    FIELDS = ['plant', 'loop', 'state', 'source', 'mode', 'setpoint', 'output', 'coils', 'electrical', 'field', 'robot', 'tracker',
              'controller', 'gamepad', 'faults']

    def __init__(self, parent=None):
        super().__init__(parent)
        f = QFormLayout(self)
        self.labels = {}
        for k in self.FIELDS:
            lab = QLabel('-')
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            f.addRow(k, lab)
            self.labels[k] = lab

    def sync(self, s, plant_desc: str, loop_hz: float, tracker_state: str, tracker_msg: str, gamepad_text: str,
             electrical_text: str = '-', field_text: str = '-'):
        L = self.labels
        L['electrical'].setText(electrical_text)
        L['field'].setText(field_text)
        L['plant'].setText(plant_desc)
        L['loop'].setText(f'{loop_hz:.1f} Hz measured, {s.loop_count} ticks, last dt {s.dt * 1000:.1f} ms')
        L['state'].setText(f"{'ARMED' if s.armed else 'disarmed'} / outputs {'ON' if s.enabled else 'OFF'} ({s.reason})")
        L['source'].setText(s.active_source)
        L['mode'].setText(f'{s.mode} ({s.units})')
        L['setpoint'].setText(f'direction {s.direction_deg:.1f} deg, magnitude {s.magnitude:+.3g} {s.units}, limit {s.limit:.3g} '
                              f'(shaped: {s.shaped_direction_deg:.1f} deg, {s.shaped_magnitude:.3g})')
        L['output'].setText(f'pwm {s.pwm_magnitude:.3f} along ({s.pwm_direction[0]:+.2f}, {s.pwm_direction[1]:+.2f})')
        d = s.duties
        L['coils'].setText('  '.join(f"{COIL_LABELS[n].split()[0]} {d.get(n, 0.0):.3f}" for n in COILS))
        if s.pos_img is not None:
            vel = f', velocity ({s.vel[0]:+.1f}, {s.vel[1]:+.1f}) px/s' if s.vel else ''
            along = f', along command {s.speed_along:+.1f} px/s' if s.speed_along is not None else ''
            L['robot'].setText(f'visible at ({s.pos_img[0]:.0f}, {s.pos_img[1]:.0f}) px{vel}{along}')
        else:
            L['robot'].setText('not visible' if s.feedback_available else 'no feedback (select the robot for velocity mode)')
        L['tracker'].setText(f'{tracker_state}: {tracker_msg}')
        L['controller'].setText(f'{s.controller} / {s.estimator}  {s.controller_status}')
        L['gamepad'].setText(gamepad_text)
        L['faults'].setText(str(s.faults))


# ============================================================================== experiment form
class ExperimentForm(QWidget):
    """Manual experimental configuration -> ExperimentMetadata -> experiment directory."""

    def __init__(self, manager, runtime_info: Callable[[], dict], camera_info: dict, log: Callable[[str], None],
                 on_created: Optional[Callable[[], None]] = None, parent=None):
        super().__init__(parent)
        self.manager, self.runtime_info, self.camera_info, self.log = manager, runtime_info, camera_info, log
        self.on_created = on_created
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.experiment_id = QLineEdit()
        self.sample_id = QLineEdit()
        self.particle_id = QLineEdit()
        self.shape = QComboBox()
        for sname in PARTICLE_SHAPES:
            self.shape.addItem(sname.capitalize() if sname != 'irregular' else 'Miscellaneous / Irregular', sname)
        self.operator = QLineEdit()
        self.notes = QPlainTextEdit()
        self.notes.setFixedHeight(60)
        f.addRow('Experiment ID *', self.experiment_id)
        f.addRow('Sample ID', self.sample_id)
        f.addRow('Particle ID', self.particle_id)
        f.addRow('Particle shape *', self.shape)
        f.addRow('Operator', self.operator)
        f.addRow('Notes', self.notes)
        lay.addLayout(f)

        g = QGroupBox('Coils')
        cf = QFormLayout(g)
        d = default_metadata().coil_config.geometry
        self.coil_count = QSpinBox(); self.coil_count.setRange(1, 8); self.coil_count.setValue(4)
        self.r_in = _spin(0.1, 200, 0.5, 2, ' mm', d.inner_radius_mm)
        self.r_out = _spin(0.1, 200, 0.5, 2, ' mm', d.outer_radius_mm)
        self.length = _spin(0.1, 500, 0.5, 2, ' mm', d.length_mm)
        self.wire = _spin(0.01, 5, 0.01, 3, ' mm', d.wire_diameter_mm)
        self.turns = QSpinBox(); self.turns.setRange(1, 100000); self.turns.setValue(d.turns)
        self.resistance = _spin(0.0, 1000, 0.1, 2, ' ohm', 0.0)
        self.rated_current = _spin(0.0, 50, 0.1, 2, ' A', d.rated_current_a)
        self.pole_dist = _spin(0.0, 500, 0.5, 2, ' mm', 10.0)
        self.core = QComboBox()
        for txt, val in (('not stated', None), ('with core', True), ('without core', False)):
            self.core.addItem(txt, val)
        cf.addRow('Number of coils', self.coil_count)
        cf.addRow('Inner / outer radius', self._pair(self.r_in, self.r_out))
        cf.addRow('Winding length', self.length)
        cf.addRow('Wire diameter', self.wire)
        cf.addRow('Turns per coil', self.turns)
        cf.addRow('Resistance (0 = not measured)', self.resistance)
        cf.addRow('Rated current', self.rated_current)
        cf.addRow('Pole face to dish centre', self.pole_dist)
        cf.addRow('Core', self.core)
        cf.addRow('Orientation', QLabel('X+ right, X- left, Y+ up, Y- down (control frame), pins from config.PINS'))
        cf.addRow('PWM', QLabel(f'{default_metadata().pwm.frequency_hz:.0f} Hz, 8 bit, StandardFirmata (fixed)'))
        lay.addWidget(g)

        g = QGroupBox('Electrical (operator observations of the DC supply; no sensor is wired)')
        ef = QFormLayout(g)
        self.current_limit = _spin(0.0, 50, 0.1, 2, ' A', 0.0)
        self.voltage_limit = _spin(0.0, 100, 0.1, 1, ' V', 0.0)
        self.supply_v = _spin(0.0, 100, 0.1, 2, ' V', 0.0)
        self.supply_a = _spin(0.0, 50, 0.01, 2, ' A', 0.0)
        ef.addRow('Current limit set on supply', self.current_limit)
        ef.addRow('Voltage limit set on supply', self.voltage_limit)
        ef.addRow('Supply voltage displayed', self.supply_v)
        ef.addRow('Supply current displayed', self.supply_a)
        lay.addWidget(g)

        h = QHBoxLayout()
        self.create_btn = QPushButton('New experiment (create folder + experiment.json)')
        self.create_btn.clicked.connect(self.create_experiment)
        self.save_btn = QPushButton('Save metadata to current experiment')
        self.save_btn.clicked.connect(self.save_metadata)
        self.save_btn.setEnabled(False)
        h.addWidget(self.create_btn)
        h.addWidget(self.save_btn)
        self.validate_btn = QPushButton('Validate dataset')
        self.validate_btn.setToolTip('check files, manifest hashes, frame / control alignment of the current experiment')
        self.validate_btn.clicked.connect(self.validate_dataset)
        self.validate_btn.setEnabled(False)
        h.addWidget(self.validate_btn)
        lay.addLayout(h)
        self.path_label = QLabel('no experiment created yet')
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.path_label)
        lay.addStretch(1)

    @staticmethod
    def _pair(a, b):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(a)
        h.addWidget(b)
        return w

    def to_metadata(self) -> ExperimentMetadata:
        m = default_metadata()
        m.experiment_id = self.experiment_id.text().strip()
        m.sample_id = self.sample_id.text().strip()
        m.particle_id = self.particle_id.text().strip()
        m.particle_shape = self.shape.currentData()
        m.operator = self.operator.text().strip()
        m.notes = self.notes.toPlainText()
        g = m.coil_config.geometry
        g.inner_radius_mm, g.outer_radius_mm, g.length_mm = self.r_in.value(), self.r_out.value(), self.length.value()
        g.wire_diameter_mm, g.turns, g.rated_current_a = self.wire.value(), int(self.turns.value()), self.rated_current.value()
        g.resistance_ohm = self.resistance.value() or None
        m.coil_config.count = int(self.coil_count.value())
        m.coil_config.coils = m.coil_config.coils[:m.coil_config.count]
        for c in m.coil_config.coils:
            c.pole_face_to_centre_mm = self.pole_dist.value()
            c.core_fitted = self.core.currentData()
        m.limits.current_limit_a = self.current_limit.value() or None
        m.limits.voltage_limit_v = self.voltage_limit.value() or None
        m.limits.supply_voltage_v_observed = self.supply_v.value() or None
        m.limits.supply_current_a_observed = self.supply_a.value() or None
        info = self.runtime_info()
        m.limits.duty_limit = float(info.get('duty_limit', m.limits.duty_limit))
        m.limits.speed_limit_px_s = float(info.get('speed_limit', m.limits.speed_limit_px_s))
        m.control_input_source = info.get('source', 'gui')
        m.control_mode = info.get('mode', m.control_mode)
        m.velocity_controller = info.get('controller', m.velocity_controller)
        m.velocity_estimator = info.get('estimator', m.velocity_estimator)
        for k, v in self.camera_info.items():
            if hasattr(m.camera, k):
                setattr(m.camera, k, v)
        return m

    def create_experiment(self):
        try:
            path = self.manager.create(self.to_metadata())
        except Exception as e:
            self.path_label.setText(f'cannot create experiment: {e}')
            self.log(f'experiment not created: {e}')
            return None
        self.path_label.setText(f'current experiment: {path}')
        self.save_btn.setEnabled(True)
        self.validate_btn.setEnabled(True)
        self.log(f'experiment created: {path}')
        if self.on_created is not None:
            self.on_created()
        return path

    def validate_dataset(self):
        if self.manager.current_dir is None:
            return
        from shared.data_schema.validate import validate_experiment
        rep = validate_experiment(self.manager.current_dir)
        for line in rep.text().splitlines():
            self.log(line)

    def save_metadata(self):
        try:
            m = self.to_metadata()
            m.created_utc = self.manager.meta.created_utc
            m.software, m.config_snapshot = self.manager.meta.software, self.manager.meta.config_snapshot
            m.timebase, m.recording = self.manager.meta.timebase, self.manager.meta.recording
            self.manager.update(m)
            self.log('metadata saved')
        except Exception as e:
            self.log(f'metadata not saved: {e}')


# ============================================================================== record bar
class RecordBar(QWidget):
    """Record / Pause / Resume / Stop and save, plus operator entries (note, DC-supply reading) that go into events.csv."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.record_btn = QPushButton('RECORD')
        self.record_btn.setStyleSheet('font-weight: bold;')
        self.pause_btn = QPushButton('Pause')
        self.resume_btn = QPushButton('Resume')
        self.stop_btn = QPushButton('Stop and save')
        for b in (self.record_btn, self.pause_btn, self.resume_btn, self.stop_btn):
            h.addWidget(b)
        self.label = QLabel('recording: idle')
        h.addWidget(self.label, 1)
        v.addLayout(h)
        h2 = QHBoxLayout()
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText('note for events.csv (Enter to log)')
        self.note_btn = QPushButton('Log note')
        self.supply_v = _spin(0.0, 100.0, 0.1, 2, ' V')
        self.supply_a = _spin(0.0, 50.0, 0.01, 2, ' A')
        self.supply_btn = QPushButton('Log supply reading')
        self.supply_btn.setToolTip('operator reading of the DC supply display; logged as an observation, not a measurement')
        h2.addWidget(self.note_edit, 2)
        h2.addWidget(self.note_btn)
        h2.addWidget(QLabel('supply'))
        h2.addWidget(self.supply_v)
        h2.addWidget(self.supply_a)
        h2.addWidget(self.supply_btn)
        v.addLayout(h2)
        self.set_state('idle', has_experiment=False, has_camera=True)

    def set_state(self, state: str, has_experiment: bool, has_camera: bool):
        rec_ok = has_experiment and has_camera and state == 'idle'
        self.record_btn.setEnabled(rec_ok)
        self.pause_btn.setEnabled(state == 'recording')
        self.resume_btn.setEnabled(state == 'paused')
        self.stop_btn.setEnabled(state in ('recording', 'paused'))
        live = state in ('recording', 'paused')
        for w in (self.note_btn, self.supply_btn, self.note_edit, self.supply_v, self.supply_a):
            w.setEnabled(live)
        if not has_camera:
            self.record_btn.setToolTip('no camera in this mode: nothing to record')
        elif not has_experiment:
            self.record_btn.setToolTip('create an experiment on the Experiment tab first')
        elif state == 'stopped':
            self.record_btn.setToolTip('one recording per experiment: create a new experiment to record again')
        else:
            self.record_btn.setToolTip('start video + control + inputs + events recording')


# ============================================================================== log panel
class LogPanel(QPlainTextEdit):
    def __init__(self, timebase, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)
        self.tb = timebase

    def append(self, text: str, t_mono: Optional[float] = None):
        t = self.tb.now() if t_mono is None else t_mono
        self.appendPlainText(f'[{t:9.3f}] {text}')
