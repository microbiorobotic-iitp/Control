"""ControlRuntime: the single loop that owns the setpoints, the safety supervisor and the coils.

Input sources call ``submit(cmd)`` (thread-safe).  The loop thread reads feedback, runs the
estimator, asks the supervisor whether outputs may be on, runs the selected controller and writes
the coils.  ``status()`` returns a snapshot for displays and the CLI.
"""
from __future__ import annotations

import csv
import threading
import time
import traceback
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

import config as C
from .commands import Command, CommandError, Limits, validate
from .controllers import make_controller
from .estimators import make_estimator
from .plant import FLIP, CoilDriver, NoFeedback, Sample
from .safety import Decision, SafetySupervisor
from .setpoints import SetpointShaper, Setpoints, angle_diff, unit_vector


def duties_from_vector(direction, magnitude):
    """Same mapping as hardware.currents(): (direction, magnitude) -> duty per coil."""
    m = max(0.0, min(1.0, float(magnitude)))
    x, y = direction[0] * m, direction[1] * m
    return dict(xplus=max(x, 0.0) + 0.0, xminus=max(-x, 0.0) + 0.0, yplus=max(y, 0.0) + 0.0, yminus=max(-y, 0.0) + 0.0)


@dataclass
class Status:
    t: float = 0.0
    dt: float = 0.0
    mode: str = 'pwm'
    armed: bool = False
    enabled: bool = False
    reason: str = 'disarmed'
    active_source: str = 'cli'
    direction_deg: float = 0.0         # setpoint
    magnitude: float = 0.0             # setpoint (signed)
    units: str = 'duty'
    limit: float = 0.0
    speed_limit: float = 0.0
    duty_limit: float = 0.0
    shaped_direction_deg: float = 0.0  # what the controller received
    shaped_magnitude: float = 0.0
    feedback_available: bool = False
    robot_visible: bool = False
    pos_img: Optional[tuple] = None
    vel: Optional[tuple] = None        # measured/estimated velocity, control frame px/s
    speed_along: Optional[float] = None  # measured speed along the commanded direction
    heading_deg: Optional[float] = None  # measured direction of motion
    pwm_direction: tuple = (0.0, 0.0)
    pwm_magnitude: float = 0.0
    duties: dict = field(default_factory=dict)
    controller: str = ''
    estimator: str = ''
    controller_status: str = ''
    driver: str = ''
    loop_count: int = 0
    faults: int = 0
    latched: bool = False
    events: list = field(default_factory=list)


class ControlRuntime:
    def __init__(self, driver: CoilDriver, feedback=None, calib=None, controller: Optional[str] = None,
                 estimator: Optional[str] = None, loop_hz: float = C.LOOP_HZ, fixed_dt: Optional[float] = None,
                 supervisor: Optional[SafetySupervisor] = None, log_path: Optional[str] = None):
        self.driver = driver
        self.feedback = feedback if feedback is not None else NoFeedback()
        self.calib = calib
        self.estimator = make_estimator(estimator)
        self.controller = make_controller(controller, self.estimator)
        self.supervisor = supervisor if supervisor is not None else SafetySupervisor()
        self.sp = Setpoints()
        self.shaper = SetpointShaper()
        self.limits = Limits(self.sp.speed_max, self.sp.duty_max)
        self.loop_hz = loop_hz
        self.fixed_dt = fixed_dt
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status = Status(controller=self.controller.name, estimator=self.estimator.name, driver=driver.info())
        self.u_prev = np.zeros(2)
        self.prev_mag = 0.0
        self.t_prev: Optional[float] = None
        self.last_sample = Sample(0.0, None, None, False)
        self.est = None
        self.consecutive_errors = 0
        self.log_path = log_path
        self._log_file = None
        self._log_writer = None
        self.history = []            # recent (t, text) of applied commands
        self.tick_listeners = []     # fn(Status snapshot) after every tick (recorder); must only enqueue
        self.command_listeners = []  # fn(Command, Decision) for every submitted command, accepted or not
        if log_path:
            self.start_log(log_path)

    # ---------------------------------------------------------------- commands (any thread)
    def submit(self, cmd: Command) -> Decision:
        """Validate -> authorise -> apply.  Returns Decision(ok, reason)."""
        d = self._submit(cmd)
        for fn in list(self.command_listeners):
            try:
                fn(cmd, d)
            except Exception:
                pass
        return d

    def _submit(self, cmd: Command) -> Decision:
        try:
            cmd = validate(cmd, self.limits)
        except CommandError as e:
            return Decision(False, f'rejected: {e}')
        with self.lock:
            d = self.supervisor.authorise(cmd)
            if not d.enabled:
                return Decision(False, f'rejected: {d.reason}')
            if cmd.kind == 'set_mode' and cmd.value == 'velocity' and not self.feedback_available:
                return Decision(False, 'rejected: velocity mode needs camera feedback (run with a camera or the simulator)')
            if cmd.kind == 'cycle_mode' and not self.feedback_available:
                return Decision(False, 'rejected: only pwm mode is available without feedback')
            if cmd.kind in ('set_speed', 'adjust_speed') and self.sp.mode != 'velocity':
                return Decision(False, "rejected: speed commands need 'velocity' mode (current mode: pwm). Use 'duty set' or 'mode velocity'")
            if cmd.kind in ('set_duty', 'adjust_duty') and self.sp.mode != 'pwm':
                return Decision(False, "rejected: duty commands need 'pwm' mode (current mode: velocity). Use 'velocity set' or 'mode pwm'")
            text = self.sp.apply(cmd)
            self.supervisor.note_applied(cmd)
            if cmd.kind != 'heartbeat':
                self.history.append((cmd.t, f'{cmd.source}: {cmd.kind}' + (f' {cmd.value}' if cmd.value is not None else '')))
                del self.history[:-30]
            return Decision(True, text)

    @property
    def feedback_available(self) -> bool:
        return bool(getattr(self.feedback, 'available', True))

    def set_source(self, source: str) -> str:
        with self.lock:
            switched = self.supervisor.set_active_source(source)
            if switched:
                self.sp.zero_magnitude()
                self.supervisor.note_applied(Command.make('stop', source='system'))
                return f"control handed to '{source}' (safe stop applied, direction kept)"
            return f"'{source}' already in control"

    def heartbeat(self, source: str):
        self.supervisor.heartbeat(source)

    def reconfigure(self):
        """Rebuild shaper, estimator and controller from the current config values (config set ...)."""
        with self.lock:
            self.shaper = SetpointShaper()
            self.estimator = make_estimator()
            self.controller = make_controller(None, self.estimator)
            self._status.controller, self._status.estimator = self.controller.name, self.estimator.name

    # ---------------------------------------------------------------- loop
    def start(self):
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, name='control-loop', daemon=True)
        self._thread.start()

    def run(self):
        period = 1.0 / self.loop_hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.tick()
            # a camera-paced feedback blocks in read() for the next frame (even while no robot is selected);
            # anything else (simulator with fixed dt, no feedback) is paced here at loop_hz
            if self.fixed_dt is None and not self._paced_by_feedback():
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        self._safe_stop_outputs()

    def _paced_by_feedback(self):
        return getattr(self.feedback, 'paces_loop', False)

    def tick(self, now: Optional[float] = None):
        try:
            self._tick(now)
            self.consecutive_errors = 0
        except Exception:
            self.consecutive_errors += 1
            traceback.print_exc()
            self._safe_stop_outputs()
            with self.lock:
                self.sp.zero_magnitude()
                if self.consecutive_errors >= 5:
                    self.supervisor.s.armed = False
                    self.supervisor._log(time.perf_counter(), 'disarmed: repeated loop errors')

    def _tick(self, now=None):
        live = now is None
        now = time.perf_counter() if live else now
        sample = self.feedback.read(now)
        if live and sample.t:
            # a camera-paced feedback blocks inside read() until the next frame arrives and stamps the sample
            # with the grab time; that observation time, not the pre-read clock, is the time of this tick
            now = sample.t
        if self.fixed_dt is not None:
            dt = self.fixed_dt
        else:
            t = time.perf_counter()
            dt = 1.0 / self.loop_hz if self.t_prev is None else float(np.clip(t - self.t_prev, 1e-3, 0.25))
            self.t_prev = t
        self.last_sample = sample
        pos_ctrl = None if sample.pos_img is None else np.asarray(sample.pos_img, float) * FLIP
        est = self.estimator.update(pos_ctrl, self.u_prev, dt)
        self.est = est
        with self.lock:
            sp = self.sp
            visible = sample.pos_img is not None
            if sp.mode == 'coils':
                cv = sp.coil_vector()
                cmd_dir = float(np.degrees(np.arctan2(cv[1], cv[0])) % 360.0) if np.linalg.norm(cv) > 1e-9 else sp.direction_deg
            else:
                cmd_dir = sp.effective_direction_deg()
            decision = self.supervisor.evaluate(now, sp.mode, cmd_dir, abs(sp.magnitude),
                                                sample.available, visible, sample.pos_img)
            if not decision.enabled and abs(sp.magnitude) > 0 and not self.supervisor.s.armed:
                sp.zero_magnitude()                     # a disarm (fault/timeout/estop) also drops the request
            shaped = self.shaper.step(sp, dt)
            mode, duty_limit = sp.mode, sp.duty_limit
            latched = sp.latched
            coil_duties = dict(sp.coil_duties)
        # ---- 'coils' mode: per-coil duties straight to the driver (cap per coil, no controller, no slew)
        if mode == 'coils':
            cap = min(float(C.MAX_PWM), float(duty_limit))
            duties = {k: (float(np.clip(v, 0.0, cap)) if decision.enabled else 0.0) for k, v in coil_duties.items()}
            self.controller.reset()
            self.driver.write_duties(duties)
            vec = np.array([duties['xplus'] - duties['xminus'], duties['yplus'] - duties['yminus']])
            mag = float(np.linalg.norm(vec))
            direction = vec / mag if mag > 1e-12 else np.zeros(2)
            self.u_prev = vec
            self.prev_mag = mag
            self._update_status(now, dt, decision, shaped, sample, est, direction, mag, latched, duties=duties)
            self._log_row()
            self._notify_tick()
            return
        # ---- controller stage
        if not decision.enabled or shaped.magnitude <= 0.0:
            u = np.zeros(2)
            self.controller.reset()
            if not decision.enabled:
                self.shaper.reset(shaped.direction_deg)
        elif mode == 'pwm':
            u = shaped.vector
        else:
            if not est.valid:
                u = self.u_prev                          # brief tracker gap: hold (supervisor cuts after LOST_TIMEOUT)
            else:
                ctx = dict(pos=pos_ctrl, pos_img=sample.pos_img, u_prev=self.u_prev, calib=self.calib,
                           estimator=self.estimator)
                u = np.asarray(self.controller.step(shaped.vector, est, dt, ctx), float)
        # ---- actuator stage: one cap for every mode, slew in velocity mode (as navigate.py)
        mag = float(np.linalg.norm(u))
        direction = u / mag if mag > 1e-12 else np.zeros(2)
        square = mode == 'velocity' and str(getattr(C, 'ACTUATOR_LAW', 'linear')) == 'square'
        if square:
            mag = float(np.sqrt(mag))               # controllers command w (v = K w); the coil needs u = sqrt(w)
        mag = min(mag, float(C.MAX_PWM), float(duty_limit))
        if mode == 'velocity' and mag > 0:
            # symmetric rate limit on the controller output (navigate.py only limits the rise; with a noisy
            # velocity estimate a one-sided limit biases the mean PWM downwards, see docs/ARCHITECTURE.md)
            slew = float(C.VELOCITY_PWM_SLEW) * dt
            mag = float(np.clip(mag, self.prev_mag - slew, self.prev_mag + slew))
        if not np.all(np.isfinite(direction)) or not np.isfinite(mag):
            direction, mag = np.zeros(2), 0.0
        self.driver.write(direction, mag)
        self.u_prev = direction * (mag * mag if square else mag)     # what the controllers see: applied w (or u)
        self.prev_mag = mag
        # ---- status
        self._update_status(now, dt, decision, shaped, sample, est, direction, mag, latched)
        self._log_row()
        self._notify_tick()

    def _notify_tick(self):
        if not self.tick_listeners:
            return
        snap = self.status()
        for fn in list(self.tick_listeners):
            try:
                fn(snap)
            except Exception:
                pass

    def _update_status(self, now, dt, decision, shaped, sample, est, direction, mag, latched, duties=None):
        with self.lock:
            sp, s = self.sp, self._status
            s.t, s.dt = now, dt
            s.mode, s.units = sp.mode, sp.units
            s.armed = self.supervisor.s.armed
            s.enabled, s.reason = decision.enabled, decision.reason
            s.active_source = self.supervisor.s.active_source
            s.direction_deg, s.magnitude, s.limit = sp.direction_deg, sp.magnitude, sp.limit
            s.speed_limit, s.duty_limit = sp.speed_limit, sp.duty_limit
            s.shaped_direction_deg, s.shaped_magnitude = shaped.direction_deg, shaped.magnitude
            s.feedback_available = sample.available
            s.robot_visible = sample.pos_img is not None
            s.pos_img = None if sample.pos_img is None else (float(sample.pos_img[0]), float(sample.pos_img[1]))
            if est is not None and est.valid:
                s.vel = (float(est.vel[0]), float(est.vel[1]))
                d = unit_vector(shaped.direction_deg)
                s.speed_along = float(np.dot(est.vel, d))
                sp_n = float(np.linalg.norm(est.vel))
                s.heading_deg = float(np.degrees(np.arctan2(est.vel[1], est.vel[0])) % 360.0) if sp_n > 2.0 else None
            else:
                s.vel, s.speed_along, s.heading_deg = None, None, None
            s.pwm_direction = (float(direction[0]), float(direction[1]))
            s.pwm_magnitude = mag
            s.duties = {k: float(v) for k, v in (duties if duties is not None else duties_from_vector(direction, mag)).items()}
            s.controller_status = self.controller.status() if sp.mode == 'velocity' else ''
            s.loop_count += 1
            s.faults = self.supervisor.s.faults
            s.latched = latched
            s.events = list(self.supervisor.events[-8:])

    def status(self) -> Status:
        """Snapshot: loop-measured fields from the last tick, setpoint/safety fields read live."""
        with self.lock:
            s = Status(**asdict(self._status))
            sp = self.sp
            s.mode, s.units = sp.mode, sp.units
            s.direction_deg, s.magnitude, s.limit = sp.direction_deg, sp.magnitude, sp.limit
            s.speed_limit, s.duty_limit, s.latched = sp.speed_limit, sp.duty_limit, sp.latched
            s.armed = self.supervisor.s.armed
            s.active_source = self.supervisor.s.active_source
            s.feedback_available = self.feedback_available
            return s

    # ---------------------------------------------------------------- logging
    LOG_COLUMNS = ['t', 'dt', 'mode', 'armed', 'enabled', 'reason', 'source', 'dir_sp', 'mag_sp', 'dir_shaped',
                   'mag_shaped', 'x_px', 'y_px', 'vx', 'vy', 'speed_along', 'pwm_x', 'pwm_y', 'pwm_mag',
                   'duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus']

    def start_log(self, path):
        self.stop_log()
        self._log_file = open(path, 'w', newline='')
        self._log_writer = csv.writer(self._log_file)
        self._log_writer.writerow(self.LOG_COLUMNS)
        self.log_path = path

    def stop_log(self):
        if self._log_file:
            self._log_file.close()
        self._log_file = self._log_writer = None

    def _log_row(self):
        if self._log_writer is None:
            return
        s = self._status
        d = s.duties
        self._log_writer.writerow([f'{s.t:.4f}', f'{s.dt:.4f}', s.mode, int(s.armed), int(s.enabled), s.reason,
                                   s.active_source, f'{s.direction_deg:.2f}', f'{s.magnitude:.4f}',
                                   f'{s.shaped_direction_deg:.2f}', f'{s.shaped_magnitude:.4f}',
                                   '' if s.pos_img is None else f'{s.pos_img[0]:.2f}', '' if s.pos_img is None else f'{s.pos_img[1]:.2f}',
                                   '' if s.vel is None else f'{s.vel[0]:.2f}', '' if s.vel is None else f'{s.vel[1]:.2f}',
                                   '' if s.speed_along is None else f'{s.speed_along:.2f}',
                                   f'{s.pwm_direction[0] * s.pwm_magnitude:.4f}', f'{s.pwm_direction[1] * s.pwm_magnitude:.4f}',
                                   f'{s.pwm_magnitude:.4f}', f"{d.get('xplus', 0):.4f}", f"{d.get('xminus', 0):.4f}",
                                   f"{d.get('yplus', 0):.4f}", f"{d.get('yminus', 0):.4f}"])

    # ---------------------------------------------------------------- shutdown
    def _safe_stop_outputs(self):
        try:
            self.driver.stop()
        except Exception:
            traceback.print_exc()
        self.u_prev = np.zeros(2)
        self.prev_mag = 0.0

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._safe_stop_outputs()
        self.stop_log()
        try:
            self.driver.close()
        finally:
            self.feedback.close()
