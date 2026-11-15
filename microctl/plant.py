"""Actuator and feedback interfaces, with a simulator and a dry-run driver.

CoilDriver.write(direction, magnitude) uses exactly the convention of hardware.currents():
``direction`` is a 2-vector in the control frame (x right, y up) and ``magnitude`` a PWM fraction.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

import config as C

FLIP = np.array([1.0, -1.0])     # control frame (y up) <-> image frame (y down)


@dataclass
class Sample:
    t: float
    pos_img: Optional[np.ndarray]     # robot centre in image px, None if not visible
    kind: Optional[str] = None        # tracker 'full' / 'partial'
    available: bool = True            # False when there is no feedback device at all


# ------------------------------------------------------------------------------------- drivers
class CoilDriver:
    name = 'base'

    def write(self, direction, magnitude: float):
        raise NotImplementedError

    def write_duties(self, duties: dict):
        """Per-coil duties ('coils' mode).  Default: collapse to the net vector (simulator / dry run);
        the Arduino driver overrides this and writes each coil pin directly."""
        v = np.array([duties.get('xplus', 0.0) - duties.get('xminus', 0.0),
                      duties.get('yplus', 0.0) - duties.get('yminus', 0.0)], float)
        m = float(np.linalg.norm(v))
        self.write(v / m if m > 1e-12 else np.zeros(2), m)

    def stop(self):
        self.write(np.zeros(2), 0.0)

    def close(self):
        pass

    def info(self) -> str:
        return self.name


class NullCoilDriver(CoilDriver):
    """Dry run: remembers the last command, touches no hardware."""
    name = 'null (dry run)'

    def __init__(self):
        self.last = (np.zeros(2), 0.0)
        self.writes = 0

    def write(self, direction, magnitude):
        self.last = (np.asarray(direction, float).copy(), float(max(0.0, min(1.0, magnitude))))
        self.writes += 1


class ArduinoCoilDriver(CoilDriver):
    """Thin adapter over hardware.Arduino + hardware.currents (unchanged coil/pin logic)."""
    name = 'arduino'

    def __init__(self, port=C.ARDUINO_PORT, pins=C.PINS):
        from hardware import Arduino, currents     # imports pyfirmata2/cv2 only when really used
        self._currents = currents
        self.board = Arduino(port, pins)
        self.port = port
        self.last = (np.zeros(2), 0.0)
        self.stop()

    def write(self, direction, magnitude):
        d = np.asarray(direction, float)
        self._currents(self.board, d, float(magnitude))
        self.last = (d.copy(), float(max(0.0, min(1.0, magnitude))))

    def write_duties(self, duties):
        # same pin convention as hardware.currents(): direction pin 0 on every coil except yminus (1)
        for name in ('xplus', 'xminus', 'yplus', 'yminus'):
            self.board.write_dir(name, 1 if name == 'yminus' else 0)
            self.board.write_pwm(name, float(max(0.0, min(1.0, duties.get(name, 0.0)))))
        v = np.array([duties.get('xplus', 0.0) - duties.get('xminus', 0.0), duties.get('yplus', 0.0) - duties.get('yminus', 0.0)])
        m = float(np.linalg.norm(v))
        self.last = (v / m if m > 1e-12 else np.zeros(2), m)

    def close(self):
        try:
            self.stop()
        finally:
            self.board.close()

    def info(self):
        return f'arduino on {self.port}'


# ------------------------------------------------------------------------------------ simulator
class MeniscusSim:
    """Planar robot floating on a meniscus, in the same units as the real system (image px, PWM).

    Model (mirrors the structure identified by caliberate.py / calib_model.py):
        net  = u - rho(r) * r_hat - phi * sign          PWM-equivalent after restoring pull and friction
        v'   = (k * net - v) / tau                      first-order velocity response, k in px/s per PWM
        p'   = FLIP * v                                 image y is down
    rho(r) grows linearly with distance r from the rest centre (meniscus pull), capped at rho_max.
    A Coulomb-like friction phi stops the robot when the net drive is below it.
    Measurement: p + Gaussian noise; the robot can be flagged invisible for tests.
    """

    def __init__(self, k=None, tau=C.TAU_V, phi=0.02, rho_per_px=0.001, rho_max=0.3,
                 centre=None, frame_size=C.FRAME_SIZE, noise_px=0.5, seed=0, breakaway=None, latency_s=0.0, law=None):
        """breakaway: PWM-equivalent net drive needed to start from rest (static friction >= phi, the
        Coulomb level that acts once moving; Armstrong-Helouvry et al. 1994 stiction model).  None = phi.
        latency_s: measurement delay (camera exposure/transfer), implemented as a position ring buffer."""
        self.k = float(getattr(C, 'K_PLANT', C.K_FALLBACK) if k is None else k)     # default: the measured plant gain
        self.tau, self.phi = float(tau), float(phi)
        self.breakaway = self.phi if breakaway is None else max(float(breakaway), self.phi)
        self.law = str(getattr(C, 'ACTUATOR_LAW', 'linear') if law is None else law)   # 'linear': drive = u, 'square': drive = u^2
        self.latency_s = float(latency_s)
        self._hist = []                         # (t, pos) for the latency buffer
        self.rho_per_px, self.rho_max = rho_per_px, rho_max
        self.W, self.H = frame_size
        self.centre = np.array(centre if centre is not None else [self.W / 2, self.H / 2], float)
        self.pos = self.centre.copy()
        self.vel = np.zeros(2)                  # control frame px/s
        self.noise_px = noise_px
        self.rng = np.random.default_rng(seed)
        self.visible = True
        self.u = np.zeros(2)
        self.t = 0.0
        self.lock = threading.Lock()

    def restoring(self, pos_img=None) -> np.ndarray:
        p = self.pos if pos_img is None else np.asarray(pos_img, float)
        v = (p - self.centre) * FLIP
        r = np.linalg.norm(v)
        if r < 1e-9:
            return np.zeros(2)
        return min(self.rho_max, self.rho_per_px * r) * v / r

    def step(self, u, dt: float):
        with self.lock:
            self.u = np.asarray(u, float)
            un = np.linalg.norm(self.u)
            drive = self.u * un if self.law == 'square' else self.u        # magnitude u^2 along u for the square law
            net = drive - self.restoring()
            n = np.linalg.norm(net)
            speed = np.linalg.norm(self.vel)
            if speed < 1.0 and n <= self.breakaway:
                target = np.zeros(2)             # stuck: static friction wins until the drive exceeds breakaway
            else:
                eff = net - self.phi * net / n if n > 1e-12 else np.zeros(2)
                target = self.k * eff
            self.vel += (target - self.vel) * min(1.0, dt / self.tau)
            self.pos += FLIP * self.vel * dt
            self.pos[0] = float(np.clip(self.pos[0], 0, self.W))
            self.pos[1] = float(np.clip(self.pos[1], 0, self.H))
            self.t += dt
            if self.latency_s > 0:
                self._hist.append((self.t, self.pos.copy()))
                while len(self._hist) > 1 and self._hist[1][0] <= self.t - self.latency_s:
                    self._hist.pop(0)

    def measure(self) -> Optional[np.ndarray]:
        with self.lock:
            if not self.visible:
                return None
            p = self._hist[0][1] if (self.latency_s > 0 and self._hist) else self.pos
            return p + self.rng.normal(0.0, self.noise_px, 2)


class SimCoilDriver(CoilDriver):
    name = 'simulator'

    def __init__(self, sim: MeniscusSim):
        self.sim = sim
        self.last = (np.zeros(2), 0.0)

    def write(self, direction, magnitude):
        d = np.asarray(direction, float)
        m = float(max(0.0, min(1.0, magnitude)))
        self.last = (d.copy(), m)
        with self.sim.lock:
            self.sim.u = d * m


class SimFeedback:
    """Advances the simulator by dt on every read and returns a noisy position sample."""
    available = True
    paces_loop = False

    def __init__(self, sim: MeniscusSim, dt: float):
        self.sim, self.dt = sim, dt
        self.t = 0.0

    def read(self, now: float) -> Sample:
        self.sim.step(self.sim.u, self.dt)
        p = self.sim.measure()
        return Sample(now, p, 'full' if p is not None else None, True)

    def close(self):
        pass


class NoFeedback:
    available = False
    paces_loop = False

    def read(self, now: float) -> Sample:
        return Sample(now, None, None, available=False)

    def close(self):
        pass


class TrackerFeedback:
    """Camera + RobotTracker (tracker.py) as a feedback source.  Blocks for a new frame (camera paces the loop)."""
    available = True
    paces_loop = True

    def __init__(self, cam, tracker, win: Optional[str] = None):
        import cv2
        self.cv2 = cv2
        self.cam, self.tracker, self.win = cam, tracker, win
        self.last_frame = None

    def read(self, now: float) -> Sample:
        frame = self.cam.snapshot()
        self.last_frame = frame
        res = self.tracker.step(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY), now=now)
        if res is None:
            return Sample(now, None, None, True)
        return Sample(now, res['center'].copy(), res['kind'], True)

    def close(self):
        self.cam.release()
