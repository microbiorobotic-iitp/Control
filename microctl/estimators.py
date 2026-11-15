"""Velocity / disturbance estimators that run from camera position measurements only.

All of them work in the CONTROL frame (x right, y up, px) and expose the same ``update`` interface:

    est.update(pos_ctrl or None, u_pwm, dt) -> Estimate(pos, vel, dist, valid)

* ``EMAVelocity``        - the existing method (finite difference + exponential filter, navigate.py)
* ``HighGainObserver``   - Arcese, Fruchard, Ferreira 2013, eq. (21): position/velocity observer
* ``ExtendedStateObserver`` - Fan et al. 2022, eq. (22)-(23): position/velocity/total-disturbance observer
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import config as C


CFG = object()     # sentinel: "take the current config value" (None stays a legal explicit value)


def _c(value, name):
    """Resolve a constructor argument: CFG -> current config value (so config can be tuned at run time)."""
    return getattr(C, name) if value is CFG else value


@dataclass
class Estimate:
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    dist: np.ndarray = field(default_factory=lambda: np.zeros(2))   # px/s^2 total disturbance (ESO only)
    valid: bool = False


def nominal_b0() -> float:
    """Nominal input gain b0 (px/s^2 per unit PWM): measured steady-state gain K_PLANT over the velocity time constant."""
    return float(C.ESO_B0) if C.ESO_B0 else float(getattr(C, 'K_PLANT', C.K_FALLBACK)) / float(C.TAU_V)


class EMAVelocity:
    """Existing approach: raw = (p - p_prev)/dt, filtered = a*raw + (1-a)*filtered  (control.py / navigate.py)."""
    name = 'ema'

    def __init__(self, alpha=CFG):
        alpha = _c(alpha, 'VEL_FILTER_ALPHA_INIT')
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.prev = None
        self.e = Estimate()

    def update(self, pos, u, dt) -> Estimate:
        if pos is None:
            self.prev = None                           # do not differentiate across a gap
            self.e.valid = False
            return self.e
        pos = np.asarray(pos, float)
        if self.prev is None or dt <= 0:
            self.e = Estimate(pos.copy(), np.zeros(2), np.zeros(2), True)
        else:
            raw = (pos - self.prev) / dt
            vel = self.alpha * raw + (1 - self.alpha) * self.e.vel
            self.e = Estimate(pos.copy(), vel, np.zeros(2), True)
        self.prev = pos.copy()
        return self.e


class HighGainObserver:
    """Arcese 2013, Proposition 5 / eq. (21), per axis:

        xhat' = zhat + L*g1*(y - xhat)
        zhat' = F(xhat, zhat, theta_hat, u) + L^2*g2*(y - xhat)

    with (g1, g2) > 0 so that the error dynamics matrix is Hurwitz (paper: G_i negative definite
    with the opposite sign convention); with g1 = 2, g2 = 1 both observer poles sit at -L.
    F is the model drift + input, F = -z/tau + b*u, used only when HGO_USE_MODEL is true (it needs
    the calibration model to be meaningful, otherwise the unmodelled meniscus pull biases the velocity
    estimate).  By default F = 0: the kinematic high-gain observer.  ``b`` may be updated externally
    (the adaptive controller keeps it equal to its theta_hat, as in the paper's observer).
    """
    name = 'hgo'

    def __init__(self, L=CFG, g1=CFG, g2=CFG, tau=CFG, b=None, use_model=None):
        L = _c(L, 'HGO_L')
        g1 = _c(g1, 'HGO_G1')
        g2 = _c(g2, 'HGO_G2')
        tau = _c(tau, 'TAU_V')
        self.use_model = bool(_c(use_model, 'HGO_USE_MODEL'))
        self.L, self.g1, self.g2, self.tau = float(L), float(g1), float(g2), float(tau)
        self.b = nominal_b0() if b is None else float(b)
        self.reset()

    def reset(self):
        self.x = None
        self.z = np.zeros(2)
        self.e = Estimate()

    def _F(self, u):
        return -self.z / self.tau + self.b * u if self.use_model else np.zeros(2)

    def update(self, pos, u, dt) -> Estimate:
        u = np.asarray(u, float)
        if pos is None:
            if self.x is not None and dt > 0:         # predict only
                F = self._F(u)
                self.x = self.x + self.z * dt
                self.z = self.z + F * dt
            self.e.valid = False
            return self.e
        y = np.asarray(pos, float)
        if self.x is None or dt <= 0:
            self.x, self.z = y.copy(), np.zeros(2)
        else:
            err = y - self.x
            F = self._F(u)
            xdot = self.z + self.L * self.g1 * err
            zdot = F + self.L ** 2 * self.g2 * err
            self.x = self.x + xdot * dt
            self.z = self.z + zdot * dt
        self.e = Estimate(self.x.copy(), self.z.copy(), np.zeros(2), True)
        return self.e


class ExtendedStateObserver:
    """Fan et al. 2022, eq. (22)-(23), per axis (x shown, y identical):

        x1 = p, x2 = p', x3 = f (total disturbance), f' = h
        z' = (A - L C) z + B u + L y,   A = [[0,1,0],[0,0,1],[0,0,0]],  B = [0, b0, 0]^T,  C = [1,0,0]

    The total disturbance f lumps viscous drag, friction, the meniscus restoring pull and modelling
    error (paper eq. (16)).  The gains L = [3w, 3w^2, w^3] follow the bandwidth parameterisation
    of Gao (the paper refers to Zheng/Gao [32] for the gain calculation).  Discretised with forward
    Euler at the loop period; stable for w*dt < 1.
    """
    name = 'eso'

    def __init__(self, omega=CFG, b0=None):
        omega = _c(omega, 'ESO_OMEGA')
        self.w = float(omega)
        self.b0 = nominal_b0() if b0 is None else float(b0)
        self.L = np.array([3 * self.w, 3 * self.w ** 2, self.w ** 3])
        self.reset()

    def reset(self):
        self.z = None                # (3, 2): rows z1, z2, z3; columns x, y axis
        self.e = Estimate()

    def update(self, pos, u, dt) -> Estimate:
        u = np.asarray(u, float)
        if pos is None:
            if self.z is not None and dt > 0:       # open-loop prediction while the robot is hidden
                z1, z2, z3 = self.z
                self.z = self.z + np.vstack([z2, z3 + self.b0 * u, np.zeros(2)]) * dt
            self.e.valid = False
            return self.e
        y = np.asarray(pos, float)
        if self.z is None or dt <= 0:
            self.z = np.vstack([y, np.zeros(2), np.zeros(2)])
        else:
            z1, z2, z3 = self.z
            err = y - z1
            dz1 = z2 + self.L[0] * err
            dz2 = z3 + self.b0 * u + self.L[1] * err
            dz3 = self.L[2] * err
            self.z = self.z + np.vstack([dz1, dz2, dz3]) * dt
        self.e = Estimate(self.z[0].copy(), self.z[1].copy(), self.z[2].copy(), True)
        return self.e


ESTIMATORS = {'ema': EMAVelocity, 'hgo': HighGainObserver, 'eso': ExtendedStateObserver}


def make_estimator(name=None):
    name = C.VELOCITY_ESTIMATOR if name is None else name
    if name not in ESTIMATORS:
        raise ValueError(f"unknown estimator '{name}', choose from {list(ESTIMATORS)}")
    return ESTIMATORS[name]()
