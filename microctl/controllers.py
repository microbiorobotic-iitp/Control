"""Closed-loop velocity controllers.  Exactly one of them is active (config VELOCITY_CONTROLLER).

Interface:  u = ctl.step(v_ref, est, dt, ctx)
    v_ref : (2,) px/s reference velocity in the control frame (magnitude x effective direction)
    est   : estimators.Estimate (pos, vel [, dist]) from the configured estimator
    ctx   : dict(pos=measured position control frame or None, pos_img=image px or None,
                 u_prev=(2,) last PWM vector, calib=calibration dict or None, estimator=estimator)
    u     : (2,) PWM vector in the control frame (ControlRuntime converts it to direction+magnitude)

Controllers:
    'pid'      vector form of the existing control.VelocityPID law (per-axis PID trim + calibration
               feedforward); the reference implementation kept for regression comparison.
    'pid2'     PID in duty units, SIMC-tuned from the measured plant, filtered derivative on the measurement,
               back-calculation anti-windup (see ImprovedPID; docs/CONTROL_IMPROVEMENT.md).
    'adrc'     Fan et al. 2022: ESO-based disturbance rejection, eq. (19)-(21).
    'adaptive' Arcese et al. 2013: adaptive input-gain law with projection, eq. (19)-(20), reduced to
               the velocity level (one backstepping step).
    'smc'      Liu, Wang, Fan 2023: RBF network + boundary-layer sliding mode, eq. (10), (16), (17), (28).
"""
from __future__ import annotations

import numpy as np

import config as C


CFG = object()     # sentinel: "take the current config value" (None stays a legal explicit value)


def _c(value, name):
    """Resolve a constructor argument: CFG -> current config value (so config can be tuned at run time)."""
    return getattr(C, name) if value is CFG else value
from calib_model import local_params
from control import feedforward
from .estimators import ExtendedStateObserver, nominal_b0


def _calib_terms(calib, pos_img):
    """(phi, G, ff) from the calibration model at pos_img, with the same fallbacks as navigate.py."""
    model = calib['model'] if (calib and calib.get('model') is not None) else None
    if model is None or pos_img is None:
        return 0.0, float(C.K_FALLBACK), np.zeros(2)
    lp = local_params(model, pos_img)
    return float(lp['phi']), float(lp['G']), feedforward(np.asarray(pos_img, float), calib)


class VelocityController:
    name = 'base'

    def reset(self):
        pass

    def step(self, v_ref, est, dt, ctx) -> np.ndarray:
        raise NotImplementedError

    def status(self) -> str:
        return ''


class VectorPID(VelocityController):
    """Existing law (control.VelocityPID.step) applied per axis:
        M = clip(Kp e + Ki int(e) + Kd de/dt, +/-M_MAX)         [px/s]
        u = ff + dir*phi + (v_ref + M)/G                         [PWM]
    """
    name = 'pid'

    def __init__(self, kp=CFG, ki=CFG, kd=CFG, imax=CFG, mmax=CFG):
        kp = _c(kp, 'KP_V')
        ki = _c(ki, 'KI_V')
        kd = _c(kd, 'KD_V')
        imax = _c(imax, 'MAX_INTEGRAL_V')
        mmax = _c(mmax, 'M_MAX')
        self.kp, self.ki, self.kd, self.imax, self.mmax = kp, ki, kd, imax, mmax
        self.reset()

    def reset(self):
        self.integral = np.zeros(2)
        self.prev_err = None
        self.M = np.zeros(2)

    def step(self, v_ref, est, dt, ctx):
        v_ref = np.asarray(v_ref, float)
        err = v_ref - est.vel
        self.integral = np.clip(self.integral + err * dt, -self.imax, self.imax)
        deriv = np.zeros(2) if self.prev_err is None or dt <= 0 else (err - self.prev_err) / dt
        self.prev_err = err
        self.M = np.clip(self.kp * err + self.ki * self.integral + self.kd * deriv, -self.mmax, self.mmax)
        phi, G, ff = _calib_terms(ctx.get('calib'), ctx.get('pos_img'))
        n = np.linalg.norm(v_ref)
        d = v_ref / n if n > 1e-9 else np.zeros(2)
        return ff + d * phi + (v_ref + self.M) / G

    def status(self):
        return f'pid M=({self.M[0]:+.1f},{self.M[1]:+.1f})px/s I=({self.integral[0]:+.0f},{self.integral[1]:+.0f})'


class ImprovedPID(VelocityController):
    """'pid2': the PID rewritten in actuator units and tuned from the measured plant.

    Differences from 'pid' (control.VelocityPID), each one a textbook fix:
      * gains act in duty units (Kc duty per px/s) instead of a px/s "trim" divided by G, so the loop gain is
        what the tuning rule says it is (the legacy law had an effective Kp/G of 2e-6 duty per px/s - open loop);
      * SIMC tuning (Skogestad 2003) from the identified first-order-plus-dead-time model K_PLANT, TAU_V,
        DEAD_TIME_S (hardware step responses 2026-10-29), tau_c = dead time: Kc = tau/(K (tau_c+theta)), Ti = min(tau, 4(tau_c+theta));
      * derivative on the measurement only, first-order filtered (Td/N), so setpoint steps do not kick the coils;
      * anti-windup by back-calculation (Astrom & Hagglund 2006, sec. 3.5): the integrator is driven back by
        (u_applied - u_computed)/Tt, where u_applied is what the actuator stage really sent (duty cap, slew), plus
        a hard clamp PID2_IMAX; the legacy law clamps a px/s integral that the actuator never sees;
      * feedforward v_ref / G with G the measured gain (calibration model where available, else K_PLANT).
    Law (per axis, vector form):  u = u_ff + Kc e + I - D_f,  e = v_ref - v_hat
    """
    name = 'pid2'

    def __init__(self, kc=CFG, ti=CFG, td=CFG, n=CFG, tt=CFG, imax=CFG, use_ff=CFG, k_plant=CFG):
        self.kc = float(_c(kc, 'PID2_KC'))
        self.ti = float(_c(ti, 'PID2_TI'))
        self.td = float(_c(td, 'PID2_TD'))
        self.n = float(_c(n, 'PID2_N'))
        self.tt = float(_c(tt, 'PID2_TT'))
        self.imax = float(_c(imax, 'PID2_IMAX'))
        self.use_ff = bool(_c(use_ff, 'PID2_FF'))
        self.k_plant = float(_c(k_plant, 'K_PLANT'))
        self.reset()

    def reset(self):
        self.I = np.zeros(2)
        self.D = np.zeros(2)
        self.v_prev = None
        self.u_sent = np.zeros(2)
        self.sat = np.zeros(2)

    def step(self, v_ref, est, dt, ctx):
        v_ref = np.asarray(v_ref, float)
        v = np.asarray(est.vel, float)
        e = v_ref - v
        # anti-windup: track what the actuator really applied last step (cap/slew live in the runtime)
        u_applied = np.asarray(ctx.get('u_prev', self.u_sent), float)
        self.sat = u_applied - self.u_sent
        if self.ti > 0:
            self.I += (self.kc / self.ti * e + self.sat / self.tt) * dt
            self.I = np.clip(self.I, -self.imax, self.imax)
        # filtered derivative on the measurement
        if self.td > 0 and self.v_prev is not None and dt > 0:
            tf = self.td / self.n
            raw = (v - self.v_prev) / dt
            self.D += (dt / (tf + dt)) * (self.kc * self.td * raw - self.D)
        self.v_prev = v.copy()
        # feedforward through the measured (or calibrated) gain
        if self.use_ff:
            calib = ctx.get('calib')
            if calib and calib.get('model') is not None and ctx.get('pos_img') is not None:
                phi, G, ff = _calib_terms(calib, ctx.get('pos_img'))
            else:
                phi, G, ff = 0.0, self.k_plant, np.zeros(2)
            nrm = np.linalg.norm(v_ref)
            d = v_ref / nrm if nrm > 1e-9 else np.zeros(2)
            u_ff = ff + d * phi + v_ref / G
        else:
            u_ff = np.zeros(2)
        self.u_sent = u_ff + self.kc * e + self.I - self.D
        return self.u_sent

    def status(self):
        return f'pid2 I=({self.I[0]:+.3f},{self.I[1]:+.3f}) sat=({self.sat[0]:+.3f},{self.sat[1]:+.3f})'


class ADRC(VelocityController):
    """Fan et al. 2022, eq. (19)-(21) with the position gain kp = 0 (velocity tracking):
        u0 = kv * (v_ref - z2)
        u  = (u0 - z3) / b0
    z2, z3 come from the extended state observer (estimators.ExtendedStateObserver).  The observer
    replaces the calibration feedforward: the meniscus pull, friction and drag are all part of the
    observed total disturbance z3, so no model term is added here (adding one would be compensated twice).
    """
    name = 'adrc'

    def __init__(self, kv=CFG, eso: ExtendedStateObserver | None = None):
        kv = _c(kv, 'ADRC_KV')
        self.kv = float(kv)
        self.eso = eso if eso is not None else ExtendedStateObserver()
        self.shared = eso is not None
        self.b0 = self.eso.b0
        self.u = np.zeros(2)

    def reset(self):
        if not self.shared:
            self.eso.reset()
        self.u = np.zeros(2)

    def step(self, v_ref, est, dt, ctx):
        if not self.shared:
            est = self.eso.update(ctx.get('pos'), ctx.get('u_prev', np.zeros(2)), dt)
        v_ref = np.asarray(v_ref, float)
        u0 = self.kv * (v_ref - est.vel)
        self.u = (u0 - est.dist) / self.b0
        return self.u

    def status(self):
        z = self.eso.e
        return f'adrc z2=({z.vel[0]:+.1f},{z.vel[1]:+.1f})px/s z3=({z.dist[0]:+.0f},{z.dist[1]:+.0f})px/s2'


class AdaptiveGain(VelocityController):
    """Arcese, Fruchard, Ferreira 2013, Proposition 4, eq. (19)-(20), reduced to one backstepping step.

    Velocity model (paper's Z' = F0 + phi*theta*u with Z = velocity):  v' = F0(v) + theta * u,
    F0 = -v/tau (viscous drag), theta = unknown input gain (b0 = K/tau nominal).  With the velocity
    error e = v_hat - v_ref and theta_hat = b0 * kappa_hat:
        u        = u_ff + ( v_ref' - k1 * e - F0 ) / theta_hat          (certainty equivalence, eq. 19 w/o position terms)
        kappa'   = P( Gamma * u * e / max(|v_ref|, 1) )                  (eq. 20: adaptation + projection)
    Projection keeps kappa_hat >= ADAPT_THETA_MIN (paper: theta_hat >= epsilon > 0); an upper cap is
    added for safety.  Lyapunov argument: V = e^2/2 + (theta_hat-theta)^2/(2 Gamma) gives V' = -k1 e^2.
    If the active estimator is a HighGainObserver its model gain ``b`` is kept equal to theta_hat,
    as in the paper's observer (21) which uses the current estimate theta_hat.
    """
    name = 'adaptive'

    def __init__(self, k1=CFG, gamma=CFG, kappa_min=CFG, kappa_max=10.0, tau=CFG, use_calib_ff=CFG):
        k1 = _c(k1, 'ADAPT_K1')
        gamma = _c(gamma, 'ADAPT_GAMMA')
        kappa_min = _c(kappa_min, 'ADAPT_THETA_MIN')
        tau = _c(tau, 'TAU_V')
        self.use_calib_ff = bool(_c(use_calib_ff, 'ADAPT_USE_CALIB_FF'))
        self.k1, self.gamma, self.kmin, self.kmax, self.tau = float(k1), float(gamma), float(kappa_min), float(kappa_max), float(tau)
        self.b0 = nominal_b0()
        self.reset()

    def reset(self):
        self.kappa = 1.0
        self.u = np.zeros(2)

    @property
    def theta(self):
        return self.b0 * self.kappa

    def step(self, v_ref, est, dt, ctx):
        v_ref = np.asarray(v_ref, float)
        e = est.vel - v_ref
        F0 = -est.vel / self.tau
        ff = _calib_terms(ctx.get('calib'), ctx.get('pos_img'))[2] if self.use_calib_ff else np.zeros(2)
        self.u = ff + (-self.k1 * e - F0) / self.theta
        # adaptation with projection (eq. 20): freeze when at the lower bound and the update points down
        scale = max(float(np.linalg.norm(v_ref)), 1.0)
        upd = self.gamma * float(np.dot(self.u - ff, e)) / scale
        if (self.kappa <= self.kmin and upd < 0) or (self.kappa >= self.kmax and upd > 0):
            upd = 0.0
        self.kappa = float(np.clip(self.kappa + upd * dt, self.kmin, self.kmax))
        estr = ctx.get('estimator')
        if estr is not None and hasattr(estr, 'b'):
            estr.b = self.theta
        return self.u

    def status(self):
        return f'adaptive theta_hat={self.theta:.0f} px/s2/PWM (x{self.kappa:.2f} nominal)'


class RBFSlidingMode(VelocityController):
    """Liu, Wang, Fan 2023 (LBASMC), per axis, velocity-tracking form.

    Position error against a virtual reference moving at v_ref (so eq. (9)-(10) keep their meaning):
        x_d' = v_ref,  e = x_hat - x_d,  e' = v_hat - v_ref,  s = e' + lambda e            (10)
        u    = W_hat^T Phi(z) - K sat(s/eps)                                                 (16),(28)
        W_hat' = -Gamma^-1 Phi(z) s                                                          (17)
    z = [v_hat, v_d', e, e'] (paper's z = [x', x_d'', e, e']), Gaussian nodes (6) with centres spread
    evenly over the normalised input range.  Not reproduced from the paper: the switching-gain
    adaptation (20)-(21) (K is a constant here, see docs/RESEARCH_MAPPING.md) and the paper's
    specific initial weights.  The virtual position error is capped (anti-windup) at SMC_E_MAX.
    """
    name = 'smc'

    def __init__(self, lam=CFG, K=CFG, eps=CFG, nodes=CFG, width=CFG,
                 gamma=CFG, e_max=CFG, v_scale=CFG, use_calib_ff=CFG):
        self.use_calib_ff = bool(_c(use_calib_ff, 'SMC_USE_CALIB_FF'))
        lam = _c(lam, 'SMC_LAMBDA')
        K = _c(K, 'SMC_K')
        eps = _c(eps, 'SMC_EPS')
        nodes = _c(nodes, 'RBF_NODES')
        width = _c(width, 'RBF_WIDTH')
        gamma = _c(gamma, 'RBF_GAMMA')
        e_max = _c(e_max, 'SMC_E_MAX')
        v_scale = _c(v_scale, 'TELEOP_SPEED_MAX')
        self.lam, self.K, self.eps, self.gamma, self.e_max = float(lam), float(K), float(eps), float(gamma), float(e_max)
        self.n = int(nodes)
        self.centres = np.linspace(-1.0, 1.0, self.n)
        self.sigma = float(width) if width else (2.0 / max(self.n - 1, 1))
        self.scale = np.array([v_scale, v_scale / C.TAU_V, e_max, v_scale])
        self.reset()

    def reset(self):
        self.W = np.zeros((2, self.n))
        self.x_d = None
        self.s = np.zeros(2)
        self.u = np.zeros(2)

    def phi(self, z):
        zn = np.asarray(z, float) / self.scale                   # (4,) normalised input
        d2 = np.sum((zn[None, :] - self.centres[:, None]) ** 2, axis=1)
        return np.exp(-d2 / (2 * self.sigma ** 2))              # (n,)

    def step(self, v_ref, est, dt, ctx):
        v_ref = np.asarray(v_ref, float)
        if self.x_d is None:
            self.x_d = est.pos.copy()
        self.x_d = self.x_d + v_ref * dt
        e = est.pos - self.x_d
        over = np.abs(e) > self.e_max
        if over.any():                                            # anti-windup: re-anchor the reference
            e = np.clip(e, -self.e_max, self.e_max)
            self.x_d = est.pos - e
        edot = est.vel - v_ref
        self.s = edot + self.lam * e
        ff = _calib_terms(ctx.get('calib'), ctx.get('pos_img'))[2] if self.use_calib_ff else np.zeros(2)
        u = np.zeros(2)
        for i in range(2):
            z = np.array([est.vel[i], 0.0, e[i], edot[i]])
            ph = self.phi(z)
            sat = np.clip(self.s[i] / self.eps, -1.0, 1.0)
            u[i] = float(self.W[i] @ ph) - self.K * sat
            self.W[i] += -self.gamma * ph * (self.s[i] / self.scale[0]) * dt
        self.u = ff + u
        return self.u

    def status(self):
        return f'smc s=({self.s[0]:+.1f},{self.s[1]:+.1f}) |W|=({np.abs(self.W[0]).sum():.3f},{np.abs(self.W[1]).sum():.3f})'


CONTROLLERS = {'pid': VectorPID, 'pid2': ImprovedPID, 'adrc': ADRC, 'adaptive': AdaptiveGain, 'smc': RBFSlidingMode}


def make_controller(name=None, estimator=None):
    name = C.VELOCITY_CONTROLLER if name is None else name
    if name not in CONTROLLERS:
        raise ValueError(f"unknown controller '{name}', choose from {list(CONTROLLERS)}")
    if name == 'adrc' and isinstance(estimator, ExtendedStateObserver):
        return ADRC(eso=estimator)
    return CONTROLLERS[name]()
