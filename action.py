"""Action mode: robot is attached to the cell and is pulled along a fixed direction with a controlled speed.

Instead of regulating velocity (noisy at 30 fps), the controller tracks a REFERENCE POSITION along the pull
direction that moves with a trapezoid speed profile (ramp up -> hold -> ramp down -> [dwell -> same back]):

    e      = s_ref(t) - s_measured                    (um along the pull direction)
    v_cmd  = v_ref(t) + Kp*e + Ki*integral(e)         (feed-forward speed + PI correction, um/s)
    pwm    = phi + |v_cmd| / G                        (same plant model as the approach mode)

Safety: pwm is capped (max_pwm) and slew-limited; the integrator is clamped; and if the robot lags the
reference by more than max_lag_um (cell resisting / robot stuck) the reference clock is PAUSED, so nothing winds up.
"""
import numpy as np


def _trap(D, v, t_up, t_down):
    v = abs(float(v))
    if D < 0.5 * v * (t_up + t_down):                 # too short to reach full speed: triangle profile
        v = 2.0 * D / (t_up + t_down)
    t_hold = (D - 0.5 * v * (t_up + t_down)) / v if v > 0 else 0.0
    return [(t_up, 0.0, v), (t_hold, v, v), (t_down, v, 0.0)]


class Reference:
    def __init__(self, p, dt=0.005):
        self.dt = dt
        D = float(p['distance_um'])
        segs = list(zip(['ramp_up', 'hold', 'ramp_down'], _trap(D, p['speed_um_s'], p['ramp_up_s'], p['ramp_down_s'])))
        segs = [(n, d, a, b) for n, (d, a, b) in segs]
        if p['retract']:
            segs.append(('dwell', float(p['dwell_s']), 0.0, 0.0))
            back = _trap(D, p['retract_speed_um_s'], p['retract_ramp_up_s'], p['retract_ramp_down_s'])
            segs += [(n, d, -a, -b) for n, (d, a, b) in zip(['back_up', 'back_hold', 'back_down'], back)]
        v_parts, names = [], []
        for n, d, a, b in segs:
            k = int(round(d / dt))
            if k > 0:
                v_parts.append(np.linspace(a, b, k, endpoint=False))
                names += [n] * k
        self.v = np.concatenate(v_parts) if v_parts else np.zeros(1)
        self.names = names or ['hold']
        self.s = np.cumsum(self.v) * dt
        self.T = len(self.v) * dt

    def at(self, t):
        i = min(max(int(t / self.dt), 0), len(self.v) - 1)
        return float(self.s[i]), float(self.v[i]), self.names[i]


class ActionController:
    def __init__(self, p, upp):
        self.p = p
        self.ref = Reference(p)
        self.t_ref = self.t_total = 0.0
        self.u = 0.0                 # signed duty along the pull direction
        self.s_f = None
        self.v_f = 0.0
        self.done = False

    def step(self, s_meas_um, dt, u_max):
        p = self.p
        a = dt / (p.get('pos_filter_tau_s', 0.08) + dt)
        s_old = self.s_f
        self.s_f = s_meas_um if s_old is None else s_old + a * (s_meas_um - s_old)
        if s_old is not None:                                   # optional damping term
            self.v_f += a * ((self.s_f - s_old) / dt - self.v_f)

        s_ref, v_ref, phase = self.ref.at(self.t_ref)
        e = s_ref - self.s_f
        lagging = abs(e) > p['max_lag_um']
        if not lagging:
            self.t_ref = min(self.t_ref + dt, self.ref.T)
        self.t_total += dt

        # effective error: position error + (optional) speed error anticipation
        e_eff = e + p.get('Tv_s', 0.0) * (v_ref - self.v_f)
        x = float(np.clip(e_eff / p['band_um'], -1.0, 1.0))     # -1..1, 0 inside the dead zone
        if abs(x) < p.get('deadzone', 0.1):
            x = 0.0

        growing = (self.u * x >= 0.0)                           # |u| increases?
        rate = p['ramp_up_per_s'] if growing else p['ramp_down_per_s']
        self.u = float(np.clip(self.u + x * rate * dt, -u_max, u_max))

        finished = self.t_ref >= self.ref.T
        if finished and (abs(e) <= p['end_tol_um'] or self.t_total > self.ref.T + p['settle_timeout_s']):
            self.done = True
        return dict(sign=1.0 if self.u >= 0 else -1.0, pwm=abs(self.u), v_cmd=v_ref, v_ref=v_ref,
                    s_ref=s_ref, e=e, P=0.0, I=self.u, phase=phase + ('(lag)' if lagging else ''),
                    lagging=lagging, done=self.done)

    def hold(self, dt=0.033):
        self.u = float(np.sign(self.u) * max(abs(self.u) - self.p['ramp_down_per_s'] * dt, 0.0))
        return self.u
    