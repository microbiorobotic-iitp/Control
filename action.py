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


class PositionHolder:
    """PI position hold in px, output = duty vector in COIL frame (y up). Starts from the last duty."""
    needs_robot = True
    def __init__(self, target_px, u0_vec, upp, p):
        self.target = np.array(target_px, float)
        self.upp = upp
        self.I = np.array(u0_vec, float)
        self.Kp = p.get('hold_Kp_u', 0.01)
        self.Ki = p.get('hold_Ki_u', 0.02)
        self.rng = p.get('hold_range_um', 30.0)
        self.cap = p.get('hold_max_pwm', 0.6)
        self.vec = self.I.copy()

    def step(self, pos_px, dt):
        e = (self.target - np.asarray(pos_px, float)) * self.upp / self.rng
        e = np.array([e[0], -e[1]])                       # image y down -> coil y up
        n = np.linalg.norm(e)
        if n > 1.0:
            e = e / n
        pre = self.I + self.Ki * e * dt
        if np.max(np.abs(pre)) <= self.cap:               # anti-windup
            self.I = pre
        self.vec = np.clip(self.I + self.Kp * e, -self.cap, self.cap)
        return self.vec

class VectorSmoother:
    """1st-order low-pass + max-rate limit on a 2-D duty vector (COIL frame)."""
    def __init__(self, tau=0.25, max_rate=0.15, v0=None):
        self.tau, self.max_rate = tau, max_rate
        self.v = np.zeros(2) if v0 is None else np.array(v0, float)

    def step(self, target, dt):
        a = dt / (self.tau + dt)
        d = a * (np.asarray(target, float) - self.v)
        lim = self.max_rate * dt
        n = np.linalg.norm(d)
        if n > lim:
            d *= lim / n
        self.v = self.v + d
        return self.v.copy()

class ActionController:
<<<<<<< HEAD
    def __init__(self, p, upp):
        self.p = p
        self.ref = Reference(p)
        self.t_ref = self.t_total = 0.0
        self.u = 0.0                 # signed duty along the pull direction
        self.s_f = None
        self.v_f = 0.0
=======
    def __init__(self, p, upp, u0_along=0.0, u0_lat=0.0):
        self.p, self.upp = p, upp
        self.ref = Reference(p)
        self.t_ref = 0.0
        self.t_total = 0.0
        self.integral = float(u0_along)      # start from the hold duty -> no bump at the transition
        self.prev_u = float(u0_along)
        self.s_f = None
        # lateral (cross-line) loop
        self.i_lat = float(u0_lat)
        self.prev_lat = float(u0_lat)
        self.d_f = None
        self.v_lat = 0.0
>>>>>>> temp-work
        self.done = False

    def step(self, s_meas_um, d_meas_um, dt, u_max):
        p = self.p
<<<<<<< HEAD
        a = dt / (p.get('pos_filter_tau_s', 0.08) + dt)
        s_old = self.s_f
        self.s_f = s_meas_um if s_old is None else s_old + a * (s_meas_um - s_old)
        if s_old is not None:                                   # optional damping term
            self.v_f += a * ((self.s_f - s_old) / dt - self.v_f)
=======
        a = dt / (p.get('pos_filter_tau_s', 0.15) + dt)

        # ---- along-line position filter
        self.s_f = s_meas_um if self.s_f is None else self.s_f + a * (s_meas_um - self.s_f)
>>>>>>> temp-work

        s_ref, v_ref, phase = self.ref.at(self.t_ref)
        e = s_ref - self.s_f
        lagging = abs(e) > p['max_lag_um']
        if not lagging:
            self.t_ref = min(self.t_ref + dt, self.ref.T)
        self.t_total += dt

<<<<<<< HEAD
        # effective error: position error + (optional) speed error anticipation
        e_eff = e + p.get('Tv_s', 0.0) * (v_ref - self.v_f)
        x = float(np.clip(e_eff / p['band_um'], -1.0, 1.0))     # -1..1, 0 inside the dead zone
        if abs(x) < p.get('deadzone', 0.1):
            x = 0.0

        growing = (self.u * x >= 0.0)                           # |u| increases?
        rate = p['ramp_up_per_s'] if growing else p['ramp_down_per_s']
        self.u = float(np.clip(self.u + x * rate * dt, -u_max, u_max))
=======
        # ---- along-line PI (signed PWM)
        en = e / p['max_lag_um']
        P = p['Kp_u'] * en
        pre = self.integral + p['Ki_u'] * en * dt
        if abs(pre) <= u_max:                 # anti-windup
            self.integral = pre
        I = self.integral
        u_target = float(np.clip(I + P, -u_max, u_max))

        b = dt / (p.get('pwm_tau_s', 0.2) + dt)
        u = self.prev_u + b * (u_target - self.prev_u)
        up, dn = p['pwm_slew_per_s'], p.get('pwm_slew_down_per_s', p['pwm_slew_per_s'])
        u = float(np.clip(u, self.prev_u - dn * dt, self.prev_u + up * dt))
        u = float(np.clip(u, -u_max, u_max))
        self.prev_u = u
>>>>>>> temp-work

        # ---- lateral PI(D): keep the robot ON the line (d = signed distance from the line, um)
        if self.d_f is None:
            self.d_f = d_meas_um
        else:
            d_old = self.d_f
            self.d_f += a * (d_meas_um - self.d_f)
            self.v_lat += a * ((self.d_f - d_old) / dt - self.v_lat)
        L = p.get('max_lat_um', 30.0)
        cap_l = p.get('max_lat_pwm', 0.4)
        en_l = -self.d_f / L
        P_l = p.get('Kp_lat', 0.004) * en_l
        D_l = -p.get('Kd_lat', 0.0) * self.v_lat / max(p['speed_um_s'], 1.0)
        pre_l = self.i_lat + p.get('Ki_lat', 0.03) * en_l * dt
        if abs(pre_l) <= cap_l:
            self.i_lat = pre_l
        l_target = float(np.clip(self.i_lat + P_l + D_l, -cap_l, cap_l))
        bl = dt / (p.get('pwm_tau_s', 0.2) + dt)
        ul = self.prev_lat + bl * (l_target - self.prev_lat)
        sl = p.get('lat_slew_per_s', 0.1)
        ul = float(np.clip(ul, self.prev_lat - sl * dt, self.prev_lat + sl * dt))
        self.prev_lat = ul

        finished = self.t_ref >= self.ref.T
        if finished and (abs(e) <= p['end_tol_um'] or self.t_total > self.ref.T + p['settle_timeout_s']):
            self.done = True
<<<<<<< HEAD
        return dict(sign=1.0 if self.u >= 0 else -1.0, pwm=abs(self.u), v_cmd=v_ref, v_ref=v_ref,
                    s_ref=s_ref, e=e, P=0.0, I=self.u, phase=phase + ('(lag)' if lagging else ''),
                    lagging=lagging, done=self.done)

    def hold(self, dt=0.033):
        self.u = float(np.sign(self.u) * max(abs(self.u) - self.p['ramp_down_per_s'] * dt, 0.0))
        return self.u
=======
        return dict(u_along=u, u_lat=ul, sign=1.0 if u >= 0 else -1.0, pwm=abs(u), v_ref=v_ref, s_ref=s_ref,
                    e=e, P=P, I=I, lat_um=self.d_f, P_lat=P_l, I_lat=self.i_lat,
                    phase=phase + ('(lag)' if lagging else ''), lagging=lagging, done=self.done)

    def hold(self, dt=0.033):
        dn = self.p.get('pwm_slew_down_per_s', self.p['pwm_slew_per_s'])
        self.prev_u = float(np.sign(self.prev_u) * max(abs(self.prev_u) - dn * dt, 0.0))
        self.prev_lat = float(np.sign(self.prev_lat) * max(abs(self.prev_lat) - dn * dt, 0.0))
        return self.prev_u

class ConstantHolder:
    """Re-sends a fixed duty vector (COIL frame). Needs no robot position."""
    needs_robot = False
    def __init__(self, vec, cap=1.0):
        self.vec = np.array(vec, float)
        self.cap = cap
    def step(self, pos_px, dt):
        return self.vec

>>>>>>> temp-work
    