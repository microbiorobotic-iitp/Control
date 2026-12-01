"""crosstrack.py - cross-track compensation for approach mode.

Problem: the meniscus pulls the robot towards its centre with a force that does not go away when the robot
moves slowly. Steering only towards a carrot point is a pure P action: it needs a permanent heading error
(i.e. a permanent cross-track error) to balance a constant sideways force, and the error keeps growing as the
robot gets farther from the meniscus centre.

Fix: add a lateral PI loop that works on the ORIGINAL path line (not the moving "virtual" line):

    e_vec  = unit vector pointing from the robot to the line  *  clipped(|cross_track| / range)
    bias  += Ki * e_vec * dt          <- keeps growing while the robot is off the line (the "increasing" PWM)
    lat    = bias + Kp * e_vec        <- extra duty vector, perpendicular to the path, COIL frame (y up)

The bias is stored as a vector in the fixed coil frame (not along the segment normal), because the meniscus
force has a fixed direction in space; it therefore stays valid when the path turns at a waypoint.

Safety: deadband (tracker noise), |bias| clamp (anti-windup), slew limit on the output.
All lengths in um, duties in PWM units.
"""
import numpy as np


class CrossTrackCompensator:
    def __init__(self, p, upp, b0=None):
        self.upp = upp                                   # um per px
        self.Kp = p.get('Kp_ct', 0.02)                   # PWM at full normalised error
        self.Ki = p.get('Ki_ct', 0.03)                   # PWM per second at full normalised error
        self.L = p.get('ct_range_um', 30.0)              # error that counts as "1.0"
        self.dead = p.get('ct_deadband_um', 2.0)         # ignore errors smaller than this
        self.cap = p.get('max_ct_pwm', 0.3)              # clamp on |bias| and |lat|
        self.slew = p.get('ct_slew_per_s', 0.05)         # max change of the output vector per second
        self.bias = np.zeros(2) if b0 is None else np.array(b0, float)
        self.out = self.bias.copy()

    def step(self, ct_px, normal_img, dt, freeze_i=False):
        """ct_px: signed cross-track error in px, normal_img: the line normal used to compute it
        (np.array([-u[1], u[0]]) in IMAGE coordinates). Returns the lateral duty vector in COIL coordinates.
        freeze_i=True: hold the learned bias (no integration) while the robot is swinging sideways."""
        ct_um = ct_px * self.upp
        mag = max(abs(ct_um) - self.dead, 0.0)
        e = np.sign(ct_um) * min(mag / self.L, 1.0)      # signed, normalised, with deadband
        e_img = -e * np.asarray(normal_img, float)       # points from the robot TOWARDS the line (image frame)
        e_vec = np.array([e_img[0], -e_img[1]])          # image y down -> coil y up

        if not freeze_i:                                  # integrate only while the robot is quiet
            pre = self.bias + self.Ki * e_vec * dt
            n = np.linalg.norm(pre)
            self.bias = pre * (self.cap / n) if n > self.cap else pre     # anti-windup (clamp)

        target = self.bias + self.Kp * e_vec
        n = np.linalg.norm(target)
        if n > self.cap:
            target *= self.cap / n

        delta = target - self.out                         # slew limit
        step = self.slew * dt
        dn = np.linalg.norm(delta)
        if dn > step:
            delta *= step / dn
        self.out = self.out + delta
        return self.out.copy()
    
    def release(self):
        """Robot lost for a long time / motors zeroed: drop the output but KEEP the learned bias."""
        self.out = np.zeros(2)

class LateralDamper:
    """Damping on the cross-track axis only. Zero while the robot is quiet; engages only when the
    cross-track error is swinging (speed envelope above env_on). Output: duty vector, COIL frame."""
    def __init__(self, p, upp):
        self.upp = upp
        self.Kd = p.get('Kd_lat_damp', 0.0)             # PWM per (um/s) above the deadband
        self.v_dead = p.get('damp_v_dead_um_s', 60.0)   # lateral speeds below this are ignored
        self.env_on = p.get('damp_env_on_um_s', 100.0)  # envelope level where damping reaches full strength
        self.env_tau = p.get('damp_env_tau_s', 1.0)     # how long the "oscillating" state lingers
        self.v_tau = p.get('damp_v_tau_s', 0.12)        # lateral speed filter
        self.cap = p.get('max_damp_pwm', 0.01)
        self.reset()

    def reset(self):
        self.prev = None
        self.v = 0.0          # filtered lateral speed, um/s (also used to freeze the integrator)
        self.env = 0.0

    def step(self, ct_px, normal_img, dt):
        ct_um = ct_px * self.upp
        if self.prev is None:
            self.prev = ct_um
        raw = (ct_um - self.prev) / dt
        self.prev = ct_um
        self.v += dt / (self.v_tau + dt) * (raw - self.v)
        av = abs(self.v)
        self.env = max(av, self.env * np.exp(-dt / self.env_tau))        # fast attack, slow decay
        gate = float(np.clip((self.env - self.env_on) / self.env_on, 0.0, 1.0))
        mag = max(av - self.v_dead, 0.0)
        f = float(np.clip(-self.Kd * np.sign(self.v) * mag * gate, -self.cap, self.cap))  # along +normal
        f_img = f * np.asarray(normal_img, float)
        return np.array([f_img[0], -f_img[1]])                           # image -> coil frame