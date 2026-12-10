import numpy as np
import config as C


class VelocityPID:
    """PI on forward speed. self.u (the integrator) IS the base PWM."""
    def __init__(self, p, u0=0.0):
        self.p = p
        self.u = float(u0)
        self.filtered_speed = 0.0
        self.t = 0.0

    def step(self, forward_speed, dist_final, dt, u_max=1.0):
        p = self.p
        self.t += dt

        # speed reference: ramp up, slow down ONLY near the final goal
        target_speed = C.CRUISE_SPEED * min(1.0, self.t / p['speed_ramp_s'])
        if dist_final < C.DECEL_RADIUS:
            target_speed = min(target_speed,
                               max(C.MIN_SPEED, C.CRUISE_SPEED * np.sqrt(dist_final / C.DECEL_RADIUS)))

        self.filtered_speed += C.VEL_FILTER_ALPHA_INIT * (forward_speed - self.filtered_speed)
        error_v = target_speed - self.filtered_speed
<<<<<<< HEAD

        # normalised error with a deadzone
        e_n = float(np.clip(error_v / C.CRUISE_SPEED, -1.0, 1.0))
        dz = p['deadzone']
        e_n = 0.0 if abs(e_n) < dz else float(np.sign(e_n) * (abs(e_n) - dz) / (1 - dz))

        P = float(np.clip(p['Kp_u'] * e_n, -p['P_max'], p['P_max']))

        # I term: slew-limited (separate up / down) and clamped = anti-windup
=======
        e_n = float(np.clip(error_v / C.CRUISE_SPEED, -1.0, 1.0))          # was unbounded
        P = float(np.clip(p['Kp_u'] * e_n, -p.get('P_max', 0.001), p.get('P_max', 0.001)))
>>>>>>> temp-work
        pre = self.u + p['Ki_u'] * e_n * dt
        pre = float(np.clip(pre, self.u - p['ramp_down_per_s'] * dt, self.u + p['ramp_up_per_s'] * dt))
        self.u = float(np.clip(pre, C.MIN_PWM, u_max))

        magnitude = float(np.clip(self.u + P, C.MIN_PWM, u_max))
        return dict(target_speed=target_speed, error_v=error_v, P=P, I=self.u, D=0.0, M=P,
                    base=self.u, magnitude=magnitude, filtered_speed=self.filtered_speed)


class DirectionSmoother:
    """Limits how fast the commanded direction (coil frame) can rotate."""
    def __init__(self, max_rate_deg_s=30.0):
        self.max = np.radians(max_rate_deg_s)
        self.ang = None

    def step(self, direction, dt):
        if np.linalg.norm(direction) < 1e-6:
            return direction
        target = np.arctan2(direction[1], direction[0])
        if self.ang is None:
            self.ang = target
        d = (target - self.ang + np.pi) % (2 * np.pi) - np.pi
        self.ang += np.clip(d, -self.max * dt, self.max * dt)
        return np.array([np.cos(self.ang), np.sin(self.ang)])


def axis_limit(direction, cap=1.0):
    m = max(abs(direction[0]), abs(direction[1]))
    return cap / m if m > 1e-6 else cap
<<<<<<< HEAD


def steering_direction(vector_to_target, last_good_dir):
    steer_dist = np.linalg.norm(vector_to_target)
    if steer_dist > C.FREEZE_RADIUS:
        direction = vector_to_target / steer_dist
        return direction, direction
    return last_good_dir, last_good_dir
=======
>>>>>>> temp-work
