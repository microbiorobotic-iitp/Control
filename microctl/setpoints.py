"""Independent velocity (or duty) and direction setpoints, plus smooth setpoint shaping.

Direction and magnitude are stored separately so that changing one never touches the other:

    direction_deg : where to push, degrees in the control frame (0 = +X right, 90 = +Y up, CCW+)
    speed         : px/s, signed, used in 'velocity' mode (closed loop, needs camera feedback)
    duty          : PWM fraction, signed, used in 'pwm' mode (open loop)

A negative magnitude means "reverse": the robot is pushed along direction + 180 deg while the
stored direction setpoint stays unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import config as C


CFG = object()     # sentinel: "take the current config value" (None stays a legal explicit value)


def _c(value, name):
    """Resolve a constructor argument: CFG -> current config value (so config can be tuned at run time)."""
    return getattr(C, name) if value is CFG else value
from .commands import Command, MODES, COILS


def unit_vector(deg: float) -> np.ndarray:
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r)])


def wrap_deg(a: float) -> float:
    return a % 360.0


def angle_diff(target: float, current: float) -> float:
    """Shortest signed angular distance target - current, in (-180, 180]."""
    d = (target - current + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


@dataclass
class Setpoints:
    mode: str = C.TELEOP_MODE
    direction_deg: float = 0.0
    speed: float = 0.0
    duty: float = 0.0
    speed_limit: float = float(C.TELEOP_SPEED_LIMIT)
    duty_limit: float = float(C.TELEOP_DUTY_LIMIT)
    speed_max: float = float(C.TELEOP_SPEED_MAX)
    duty_max: float = float(C.TELEOP_DUTY_MAX)
    latched: bool = not C.GAMEPAD_HOLD_TO_MOVE
    coil_duties: dict = field(default_factory=lambda: {c: 0.0 for c in COILS})   # 'coils' mode only

    # ---- derived ------------------------------------------------------------------------
    @property
    def magnitude(self) -> float:
        if self.mode == 'coils':
            return max(self.coil_duties.values()) if self.coil_duties else 0.0
        return self.speed if self.mode == 'velocity' else self.duty

    def coil_vector(self) -> np.ndarray:
        """Net (x, y) duty equivalent of the per-coil duties (for status, wall guard and logging)."""
        d = self.coil_duties
        return np.array([d['xplus'] - d['xminus'], d['yplus'] - d['yminus']])

    @property
    def limit(self) -> float:
        return self.speed_limit if self.mode == 'velocity' else self.duty_limit

    @property
    def units(self) -> str:
        return 'px/s' if self.mode == 'velocity' else 'duty'

    @property
    def reverse(self) -> bool:
        return self.magnitude < 0

    def effective_direction_deg(self) -> float:
        return wrap_deg(self.direction_deg + (180.0 if self.reverse else 0.0))

    def effective_direction(self) -> np.ndarray:
        return unit_vector(self.effective_direction_deg())

    def command_vector(self) -> np.ndarray:
        """Magnitude x effective direction (px/s in velocity mode, duty in pwm mode)."""
        return abs(self.magnitude) * self.effective_direction()

    # ---- mutation -------------------------------------------------------------------------
    def _clip_mag(self):
        self.speed = float(np.clip(self.speed, -self.speed_limit, self.speed_limit))
        self.duty = float(np.clip(self.duty, -self.duty_limit, self.duty_limit))
        for c in self.coil_duties:
            self.coil_duties[c] = float(np.clip(self.coil_duties[c], 0.0, self.duty_limit))

    def zero_magnitude(self):
        self.speed = 0.0
        self.duty = 0.0
        for c in self.coil_duties:
            self.coil_duties[c] = 0.0

    def apply(self, cmd: Command) -> str:
        """Apply an already-validated, already-authorised command.  Returns a short event text."""
        k, v = cmd.kind, cmd.value
        if k == 'set_speed':
            self.speed = float(v)
        elif k == 'adjust_speed':
            self.speed += float(v)
        elif k == 'set_duty':
            self.duty = float(v)
        elif k == 'adjust_duty':
            self.duty += float(v)
        elif k == 'set_fraction':
            if self.mode == 'velocity':
                self.speed = float(v) * self.speed_limit
            else:
                self.duty = float(v) * self.duty_limit
        elif k == 'set_direction':
            self.direction_deg = wrap_deg(float(v))
        elif k == 'adjust_direction':
            self.direction_deg = wrap_deg(self.direction_deg + float(v))
        elif k == 'set_speed_limit':
            self.speed_limit = float(min(v, self.speed_max))
        elif k == 'adjust_speed_limit':
            self.speed_limit = float(np.clip(self.speed_limit + v, C.SPEED_FINE_STEP, self.speed_max))
        elif k == 'set_duty_limit':
            self.duty_limit = float(min(v, self.duty_max))
        elif k == 'adjust_duty_limit':
            self.duty_limit = float(np.clip(self.duty_limit + v, C.DUTY_FINE_STEP, self.duty_max))
        elif k == 'adjust_limit':
            sign = 1.0 if float(v) >= 0 else -1.0
            if self.mode == 'velocity':
                self.speed_limit = float(np.clip(self.speed_limit + sign * C.LIMIT_STEP_SPEED,
                                                 C.SPEED_FINE_STEP, self.speed_max))
            else:
                self.duty_limit = float(np.clip(self.duty_limit + sign * C.LIMIT_STEP_DUTY,
                                                C.DUTY_FINE_STEP, self.duty_max))
        elif k == 'set_mode':
            if v != self.mode:
                self.mode = v
                self.zero_magnitude()          # a mode change always starts from rest
        elif k == 'cycle_mode':
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)] if self.mode in MODES else MODES[0]
            self.zero_magnitude()
        elif k == 'set_coil_duty':
            name, duty = v
            self.coil_duties[name] = float(np.clip(duty, 0.0, self.duty_limit))
        elif k in ('stop', 'estop'):
            self.zero_magnitude()
        elif k == 'latch':
            self.latched = bool(v)
        elif k in ('arm', 'disarm', 'heartbeat'):
            pass
        else:
            raise ValueError(f'unhandled command {k}')
        self._clip_mag()
        return self.describe()

    def describe(self) -> str:
        return (f"mode={self.mode} dir={self.direction_deg:.1f}deg "
                f"mag={self.magnitude:+.4g} {self.units} (limit {self.limit:.4g})")

    def copy(self) -> 'Setpoints':
        return Setpoints(**self.__dict__)


@dataclass
class ShapedSetpoint:
    """What the controller actually receives this tick: rate-limited direction and magnitude."""
    mode: str = 'pwm'
    direction_deg: float = 0.0      # effective (reverse already folded in)
    magnitude: float = 0.0          # >= 0, px/s or duty
    vector: np.ndarray = field(default_factory=lambda: np.zeros(2))


class SetpointShaper:
    """Rate-limits the transitions so that a direction jump or a speed step is applied smoothly.

    The direction turns at most DIRECTION_SLEW_DEG_S along the shorter arc; magnitude follows a slew
    (SPEED_SLEW px/s^2 or DUTY_SLEW duty/s).  Decreases to zero (stop) are applied immediately.
    """

    def __init__(self, direction_slew=CFG, speed_slew=CFG, duty_slew=CFG):
        direction_slew = _c(direction_slew, 'DIRECTION_SLEW_DEG_S')
        speed_slew = _c(speed_slew, 'SPEED_SLEW')
        duty_slew = _c(duty_slew, 'DUTY_SLEW')
        self.direction_slew = direction_slew
        self.speed_slew = speed_slew
        self.duty_slew = duty_slew
        self.out = ShapedSetpoint()
        self._init = False

    def reset(self, direction_deg: float = 0.0):
        self.out = ShapedSetpoint(direction_deg=direction_deg)
        self._init = False

    def step(self, sp: Setpoints, dt: float) -> ShapedSetpoint:
        target_dir = sp.effective_direction_deg()
        target_mag = abs(sp.magnitude)
        o = self.out
        if not self._init or o.mode != sp.mode:
            o.direction_deg, o.magnitude, o.mode = target_dir, 0.0, sp.mode
            self._init = True
        # direction: shortest arc, rate limited (only matters while something is being pushed)
        if self.direction_slew is None or o.magnitude <= 0.0 and target_mag <= 0.0:
            o.direction_deg = target_dir
        else:
            d = angle_diff(target_dir, o.direction_deg)
            step = self.direction_slew * dt
            o.direction_deg = wrap_deg(o.direction_deg + float(np.clip(d, -step, step)))
        # magnitude: slew up/down, but a stop (target 0) is immediate
        slew = (self.speed_slew if sp.mode == 'velocity' else self.duty_slew)
        if target_mag <= 0.0 or slew is None:
            o.magnitude = target_mag
        else:
            o.magnitude = float(np.clip(target_mag, o.magnitude - slew * dt, o.magnitude + slew * dt))
        o.vector = o.magnitude * unit_vector(o.direction_deg)
        return o
