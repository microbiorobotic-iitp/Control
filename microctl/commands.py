"""Command objects shared by every input source, and their validation.

A Command is a small immutable record: ``kind`` (string), optional ``value``, the ``source`` that
produced it ('cli', 'keyboard', 'xbox', 'system') and a timestamp.  ``validate()`` checks the value
type/range against the run-time limits and returns a normalised copy, or raises CommandError.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

MODES = ('pwm', 'velocity')                       # modes reachable with cycle_mode
ALL_MODES = ('pwm', 'velocity', 'coils')          # 'coils': per-coil manual duties (GUI coil panel), set_mode only
SOURCES = ('cli', 'keyboard', 'xbox', 'gui', 'system')
COILS = ('xplus', 'xminus', 'yplus', 'yminus')

# kind -> (value type, human description)
KINDS = {
    'set_speed':        (float, 'speed setpoint, px/s (negative = reverse)'),
    'adjust_speed':     (float, 'add to the speed setpoint, px/s'),
    'set_duty':         (float, 'duty setpoint, PWM fraction (negative = reverse)'),
    'adjust_duty':      (float, 'add to the duty setpoint'),
    'set_fraction':     (float, 'magnitude as a fraction [-1, 1] of the active-mode limit (gamepad stick)'),
    'set_direction':    (float, 'direction setpoint, degrees (control frame, CCW from +X)'),
    'adjust_direction': (float, 'rotate the direction setpoint, degrees (positive = left/CCW)'),
    'set_speed_limit':  (float, 'speed limit, px/s'),
    'adjust_speed_limit': (float, 'add to the speed limit, px/s'),
    'set_duty_limit':   (float, 'duty limit, PWM fraction'),
    'adjust_duty_limit': (float, 'add to the duty limit'),
    'adjust_limit':     (float, 'add to the limit of the active mode (sign only; step from config)'),
    'set_mode':         (str,   "drive mode: 'pwm', 'velocity' or 'coils'"),
    'set_coil_duty':    (tuple, "per-coil duty in 'coils' mode: (coil name, duty in [0, duty_max])"),
    'cycle_mode':       (type(None), 'switch to the next drive mode'),
    'stop':             (type(None), 'safe stop: magnitude -> 0, outputs off, direction kept'),
    'estop':            (type(None), 'emergency stop: safe stop + disarm'),
    'arm':              (type(None), 'enable coil outputs'),
    'disarm':           (type(None), 'disable coil outputs'),
    'latch':            (bool,  'gamepad: keep magnitude when the stick is released'),
    'heartbeat':        (type(None), 'source is alive, no change'),
}

ALWAYS_ALLOWED = ('stop', 'estop', 'disarm', 'heartbeat')   # accepted from any source, active or not


class CommandError(ValueError):
    """Raised when a command is malformed or its value is out of range."""


@dataclass(frozen=True)
class Command:
    kind: str
    value: Any = None
    source: str = 'system'
    t: float = 0.0

    @staticmethod
    def make(kind: str, value: Any = None, source: str = 'system', t: Optional[float] = None) -> 'Command':
        return Command(kind, value, source, time.perf_counter() if t is None else t)

    def __str__(self):
        return f"{self.kind}" + (f"({self.value})" if self.value is not None else '') + f"@{self.source}"


@dataclass(frozen=True)
class Limits:
    """Run-time limits that validation checks against (hard ceilings come from config)."""
    speed_max: float
    duty_max: float


def _finite(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise CommandError(f'expected a number, got {v!r}')
    if not math.isfinite(f):
        raise CommandError(f'value must be finite, got {v!r}')
    return f


def validate(cmd: Command, limits: Limits) -> Command:
    """Return a normalised copy of ``cmd`` or raise CommandError."""
    if cmd.kind not in KINDS:
        raise CommandError(f"unknown command '{cmd.kind}'")
    if cmd.source not in SOURCES:
        raise CommandError(f"unknown source '{cmd.source}'")
    vtype, _ = KINDS[cmd.kind]
    v = cmd.value
    if vtype is type(None):
        if v is not None:
            raise CommandError(f"'{cmd.kind}' takes no value")
        return cmd
    if vtype is bool:
        if not isinstance(v, bool):
            raise CommandError(f"'{cmd.kind}' expects true/false")
        return cmd
    if vtype is str:
        if cmd.kind == 'set_mode':
            if v not in ALL_MODES:
                raise CommandError(f"mode must be one of {ALL_MODES}, got {v!r}")
        return cmd
    if vtype is tuple:
        if not (isinstance(v, (tuple, list)) and len(v) == 2):
            raise CommandError(f"'{cmd.kind}' expects (coil name, duty)")
        name, duty = v
        if name not in COILS:
            raise CommandError(f'coil must be one of {COILS}, got {name!r}')
        d = _finite(duty)
        if not (0.0 <= d <= limits.duty_max):
            raise CommandError(f'coil duty {d:g} must be in [0, {limits.duty_max:g}]')
        return replace(cmd, value=(name, d))
    f = _finite(v)
    k = cmd.kind
    if k in ('set_speed',) and abs(f) > limits.speed_max:
        raise CommandError(f'|speed| {f:g} px/s exceeds the hard ceiling {limits.speed_max:g} px/s')
    if k in ('set_duty',) and abs(f) > limits.duty_max:
        raise CommandError(f'|duty| {f:g} exceeds the hard ceiling {limits.duty_max:g}')
    if k == 'set_fraction' and abs(f) > 1.0 + 1e-9:
        raise CommandError('fraction must be within [-1, 1]')
    if k == 'set_speed_limit' and not (0.0 < f <= limits.speed_max):
        raise CommandError(f'speed limit must be in (0, {limits.speed_max:g}] px/s')
    if k == 'set_duty_limit' and not (0.0 < f <= limits.duty_max):
        raise CommandError(f'duty limit must be in (0, {limits.duty_max:g}]')
    if k == 'set_direction':
        f = f % 360.0
    return replace(cmd, value=f)


def describe_kinds() -> str:
    return '\n'.join(f'  {k:20s} {d}' for k, (_, d) in KINDS.items())
