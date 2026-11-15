"""Keyboard mapping: key name -> command(s).  Pure functions, no I/O (unit-tested).

Final mapping (conflicts with the old manual.py resolved: there W/A/S/D toggled individual coils and
1-4 selected a coil; here W/S change the magnitude along the current direction and A/D rotate it):

    W / S            magnitude + / - step along the direction (negative = reverse)
    A / D            rotate direction left (CCW) / right (CW) by DIRECTION_STEP
    Up / Down        fine magnitude step               Left / Right   fine direction step
    + / =  and  -    raise / lower the limit of the active mode
    Space            safe stop (magnitude -> 0, direction kept)
    X                emergency stop (stop + disarm, latched until the next 'stop')
    E                arm / disarm toggle
    M                cycle drive mode (pwm <-> velocity)
    0                direction -> 0 deg (+X);  1..8 -> compass presets (1 = 0, 2 = 45, ... 8 = 315 deg)
    L                toggle latch (gamepad hold-to-move) - informational for keyboard
    H or ?           help                               Esc    leave the keyboard interface safely
"""
from __future__ import annotations

from typing import List, Optional, Union

import config as C
from ..commands import Command

HELP = __doc__.split('resolved:')[1].strip() if 'resolved:' in __doc__ else __doc__

MAG_KEYS = {'w': +1.0, 's': -1.0}
FINE_MAG_KEYS = {'up': +1.0, 'down': -1.0}
DIR_KEYS = {'a': +1.0, 'd': -1.0}                  # positive = left = counter-clockwise
FINE_DIR_KEYS = {'left': +1.0, 'right': -1.0}
LIMIT_KEYS = {'+': +1.0, '=': +1.0, '-': -1.0, '_': -1.0}
COMPASS = {'1': 0.0, '2': 45.0, '3': 90.0, '4': 135.0, '5': 180.0, '6': 225.0, '7': 270.0, '8': 315.0, '0': 0.0}
EXIT, HELP_KEY, TOGGLE_ARM = 'exit', 'help', 'toggle_arm'


def key_to_commands(key: Optional[str], mode: str, armed: bool, source: str = 'keyboard',
                    t: Optional[float] = None) -> Union[List[Command], str, None]:
    """Translate one key name into commands.  Returns a list of Commands, or one of the strings
    'exit' / 'help' for interface actions, or None for keys that do nothing."""
    if key is None:
        return None
    k = key.lower() if len(key) == 1 else key
    mk = lambda kind, value=None: Command.make(kind, value, source, t)
    if k in MAG_KEYS or k in FINE_MAG_KEYS:
        sign = MAG_KEYS.get(k, FINE_MAG_KEYS.get(k))
        fine = k in FINE_MAG_KEYS
        if mode == 'velocity':
            return [mk('adjust_speed', sign * (C.SPEED_FINE_STEP if fine else C.SPEED_STEP))]
        return [mk('adjust_duty', sign * (C.DUTY_FINE_STEP if fine else C.DUTY_STEP))]
    if k in DIR_KEYS:
        return [mk('adjust_direction', DIR_KEYS[k] * C.DIRECTION_STEP)]
    if k in FINE_DIR_KEYS:
        return [mk('adjust_direction', FINE_DIR_KEYS[k] * C.DIRECTION_FINE_STEP)]
    if k in LIMIT_KEYS:
        return [mk('adjust_limit', LIMIT_KEYS[k])]
    if k in COMPASS:
        return [mk('set_direction', COMPASS[k])]
    if k == 'space':
        return [mk('stop')]
    if k == 'x':
        return [mk('estop')]
    if k == 'e':
        return [mk('disarm' if armed else 'arm')]
    if k == 'm':
        return [mk('cycle_mode')]
    if k == 'l':
        return [mk('latch', not getattr(C, '_latch_state', False))]
    if k in ('h', '?'):
        return HELP_KEY
    if k in ('esc', 'escape'):
        return EXIT
    return None
