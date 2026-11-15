"""The GUI as a command source.  Every button, slider and key press becomes a microctl Command with
source='gui' and goes through ControlRuntime.submit (validation + safety supervisor), exactly like the
pad, the keyboard and the CLI.  Nothing here talks to the coils."""
from __future__ import annotations

import time
from typing import Callable, Optional

from microctl.commands import Command
from microctl.runtime import ControlRuntime

SOURCE = 'gui'


class GuiSource:
    def __init__(self, rt: ControlRuntime, on_result: Optional[Callable[[str, bool, str], None]] = None):
        self.rt = rt
        self.on_result = on_result          # fn(text, ok, reason) for the event log
        self.rejections = 0

    def submit(self, kind: str, value=None):
        d = self.rt.submit(Command.make(kind, value, SOURCE))
        if not d.enabled:
            self.rejections += 1
        if self.on_result is not None:
            text = kind if value is None else f'{kind} {value}'
            self.on_result(text, d.enabled, d.reason)
        return d

    # ---- convenience ---------------------------------------------------------------------------
    def take_control(self) -> str:
        return self.rt.set_source(SOURCE)

    def heartbeat(self):
        self.rt.supervisor.heartbeat(SOURCE, time.perf_counter())

    def arm(self): return self.submit('arm')
    def disarm(self): return self.submit('disarm')
    def stop(self): return self.submit('stop')
    def estop(self): return self.submit('estop')
    def set_mode(self, mode: str): return self.submit('set_mode', mode)
    def set_direction(self, deg: float): return self.submit('set_direction', float(deg))
    def adjust_direction(self, deg: float): return self.submit('adjust_direction', float(deg))
    def set_duty(self, duty: float): return self.submit('set_duty', float(duty))
    def set_speed(self, speed: float): return self.submit('set_speed', float(speed))
    def set_duty_limit(self, v: float): return self.submit('set_duty_limit', float(v))
    def set_speed_limit(self, v: float): return self.submit('set_speed_limit', float(v))
    def set_coil_duty(self, name: str, duty: float): return self.submit('set_coil_duty', (name, float(duty)))

    def set_magnitude(self, value: float):
        """Magnitude in the units of the current mode."""
        return self.set_speed(value) if self.rt.status().mode == 'velocity' else self.set_duty(value)
