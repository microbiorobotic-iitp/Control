"""Safety supervisor: arming, source arbitration, stale-input watchdogs, feedback-loss and wall guard.

The supervisor never commands the coils itself.  ControlRuntime asks it two questions each tick:

* ``authorise(cmd)``  - may this command (from this source) change the setpoints?
* ``evaluate(...)``   - given the current time, feedback and shaped setpoints, may the outputs be on?

Any 'no' from ``evaluate`` makes the runtime write zero to every coil on that same tick.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

import config as C


CFG = object()     # sentinel: "take the current config value" (None stays a legal explicit value)


def _c(value, name):
    """Resolve a constructor argument: CFG -> current config value (so config can be tuned at run time)."""
    return getattr(C, name) if value is CFG else value
from .commands import ALWAYS_ALLOWED, Command


@dataclass
class Decision:
    enabled: bool
    reason: str = ''


@dataclass
class SafetyState:
    armed: bool = False
    active_source: str = 'cli'
    estop_latched: bool = False
    last_seen: Dict[str, float] = field(default_factory=dict)
    last_reason: str = 'disarmed'
    lost_since: Optional[float] = None
    faults: int = 0


class SafetySupervisor:
    def __init__(self, input_timeouts: Optional[dict] = None, lost_timeout=CFG,
                 abort_lost=CFG, wall_guard=CFG, wall_margin=CFG,
                 frame_size=CFG):
        lost_timeout = _c(lost_timeout, 'LOST_TIMEOUT')
        abort_lost = _c(abort_lost, 'ABORT_LOST_S')
        wall_guard = _c(wall_guard, 'WALL_GUARD')
        wall_margin = _c(wall_margin, 'WALL_MARGIN_PX')
        frame_size = _c(frame_size, 'FRAME_SIZE')
        self.timeouts = dict(C.INPUT_TIMEOUT_S if input_timeouts is None else input_timeouts)
        self.lost_timeout = lost_timeout
        self.abort_lost = abort_lost
        self.wall_guard = wall_guard
        self.wall_margin = wall_margin
        self.frame_size = frame_size
        self.s = SafetyState()
        self.events = []          # (t, text) ring for diagnostics
        self.listeners = []       # fn(t_perf, text) for every event (recording)

    # ---- bookkeeping --------------------------------------------------------------------------
    def _log(self, t, text):
        self.events.append((t, text))
        del self.events[:-50]
        for fn in list(self.listeners):          # recorder hook; must not raise
            try:
                fn(t, text)
            except Exception:
                pass

    def heartbeat(self, source: str, t: Optional[float] = None):
        self.s.last_seen[source] = time.perf_counter() if t is None else t

    def set_active_source(self, source: str, t: Optional[float] = None) -> bool:
        """Hand control to ``source``.  Returns True if the switch should be followed by a safe stop."""
        t = time.perf_counter() if t is None else t
        if source == self.s.active_source:
            return False
        self._log(t, f'control source {self.s.active_source} -> {source}')
        self.s.active_source = source
        self.heartbeat(source, t)
        return True

    # ---- command arbitration ------------------------------------------------------------------
    def authorise(self, cmd: Command) -> Decision:
        self.heartbeat(cmd.source, cmd.t)
        if cmd.kind in ALWAYS_ALLOWED or cmd.source == 'system':
            return Decision(True)
        if cmd.source != self.s.active_source:
            return Decision(False, f"source '{cmd.source}' is not in control (active: '{self.s.active_source}'); "
                                   f"use 'control {cmd.source}' first")
        if cmd.kind == 'arm':
            if self.s.estop_latched:
                return Decision(False, 'emergency stop is latched; send stop (clears it) before arming')
            return Decision(True)
        return Decision(True)

    def note_applied(self, cmd: Command):
        """Update latched state after a command has been applied to the setpoints."""
        t = cmd.t
        if cmd.kind == 'estop':
            self.s.estop_latched = True
            self.s.armed = False
            self._log(t, f'EMERGENCY STOP from {cmd.source}')
        elif cmd.kind == 'stop':
            self.s.estop_latched = False
            self._log(t, f'safe stop from {cmd.source}')
        elif cmd.kind == 'arm':
            self.s.armed = True
            self._log(t, f'armed by {cmd.source}')
        elif cmd.kind == 'disarm':
            self.s.armed = False
            self._log(t, f'disarmed by {cmd.source}')

    # ---- per-tick evaluation ------------------------------------------------------------------
    def evaluate(self, now: float, mode: str, direction_deg: float, magnitude: float,
                 feedback_available: bool, robot_visible: bool, pos_img) -> Decision:
        s = self.s
        if not s.armed:
            return self._decide(False, 'disarmed')
        # stale active source
        to = self.timeouts.get(s.active_source)
        if to is not None:
            seen = s.last_seen.get(s.active_source)
            if seen is None or now - seen > to:
                self.s.armed = False
                return self._decide(False, f"input '{s.active_source}' stale for > {to:g}s: disarmed")
        # closed-loop velocity mode needs the robot
        if mode == 'velocity':
            if not feedback_available:
                return self._decide(False, 'velocity mode needs camera feedback (none configured)')
            if not robot_visible:
                if s.lost_since is None:
                    s.lost_since = now
                lost = now - s.lost_since
                if lost > self.abort_lost:
                    self.s.armed = False
                    return self._decide(False, f'robot lost for > {self.abort_lost:g}s: disarmed')
                if lost > self.lost_timeout:
                    return self._decide(False, f'robot lost ({lost:.1f}s): outputs cut')
            else:
                s.lost_since = None
        # wall guard (any mode, whenever a position is known)
        if self.wall_guard and robot_visible and pos_img is not None and magnitude > 0:
            if self.toward_wall(pos_img, direction_deg):
                return self._decide(False, 'wall guard: robot at the edge it is being pushed toward')
        return self._decide(True, 'running')

    def _decide(self, ok, reason):
        if reason != self.s.last_reason:
            self._log(time.perf_counter(), reason)
            self.s.last_reason = reason
        if not ok and reason != 'disarmed':
            self.s.faults += 1          # 'disarmed' is the normal idle state, not a fault
        return Decision(ok, reason)

    def toward_wall(self, pos_img, direction_deg: float) -> bool:
        """True if pos (image px) is within wall_margin of an edge that the control-frame direction points toward."""
        W, H = self.frame_size
        r = math.radians(direction_deg)
        dx, dy = math.cos(r), -math.sin(r)        # control frame (y up) -> image frame (y down)
        m = self.wall_margin
        x, y = float(pos_img[0]), float(pos_img[1])
        return bool((dx > 0.1 and x > W - m) or (dx < -0.1 and x < m) or
                    (dy > 0.1 and y > H - m) or (dy < -0.1 and y < m))
