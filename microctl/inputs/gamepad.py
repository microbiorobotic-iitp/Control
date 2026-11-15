"""Xbox-compatible gamepad input (pygame backend, mock backend for tests).

Mapping (default, all indices configurable through GamepadLayout):

    Left stick  Y   magnitude: forward (push up) / reverse (pull down) x active-mode limit (hold-to-move)
    Left stick  X   steer: rotates the direction at GAMEPAD_STEER_RATE_DEG_S x deflection
    Right stick     point: when deflected > 50 % the direction is set to the stick angle (absolute)
    LT / RT         lower / raise the limit of the active mode continuously
    LB / RB         rotate the direction by -45 / +45 deg
    D-pad           up/down: fine magnitude step, left/right: fine direction step
    A               toggle latch (keep magnitude when the stick is released; off = hold-to-move)
    B               SAFE STOP (dedicated)
    X               cycle drive mode (pwm <-> velocity)
    Y               direction -> 0 deg
    Start           arm / disarm toggle
    Back            emergency stop (stop + disarm, latched until the next stop)

Processing: radial dead zone -> expo curve -> exponential smoothing -> commands.  The source sends a
heartbeat on every poll; if the pad disconnects, or the poll thread stops, the runtime's stale-input
watchdog (INPUT_TIMEOUT_S['xbox']) disarms the outputs.  On a detected disconnect the source itself
also submits stop + disarm immediately.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config as C
from ..commands import Command


# ------------------------------------------------------------------------------------- layouts
@dataclass
class GamepadLayout:
    name: str = 'xbox_linux'
    lx: int = 0
    ly: int = 1
    rx: int = 3
    ry: int = 4
    lt: int = 2
    rt: int = 5
    a: int = 0
    b: int = 1
    x: int = 2
    y: int = 3
    lb: int = 4
    rb: int = 5
    back: int = 6
    start: int = 7
    hat: int = 0
    trigger_rest: float = -1.0    # raw trigger value when released (pygame/SDL: -1 .. +1)
    invert_y: bool = True         # pygame: up = -1


LAYOUTS = {
    'xbox_linux': GamepadLayout('xbox_linux', lx=0, ly=1, rx=3, ry=4, lt=2, rt=5),
    'xbox_windows': GamepadLayout('xbox_windows', lx=0, ly=1, rx=2, ry=3, lt=4, rt=5),
}


def pick_layout(name: Optional[str] = None) -> GamepadLayout:
    name = C.GAMEPAD_LAYOUT if name is None else name
    if name == 'auto':
        name = 'xbox_windows' if sys.platform.startswith('win') else 'xbox_linux'
    if name not in LAYOUTS:
        raise ValueError(f"unknown gamepad layout '{name}', choose from {list(LAYOUTS)} or 'auto'")
    return LAYOUTS[name]


# ----------------------------------------------------------------------------------- raw state
@dataclass
class RawState:
    axes: List[float] = field(default_factory=list)
    buttons: List[bool] = field(default_factory=list)
    hat: tuple = (0, 0)
    connected: bool = False
    name: str = ''


class GamepadBackend:
    def start(self):
        pass

    def stop(self):
        pass

    def poll(self) -> RawState:
        raise NotImplementedError


class MockBackend(GamepadBackend):
    """Scriptable backend for tests."""

    def __init__(self, n_axes=6, n_buttons=11):
        self.state = RawState([0.0] * n_axes, [False] * n_buttons, (0, 0), True, 'mock')
        self.state.axes[2] = self.state.axes[5] = -1.0          # triggers at rest

    def poll(self) -> RawState:
        return RawState(list(self.state.axes), list(self.state.buttons), self.state.hat, self.state.connected, self.state.name)


class PygameBackend(GamepadBackend):
    """pygame.joystick backend (works on Windows and Linux; no window needed)."""

    def __init__(self, index: int = 0):
        self.index = index
        self.pg = None
        self.joy = None

    def start(self):
        import os
        os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
        import pygame                                # imported lazily: not needed for tests / keyboard
        self.pg = pygame
        pygame.init()
        pygame.joystick.init()
        self._open()

    def _open(self):
        self.joy = None
        if self.pg.joystick.get_count() > self.index:
            self.joy = self.pg.joystick.Joystick(self.index)
            self.joy.init()

    def stop(self):
        if self.pg:
            self.pg.joystick.quit()
            self.pg.quit()

    def poll(self) -> RawState:
        pg = self.pg
        for ev in pg.event.get():
            if ev.type == getattr(pg, 'JOYDEVICEADDED', -1) or ev.type == getattr(pg, 'JOYDEVICEREMOVED', -2):
                self._open()
        if self.joy is None or pg.joystick.get_count() <= self.index:
            self.joy = None
            return RawState(connected=False)
        try:
            j = self.joy
            axes = [j.get_axis(i) for i in range(j.get_numaxes())]
            buttons = [bool(j.get_button(i)) for i in range(j.get_numbuttons())]
            hat = j.get_hat(0) if j.get_numhats() > 0 else (0, 0)
            return RawState(axes, buttons, hat, True, j.get_name())
        except Exception:
            self.joy = None
            return RawState(connected=False)


# ----------------------------------------------------------------------------- axis processing
def apply_deadzone_radial(x: float, y: float, dz: float):
    """Radial dead zone with rescaling so the output grows continuously from 0 at the edge of the zone."""
    m = math.hypot(x, y)
    if m <= dz:
        return 0.0, 0.0
    scale = min(1.0, (m - dz) / (1.0 - dz)) / m
    return x * scale, y * scale


def apply_deadzone(v: float, dz: float) -> float:
    if abs(v) <= dz:
        return 0.0
    return math.copysign(min(1.0, (abs(v) - dz) / (1.0 - dz)), v)


def expo(v: float, k: float) -> float:
    """Sensitivity curve: k = 0 linear, k = 1 cubic (finer control near the centre)."""
    return (1.0 - k) * v + k * v ** 3


def normalise_trigger(raw: float, rest: float) -> float:
    """raw in [rest, -rest] -> [0, 1]"""
    if rest == -1.0:
        return max(0.0, min(1.0, (raw + 1.0) / 2.0))
    return max(0.0, min(1.0, raw))


@dataclass
class ProcessedState:
    lx: float = 0.0
    ly: float = 0.0       # +1 = forward (up on the stick)
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: Dict[str, bool] = field(default_factory=dict)
    hat: tuple = (0, 0)
    connected: bool = False
    name: str = ''


class AxisProcessor:
    def __init__(self, layout: GamepadLayout, deadzone=None, trigger_deadzone=None, expo_k=None, smoothing=None):
        self.layout = layout
        self.dz = C.GAMEPAD_DEADZONE if deadzone is None else deadzone
        self.tdz = C.GAMEPAD_TRIGGER_DEADZONE if trigger_deadzone is None else trigger_deadzone
        self.k = C.GAMEPAD_EXPO if expo_k is None else expo_k
        self.alpha = C.GAMEPAD_SMOOTHING if smoothing is None else smoothing
        self.prev = ProcessedState()

    def _axis(self, raw: RawState, i: int) -> float:
        return raw.axes[i] if 0 <= i < len(raw.axes) else 0.0

    def _button(self, raw: RawState, i: int) -> bool:
        return raw.buttons[i] if 0 <= i < len(raw.buttons) else False

    def process(self, raw: RawState) -> ProcessedState:
        L = self.layout
        if not raw.connected:
            self.prev = ProcessedState(connected=False)
            return self.prev
        sy = -1.0 if L.invert_y else 1.0
        lx, ly = apply_deadzone_radial(self._axis(raw, L.lx), sy * self._axis(raw, L.ly), self.dz)
        rx, ry = apply_deadzone_radial(self._axis(raw, L.rx), sy * self._axis(raw, L.ry), self.dz)
        lt = apply_deadzone(normalise_trigger(self._axis(raw, L.lt), L.trigger_rest), self.tdz)
        rt = apply_deadzone(normalise_trigger(self._axis(raw, L.rt), L.trigger_rest), self.tdz)
        vals = [expo(v, self.k) for v in (lx, ly, rx, ry)] + [lt, rt]
        a = self.alpha
        p = self.prev
        sm = [a * v + (1 - a) * old for v, old in zip(vals, (p.lx, p.ly, p.rx, p.ry, p.lt, p.rt))] if p.connected else vals
        sm = [0.0 if abs(v) < 1e-3 else v for v in sm]
        buttons = {n: self._button(raw, getattr(L, n)) for n in ('a', 'b', 'x', 'y', 'lb', 'rb', 'back', 'start')}
        self.prev = ProcessedState(*sm, buttons=buttons, hat=raw.hat, connected=True, name=raw.name)
        return self.prev


# ------------------------------------------------------------------------------------- mapping
class GamepadMapper:
    """ProcessedState (+ previous) -> list of Commands.  Pure, unit-tested."""

    def __init__(self, steer_rate=None, limit_rate=None, point_threshold=0.5, source='xbox'):
        self.steer_rate = C.GAMEPAD_STEER_RATE_DEG_S if steer_rate is None else steer_rate
        self.limit_rate = C.GAMEPAD_LIMIT_RATE if limit_rate is None else limit_rate
        self.point_threshold = point_threshold
        self.source = source
        self.prev_buttons: Dict[str, bool] = {}
        self.prev_hat = (0, 0)
        self.latched = not C.GAMEPAD_HOLD_TO_MOVE
        self.last_fraction: Optional[float] = None

    def rising(self, name: str, buttons: Dict[str, bool]) -> bool:
        return bool(buttons.get(name)) and not self.prev_buttons.get(name, False)

    def map(self, st: ProcessedState, dt: float, mode: str, armed: bool, t: Optional[float] = None) -> List[Command]:
        mk = lambda kind, value=None: Command.make(kind, value, self.source, t)
        cmds: List[Command] = [mk('heartbeat')]
        if not st.connected:
            self.prev_buttons = {}
            return cmds
        b = st.buttons
        # dedicated safety buttons first
        if self.rising('b', b):
            cmds.append(mk('stop'))
        if self.rising('back', b):
            cmds.append(mk('estop'))
        if self.rising('start', b):
            cmds.append(mk('disarm' if armed else 'arm'))
        if self.rising('x', b):
            cmds.append(mk('cycle_mode'))
        if self.rising('y', b):
            cmds.append(mk('set_direction', 0.0))
        if self.rising('a', b):
            self.latched = not self.latched
            cmds.append(mk('latch', self.latched))
        if self.rising('lb', b):
            cmds.append(mk('adjust_direction', 45.0))
        if self.rising('rb', b):
            cmds.append(mk('adjust_direction', -45.0))
        # d-pad edges
        hx, hy = st.hat
        if hy != self.prev_hat[1] and hy != 0:
            step = (C.SPEED_FINE_STEP if mode == 'velocity' else C.DUTY_FINE_STEP) * hy
            cmds.append(mk('adjust_speed' if mode == 'velocity' else 'adjust_duty', step))
        if hx != self.prev_hat[0] and hx != 0:
            cmds.append(mk('adjust_direction', -hx * C.DIRECTION_FINE_STEP))
        # continuous: steer, point, limit
        if st.lx != 0.0:
            cmds.append(mk('adjust_direction', -st.lx * self.steer_rate * dt))
        if math.hypot(st.rx, st.ry) > self.point_threshold:
            cmds.append(mk('set_direction', math.degrees(math.atan2(st.ry, st.rx)) % 360.0))
        trig = st.rt - st.lt
        if trig != 0.0:
            cap = C.TELEOP_SPEED_MAX if mode == 'velocity' else C.TELEOP_DUTY_MAX
            cmds.append(mk('adjust_speed_limit' if mode == 'velocity' else 'adjust_duty_limit',
                           trig * self.limit_rate * cap * dt))
        # magnitude from the left stick Y (hold-to-move unless latched)
        frac = max(-1.0, min(1.0, st.ly))
        if frac != 0.0:
            cmds.append(mk('set_fraction', frac))
            self.last_fraction = frac
        elif self.last_fraction is not None and not self.latched:
            cmds.append(mk('set_fraction', 0.0))
            self.last_fraction = None
        elif self.last_fraction is not None and self.latched:
            self.last_fraction = None            # keep the current magnitude, stop re-sending
        self.prev_buttons = dict(b)
        self.prev_hat = st.hat
        return cmds


# -------------------------------------------------------------------------------------- source
class GamepadSource:
    """Polls a backend in its own thread and submits commands to the runtime."""

    def __init__(self, runtime, backend: Optional[GamepadBackend] = None, layout: Optional[GamepadLayout] = None,
                 poll_hz: float = None, on_message=None):
        self.runtime = runtime
        self.backend = backend if backend is not None else PygameBackend()
        self.layout = layout if layout is not None else pick_layout()
        self.proc = AxisProcessor(self.layout)
        self.mapper = GamepadMapper()
        self.poll_hz = C.GAMEPAD_POLL_HZ if poll_hz is None else poll_hz
        self.on_message = on_message or (lambda s: None)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.connected = False
        self.name = ''
        self.polls = 0
        self.last_state: Optional[ProcessedState] = None
        self.last_raw: Optional[RawState] = None
        self.disconnects = 0

    def start(self):
        self.backend.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name='gamepad', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.backend.stop()

    def poll_once(self, dt: float, now: Optional[float] = None) -> List[Command]:
        """One poll step (also used directly by tests)."""
        raw = self.backend.poll()
        self.last_raw = raw
        st = self.proc.process(raw)
        self.last_state = st
        self.polls += 1
        if st.connected != self.connected:
            self.connected = st.connected
            self.name = st.name
            if st.connected:
                self.on_message(f'gamepad connected: {st.name}')
            else:
                self.disconnects += 1
                self.on_message('gamepad DISCONNECTED: stopping and disarming')
                for kind in ('stop', 'disarm'):
                    self.runtime.submit(Command.make(kind, source=self.mapper.source, t=now))
                self.mapper.last_fraction = None
        status = self.runtime.status()
        cmds = self.mapper.map(st, dt, status.mode, status.armed, now)
        for c in cmds:
            d = self.runtime.submit(c)
            if not d.enabled and c.kind != 'heartbeat':
                self.on_message(d.reason)
        return cmds

    def _loop(self):
        period = 1.0 / self.poll_hz
        t_prev = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            dt = max(1e-3, now - t_prev)
            t_prev = now
            try:
                self.poll_once(dt, now)
            except Exception as e:                   # never let the input thread die silently
                self.on_message(f'gamepad error: {e!r}')
            time.sleep(max(0.0, period - (time.perf_counter() - now)))

    def diagnostics(self) -> str:
        raw = self.last_raw
        if raw is None:
            return 'gamepad: not polled yet'
        if not raw.connected:
            return f'gamepad: NOT CONNECTED (layout {self.layout.name}, disconnects={self.disconnects})'
        st = self.last_state
        return (f"gamepad: {raw.name} layout={self.layout.name} polls={self.polls}\n"
                f"  raw axes   : {[round(a, 2) for a in raw.axes]}\n"
                f"  raw buttons: {[int(b) for b in raw.buttons]}  hat={raw.hat}\n"
                f"  processed  : lx={st.lx:+.2f} ly={st.ly:+.2f} rx={st.rx:+.2f} ry={st.ry:+.2f} lt={st.lt:.2f} rt={st.rt:.2f}"
                f" latched={self.mapper.latched}")
