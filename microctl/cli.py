"""Command-line interface: a line parser (pure, unit-tested) and a REPL that talks to ControlRuntime.

The REPL runs in the main thread while the control loop runs in its own thread, so a blocking
``input()`` never stalls the coils.  Every control command goes through runtime.submit(), i.e. the
same validation and safety supervisor as the keyboard and the gamepad.
"""
from __future__ import annotations

import shlex
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import config as C
from .commands import Command, MODES, describe_kinds

USAGE = {
    'help':        'help [command]                 show this list or details for one command',
    'status':      'status                         commanded and measured velocity / direction, outputs, safety state',
    'diagnostics': 'diagnostics                    loop timing, feedback, controller, gamepad, recent events',
    'control':     'control keyboard|xbox|cli      hand control to a source (keyboard = modal session until Esc)',
    'arm':         'arm                            enable coil outputs (required before anything moves)',
    'disarm':      'disarm                         disable coil outputs (setpoints kept)',
    'stop':        'stop                           safe stop: magnitude -> 0, outputs off, direction kept',
    'estop':       'estop                          emergency stop: stop + disarm (latched until the next stop)',
    'mode':        'mode pwm|velocity              open-loop duty (pwm) or closed-loop speed in px/s (velocity)',
    'velocity':    'velocity set|limit|adjust <v>  speed setpoint / limit / increment in px/s (velocity mode)',
    'duty':        'duty set|limit|adjust <d>      duty setpoint / limit / increment, PWM fraction (pwm mode)',
    'direction':   'direction set <deg> | left [deg] | right [deg]   direction setpoint (0 = +X, 90 = +Y up, CCW+)',
    'limit':       'limit up|down                  step the limit of the active mode',
    'latch':       'latch on|off                   gamepad: keep the magnitude when the stick is released',
    'config':      'config show [key] | set <key> <value>   view / change live-tunable settings',
    'log':         'log start <file.csv> | stop    record one row per control tick',
    'exit':        'exit | quit                    stop everything safely and leave',
}

TUNABLE = ['SPEED_STEP', 'SPEED_FINE_STEP', 'DUTY_STEP', 'DUTY_FINE_STEP', 'DIRECTION_STEP', 'DIRECTION_FINE_STEP',
           'LIMIT_STEP_SPEED', 'LIMIT_STEP_DUTY', 'DIRECTION_SLEW_DEG_S', 'SPEED_SLEW', 'DUTY_SLEW', 'VELOCITY_PWM_SLEW',
           'WALL_GUARD', 'VELOCITY_CONTROLLER', 'VELOCITY_ESTIMATOR', 'TAU_V', 'ESO_OMEGA', 'ESO_B0', 'ADRC_KV',
           'HGO_L', 'HGO_G1', 'HGO_G2', 'HGO_USE_MODEL', 'ADAPT_K1', 'ADAPT_GAMMA', 'ADAPT_THETA_MIN', 'ADAPT_USE_CALIB_FF', 'SMC_USE_CALIB_FF',
           'SMC_LAMBDA', 'SMC_K', 'SMC_EPS', 'SMC_E_MAX', 'RBF_NODES', 'RBF_WIDTH', 'RBF_GAMMA',
           'KP_V', 'KI_V', 'KD_V', 'M_MAX', 'MAX_INTEGRAL_V', 'VEL_FILTER_ALPHA_INIT',
           'PID2_KC', 'PID2_TI', 'PID2_TD', 'PID2_N', 'PID2_TT', 'PID2_IMAX', 'PID2_FF', 'K_PLANT', 'DEAD_TIME_S', 'ACTUATOR_LAW',
           'GAMEPAD_DEADZONE', 'GAMEPAD_TRIGGER_DEADZONE', 'GAMEPAD_EXPO', 'GAMEPAD_SMOOTHING',
           'GAMEPAD_STEER_RATE_DEG_S', 'GAMEPAD_LIMIT_RATE', 'GAMEPAD_HOLD_TO_MOVE', 'STATUS_HZ']
READ_ONLY = ['TELEOP_SPEED_MAX', 'TELEOP_DUTY_MAX', 'MAX_PWM', 'LOST_TIMEOUT', 'ABORT_LOST_S', 'WALL_MARGIN_PX',
             'INPUT_TIMEOUT_S', 'K_FALLBACK', 'ARDUINO_PORT', 'GAMEPAD_LAYOUT', 'LOOP_HZ']


class CLIError(ValueError):
    pass


@dataclass
class Parsed:
    action: str                       # 'command' or an interface action name
    args: List[str] = field(default_factory=list)
    command: Optional[Command] = None


def _num(tok: str, what: str) -> float:
    try:
        v = float(tok)
    except ValueError:
        raise CLIError(f"{what} must be a number, got '{tok}'")
    return v


def _need(args, n, usage):
    if len(args) < n:
        raise CLIError(f'missing argument. usage: {usage}')


def parse(line: str, source: str = 'cli', t: Optional[float] = None) -> Optional[Parsed]:
    """Parse one line.  Returns None for a blank line, Parsed otherwise, raises CLIError when invalid."""
    try:
        toks = shlex.split(line)
    except ValueError as e:
        raise CLIError(f'cannot parse line: {e}')
    if not toks:
        return None
    verb, args = toks[0].lower(), toks[1:]
    mk = lambda kind, value=None: Command.make(kind, value, source, t)
    cmd = lambda kind, value=None: Parsed('command', args, mk(kind, value))

    if verb in ('exit', 'quit', 'q'):
        return Parsed('exit')
    if verb in ('help', 'h', '?'):
        return Parsed('help', args)
    if verb in ('status', 's'):
        return Parsed('status')
    if verb in ('diagnostics', 'diag'):
        return Parsed('diagnostics')
    if verb == 'control':
        _need(args, 1, USAGE['control'])
        tgt = args[0].lower()
        if tgt == 'none':
            tgt = 'cli'
        if tgt not in ('keyboard', 'xbox', 'cli'):
            raise CLIError(f"unknown control source '{args[0]}'. usage: {USAGE['control']}")
        return Parsed('control', [tgt])
    if verb in ('arm', 'disarm', 'stop', 'estop'):
        if args:
            raise CLIError(f"'{verb}' takes no arguments")
        return cmd(verb)
    if verb == 'mode':
        _need(args, 1, USAGE['mode'])
        if args[0].lower() not in MODES:
            raise CLIError(f"mode must be one of {MODES}. usage: {USAGE['mode']}")
        return cmd('set_mode', args[0].lower())
    if verb in ('velocity', 'speed', 'duty'):
        base = 'speed' if verb in ('velocity', 'speed') else 'duty'
        _need(args, 1, USAGE['velocity' if base == 'speed' else 'duty'])
        sub = args[0].lower()
        if sub == 'show':
            return Parsed('status')
        _need(args, 2, USAGE['velocity' if base == 'speed' else 'duty'])
        v = _num(args[1], f'{base} value')
        if sub == 'set':
            return cmd(f'set_{base}', v)
        if sub == 'limit':
            return cmd(f'set_{base}_limit', v)
        if sub in ('adjust', 'add'):
            return cmd(f'adjust_{base}', v)
        raise CLIError(f"unknown sub-command '{sub}'. usage: {USAGE['velocity' if base == 'speed' else 'duty']}")
    if verb in ('direction', 'dir'):
        _need(args, 1, USAGE['direction'])
        sub = args[0].lower()
        if sub == 'show':
            return Parsed('status')
        if sub == 'set':
            _need(args, 2, USAGE['direction'])
            return cmd('set_direction', _num(args[1], 'direction'))
        if sub in ('left', 'right', 'adjust'):
            step = _num(args[1], 'angle') if len(args) > 1 else float(C.DIRECTION_STEP)
            if sub == 'right':
                step = -step
            return cmd('adjust_direction', step)
        raise CLIError(f"unknown sub-command '{sub}'. usage: {USAGE['direction']}")
    if verb == 'limit':
        _need(args, 1, USAGE['limit'])
        if args[0].lower() not in ('up', 'down'):
            raise CLIError(USAGE['limit'])
        return cmd('adjust_limit', 1.0 if args[0].lower() == 'up' else -1.0)
    if verb == 'latch':
        _need(args, 1, USAGE['latch'])
        if args[0].lower() not in ('on', 'off', 'true', 'false'):
            raise CLIError(USAGE['latch'])
        return cmd('latch', args[0].lower() in ('on', 'true'))
    if verb == 'config':
        _need(args, 1, USAGE['config'])
        sub = args[0].lower()
        if sub == 'show':
            return Parsed('config_show', args[1:])
        if sub == 'set':
            _need(args, 3, USAGE['config'])
            return Parsed('config_set', args[1:])
        raise CLIError(USAGE['config'])
    if verb == 'log':
        _need(args, 1, USAGE['log'])
        if args[0].lower() == 'start':
            _need(args, 2, USAGE['log'])
            return Parsed('log_start', [args[1]])
        if args[0].lower() == 'stop':
            return Parsed('log_stop')
        raise CLIError(USAGE['log'])
    raise CLIError(f"unknown command '{verb}'. Type 'help' for the list")


def parse_value(tok: str):
    low = tok.lower()
    if low in ('true', 'on', 'yes'):
        return True
    if low in ('false', 'off', 'no'):
        return False
    if low == 'none':
        return None
    try:
        return int(tok) if tok.lstrip('-').isdigit() else float(tok)
    except ValueError:
        return tok


def help_text(topic: Optional[str] = None) -> str:
    if topic:
        t = topic.lower()
        if t in USAGE:
            return USAGE[t]
        if t == 'commands':
            return 'low-level command kinds:\n' + describe_kinds()
        return f"no help for '{topic}'"
    lines = ['Commands (type help <command> for details):'] + ['  ' + u for u in USAGE.values()]
    lines.append("Conventions: direction in degrees, 0 = +X (image right), 90 = +Y (image up), counter-clockwise positive;"
                 " velocity in px/s (camera feedback), duty = coil PWM fraction; negative magnitude = reverse.")
    return '\n'.join(lines)


def format_status(s) -> str:
    """Multi-line status: commanded setpoints, shaped values, measured state, outputs."""
    out_state = 'ON' if s.enabled else 'OFF'
    lines = [f"mode      : {s.mode} ({'closed loop, px/s' if s.mode == 'velocity' else 'open loop, duty'})   "
             f"armed: {'yes' if s.armed else 'no'}   outputs: {out_state} ({s.reason})   source: {s.active_source}"]
    heading = f"   measured motion heading {s.heading_deg:.1f} deg" if s.heading_deg is not None else ''
    lines.append(f"direction : setpoint {s.direction_deg:.1f} deg   shaped {s.shaped_direction_deg:.1f} deg{heading}")
    meas = f"   measured along command {s.speed_along:+.1f} px/s" if s.speed_along is not None else '   (no measured velocity)'
    lines.append(f"magnitude : setpoint {s.magnitude:+.4g} {s.units} ({'reverse' if s.magnitude < 0 else 'forward'})   "
                 f"shaped {s.shaped_magnitude:.4g}   limit {s.limit:.4g}{meas}")
    d = s.duties
    lines.append(f"outputs   : pwm {s.pwm_magnitude:.4f} along ({s.pwm_direction[0]:+.2f},{s.pwm_direction[1]:+.2f})"
                 f"  coils x+ {d.get('xplus', 0):.4f} x- {d.get('xminus', 0):.4f} y+ {d.get('yplus', 0):.4f} y- {d.get('yminus', 0):.4f}"
                 f"   duty limit {s.duty_limit:.3f}  speed limit {s.speed_limit:.4g}")
    if not s.feedback_available:
        lines.append('robot     : no feedback device (open loop only; measured values unavailable)')
    elif s.robot_visible and s.pos_img is not None:
        v = s.vel or (0.0, 0.0)
        lines.append(f"robot     : visible at ({s.pos_img[0]:.0f}, {s.pos_img[1]:.0f}) px   estimated velocity ({v[0]:+.1f}, {v[1]:+.1f}) px/s   [{s.estimator}]")
    else:
        lines.append('robot     : NOT VISIBLE')
    if s.controller_status:
        lines.append(f"controller: {s.controller_status}")
    if s.latched:
        lines.append('gamepad   : LATCHED (magnitude kept when the stick is released)')
    return '\n'.join(lines)


class CLI:
    def __init__(self, runtime, out=None, keyboard_runner: Optional[Callable] = None,
                 gamepad_starter: Optional[Callable] = None, gamepad_stopper: Optional[Callable] = None,
                 extra_diagnostics: Optional[Callable[[], str]] = None, on_config_change: Optional[Callable] = None):
        self.rt = runtime
        self.out = out or sys.stdout
        self.keyboard_runner = keyboard_runner
        self.gamepad_starter = gamepad_starter
        self.gamepad_stopper = gamepad_stopper
        self.extra_diagnostics = extra_diagnostics
        self.on_config_change = on_config_change
        self.running = True

    # ---- one line -> response text ---------------------------------------------------------
    def execute(self, line: str) -> str:
        try:
            p = parse(line)
        except CLIError as e:
            return f'error: {e}'
        if p is None:
            return ''
        a = p.action
        if a == 'command':
            d = self.rt.submit(p.command)
            return ('ok: ' if d.enabled else '') + d.reason
        if a == 'exit':
            self.running = False
            return 'stopping outputs and exiting'
        if a == 'help':
            return help_text(p.args[0] if p.args else None)
        if a == 'status':
            return format_status(self.rt.status())
        if a == 'diagnostics':
            return self.diagnostics()
        if a == 'control':
            return self.control(p.args[0])
        if a == 'config_show':
            return self.config_show(p.args[0] if p.args else None)
        if a == 'config_set':
            return self.config_set(p.args[0], p.args[1])
        if a == 'log_start':
            try:
                self.rt.start_log(p.args[0])
            except OSError as e:
                return f'error: cannot open log file: {e}'
            return f'logging to {p.args[0]}'
        if a == 'log_stop':
            self.rt.stop_log()
            return 'logging stopped'
        return f'error: unhandled action {a}'

    def control(self, target: str) -> str:
        if target == 'keyboard':
            if self.keyboard_runner is None:
                return 'error: keyboard interface not available in this session'
            if self.gamepad_stopper:
                self.gamepad_stopper()
            n = self.keyboard_runner()
            return f'keyboard session ended ({n} commands sent); control is back with the CLI'
        if target == 'xbox':
            if self.gamepad_starter is None:
                return 'error: gamepad support not available in this session (start drive.py with --xbox or install pygame)'
            msg = self.gamepad_starter()
            return self.rt.set_source('xbox') + ('\n' + msg if msg else '')
        if self.gamepad_stopper:
            self.gamepad_stopper()
        return self.rt.set_source('cli')

    def config_show(self, key: Optional[str] = None) -> str:
        if key:
            k = key.upper()
            if not hasattr(C, k):
                return f"error: no setting named '{key}'"
            return f'{k} = {getattr(C, k)!r}' + ('' if k in TUNABLE else '   (read-only at run time)')
        lines = ['live-tunable (config set <key> <value>):']
        lines += [f'  {k:26s} = {getattr(C, k)!r}' for k in TUNABLE if hasattr(C, k)]
        lines.append('read-only:')
        lines += [f'  {k:26s} = {getattr(C, k)!r}' for k in READ_ONLY if hasattr(C, k)]
        return '\n'.join(lines)

    def config_set(self, key: str, value: str) -> str:
        k = key.upper()
        if k not in TUNABLE:
            return f"error: '{key}' is not live-tunable (see 'config show')"
        old = getattr(C, k)
        v = parse_value(value)
        if k == 'VELOCITY_CONTROLLER' and v not in ('pid', 'pid2', 'adrc', 'adaptive', 'smc'):
            return "error: VELOCITY_CONTROLLER must be pid | pid2 | adrc | adaptive | smc"
        if k == 'VELOCITY_ESTIMATOR' and v not in ('ema', 'hgo', 'eso'):
            return "error: VELOCITY_ESTIMATOR must be ema | hgo | eso"
        if isinstance(old, bool) and not isinstance(v, bool):
            return f"error: {k} expects true/false"
        if isinstance(old, (int, float)) and not isinstance(old, bool) and not isinstance(v, (int, float)):
            return f"error: {k} expects a number"
        setattr(C, k, v)
        try:
            self.rt.reconfigure()
            if self.on_config_change:
                self.on_config_change()
        except Exception as e:
            setattr(C, k, old)
            self.rt.reconfigure()
            return f'error: {e} (reverted)'
        return f'{k}: {old!r} -> {v!r}'

    def diagnostics(self) -> str:
        s = self.rt.status()
        lines = [f"loop      : {s.loop_count} ticks, last dt {s.dt * 1000:.1f} ms, driver {s.driver}, "
                 f"feedback {'available' if s.feedback_available else 'none'}, faults {s.faults}",
                 f"controller: {s.controller}   estimator: {s.estimator}   log: {self.rt.log_path or 'off'}",
                 f"safety    : armed={s.armed} enabled={s.enabled} reason='{s.reason}' source={s.active_source}"
                 f" estop_latched={self.rt.supervisor.s.estop_latched}"]
        seen = self.rt.supervisor.s.last_seen
        now = time.perf_counter()
        lines.append('inputs    : ' + ', '.join(f"{k} seen {now - v:.1f}s ago" for k, v in seen.items()) if seen else 'inputs    : none yet')
        if self.extra_diagnostics:
            lines.append(self.extra_diagnostics())
        if s.events:
            lines.append('events    :')
            lines += [f'  {t:.1f}s  {txt}' for t, txt in s.events]
        if self.rt.history:
            lines.append('commands  :')
            lines += [f'  {t:.1f}s  {txt}' for t, txt in self.rt.history[-8:]]
        return '\n'.join(lines)

    # ---- REPL -------------------------------------------------------------------------------
    def loop(self, prompt: str = 'microctl> '):
        self.out.write("Type 'help' for commands. Outputs stay off until you 'arm'.\n")
        while self.running:
            try:
                line = input(prompt)
            except (EOFError, KeyboardInterrupt):
                self.out.write('\n')
                line = 'exit'
            resp = self.execute(line)
            if resp:
                self.out.write(resp + '\n')
