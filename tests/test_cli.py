import io
import os

import pytest

import config as C
from microctl.cli import CLI, CLIError, parse, parse_value
from tests.helpers import send, make_runtime, run_ticks


@pytest.mark.parametrize('line,kind,value', [
    ('velocity set 20', 'set_speed', 20.0), ('velocity set -5', 'set_speed', -5.0), ('speed limit 40', 'set_speed_limit', 40.0),
    ('velocity adjust 2', 'adjust_speed', 2.0), ('duty set 0.2', 'set_duty', 0.2), ('duty limit 0.5', 'set_duty_limit', 0.5),
    ('direction set 90', 'set_direction', 90.0), ('direction left', 'adjust_direction', C.DIRECTION_STEP),
    ('direction right', 'adjust_direction', -C.DIRECTION_STEP), ('direction left 5', 'adjust_direction', 5.0),
    ('direction right 30', 'adjust_direction', -30.0), ('dir set 10', 'set_direction', 10.0),
    ('stop', 'stop', None), ('estop', 'estop', None), ('arm', 'arm', None), ('disarm', 'disarm', None),
    ('mode velocity', 'set_mode', 'velocity'), ('MODE PWM', 'set_mode', 'pwm'), ('limit up', 'adjust_limit', 1.0),
    ('limit down', 'adjust_limit', -1.0), ('latch on', 'latch', True), ('latch off', 'latch', False),
])
def test_parse_control_commands(line, kind, value):
    p = parse(line)
    assert p.action == 'command' and p.command.kind == kind and p.command.value == value and p.command.source == 'cli'


@pytest.mark.parametrize('line,action,args', [
    ('help', 'help', []), ('help velocity', 'help', ['velocity']), ('status', 'status', []), ('s', 'status', []),
    ('diagnostics', 'diagnostics', []), ('control keyboard', 'control', ['keyboard']), ('control xbox', 'control', ['xbox']),
    ('control none', 'control', ['cli']), ('config show', 'config_show', []), ('config show ESO_OMEGA', 'config_show', ['ESO_OMEGA']),
    ('config set eso_omega 12', 'config_set', ['eso_omega', '12']), ('log start run.csv', 'log_start', ['run.csv']),
    ('log stop', 'log_stop', []), ('exit', 'exit', []), ('quit', 'exit', []), ('velocity show', 'status', []),
])
def test_parse_interface_actions(line, action, args):
    p = parse(line)
    assert p.action == action and p.args[:len(args)] == args


@pytest.mark.parametrize('line', ['fly', 'velocity', 'velocity set', 'velocity set fast', 'velocity warp 3', 'duty set x',
                                  'direction', 'direction set', 'direction up', 'mode warp', 'control brain', 'limit sideways',
                                  'latch maybe', 'config', 'config set only_key', 'log', 'log start', 'stop now', 'arm please',
                                  'velocity set "unterminated'])
def test_parse_rejects_invalid(line):
    with pytest.raises(CLIError):
        parse(line)


def test_blank_line_is_noop():
    assert parse('') is None and parse('   ') is None


def test_parse_value():
    assert parse_value('true') is True and parse_value('off') is False and parse_value('none') is None
    assert parse_value('12') == 12 and parse_value('1.5') == 1.5 and parse_value('adrc') == 'adrc'


def test_cli_execute_through_runtime(tmp_path):
    rt, sim = make_runtime()
    run_ticks(rt, 2)
    cli = CLI(rt, out=io.StringIO())
    assert cli.execute('velocity set 10').startswith('rejected')          # pwm mode
    assert cli.execute('arm').startswith('ok')
    send(rt, 'set_duty_limit', 0.3)                                      # config default is 0.10
    assert cli.execute('duty set 0.2').startswith('ok')
    assert cli.execute('duty set 2').startswith('rejected')               # above hard ceiling
    assert cli.execute('direction set 90').startswith('ok')
    run_ticks(rt, 5)
    st = cli.execute('status')
    assert 'setpoint 90.0 deg' in st and 'setpoint +0.2 duty' in st and 'outputs: ON' in st
    assert cli.execute('mode velocity').startswith('ok')
    assert cli.execute('velocity set 10').startswith('ok')
    assert cli.execute('duty set 0.1').startswith('rejected')             # wrong mode
    assert cli.execute('bogus').startswith('error')
    assert 'live-tunable' in cli.execute('config show')
    assert cli.execute('config set ARDUINO_PORT COM1').startswith('error')
    assert cli.execute('config set velocity_controller warp').startswith('error')
    orig_controller = C.VELOCITY_CONTROLLER
    assert 'VELOCITY_CONTROLLER' in cli.execute('config set velocity_controller adrc')
    assert rt.controller.name == 'adrc'
    cli.execute(f'config set velocity_controller {orig_controller}')      # restore: other tests rely on the default
    log = tmp_path / 'run.csv'
    assert 'logging to' in cli.execute(f'log start {log}')
    run_ticks(rt, 3)
    cli.execute('log stop')
    assert log.read_text().count('\n') == 4                                # header + 3 rows
    assert 'loop' in cli.execute('diagnostics')
    assert cli.execute('control keyboard').startswith('error')             # no keyboard runner wired
    assert 'exiting' in cli.execute('exit') and not cli.running


def test_cli_control_handover_applies_safe_stop():
    rt, sim = make_runtime()
    run_ticks(rt, 2)
    started = []
    cli = CLI(rt, out=io.StringIO(), gamepad_starter=lambda: started.append(1) or 'started', gamepad_stopper=lambda: None)
    cli.execute('arm'); cli.execute('duty set 0.2'); cli.execute('direction set 45')
    msg = cli.execute('control xbox')
    assert 'xbox' in msg and started
    s = rt.status()
    assert s.active_source == 'xbox' and s.magnitude == 0.0 and s.direction_deg == 45.0
    assert cli.execute('duty set 0.1').startswith('rejected')             # CLI no longer in control
    assert cli.execute('stop').startswith('ok')                           # but stop always works
    assert 'cli' in cli.execute('control none')
