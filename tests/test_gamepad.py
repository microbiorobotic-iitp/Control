import math

import pytest

import config as C
from microctl.commands import Command
from microctl.inputs.gamepad import (AxisProcessor, GamepadLayout, GamepadMapper, GamepadSource, MockBackend,
                                     ProcessedState, apply_deadzone, apply_deadzone_radial, expo, normalise_trigger,
                                     pick_layout)
from tests.helpers import make_runtime, run_ticks, send


def test_deadzone_and_curves():
    assert apply_deadzone_radial(0.1, 0.05, 0.15) == (0.0, 0.0)
    x, y = apply_deadzone_radial(1.0, 0.0, 0.15)
    assert x == pytest.approx(1.0) and y == 0.0
    x, y = apply_deadzone_radial(0.575, 0.0, 0.15)         # half way between the zone edge and full
    assert x == pytest.approx(0.5)
    assert apply_deadzone(-0.5, 0.0) == -0.5 and apply_deadzone(0.02, 0.05) == 0.0
    assert expo(0.5, 0.0) == 0.5 and expo(0.5, 1.0) == 0.125 and expo(1.0, 0.7) == pytest.approx(1.0)
    assert normalise_trigger(-1.0, -1.0) == 0.0 and normalise_trigger(1.0, -1.0) == 1.0
    assert normalise_trigger(0.5, 0.0) == 0.5


def test_axis_processor_normalises_and_smooths():
    layout = GamepadLayout()
    p = AxisProcessor(layout, deadzone=0.1, expo_k=0.0, smoothing=1.0)
    raw = MockBackend().poll()
    raw.axes[layout.ly] = -1.0                              # stick pushed up
    st = p.process(raw)
    assert st.ly == pytest.approx(1.0) and st.connected
    p2 = AxisProcessor(layout, deadzone=0.1, expo_k=0.0, smoothing=0.5)
    p2.process(MockBackend().poll())                        # settle at zero
    st = p2.process(raw)
    assert st.ly == pytest.approx(0.5)                      # EMA half way
    st = p2.process(raw)
    assert st.ly == pytest.approx(0.75)
    raw.connected = False
    assert not p2.process(raw).connected


def test_layout_presets():
    assert pick_layout('xbox_linux').lt == 2 and pick_layout('xbox_windows').lt == 4
    assert pick_layout('auto').name in ('xbox_linux', 'xbox_windows')
    with pytest.raises(ValueError):
        pick_layout('playstation')


def kinds(cmds):
    return [c.kind for c in cmds if c.kind != 'heartbeat']


def test_mapper_stick_sets_fraction_and_release_stops_in_hold_to_move():
    m = GamepadMapper(steer_rate=90.0, limit_rate=0.5)
    m.latched = False
    st = ProcessedState(ly=0.6, connected=True, buttons={})
    cmds = m.map(st, 0.02, 'pwm', True)
    assert [(c.kind, c.value) for c in cmds if c.kind == 'set_fraction'] == [('set_fraction', 0.6)]
    cmds = m.map(ProcessedState(connected=True, buttons={}), 0.02, 'pwm', True)
    assert [(c.kind, c.value) for c in cmds if c.kind == 'set_fraction'] == [('set_fraction', 0.0)]
    cmds = m.map(ProcessedState(connected=True, buttons={}), 0.02, 'pwm', True)
    assert kinds(cmds) == []                                # nothing re-sent while idle


def test_mapper_latch_keeps_magnitude_on_release():
    m = GamepadMapper()
    m.latched = True
    m.map(ProcessedState(ly=0.8, connected=True, buttons={}), 0.02, 'velocity', True)
    cmds = m.map(ProcessedState(connected=True, buttons={}), 0.02, 'velocity', True)
    assert 'set_fraction' not in kinds(cmds)


def test_mapper_buttons_edges_and_steering():
    m = GamepadMapper(steer_rate=90.0)
    b = dict(a=False, b=True, x=False, y=False, lb=False, rb=False, back=False, start=True)
    cmds = m.map(ProcessedState(connected=True, buttons=b), 0.02, 'pwm', False)
    assert 'stop' in kinds(cmds) and 'arm' in kinds(cmds)
    cmds = m.map(ProcessedState(connected=True, buttons=b), 0.02, 'pwm', True)
    assert kinds(cmds) == []                                # held buttons do not repeat
    b2 = dict(b, b=False, start=False, back=True, x=True, y=True, lb=True, rb=False, a=True)
    cmds = m.map(ProcessedState(connected=True, buttons=b2), 0.02, 'pwm', True)
    ks = kinds(cmds)
    assert 'estop' in ks and 'cycle_mode' in ks and 'set_direction' in ks and 'adjust_direction' in ks and 'latch' in ks
    # steering: full left deflection for 0.5 s turns 45 deg to the left (CCW)
    m2 = GamepadMapper(steer_rate=90.0)
    cmds = m2.map(ProcessedState(lx=-1.0, connected=True, buttons={}), 0.5, 'pwm', True)
    adj = [c for c in cmds if c.kind == 'adjust_direction']
    assert len(adj) == 1 and adj[0].value == pytest.approx(45.0)
    # right stick pointing straight up -> direction 90 deg
    cmds = m2.map(ProcessedState(rx=0.0, ry=1.0, connected=True, buttons={}), 0.02, 'pwm', True)
    assert [c.value for c in cmds if c.kind == 'set_direction'] == [pytest.approx(90.0)]
    # triggers adjust the limit continuously
    cmds = m2.map(ProcessedState(rt=1.0, connected=True, buttons={}), 0.1, 'velocity', True)
    lim = [c for c in cmds if c.kind == 'adjust_speed_limit']
    assert len(lim) == 1 and lim[0].value == pytest.approx(C.GAMEPAD_LIMIT_RATE * C.TELEOP_SPEED_MAX * 0.1)


def test_gamepad_source_drives_runtime_and_disconnect_is_safe():
    rt, sim = make_runtime()
    run_ticks(rt, 2)
    rt.set_source('xbox')
    backend = MockBackend()
    src = GamepadSource(rt, backend=backend, layout=GamepadLayout(), poll_hz=50)
    src.proc = AxisProcessor(src.layout, deadzone=0.1, expo_k=0.0, smoothing=1.0)
    src.mapper.latched = False
    t = 0.0
    backend.state.buttons[7] = True                         # Start -> arm
    src.poll_once(0.02, t); backend.state.buttons[7] = False
    backend.state.axes[1] = -1.0                            # push the left stick up
    for i in range(5):
        t += 0.02; src.poll_once(0.02, t); rt.tick(t)
    s = rt.status()
    assert s.armed and s.magnitude == pytest.approx(s.duty_limit) and s.pwm_magnitude > 0
    backend.state.connected = False                         # pull the cable
    t += 0.02; src.poll_once(0.02, t); rt.tick(t)
    s = rt.status()
    assert src.disconnects == 1 and not s.armed and s.magnitude == 0.0 and s.pwm_magnitude == 0.0
    assert 'NOT CONNECTED' in src.diagnostics()
    backend.state.connected = True                          # plug back in: stays disarmed until Start
    t += 0.02; src.poll_once(0.02, t); rt.tick(t)
    assert not rt.status().armed


def test_stale_gamepad_disarms_even_without_disconnect_event():
    rt, sim = make_runtime(supervisor=None)
    rt.supervisor.timeouts['xbox'] = 0.2
    run_ticks(rt, 2)
    rt.set_source('xbox')
    t = 1.0
    assert send(rt, 'arm', source='xbox', t=t).enabled
    assert send(rt, 'set_fraction', 0.5, source='xbox', t=t).enabled
    rt.tick(t + 0.1)
    assert rt.status().enabled
    rt.tick(t + 0.5)                                        # no heartbeat for 0.5 s
    s = rt.status()
    assert not s.armed and s.pwm_magnitude == 0.0 and 'stale' in s.reason
