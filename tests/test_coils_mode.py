"""'coils' mode (per-coil manual duties, used by the Experiment GUI coil panel) and the 'gui' command source."""
import numpy as np
import pytest

import config as C
from microctl.commands import Command, CommandError, Limits, validate
from microctl.plant import NullCoilDriver, NoFeedback
from microctl.runtime import ControlRuntime
from tests.helpers import make_runtime, run_ticks, send

DT = 1 / 30


def test_set_coil_duty_is_validated():
    lim = Limits(150.0, 1.0)
    ok = validate(Command.make('set_coil_duty', ('xplus', 0.2), 'gui'), lim)
    assert ok.value == ('xplus', 0.2)
    with pytest.raises(CommandError):
        validate(Command.make('set_coil_duty', ('zplus', 0.2), 'gui'), lim)
    with pytest.raises(CommandError):
        validate(Command.make('set_coil_duty', ('xplus', -0.1), 'gui'), lim)
    with pytest.raises(CommandError):
        validate(Command.make('set_coil_duty', ('xplus', 1.5), 'gui'), lim)
    with pytest.raises(CommandError):
        validate(Command.make('set_coil_duty', 0.2, 'gui'), lim)
    with pytest.raises(CommandError):
        validate(Command.make('set_mode', 'coils', 'nobody'), lim)       # unknown source


def test_coils_mode_drives_each_coil_independently_and_caps_at_the_limit():
    rt = ControlRuntime(NullCoilDriver(), NoFeedback(), fixed_dt=DT)
    rt.set_source('gui')
    assert send(rt, 'set_mode', 'coils', source='gui').enabled
    assert send(rt, 'set_duty_limit', 0.3, source='gui').enabled
    assert send(rt, 'arm', source='gui').enabled
    assert send(rt, 'set_coil_duty', ('xplus', 0.2), source='gui').enabled
    assert send(rt, 'set_coil_duty', ('yminus', 0.9), source='gui').enabled    # above the limit -> clipped
    run_ticks(rt, 3)
    s = rt.status()
    assert s.mode == 'coils' and s.enabled
    assert s.duties['xplus'] == pytest.approx(0.2) and s.duties['yminus'] == pytest.approx(0.3)
    assert s.duties['xminus'] == 0.0 and s.duties['yplus'] == 0.0
    assert s.magnitude == pytest.approx(0.3)                               # magnitude = largest coil duty
    # both coils of one axis may be on at once (not representable as a single vector)
    send(rt, 'set_coil_duty', ('xminus', 0.1), source='gui')
    run_ticks(rt, 2)
    d = rt.status().duties
    assert d['xplus'] == pytest.approx(0.2) and d['xminus'] == pytest.approx(0.1)


def test_coils_mode_stop_and_disarm_zero_every_coil():
    rt = ControlRuntime(NullCoilDriver(), NoFeedback(), fixed_dt=DT)
    rt.set_source('gui')
    send(rt, 'set_mode', 'coils', source='gui'); send(rt, 'arm', source='gui')
    send(rt, 'set_coil_duty', ('xplus', 0.1), source='gui'); send(rt, 'set_coil_duty', ('yplus', 0.1), source='gui')
    run_ticks(rt, 2)
    assert rt.status().duties['xplus'] > 0
    send(rt, 'stop', source='xbox')                                      # stop is accepted from any source
    run_ticks(rt, 2)
    assert all(v == 0.0 for v in rt.status().duties.values())
    send(rt, 'set_coil_duty', ('xplus', 0.1), source='gui'); run_ticks(rt, 2)
    assert rt.status().duties['xplus'] > 0
    send(rt, 'disarm', source='gui'); run_ticks(rt, 2)
    s = rt.status()
    assert not s.enabled and all(v == 0.0 for v in s.duties.values()) and rt.driver.last[1] == 0.0


def test_coils_mode_in_the_simulator_moves_the_robot_along_the_net_vector():
    rt, sim = make_runtime()
    rt.set_source('gui')
    send(rt, 'set_mode', 'coils', source='gui'); send(rt, 'set_duty_limit', 0.5, source='gui'); send(rt, 'arm', source='gui')
    send(rt, 'set_coil_duty', ('yplus', 0.4), source='gui')               # +Y = image up
    run_ticks(rt, 90)
    assert sim.pos[1] < sim.centre[1] - 10
    # switching mode zeroes the coils (a mode change always starts from rest)
    send(rt, 'set_mode', 'pwm', source='gui'); run_ticks(rt, 2)
    assert all(v == 0.0 for v in rt.status().duties.values())


def test_gui_source_is_arbitrated_like_the_others():
    rt = ControlRuntime(NullCoilDriver(), NoFeedback(), fixed_dt=DT)
    rt.set_source('xbox')
    assert not send(rt, 'set_direction', 90.0, source='gui').enabled    # xbox has control
    assert send(rt, 'estop', source='gui').enabled                       # e-stop always accepted
    rt.set_source('gui')
    assert send(rt, 'set_direction', 90.0, source='gui').enabled
    assert C.INPUT_TIMEOUT_S['gui'] is not None                          # a frozen GUI stops the outputs


def test_cycle_mode_from_coils_returns_to_pwm():
    rt, sim = make_runtime()
    rt.set_source('gui')
    send(rt, 'set_mode', 'coils', source='gui')
    assert send(rt, 'cycle_mode', source='gui').enabled
    assert rt.status().mode == 'pwm'
