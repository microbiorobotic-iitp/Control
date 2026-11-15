import numpy as np
import pytest

import config as C
from microctl.commands import Command
from microctl.setpoints import SetpointShaper, Setpoints, angle_diff, unit_vector


def cmd(kind, value=None):
    return Command.make(kind, value, 'cli')


def test_direction_and_magnitude_are_independent():
    sp = Setpoints(mode='velocity')
    sp.apply(cmd('set_speed', 20.0))
    sp.apply(cmd('set_direction', 135.0))
    assert sp.speed == 20.0 and sp.direction_deg == 135.0
    sp.apply(cmd('adjust_direction', -45.0))
    assert sp.speed == 20.0 and sp.direction_deg == 90.0          # direction change kept the speed
    sp.apply(cmd('set_speed', 5.0))
    assert sp.direction_deg == 90.0                                # speed change kept the direction
    sp.apply(cmd('stop'))
    assert sp.speed == 0.0 and sp.direction_deg == 90.0            # stop keeps the direction


def test_duty_and_speed_are_kept_separately_across_mode_switch():
    sp = Setpoints(mode='pwm')
    sp.apply(cmd('set_duty', 0.2))
    sp.apply(cmd('set_mode', 'velocity'))
    assert sp.mode == 'velocity' and sp.speed == 0.0 and sp.duty == 0.0   # a mode change starts from rest
    sp.apply(cmd('set_speed', 10.0))
    sp.apply(cmd('set_mode', 'pwm'))
    assert sp.magnitude == 0.0 and sp.units == 'duty'


def test_reverse_uses_opposite_effective_direction_without_changing_setpoint():
    sp = Setpoints(mode='velocity', direction_deg=30.0)
    sp.apply(cmd('set_speed', -10.0))
    assert sp.direction_deg == 30.0
    assert sp.effective_direction_deg() == pytest.approx(210.0)
    assert np.allclose(sp.command_vector(), 10.0 * unit_vector(210.0))


def test_limits_clip_and_can_be_adjusted():
    sp = Setpoints(mode='velocity', speed_limit=35.0, speed_max=150.0)
    sp.apply(cmd('set_speed', 100.0))
    assert sp.speed == 35.0
    sp.apply(cmd('set_speed_limit', 50.0))
    sp.apply(cmd('set_speed', 100.0))
    assert sp.speed == 50.0
    sp.apply(cmd('adjust_speed_limit', 1000.0))
    assert sp.speed_limit == 150.0                                 # hard ceiling
    sp.apply(cmd('set_speed_limit', 20.0))
    assert sp.speed == 20.0                                        # lowering the limit clips the setpoint
    sp.apply(cmd('adjust_limit', -1.0))
    assert sp.speed_limit == 20.0 - C.LIMIT_STEP_SPEED


def test_fraction_scales_with_active_mode_limit():
    sp = Setpoints(mode='pwm', duty_limit=0.3)
    sp.apply(cmd('set_fraction', 0.5))
    assert sp.duty == pytest.approx(0.15)
    sp.apply(cmd('set_mode', 'velocity'))
    sp.apply(cmd('set_speed_limit', 40.0))
    sp.apply(cmd('set_fraction', -1.0))
    assert sp.speed == pytest.approx(-40.0)


def test_angle_diff_shortest_arc():
    assert angle_diff(10, 350) == pytest.approx(20)
    assert angle_diff(350, 10) == pytest.approx(-20)
    assert angle_diff(180, 0) == pytest.approx(180)


def test_shaper_rate_limits_direction_and_magnitude_but_stops_immediately():
    sh = SetpointShaper(direction_slew=90.0, speed_slew=10.0)
    sp = Setpoints(mode='velocity', direction_deg=0.0)
    sp.apply(cmd('set_speed', 30.0))
    o = sh.step(sp, 0.1)
    assert o.magnitude == pytest.approx(1.0)                        # 10 px/s^2 * 0.1 s
    for _ in range(40):
        o = sh.step(sp, 0.1)
    assert o.magnitude == pytest.approx(30.0)
    sp.apply(cmd('set_direction', 180.0))
    o = sh.step(sp, 0.1)
    assert abs(angle_diff(o.direction_deg, 0.0)) == pytest.approx(9.0)   # 90 deg/s * 0.1 s
    sp.apply(cmd('stop'))
    o = sh.step(sp, 0.1)
    assert o.magnitude == 0.0                                       # stop is not slewed


def test_shaper_instant_when_slew_disabled():
    sh = SetpointShaper(direction_slew=None, speed_slew=None)
    sp = Setpoints(mode='velocity', direction_deg=45.0)
    sp.apply(cmd('set_speed', 12.0))
    o = sh.step(sp, 0.02)
    assert o.magnitude == 12.0 and o.direction_deg == 45.0
