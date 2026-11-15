import pytest

from microctl.commands import Command
from microctl.safety import SafetySupervisor


def sup(**kw):
    kw.setdefault('input_timeouts', {'xbox': 0.5, 'keyboard': 1.0, 'cli': None})
    return SafetySupervisor(**kw)


def test_only_active_source_may_command_but_stop_is_always_accepted():
    s = sup()
    assert s.authorise(Command.make('set_speed', 1, 'cli', 0.0)).enabled
    assert not s.authorise(Command.make('set_speed', 1, 'xbox', 0.0)).enabled
    assert s.authorise(Command.make('stop', None, 'xbox', 0.0)).enabled
    assert s.authorise(Command.make('estop', None, 'keyboard', 0.0)).enabled
    s.set_active_source('xbox', 0.0)
    assert s.authorise(Command.make('set_speed', 1, 'xbox', 0.0)).enabled
    assert not s.authorise(Command.make('set_speed', 1, 'cli', 0.0)).enabled


def test_disarmed_until_armed_and_estop_latches():
    s = sup()
    assert not s.evaluate(0.0, 'pwm', 0.0, 0.1, False, False, None).enabled
    c = Command.make('arm', None, 'cli', 0.0)
    s.authorise(c); s.note_applied(c)
    assert s.evaluate(0.1, 'pwm', 0.0, 0.1, False, False, None).enabled
    e = Command.make('estop', None, 'keyboard', 0.2)
    s.authorise(e); s.note_applied(e)
    assert not s.s.armed and s.s.estop_latched
    assert not s.authorise(Command.make('arm', None, 'cli', 0.3)).enabled       # latched
    st = Command.make('stop', None, 'cli', 0.4)
    s.authorise(st); s.note_applied(st)
    assert s.authorise(Command.make('arm', None, 'cli', 0.5)).enabled


def test_stale_gamepad_input_disarms():
    s = sup()
    s.set_active_source('xbox', 0.0)
    c = Command.make('arm', None, 'xbox', 0.0)
    s.authorise(c); s.note_applied(c)
    assert s.evaluate(0.3, 'pwm', 0.0, 0.1, False, False, None).enabled
    d = s.evaluate(0.9, 'pwm', 0.0, 0.1, False, False, None)
    assert not d.enabled and 'stale' in d.reason and not s.s.armed


def test_cli_has_no_timeout():
    s = sup()
    c = Command.make('arm', None, 'cli', 0.0)
    s.authorise(c); s.note_applied(c)
    assert s.evaluate(1000.0, 'pwm', 0.0, 0.1, False, False, None).enabled


def test_velocity_mode_requires_feedback_and_cuts_when_robot_lost():
    s = sup(lost_timeout=0.3, abort_lost=1.5)
    c = Command.make('arm', None, 'cli', 0.0)
    s.authorise(c); s.note_applied(c)
    assert not s.evaluate(0.0, 'velocity', 0.0, 10, False, False, None).enabled
    assert s.evaluate(0.0, 'velocity', 0.0, 10, True, True, (100, 100)).enabled
    assert s.evaluate(0.1, 'velocity', 0.0, 10, True, False, None).enabled        # short gap tolerated
    d = s.evaluate(0.5, 'velocity', 0.0, 10, True, False, None)
    assert not d.enabled and 'lost' in d.reason and s.s.armed
    assert s.evaluate(0.6, 'velocity', 0.0, 10, True, True, (100, 100)).enabled   # back again
    s.evaluate(1.0, 'velocity', 0.0, 10, True, False, None)
    d = s.evaluate(2.7, 'velocity', 0.0, 10, True, False, None)
    assert not d.enabled and not s.s.armed                                        # aborted


def test_wall_guard_blocks_pushing_into_the_edge_only():
    s = sup(wall_guard=True, wall_margin=40, frame_size=(640, 480))
    c = Command.make('arm', None, 'cli', 0.0)
    s.authorise(c); s.note_applied(c)
    assert not s.evaluate(0.0, 'pwm', 0.0, 0.1, True, True, (620, 240)).enabled    # +X into the right wall
    assert s.evaluate(0.0, 'pwm', 180.0, 0.1, True, True, (620, 240)).enabled       # away from it
    assert not s.evaluate(0.0, 'pwm', 90.0, 0.1, True, True, (320, 20)).enabled     # +Y = image up into the top
    assert s.evaluate(0.0, 'pwm', 270.0, 0.1, True, True, (320, 20)).enabled
    assert s.evaluate(0.0, 'pwm', 0.0, 0.0, True, True, (620, 240)).enabled         # zero magnitude is fine
