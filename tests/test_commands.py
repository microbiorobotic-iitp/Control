import math

import pytest

from microctl.commands import Command, CommandError, Limits, validate

LIM = Limits(speed_max=150.0, duty_max=1.0)


def test_valid_numeric_commands_are_normalised():
    c = validate(Command.make('set_speed', '20', 'cli'), LIM)
    assert c.value == 20.0 and isinstance(c.value, float)
    assert validate(Command.make('set_direction', 370, 'cli'), LIM).value == 10.0
    assert validate(Command.make('set_direction', -90, 'cli'), LIM).value == 270.0


@pytest.mark.parametrize('kind,value', [
    ('set_speed', 151), ('set_speed', -151), ('set_duty', 1.1), ('set_fraction', 1.5),
    ('set_speed_limit', 0), ('set_speed_limit', 200), ('set_duty_limit', -0.1), ('set_duty_limit', 2),
    ('set_speed', float('nan')), ('set_speed', float('inf')), ('set_speed', 'fast'), ('set_speed', None),
])
def test_out_of_range_or_bad_values_rejected(kind, value):
    with pytest.raises(CommandError):
        validate(Command.make(kind, value, 'cli'), LIM)


def test_unknown_kind_and_source_rejected():
    with pytest.raises(CommandError):
        validate(Command.make('fly', 1, 'cli'), LIM)
    with pytest.raises(CommandError):
        validate(Command.make('stop', None, 'telepathy'), LIM)


def test_no_value_commands_reject_values():
    with pytest.raises(CommandError):
        validate(Command.make('stop', 1, 'cli'), LIM)
    assert validate(Command.make('stop', None, 'xbox'), LIM).kind == 'stop'


def test_mode_and_bool_values():
    assert validate(Command.make('set_mode', 'velocity', 'cli'), LIM).value == 'velocity'
    with pytest.raises(CommandError):
        validate(Command.make('set_mode', 'warp', 'cli'), LIM)
    with pytest.raises(CommandError):
        validate(Command.make('latch', 'yes', 'cli'), LIM)
    assert validate(Command.make('latch', True, 'cli'), LIM).value is True
