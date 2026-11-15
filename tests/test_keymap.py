import config as C
from microctl.inputs.keymap import EXIT, HELP_KEY, key_to_commands


def kinds(res):
    return [(c.kind, c.value) for c in res]


def test_wasd_in_velocity_mode():
    assert kinds(key_to_commands('w', 'velocity', True)) == [('adjust_speed', C.SPEED_STEP)]
    assert kinds(key_to_commands('s', 'velocity', True)) == [('adjust_speed', -C.SPEED_STEP)]
    assert kinds(key_to_commands('a', 'velocity', True)) == [('adjust_direction', C.DIRECTION_STEP)]
    assert kinds(key_to_commands('d', 'velocity', True)) == [('adjust_direction', -C.DIRECTION_STEP)]


def test_wasd_in_pwm_mode_adjust_duty():
    assert kinds(key_to_commands('W', 'pwm', True)) == [('adjust_duty', C.DUTY_STEP)]
    assert kinds(key_to_commands('up', 'pwm', True)) == [('adjust_duty', C.DUTY_FINE_STEP)]
    assert kinds(key_to_commands('down', 'velocity', True)) == [('adjust_speed', -C.SPEED_FINE_STEP)]


def test_arrows_fine_direction_and_limit_keys():
    assert kinds(key_to_commands('left', 'pwm', True)) == [('adjust_direction', C.DIRECTION_FINE_STEP)]
    assert kinds(key_to_commands('right', 'pwm', True)) == [('adjust_direction', -C.DIRECTION_FINE_STEP)]
    assert kinds(key_to_commands('+', 'pwm', True)) == [('adjust_limit', 1.0)]
    assert kinds(key_to_commands('=', 'pwm', True)) == [('adjust_limit', 1.0)]
    assert kinds(key_to_commands('-', 'pwm', True)) == [('adjust_limit', -1.0)]


def test_safety_and_mode_keys():
    assert kinds(key_to_commands('space', 'pwm', True)) == [('stop', None)]
    assert kinds(key_to_commands('x', 'pwm', True)) == [('estop', None)]
    assert kinds(key_to_commands('e', 'pwm', False)) == [('arm', None)]
    assert kinds(key_to_commands('e', 'pwm', True)) == [('disarm', None)]
    assert kinds(key_to_commands('m', 'pwm', True)) == [('cycle_mode', None)]
    assert key_to_commands('esc', 'pwm', True) == EXIT
    assert key_to_commands('h', 'pwm', True) == HELP_KEY
    assert key_to_commands('?', 'pwm', True) == HELP_KEY


def test_compass_presets_and_unknown_keys():
    assert kinds(key_to_commands('3', 'pwm', True)) == [('set_direction', 90.0)]
    assert kinds(key_to_commands('0', 'pwm', True)) == [('set_direction', 0.0)]
    assert key_to_commands('z', 'pwm', True) is None
    assert key_to_commands(None, 'pwm', True) is None


def test_no_duplicate_assignments():
    """Every mapped key resolves to exactly one action (conflicts from manual.py resolved)."""
    seen = {}
    for k in 'wasdemxlh?012345678+-=' + ' ':
        key = 'space' if k == ' ' else k
        r = key_to_commands(key, 'velocity', True)
        if r is not None:
            seen[key] = r if isinstance(r, str) else kinds(r)
    assert seen['w'] != seen['s'] and seen['a'] != seen['d']
    assert len(seen) == len('wasdemxlh?012345678+-=') + 1
