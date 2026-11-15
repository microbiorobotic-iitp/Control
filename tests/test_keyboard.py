import io

from microctl.inputs.keyboard import KeyQueueReader, decode_cv2_key, format_status, keyboard_session
from tests.helpers import make_runtime, run_ticks, send


def test_decode_cv2_key_codes():
    assert decode_cv2_key(-1) is None
    assert decode_cv2_key(2490368) == 'up' and decode_cv2_key(65364) == 'down'
    assert decode_cv2_key(2424832) == 'left' and decode_cv2_key(0x270000) == 'right'
    assert decode_cv2_key(27) == 'esc' and decode_cv2_key(32) == 'space'
    assert decode_cv2_key(ord('W')) == 'w'
    assert decode_cv2_key(1_000_000) is None


def test_keyboard_session_end_to_end_with_queued_keys():
    rt, sim = make_runtime()
    run_ticks(rt, 2)
    reader = KeyQueueReader()
    for k in ['e', 'w', 'w', 'a', 'a', '3', 'up', 'space', 'esc']:
        reader.push(k)
    out = io.StringIO()
    n = keyboard_session(rt, [reader], out=out, poll_hz=500, status_hz=1000)
    assert n == 8
    s = rt.status()
    assert s.armed
    assert s.direction_deg == 90.0                        # '3' preset after two A presses
    assert s.magnitude == 0.0                             # space -> stop
    assert s.active_source == 'cli'                       # handed back on exit
    assert 'Keyboard control' in out.getvalue()


def test_keyboard_session_respects_mode_for_wasd():
    rt, sim = make_runtime()
    run_ticks(rt, 2)
    reader = KeyQueueReader()
    for k in ['m', 'w', 'esc']:                           # cycle to velocity, then W
        reader.push(k)
    keyboard_session(rt, [reader], out=io.StringIO(), poll_hz=500)
    s = rt.status()
    assert s.mode == 'velocity' and s.units == 'px/s'
    assert any('adjust_speed 5.0' in h for _, h in rt.history)   # W became a speed step, not a duty step
    assert s.magnitude == 0.0                                     # hand-back to the CLI applied a safe stop


def test_format_status_mentions_measurement_state():
    rt, sim = make_runtime()
    run_ticks(rt, 3)
    txt = format_status(rt.status())
    assert 'pos=' in txt and 'src=cli' in txt
    sim.visible = False
    run_ticks(rt, 2)
    assert 'NOT VISIBLE' in format_status(rt.status())
