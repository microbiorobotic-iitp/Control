"""Regression tests for the pre-existing modules (control.py, path.py, calib_model.py, hardware.currents)."""
import numpy as np
import pytest

import config as C
from calib_model import FLIP, heading_correction, local_params, motion_drive, restoring_drive
from control import VelocityPID, combine_commands, feedforward, steering_direction
from path import advance_segment, carrot_point, segment_geometry
from tests.helpers import synthetic_calib
from microctl.plant import MeniscusSim


class FakeBoard:
    """Stands in for hardware.Arduino: records dir/pwm writes per coil."""

    def __init__(self):
        self.dir, self.pwm = {}, {}

    def write_dir(self, name, value):
        self.dir[name] = int(value)

    def write_pwm(self, name, duty):
        self.pwm[name] = float(duty)


def test_currents_maps_direction_vector_to_coils():
    hardware = pytest.importorskip('hardware')           # needs cv2 + pyfirmata2 importable
    b = FakeBoard()
    hardware.currents(b, [1.0, 0.0], 0.5)
    assert b.pwm == dict(xplus=0.5, xminus=0.0, yplus=0.0, yminus=0.0)
    hardware.currents(b, [0.0, -1.0], 0.2)
    assert b.pwm['yminus'] == pytest.approx(0.2) and b.pwm['yplus'] == 0.0
    assert b.dir['yminus'] == 1                              # kept from the original wiring logic
    hardware.currents(b, [-0.6, 0.8], 2.0)                   # magnitude clipped to 1
    assert b.pwm['xminus'] == pytest.approx(0.6) and b.pwm['yplus'] == pytest.approx(0.8)


def test_velocity_pid_step_runs_with_m_max_defined():
    pid = VelocityPID()
    out = pid.step(forward_speed=10.0, dist_to_waypoint=100.0, dist_final=200.0, dt=0.03, phi=0.02, G=900.0)
    assert out['target_speed'] == C.CRUISE_SPEED
    assert abs(out['M']) <= C.M_MAX
    assert C.MIN_PWM <= out['magnitude'] <= C.MAX_PWM
    out2 = pid.step(forward_speed=10.0, dist_to_waypoint=5.0, dist_final=5.0, dt=0.03)
    assert out2['target_speed'] < C.CRUISE_SPEED               # decelerating near the goal


def test_steering_and_combine_commands():
    d, last = steering_direction(np.array([30.0, 40.0]), np.zeros(2))
    assert np.allclose(d, [0.6, 0.8]) and np.allclose(last, d)
    d2, _ = steering_direction(np.array([1.0, 1.0]), d)         # inside FREEZE_RADIUS -> keep last
    assert np.allclose(d2, d)
    direction, mag = combine_commands(np.array([1.0, 0.0]), 0.1, np.array([0.0, 0.1]))
    assert np.allclose(direction, [np.sqrt(0.5), np.sqrt(0.5)]) and mag == pytest.approx(np.sqrt(0.02))


def test_path_helpers():
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
    idx, adv = advance_segment(np.array([99.0, 0.0]), pts, 0, 2)
    assert idx == 1 and adv
    u, L, xt, proj = segment_geometry(np.array([50.0, 5.0]), pts[0], pts[1])
    assert np.allclose(u, [1, 0]) and L == 100 and xt == pytest.approx(5.0) and proj == 50
    c = carrot_point(pts, 0, 2, pts[0], pts[1], u, L, proj)
    assert np.allclose(c, [50 + C.LOOKAHEAD, 0.0])
    c2 = carrot_point(pts, 0, 2, pts[0], pts[1], u, L, 90.0)   # lookahead wraps onto the next segment
    assert np.allclose(c2, [100.0, 90 + C.LOOKAHEAD - 100])


def test_calibration_model_functions_consistent_with_build_model_keys():
    sim = MeniscusSim()
    calib = synthetic_calib(sim)
    model = calib['model']
    pos = np.array([420.0, 240.0])                              # 100 px right of the centre
    rd = restoring_drive(model, pos)
    assert rd[0] > 0 and abs(rd[1]) < 1e-6                      # outward = +X in the control frame
    assert np.linalg.norm(rd) == pytest.approx(np.linalg.norm(sim.restoring(pos)), rel=0.4)   # IDW smooths over the grid
    lp = local_params(model, pos)
    assert lp['G'] == pytest.approx(sim.k) and lp['phi'] == pytest.approx(sim.phi)
    assert motion_drive(model, pos, np.array([1.0, 0.0]), 30.0) == pytest.approx(sim.phi + 30.0 / sim.k)
    u = heading_correction(model, np.array([0.0, 1.0]))
    assert np.allclose(u, [0.0, 1.0])                           # zero bias -> unchanged
    ff = feedforward(pos, calib)
    assert np.linalg.norm(ff) <= C.FF_MAX_MAG and np.allclose(ff, rd * C.FF_GAIN_SCALE) or np.linalg.norm(ff) == C.FF_MAX_MAG


def test_duties_match_recording_helper():
    recording = pytest.importorskip('recording')
    from microctl.runtime import duties_from_vector
    for d, m in [([1, 0], 0.3), ([0, -1], 0.2), ([-0.6, 0.8], 0.5)]:
        assert duties_from_vector(d, m) == pytest.approx(recording.duties_from_vector(d, m))


def test_manual_key_logic_unchanged():
    manual = pytest.importorskip('manual')
    st = manual.new_state()
    manual.key_down(st, 'w', 0.0)
    assert st['on']['w'] is True
    manual.key_down(st, 'w', 0.1)                               # held within KEY_HOLD_TIMEOUT: no toggle
    assert st['on']['w'] is True
    manual.key_down(st, '2', 0.2)
    manual.key_down(st, 'uparrow', 0.3)
    assert st['selected'] == 'a' and st['pwm']['a'] == pytest.approx(C.DEFAULT_PWM + C.MANUAL_RAMP_STEP)
