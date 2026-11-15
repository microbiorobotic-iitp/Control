"""Integration tests: the whole pipeline against the meniscus simulator."""
import numpy as np
import pytest

import config as C
from microctl.commands import Command
from microctl.plant import NoFeedback, NullCoilDriver
from microctl.runtime import ControlRuntime
from tests.helpers import make_runtime, run_ticks, send, synthetic_calib, true_speed_along

DT = 1 / 30


def arm_and_drive(rt, mode, direction, magnitude):
    assert send(rt, 'arm').enabled
    if mode == 'velocity':
        assert send(rt, 'set_mode', 'velocity').enabled
    assert send(rt, 'set_direction', direction).enabled
    assert send(rt, 'set_speed' if mode == 'velocity' else 'set_duty', magnitude).enabled


def test_nothing_moves_until_armed():
    rt, sim = make_runtime()
    send(rt, 'set_duty', 0.2); send(rt, 'set_direction', 0.0)
    run_ticks(rt, 30)
    assert rt.status().pwm_magnitude == 0.0 and np.allclose(sim.pos, sim.centre)


def test_pwm_mode_moves_in_commanded_direction_and_disarm_cuts_outputs():
    rt, sim = make_runtime()
    send(rt, 'set_duty_limit', 0.3)                                      # config default is 0.10
    arm_and_drive(rt, 'pwm', 90.0, 0.3)                      # +Y = image up (0.3: the square-law sim barely moves at 0.15)
    run_ticks(rt, 60)
    s = rt.status()
    assert s.enabled and s.pwm_magnitude == pytest.approx(0.3, abs=1e-6)
    assert s.duties['yplus'] == pytest.approx(0.3) and s.duties['xplus'] == pytest.approx(0.0, abs=1e-9)
    assert sim.pos[1] < sim.centre[1] - 20                    # moved up in the image
    send(rt, 'disarm')
    rt.tick(10.0)
    s = rt.status()
    assert not s.enabled and s.pwm_magnitude == 0.0 and rt.driver.last[1] == 0.0


def test_direction_change_keeps_magnitude_and_vice_versa():
    rt, sim = make_runtime()
    arm_and_drive(rt, 'pwm', 0.0, 0.1)
    run_ticks(rt, 10)
    send(rt, 'set_direction', 180.0)
    run_ticks(rt, 60)                                         # slew 360 deg/s: fully turned within 0.5 s
    s = rt.status()
    assert s.magnitude == 0.1 and s.pwm_magnitude == pytest.approx(0.1, abs=1e-6)
    assert s.duties['xminus'] == pytest.approx(0.1) and s.duties['xplus'] == 0.0
    send(rt, 'set_duty', 0.05)
    run_ticks(rt, 30)
    s = rt.status()
    assert s.direction_deg == 180.0 and s.duties['xminus'] == pytest.approx(0.05)


def test_duty_limit_caps_every_mode_and_safe_stop_keeps_direction():
    rt, sim = make_runtime()
    arm_and_drive(rt, 'pwm', 45.0, 0.3)
    send(rt, 'set_duty_limit', 0.1)
    run_ticks(rt, 30)
    assert rt.status().pwm_magnitude <= 0.1 + 1e-9
    send(rt, 'stop', source='xbox')                            # stop is accepted from any source
    rt.tick(100.0)
    s = rt.status()
    assert s.magnitude == 0.0 and s.pwm_magnitude == 0.0 and s.direction_deg == 45.0 and s.armed


def test_velocity_mode_rejected_without_feedback():
    rt = ControlRuntime(NullCoilDriver(), NoFeedback(), fixed_dt=DT)
    assert not send(rt, 'set_mode', 'velocity').enabled
    assert not send(rt, 'cycle_mode').enabled
    send(rt, 'arm'); send(rt, 'set_duty', 0.1)
    run_ticks(rt, 30)                                         # duty slew 0.3/s -> reaches 0.1 within 1 s
    assert rt.driver.last[1] == pytest.approx(0.1, abs=1e-6)   # open loop still works


# Simulator = the measured grey-particle plant (square actuator law, K_PLANT 870, TAU_V 0.05).  Tolerances are the
# 3-seed values of 2026-10-29 plus margin (pid2 ~4.8/3.4, adrc ~12.9, legacy pid with calibration ~8, adaptive ~11).
# 'smc' is not in this list: its gains were tuned for the earlier linear plant and it tracks poorly here (rmse ~26,
# see docs/CONTROL_IMPROVEMENT.md); it is still exercised by test_every_controller_runs_without_error.
@pytest.mark.parametrize('controller,estimator,with_calib,tol', [
    ('pid2', 'ema', False, 8.0), ('pid2', 'hgo', False, 6.0), ('adrc', 'eso', False, 16.0),
    ('pid', 'ema', True, 12.0), ('adaptive', 'hgo', True, 14.0), ('pid2', 'ema', True, 8.0),
])
def test_velocity_controllers_track_a_speed_step(controller, estimator, with_calib, tol):
    sim_kwargs = dict(seed=0, noise_px=0.7, rho_per_px=0.0005)
    rt, sim = make_runtime(controller=controller, estimator=estimator, sim_kwargs=sim_kwargs)
    if with_calib:
        rt.calib = synthetic_calib(sim)
    arm_and_drive(rt, 'velocity', 90.0, 30.0)
    errs = []
    for i in range(int(4.0 / DT)):
        rt.tick(i * DT)
        if i * DT > 1.5:
            errs.append(30.0 - true_speed_along(sim, 90.0))
    rmse = float(np.sqrt(np.mean(np.square(errs))))
    s = rt.status()
    assert s.enabled and s.speed_along is not None
    assert rmse < tol, f'{controller}/{estimator} rmse {rmse:.1f}'


def test_every_controller_runs_without_error():
    for controller, estimator in [('pid', 'ema'), ('pid2', 'ema'), ('adrc', 'eso'), ('adaptive', 'hgo'), ('smc', 'hgo')]:
        rt, sim = make_runtime(controller=controller, estimator=estimator)
        arm_and_drive(rt, 'velocity', 45.0, 20.0)
        run_ticks(rt, 60)
        s = rt.status()
        assert s.enabled and s.faults == 0 and np.isfinite(s.pwm_magnitude), f'{controller}/{estimator}'


def test_pid2_and_adrc_beat_legacy_pid_without_calibration():
    def rmse(controller, estimator):
        rt, sim = make_runtime(controller=controller, estimator=estimator, sim_kwargs=dict(seed=0, noise_px=0.7, rho_per_px=0.0005))
        arm_and_drive(rt, 'velocity', 90.0, 30.0)
        e = []
        for i in range(int(4.0 / DT)):
            rt.tick(i * DT)
            if i * DT > 1.5:
                e.append(30.0 - true_speed_along(sim, 90.0))
        return float(np.sqrt(np.mean(np.square(e))))
    legacy = rmse('pid', 'ema')                                   # ~26 px/s: effectively open loop (see pid2 docstring)
    assert rmse('pid2', 'ema') < 0.4 * legacy
    assert rmse('adrc', 'eso') < 0.7 * legacy


def test_pid2_integral_stays_bounded_when_the_duty_limit_saturates():
    rt, sim = make_runtime(controller='pid2', estimator='ema')
    arm_and_drive(rt, 'velocity', 90.0, 100.0)
    send(rt, 'set_duty_limit', 0.05)                              # far too little duty for 100 px/s -> actuator saturates
    run_ticks(rt, int(4.0 / DT))
    assert np.linalg.norm(rt.controller.I) <= C.PID2_IMAX + 1e-9
    # back-calculation keeps the computed output close to what was applied instead of winding up
    assert np.linalg.norm(rt.controller.u_sent) < 0.05 ** 2 * 3 + 0.05   # (square law: applied w = 0.0025)
    send(rt, 'set_duty_limit', 0.4)
    peak = 0.0
    for i in range(int(2.0 / DT)):
        rt.tick(100.0 + i * DT)
        peak = max(peak, true_speed_along(sim, 90.0))
    assert peak < 1.5 * 100.0                                     # no large overshoot after the limit is lifted


def test_square_actuator_law_sends_sqrt_of_the_controller_output_to_the_coils(monkeypatch):
    monkeypatch.setattr(C, 'ACTUATOR_LAW', 'square')
    rt, sim = make_runtime(controller='pid2', estimator='ema', sim_kwargs=dict(law='square'))
    arm_and_drive(rt, 'velocity', 0.0, 30.0)
    run_ticks(rt, 90)
    s = rt.status()
    w = float(np.linalg.norm(rt.controller.u_sent))             # controllers work on the virtual linear input w
    assert s.pwm_magnitude == pytest.approx(np.sqrt(w), rel=0.02)
    assert np.linalg.norm(rt.u_prev) == pytest.approx(w, rel=0.02)   # and are told the applied w back (anti-windup)
    monkeypatch.setattr(C, 'ACTUATOR_LAW', 'linear')
    rt2, sim2 = make_runtime(controller='pid2', estimator='ema', sim_kwargs=dict(law='linear'))
    arm_and_drive(rt2, 'velocity', 0.0, 30.0)
    run_ticks(rt2, 90)
    assert rt2.status().pwm_magnitude == pytest.approx(float(np.linalg.norm(rt2.controller.u_sent)), rel=0.02)


def test_adaptive_gain_moves_toward_true_input_gain(monkeypatch):
    sim_kwargs = dict(seed=0, noise_px=0.3, rho_per_px=0.0005, k=400.0)   # nominal is K_PLANT = 870
    monkeypatch.setattr(C, 'ADAPT_GAMMA', 2.0)                            # faster adaptation than the default 0.5
    rt, sim = make_runtime(controller='adaptive', estimator='hgo', sim_kwargs=sim_kwargs)
    rt.calib = synthetic_calib(sim)
    arm_and_drive(rt, 'velocity', 0.0, 20.0)
    run_ticks(rt, int(6.0 / DT))
    assert rt.controller.kappa < 0.9                             # estimate decreased from 1.0 toward 400/870
    assert rt.controller.kappa >= C.ADAPT_THETA_MIN


def test_velocity_mode_robot_lost_cuts_then_aborts():
    rt, sim = make_runtime()
    arm_and_drive(rt, 'velocity', 0.0, 20.0)
    t = run_ticks(rt, 30)
    assert rt.status().enabled and rt.status().pwm_magnitude > 0
    sim.visible = False
    for i in range(int(C.LOST_TIMEOUT / DT) + 3):
        t += DT; rt.tick(t)
    s = rt.status()
    assert not s.enabled and s.pwm_magnitude == 0.0 and s.armed and 'lost' in s.reason
    for i in range(int(C.ABORT_LOST_S / DT) + 3):
        t += DT; rt.tick(t)
    s = rt.status()
    assert not s.armed and s.magnitude == 0.0


def test_estop_latches_and_mode_switch_starts_from_rest():
    rt, sim = make_runtime()
    arm_and_drive(rt, 'pwm', 0.0, 0.2)
    run_ticks(rt, 5)
    send(rt, 'estop', source='keyboard')
    rt.tick(1.0)
    s = rt.status()
    assert not s.armed and s.pwm_magnitude == 0.0
    assert not send(rt, 'arm').enabled
    send(rt, 'stop'); assert send(rt, 'arm').enabled
    send(rt, 'set_duty', 0.2)
    send(rt, 'set_mode', 'velocity')
    assert rt.status().magnitude == 0.0


def test_wall_guard_stops_at_the_frame_edge():
    rt, sim = make_runtime(sim_kwargs=dict(rho_per_px=0.0, phi=0.0))
    arm_and_drive(rt, 'pwm', 0.0, 0.3)                          # push +X hard, no restoring pull
    t = run_ticks(rt, 400)
    s = rt.status()
    assert s.pos_img[0] > sim.W - C.WALL_MARGIN_PX - 5
    assert not s.enabled and 'wall' in s.reason and s.pwm_magnitude == 0.0
    send(rt, 'set_direction', 180.0)                            # pushing away is allowed again
    run_ticks(rt, 30, t0=t)
    assert rt.status().enabled


def test_reconfigure_rebuilds_controller_and_estimator():
    rt, sim = make_runtime()
    old = (C.VELOCITY_CONTROLLER, C.VELOCITY_ESTIMATOR)
    try:
        C.VELOCITY_CONTROLLER, C.VELOCITY_ESTIMATOR = 'smc', 'eso'
        rt.reconfigure()
        assert rt.controller.name == 'smc' and rt.estimator.name == 'eso'
        run_ticks(rt, 3)
    finally:
        C.VELOCITY_CONTROLLER, C.VELOCITY_ESTIMATOR = old
        rt.reconfigure()


def test_loop_exception_is_contained(monkeypatch):
    rt, sim = make_runtime()
    arm_and_drive(rt, 'pwm', 0.0, 0.1)
    run_ticks(rt, 3)
    calls = {'n': 0}
    orig = rt.feedback.read

    def boom(now):
        calls['n'] += 1
        if calls['n'] <= 6:
            raise RuntimeError('camera glitch')
        return orig(now)
    monkeypatch.setattr(rt.feedback, 'read', boom)
    run_ticks(rt, 8, t0=1.0)
    s = rt.status()
    assert rt.driver.last[1] == 0.0 and not s.armed          # repeated errors -> outputs off, disarmed


def test_log_rows_written(tmp_path):
    rt, sim = make_runtime(log_path=str(tmp_path / 'log.csv'))
    arm_and_drive(rt, 'pwm', 90.0, 0.1)
    run_ticks(rt, 5)
    rt.close()
    lines = (tmp_path / 'log.csv').read_text().strip().splitlines()
    assert lines[0].startswith('t,dt,mode') and len(lines) == 6
    assert ',pwm,' in lines[1] or 'pwm' in lines[1]
