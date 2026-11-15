import numpy as np
import pytest

from microctl.estimators import EMAVelocity, ExtendedStateObserver, HighGainObserver, make_estimator


def constant_velocity_track(est, v=(20.0, -5.0), dt=1 / 30, n=200, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    p = np.zeros(2)
    out = None
    for _ in range(n):
        p = p + np.array(v) * dt
        out = est.update(p + rng.normal(0, noise, 2), np.zeros(2), dt)
    return out


@pytest.mark.parametrize('est', [EMAVelocity(), HighGainObserver(L=8), ExtendedStateObserver(omega=10)])
def test_velocity_converges_on_clean_constant_velocity(est):
    e = constant_velocity_track(est)
    assert e.valid and np.allclose(e.vel, [20.0, -5.0], atol=0.5)


def test_observers_filter_noise_better_than_finite_difference():
    def noise_std(est):
        errs = []
        rng = np.random.default_rng(1)
        p = np.zeros(2)
        for i in range(400):
            p = p + np.array([20.0, 0.0]) / 30
            e = est.update(p + rng.normal(0, 0.7, 2), np.zeros(2), 1 / 30)
            if i > 100:
                errs.append(e.vel[0] - 20.0)
        return float(np.std(errs))
    ema = noise_std(EMAVelocity())
    assert noise_std(ExtendedStateObserver(omega=10)) < 0.75 * ema
    assert noise_std(HighGainObserver(L=8)) < 0.6 * ema


def test_eso_estimates_constant_disturbance():
    """p'' = f + b0 u with u = 0 and f = (-300, 100): z3 must converge to f."""
    eso = ExtendedStateObserver(omega=10, b0=9000.0)
    f = np.array([-300.0, 100.0])
    p, v, dt = np.zeros(2), np.zeros(2), 1 / 30
    for _ in range(300):
        v = v + f * dt
        p = p + v * dt
        e = eso.update(p, np.zeros(2), dt)
    assert np.allclose(e.dist, f, atol=15.0)
    assert np.allclose(e.vel, v, rtol=0.02, atol=5.0)


def test_estimators_handle_gaps_and_reset():
    for est in (EMAVelocity(), HighGainObserver(), ExtendedStateObserver()):
        constant_velocity_track(est, n=50)
        e = est.update(None, np.zeros(2), 1 / 30)
        assert not e.valid
        est.reset()
        e = est.update(np.array([5.0, 5.0]), np.zeros(2), 1 / 30)
        assert e.valid and np.allclose(e.vel, 0.0)


def test_factory():
    assert make_estimator('hgo').name == 'hgo'
    with pytest.raises(ValueError):
        make_estimator('kalman')
