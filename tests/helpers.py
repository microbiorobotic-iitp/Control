"""Shared test helpers: simulator-backed runtime and a synthetic calibration model."""
import numpy as np

from microctl.commands import Command
from microctl.plant import FLIP, MeniscusSim, SimCoilDriver, SimFeedback
from microctl.runtime import ControlRuntime


def make_runtime(dt=1 / 30, controller=None, estimator=None, calib=None, sim_kwargs=None, **kw):
    sim = MeniscusSim(**(sim_kwargs or {}))
    rt = ControlRuntime(SimCoilDriver(sim), SimFeedback(sim, dt), calib=calib, controller=controller,
                        estimator=estimator, fixed_dt=dt, **kw)
    return rt, sim


def send(rt, kind, value=None, source='cli', t=None):
    d = rt.submit(Command.make(kind, value, source, t))
    return d


def run_ticks(rt, n, dt=1 / 30, t0=0.0):
    for i in range(n):
        rt.tick(t0 + i * dt)
    return t0 + n * dt


def synthetic_calib(sim: MeniscusSim, n=9):
    """A calibration dict whose IDW model reproduces the simulator's restoring pull, friction and gain."""
    xs = np.linspace(40, sim.W - 40, n)
    ys = np.linspace(40, sim.H - 40, n)
    pts = np.array([[x, y] for x in xs for y in ys], float)
    rho = np.array([np.linalg.norm(sim.restoring(p)) for p in pts])
    model = dict(centre=sim.centre.copy(), pts=pts, rho=rho, phi=np.full(len(pts), sim.phi),
                 G=np.full(len(pts), sim.k), theta=np.linspace(-np.pi, np.pi, 8, endpoint=False),
                 bias=np.zeros(8), rays={})
    return dict(model=model)


def true_speed_along(sim, direction_deg):
    d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])
    return float(sim.vel @ d)
