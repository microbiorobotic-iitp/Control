"""Phase 7: kinematics with real timestamps and gaps, geometry vs time, excitation alignment, GUI tabs and export."""
import json
import math
import os
import time

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt5')
from PyQt5.QtWidgets import QApplication  # noqa: E402

from evaluation_gui.experiment_loader import Experiment  # noqa: E402
from evaluation_gui.geometry_analysis import geometry_time_series, summarise_geometry  # noqa: E402
from evaluation_gui.motion_analysis import align_excitation, kinematics, positions_from_experiment, summarise_motion  # noqa: E402
from evaluation_gui.particle_tracking import OfflineTracker  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def synthetic_positions(v=(30.0, -10.0), n=60, dt=1 / 30, gap_at=(20, 25), pause_after=40, jitter_dt=0.003, seed=0):
    """Straight-line motion at constant velocity (control frame: vx right, vy up) with irregular dt, a detection gap and a pause."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(np.full(n, dt) + rng.uniform(-jitter_dt, jitter_dt, n))
    t[pause_after:] += 0.5                                    # pause: segment 1 starts 0.5 s later
    seg = np.where(np.arange(n) >= pause_after, 1, 0)
    x = 100 + v[0] * t
    y = 200 - v[1] * t                                        # image y down
    x[gap_at[0]:gap_at[1]] = np.nan
    y[gap_at[0]:gap_at[1]] = np.nan
    return pd.DataFrame(dict(frame_index=np.arange(n), source_frame_index=np.arange(n) + 1, segment=seg, t_mono=t, cx_px=x, cy_px=y))


def test_kinematics_respects_timestamps_gaps_and_pauses():
    pos = synthetic_positions()
    m = kinematics(pos, um_per_px=2.0)
    assert list(m['frame_index']) == list(range(60))
    valid = m[m['vx_px_s'].notna()]
    assert np.allclose(valid['vx_px_s'], 30.0, atol=1e-6) and np.allclose(valid['vy_px_s'], -10.0, atol=1e-6)
    assert np.allclose(valid['speed_px_s'], math.hypot(30, 10), atol=1e-6)
    assert np.allclose(valid['direction_deg'], (math.degrees(math.atan2(-10, 30)) % 360), atol=1e-6)
    # no derivative on the first frame, inside the gap, on the first detection after the gap, or across the pause
    assert np.isnan(m['vx_px_s'].iloc[0]) and m['vx_px_s'].iloc[20:26].isna().all() and m['gap'].iloc[25] == 1
    assert np.isnan(m['vx_px_s'].iloc[40]) and m['gap'].iloc[40] == 1 and not np.isnan(m['vx_px_s'].iloc[41])
    assert np.allclose(valid['accel_px_s2'].dropna(), 0.0, atol=1e-6)
    assert m['speed_um_s'].dropna().iloc[0] == pytest.approx(2.0 * math.hypot(30, 10))
    # distance ignores the gap and the pause; summary uses detected end points
    s = summarise_motion(m)
    assert s['detected'] == 55 and s['gaps'] == 2
    assert s['avg_velocity_px_s'] == pytest.approx(math.hypot(30, 10), rel=1e-6) and s['net_direction_deg'] == pytest.approx(math.degrees(math.atan2(-10, 30)) % 360, abs=1e-6)
    assert s['distance_px'] < s['net_displacement_px'] + 1e-6                      # the gap's travel is not counted as distance
    # smoothing keeps NaNs where there is no derivative
    ms = kinematics(pos, smooth_frames=5)
    assert ms['vx_px_s'].isna().sum() == m['vx_px_s'].isna().sum()
    # a long interval counts as a gap
    pos2 = pos.copy(); pos2.loc[30:, 't_mono'] += 1.0
    m2 = kinematics(pos2)
    assert np.isnan(m2['vx_px_s'].iloc[30]) and m2['gap'].iloc[30] == 1


def test_geometry_time_series_unwraps_orientation_and_summarises(tmp_path):
    n = 40
    tr = pd.DataFrame(dict(frame_index=range(n), source_frame_index=range(1, n + 1), segment=0, t_mono=np.arange(n) / 30, status=['full'] * n,
                           eccentricity=0.6, aspect_ratio=1.25, major_axis_px=50.0, minor_axis_px=40.0, area_px2=1500.0, perimeter_px=140.0,
                           equiv_diameter_px=43.7, circularity=0.95, solidity=0.98, feret_max_px=51.0, feret_min_px=39.0,
                           orientation_deg=(np.arange(n) * 7.0) % 180.0))
    tr.loc[5, 'status'] = 'absent'
    g = geometry_time_series(tr, um_per_px=2.0)
    assert g['major_axis_um'].iloc[0] == 100.0 and g['area_um2'].iloc[0] == 6000.0
    d = np.diff(g['orientation_unwrapped_deg'])
    assert np.all(np.abs(d) < 90) and g['orientation_unwrapped_deg'].iloc[-1] == pytest.approx(7.0 * (n - 1))
    s = summarise_geometry(g, pd.Series(np.r_[np.zeros(20), np.ones(20)], index=g.index))
    assert s['all']['aspect_ratio']['mean'] == pytest.approx(1.25) and s['all']['major_axis_px']['n'] == 39
    assert 'coils_on' in s and s['coils_on']['area_px2']['n'] == 20 and 0 <= s['all']['orientation_deg']['alignment'] <= 1


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    from experiment_gui.coil_controller import GuiSource
    from experiment_gui.experiment_manager import ExperimentManager
    from experiment_gui.hardware import build_plant
    from experiment_gui.magnetic_field import FieldEstimator
    from experiment_gui.recording import Recorder
    from shared.metadata import default_metadata
    from shared.utilities import TimeBase
    root = tmp_path_factory.mktemp('Experiments')
    rt, plant = build_plant('sim', fps=60.0)
    rt.start()
    src = GuiSource(rt)
    mgr = ExperimentManager(str(root))
    meta = default_metadata(); meta.experiment_id = 'motion'; meta.particle_shape = 'ellipsoidal'
    d = mgr.create(meta)
    rec = Recorder(rt, plant.camera, rt.supervisor, TimeBase.start(), codec='mjpg', container_fps=60, field_estimator=FieldEstimator(meta.coil_config))
    try:
        src.take_control()
        t0 = time.time()
        while plant.feedback.frame_index < 5 and time.time() - t0 < 3:
            time.sleep(0.02)
        x, y = plant.sim.pos
        plant.feedback.select((int(x) - 45, int(y) - 45, 90, 90))
        while plant.feedback.state != 'locked' and time.time() - t0 < 8:
            time.sleep(0.02)
        rec.start(d, mgr)
        time.sleep(0.4)
        src.arm(); src.set_direction(0.0); src.set_duty(0.3)
        time.sleep(0.8)
        src.stop()
        time.sleep(0.4)
        rec.stop()
    finally:
        rt.close()
    return str(root), d


def test_positions_from_live_tracker_and_excitation_alignment(dataset):
    root, d = dataset
    exp = Experiment(d)
    pos = positions_from_experiment(exp, 'auto')                 # no offline track yet -> live tracker positions
    assert pos is not None and 'control.csv' in pos.attrs['source'] and pos['cx_px'].notna().sum() > 20
    m = align_excitation(exp, kinematics(pos))
    assert len(m) == len(exp.frames)
    assert m['excited'].sum() > 5 and (m['ctl_duty_xplus'].fillna(0) > 0).sum() > 5
    assert 'est_i_xplus_a' in m and 'est_b_mag_mT' in m and m['est_b_mag_mT'].where(m['excited'] == 1).dropna().min() > 0
    on = summarise_motion(m[m['excited'] == 1])
    assert on['net_direction_deg'] == pytest.approx(0.0, abs=25) or on['net_direction_deg'] > 335  # pushed toward +x
    assert on['mean_speed_px_s'] > 2          # the simulated push is short; only the direction and non-zero motion are asserted
    assert positions_from_experiment(exp, 'track') is None


def test_motion_and_geometry_tabs_with_export(app, dataset):
    root, d = dataset
    from evaluation_gui.gui import EvalMainWindow
    win = EvalMainWindow([d], root=root)
    win.show()
    try:
        app.processEvents()
        m = win.motion.compute()                                  # live positions
        assert m is not None and 'coils on' in win.motion.summary.toPlainText()
        p = win.motion.export()
        assert p and os.path.isfile(p) and os.path.isfile(os.path.join(d, 'analysis', 'motion_summary.json'))
        assert win.geometry.compute() is None                      # needs a saved track
        # produce a track through the tracking tab, then geometry works and motion prefers the track
        c0 = win.current.control_at_frame(0)
        win.tracking._roi = (int(c0['x_px']) - 45, int(c0['y_px']) - 45, 90, 90)
        win.video.goto(0)
        win.tracking.track_forward()
        t0 = time.time()
        while win.tracking.worker.isRunning() and time.time() - t0 < 60:
            app.processEvents(); time.sleep(0.02)
        app.processEvents()
        assert win.tracking.save()
        g = win.geometry.compute()
        assert g is not None and 'aspect_ratio' in win.geometry.summary.toPlainText()
        pg = win.geometry.export()
        assert pg and os.path.isfile(pg)
        m2 = win.motion.compute()
        assert 'track.csv' in m2.attrs['positions_source']
        js = json.load(open(os.path.join(d, 'analysis', 'motion_summary.json')))
        assert 'summary' in js and 'params' in js
        from shared.data_schema.validate import validate_experiment
        assert validate_experiment(d).ok                           # analysis/ never touches the raw files
    finally:
        win.close()
