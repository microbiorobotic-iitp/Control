"""Phase 8: regression with confidence intervals, episodes, angular comparison, comparison table / stats, exports and reports."""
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

from evaluation_gui.comparison import experiment_table, group_stats  # noqa: E402
from evaluation_gui.experiment_loader import Experiment  # noqa: E402
from evaluation_gui.export import export_experiment_csvs, write_comparison_report, write_experiment_report  # noqa: E402
from evaluation_gui.magnetic_analysis import ANALYSES, angular_comparison, episodes, fit, frame_table, run_analysis  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_fits_recover_known_relations_with_confidence_intervals():
    rng = np.random.default_rng(1)
    x = np.linspace(0.1, 1.0, 40)
    y = 2.0 + 5.0 * x + rng.normal(0, 0.2, 40)
    r = fit(x, y, 'linear')
    a, b = r['coefficients']['a (intercept)'], r['coefficients']['b (slope)']
    assert a['ci95'][0] < 2.0 < a['ci95'][1] and b['ci95'][0] < 5.0 < b['ci95'][1] and r['r2'] > 0.95 and r['n'] == 40
    assert 'not physical constants' in r['disclaimer'] and len(r['residuals']) == 40 and len(r['band']['x']) == 60
    yp = 3.0 * x ** 2.0 * np.exp(rng.normal(0, 0.05, 40))
    rp = fit(x, yp, 'power')
    n = rp['coefficients']['n (exponent)']
    assert n['ci95'][0] < 2.0 < n['ci95'][1] and abs(rp['coefficients']['k']['value'] - 3.0) < 0.5
    rq = fit(x, 1 + 2 * x + 3 * x ** 2, 'quadratic')
    assert rq['coefficients']['c (x^2)']['value'] == pytest.approx(3.0, abs=1e-6) and rq['r2'] == pytest.approx(1.0)
    rpr = fit(x, 4 * x, 'proportional')
    assert rpr['coefficients']['b (slope through origin)']['value'] == pytest.approx(4.0)
    assert 'error' in fit([1, 2], [1, 2], 'linear')
    assert 'error' in fit([0, 1, 2], [1, 2, 3], 'power') or fit([0, 1, 2], [1, 2, 3], 'power')['n'] == 2


def test_episodes_and_angular_comparison():
    n = 120
    t = np.arange(n) / 30
    ex = np.zeros(n, int); ex[20:50] = 1; ex[80:110] = 1
    seg = np.zeros(n, int)
    x = np.cumsum(np.where(ex == 1, 1.0, 0.0)) + 100       # moves +x 1 px/frame while on
    m = pd.DataFrame(dict(frame_index=np.arange(n), source_frame_index=np.arange(n) + 1, segment=seg, t_mono=t, detected=1, x_px=x, y_px=200.0,
                          speed_px_s=np.where(ex == 1, 30.0, 0.0), accel_px_s2=0.0, excited=ex, ctl_pwm_mag=np.where(ex == 1, 0.2, 0.0),
                          ctl_dir_sp=0.0, est_b_mag_mT=np.where(ex == 1, 0.5, 0.0), est_grad_bmag_mT_mm=0.01, est_i_total_a=np.where(ex == 1, 0.14, 0.0)))
    ep = episodes(m)
    assert len(ep) == 2 and list(ep['frame_start']) == [20, 80] and ep['frames'].tolist() == [30, 30]
    assert ep['mean_speed_px_s'].tolist() == [30.0, 30.0] and ep['ctl_pwm_mag'].tolist() == pytest.approx([0.2, 0.2]) and ep['ctl_pwm_max'].tolist() == pytest.approx([0.2, 0.2])
    assert ep['net_displacement_px'].iloc[0] == pytest.approx(29.0) and ep['motion_direction_deg'].iloc[0] == pytest.approx(0.0)
    assert ep['direction_error_deg'].iloc[0] == pytest.approx(0.0) and ep['est_b_mag_mT'].iloc[0] == pytest.approx(0.5)
    a = angular_comparison([0, 90, 180, 270, 0], [10, 80, 190, 260, 350])
    assert a['n'] == 5 and abs(a['mean_error_deg']) < 5 and a['within_30deg'] == 1.0 and 0 < a['circular_std_deg'] < 30
    r = run_analysis('G field direction vs trajectory', m, ep)
    assert r['kind'] == 'angular' and r['result']['n'] == 2
    r = run_analysis('H response under excitation sequences', m, ep)
    assert r['kind'] == 'sequence' and r['result']['n'] == 2
    r = run_analysis('F PWM duty vs response (speed)', m, ep)
    assert 'error' in r['result']                              # only two identical points: not enough for a fit


@pytest.fixture(scope='module')
def datasets(tmp_path_factory):
    """Three simulator pulses at duties 0.15 / 0.25 / 0.35 in +x, recorded as separate experiments with estimates + a track for one."""
    from experiment_gui.coil_controller import GuiSource
    from experiment_gui.experiment_manager import ExperimentManager
    from experiment_gui.hardware import build_plant
    from experiment_gui.magnetic_field import FieldEstimator
    from experiment_gui.recording import Recorder
    from shared.metadata import default_metadata
    from shared.utilities import TimeBase
    import config as C
    root = tmp_path_factory.mktemp('Experiments')
    dirs = []
    old_slew = C.DUTY_SLEW
    C.DUTY_SLEW = 5.0                      # crisp steps, as protocol.py does (the default 0.3/s would ramp through the whole pulse)
    for duty in (0.15, 0.25, 0.35):
        rt, plant = build_plant('sim', fps=60.0)
        rt.start()
        src = GuiSource(rt)
        mgr = ExperimentManager(str(root))
        meta = default_metadata(); meta.experiment_id = f'cmp_u{duty:.2f}'; meta.particle_id = 'SIMP'; meta.particle_shape = 'ellipsoidal'
        d = mgr.create(meta)
        json.dump(dict(protocol='test', case=dict(id=f'step_d000_u{duty:.2f}_r1', type='step', direction_deg=0.0, duty=duty, rep=1)), open(os.path.join(d, 'protocol.json'), 'w'))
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
            time.sleep(0.3)
            src.arm(); src.set_direction(0.0); src.set_duty(duty)
            time.sleep(0.9)
            src.stop(); time.sleep(0.3)
            rec.stop()
        finally:
            rt.close()
        dirs.append(d)
    C.DUTY_SLEW = old_slew
    return str(root), dirs


def test_frame_table_episodes_and_comparison_on_recordings(datasets):
    root, dirs = datasets
    exps = [Experiment(d, check_hashes=False) for d in dirs]
    m = frame_table(exps[1])
    ep = episodes(m)
    assert len(ep) >= 1 and ep['ctl_pwm_max'].iloc[0] == pytest.approx(0.25, abs=0.01) and ep['ctl_pwm_mag'].iloc[0] > 0.2 and ep['est_b_mag_mT'].iloc[0] > 0
    assert m.attrs['field_method'] == 'coil_model'
    t = experiment_table(exps)
    assert len(t) == 3 and list(t['case_duty']) == [0.15, 0.25, 0.35] and t['episodes'].min() >= 1
    assert t['mean_speed_px_s'].is_monotonic_increasing                          # more duty -> faster (simulator)
    assert (t['est_i_total_a'].diff().dropna() > 0).all() and (t['est_b_mag_mT'].diff().dropna() > 0).all()
    s = group_stats(t, 'case_duty', 'mean_speed_px_s')
    assert len(s) == 3 and s['n'].tolist() == [1, 1, 1]
    te = experiment_table(exps, per_episode=True)
    assert len(te) >= 3 and 'episode' in te
    # a cross-experiment fit: duty vs speed over the three experiments
    r = fit(t['ctl_pwm_mag'], t['mean_speed_px_s'], 'linear')
    assert 'coefficients' in r and r['n'] == 3


def test_exports_and_reports(app, datasets):
    root, dirs = datasets
    from evaluation_gui.gui import EvalMainWindow
    win = EvalMainWindow(dirs, root=root)
    win.show()
    try:
        app.processEvents()
        win.exp_list.list.setCurrentRow(2); app.processEvents()
        exp = win.current
        # correlation tab on one experiment: sequence (H) works, xy with one pulse reports the point shortage
        win.correlation.analysis.setCurrentText('H response under excitation sequences')
        r = win.correlation.run()
        assert r['kind'] == 'sequence' and r['result']['n'] >= 1
        win.correlation.analysis.setCurrentText('F PWM duty vs response (speed)'); win.correlation.level.setCurrentText('frames')
        win.correlation.analysis.setCurrentText('custom')
        win.correlation.xvar.setCurrentIndex(win.correlation.xvar.findData('ctl_pwm_mag')); win.correlation.yvar.setCurrentIndex(win.correlation.yvar.findData('speed_px_s'))
        win.correlation.level.setCurrentText('frames')
        r = win.correlation.run()
        assert r['kind'] == 'xy' and 'coefficients' in r['result'] and r['result']['n'] > 20
        figs = win.correlation.export()
        assert figs and all(os.path.isfile(f) for f in figs)
        # export tab
        out = win.export_tab.export_csvs()
        assert 'motion' in out and 'episodes' in out and 'fits' in out and os.path.isfile(out['fits'])
        fits = json.load(open(out['fits']))
        assert set(fits) == set(ANALYSES)
        p = win.export_tab.write_report()
        assert p and os.path.isfile(p)
        txt = open(p).read()
        assert '# Experiment report' in txt and 'Pulses' in txt and 'not physical constants' in txt and 'Protocol case' in txt
        assert os.path.isfile(os.path.join(exp.path, 'analysis', 'figures', 'motion.png')) and os.path.isfile(os.path.join(exp.path, 'analysis', 'figures', 'motion.svg'))
        # comparison tab across the three experiments
        t = win.comparison.build()
        assert t is not None and len(t) == 3 and win.comparison.table.rowCount() == 3
        win.comparison.group.setCurrentText('case_duty'); win.comparison.metric.setCurrentText('mean_speed_px_s')
        s = win.comparison.stats()
        assert len(s) == 3
        win.comparison.plot()
        out_dir = os.path.join(root, 'comparison_out')
        rp = win.comparison.export(out_dir)
        assert rp and os.path.isfile(rp) and os.path.isfile(os.path.join(out_dir, 'comparison_table.csv')) and os.path.isfile(os.path.join(out_dir, 'comparison_stats.csv'))
        assert '# Comparison report' in open(rp).read()
        # raw data untouched
        from shared.data_schema.validate import validate_experiment
        assert all(validate_experiment(d).ok for d in dirs)
    finally:
        win.close()
