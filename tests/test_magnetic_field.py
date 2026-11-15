"""Phase 3: bench table, coil model, COMSOL import, estimator labels, and the electrical / field streams in a recording."""
import csv
import json
import os

import numpy as np
import pytest

from experiment_gui.magnetic_field import BenchTable, ComsolGrid, FieldEstimator, QuadrupoleModel, ThickSolenoid
from shared.metadata import default_metadata


def test_bench_table_loads_and_flags_anomalies():
    bt = BenchTable()
    assert bt.raw['without_core'].shape == (20, 3) and bt.raw['with_core'].shape == (20, 3)
    assert bt.current_a(0.0) == 0.0 and bt.current_a(1.0) == pytest.approx(2.21) and bt.current_a(0.5) == pytest.approx(0.6)
    assert bt.current_a(0.275) == pytest.approx(0.235)                   # linear between 0.25 (0.20 A) and 0.30 (0.27 A)
    assert bt.field_pole_mT(0.3) == pytest.approx(63.0) and bt.field_pole_mT(0.3, core=True) == pytest.approx(385.0)
    assert bt.current_a(2.0) == pytest.approx(2.21)                      # clipped at the table end
    # the with-core current column has two entries (0.5 A, 0.9 A at duties 0.05, 0.10) above later values
    assert len(bt.anomalies) == 2 and all('with_core: current' in a for a in bt.anomalies)
    assert bt.current_a(0.05, core=True) < 0.12                          # anomalies excluded from the interpolation
    d = bt.describe()
    assert d['field_unit'] == 'mT' and len(d['sha256']) == 64 and d['anomalies']


def test_thick_solenoid_matches_a1_analytical_and_behaves_physically():
    sol = ThickSolenoid(5.0, 15.0, 38.0, 790)
    # same formula as magnetic force analysis/a1_analytical.py: B(centre) for 790 turns at 2 A
    import importlib.util
    spec = importlib.util.spec_from_file_location('a1', os.path.join(os.path.dirname(__file__), '..', 'magnetic force analysis', 'a1_analytical.py'))
    a1 = importlib.util.module_from_spec(spec)
    import matplotlib
    matplotlib.use('Agg')
    spec.loader.exec_module(a1)
    assert sol.b_axis_mT(0.0, 2.0) == pytest.approx(a1.B_axis(0.0, 790, 2.0) * 1e3, rel=1e-9)
    assert sol.b_axis_mT(7.0, 2.0) == pytest.approx(a1.B_axis(0.007, 790, 2.0) * 1e3, rel=1e-9)
    assert 20 < sol.b_axis_mT(0.0, 2.0) < 60                             # tens of mT at the centre of an air coil
    assert sol.b_from_pole_mT(0.0, 1.0) > sol.b_from_pole_mT(10.0, 1.0) > sol.b_from_pole_mT(30.0, 1.0) > 0
    assert sol.b_from_pole_mT(10.0, 2.0) == pytest.approx(2 * sol.b_from_pole_mT(10.0, 1.0))


def test_quadrupole_superposition_and_gradient():
    m = default_metadata().coil_config
    sol = ThickSolenoid(5.0, 15.0, 38.0, 790)
    q = QuadrupoleModel(sol, [dict(name=c.name, axis=c.axis, pole_face_to_centre_mm=10.0) for c in m.coils])
    # one coil: field along its axis into the workspace, larger closer to that coil
    b = q.field_mT([0.0, 0.0], {'xplus': 1.0})
    assert b[0] > 0 and b[1] == 0
    assert q.field_mT([-3.0, 0.0], {'xplus': 1.0})[0] > b[0] > q.field_mT([3.0, 0.0], {'xplus': 1.0})[0]
    # opposite coils with equal current cancel at the centre; gradient does not
    assert np.allclose(q.field_mT([0.0, 0.0], {'xplus': 1.0, 'xminus': 1.0}), 0.0, atol=1e-9)
    J = q.gradient_mT_per_mm([0.0, 0.0], {'xplus': 1.0, 'xminus': 1.0})
    assert J[0, 0] < 0 and abs(J[1, 1]) < 1e-9                           # Bx decreases toward +x (pull toward the x+ coil is -dBx/dx... sign per convention)
    assert abs(J[0, 0]) > abs(q.gradient_mT_per_mm([0.0, 0.0], {'xplus': 1.0})[0, 0])   # two coils: steeper than one


def test_comsol_grid_import_recovers_a_linear_field(tmp_path):
    xs = np.linspace(-20, 20, 21)
    rows = []
    for x in xs:
        for y in xs:
            rows.append((x * 1e-3, y * 1e-3, 0.0, (0.010 + 0.0005 * x) , (0.0002 * y), 0.0))   # T, x in m
    p = tmp_path / 'xplus.txt'
    with open(p, 'w') as f:
        f.write('% Model: quadrupole\n% x  y  z  Bx  By  Bz  (m, T) at 1 A\n')
        for r in rows:
            f.write(' '.join(f'{v:.6e}' for v in r) + '\n')
    g = ComsolGrid(str(p), export_current_a=1.0, length_unit='m', field_unit='T', coil_name='xplus')
    b = g.field_mT([2.0, 3.0], 1.0)
    assert b[0] == pytest.approx(10.0 + 0.5 * 2.0, abs=1e-6) and b[1] == pytest.approx(0.2 * 3.0, abs=1e-6)
    assert np.allclose(g.field_mT([2.0, 3.0], 2.0), 2 * b)
    J = g.gradient_mT_per_mm([2.0, 3.0], 1.0)
    assert J[0, 0] == pytest.approx(0.5, abs=1e-6) and J[1, 1] == pytest.approx(0.2, abs=1e-6)
    assert g.describe()['points'] == 441


def test_estimator_records_are_labelled_estimates():
    meta = default_metadata()
    est = FieldEstimator(meta.coil_config, method='coil_model')
    duties = dict(xplus=0.3, xminus=0.0, yplus=0.0, yminus=0.0)
    e = est.electrical_record(duties)
    assert e['currents_a']['xplus'] == pytest.approx(0.27) and e['currents_a']['yplus'] == 0.0
    assert e['is_measured'] is False and 'estimate' in e['current_source'] and 'without core' in e['current_source']
    assert e['voltages_v'] is None and 'not available' in e['voltage_source']
    f = est.field_record(duties)
    assert f['is_measured'] is False and f['method'] == 'coil_model' and f['point'] == 'dish centre'
    assert f['bx_mT'] > 0 and f['by_mT'] == 0 and f['b_mag_mT'] == pytest.approx(f['bx_mT'])
    # with a pixel calibration the point moves with the particle
    est2 = FieldEstimator(meta.coil_config, method='bench_table_scaled', pixel_size_um=5.0, supply_voltage_v=12.0)
    f2 = est2.field_record(duties, pos_img=(640 / 2 + 100, 480 / 2))      # 100 px right of centre = +0.5 mm
    assert f2['point'].startswith('particle') and f2['x_mm'] == pytest.approx(0.5) and f2['y_mm'] == 0.0
    assert 'bench_table_v1' in f2['model_version'] and f2['bx_mT'] > f['bx_mT'] * 0   # positive, scaled table value
    e2 = est2.electrical_record(duties)
    assert e2['voltages_v']['xplus'] == pytest.approx(3.6) and 'operator-observed' in e2['voltage_source']
    erow, frow = est2.rows('1.0000', '2026-11-14T00:00:00.000+00:00', 0, duties, None)
    assert len(erow) == 15 and len(frow) == 18 and erow[-1] == 0 and frow[-1] == 0
    d = est2.describe()
    assert d['is_measured'] is False and d['bench_table']['anomalies'] and d['coil_model']['assumptions']
    with pytest.raises(ValueError):
        FieldEstimator(meta.coil_config, method='comsol')


def test_recording_writes_electrical_and_field_streams(tmp_path):
    import time
    from experiment_gui.coil_controller import GuiSource
    from experiment_gui.experiment_manager import ExperimentManager
    from experiment_gui.hardware import build_plant
    from experiment_gui.recording import Recorder
    from shared.data_schema import FILES
    from shared.metadata import ExperimentMetadata
    from shared.utilities import TimeBase
    rt, plant = build_plant('sim', fps=60.0)
    rt.start()
    src = GuiSource(rt)
    tb = TimeBase.start()
    mgr = ExperimentManager(str(tmp_path / 'E'))
    meta = default_metadata()
    meta.experiment_id = 'field'
    d = mgr.create(meta)
    est = FieldEstimator(meta.coil_config, method='coil_model')
    rec = Recorder(rt, plant.camera, rt.supervisor, tb, codec='mjpg', container_fps=60, field_estimator=est)
    try:
        src.take_control(); rec.start(d, mgr); src.arm(); src.set_direction(0.0); src.set_duty(0.3)
        time.sleep(0.8)
        src.stop(); st = rec.stop()
    finally:
        rt.close()
    for k in ('electrical', 'field'):
        assert os.path.isfile(os.path.join(d, FILES[k])), k
    el = list(csv.DictReader(open(os.path.join(d, FILES['electrical']))))
    fi = list(csv.DictReader(open(os.path.join(d, FILES['field']))))
    ct = list(csv.DictReader(open(os.path.join(d, FILES['control']))))
    assert len(el) == len(fi) == len(ct) > 10                            # one estimate per control tick, same stamps
    assert [r['t_mono'] for r in el] == [r['t_mono'] for r in ct] == [r['t_mono'] for r in fi]
    on = [r for r in el if float(r['duty_xplus']) > 0.1]                  # duty ramps at DUTY_SLEW, so check the table mapping row by row
    bt = est.bench
    assert on and all(abs(float(r['i_xplus_a']) - bt.current_a(float(r['duty_xplus']))) < 1e-3 for r in on)
    assert all(r['is_measured'] == '0' for r in el)
    fon = [r for r in fi if float(r['bx_mT']) > 0]
    assert fon and all(r['method'] == 'coil_model' and r['is_measured'] == '0' for r in fi)
    m = ExperimentMetadata.load(os.path.join(d, FILES['experiment']))
    assert m.field_model['method'] == 'coil_model' and m.field_model['is_measured'] is False
    assert st['rows']['field'] == len(fi)
