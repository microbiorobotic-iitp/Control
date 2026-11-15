"""Phase 6: calibration, geometry, offline tracking with correction, and the GUI tabs (offscreen)."""
import json
import math
import os
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt5')
from PyQt5.QtWidgets import QApplication  # noqa: E402

from evaluation_gui.calibration import CalibrationLibrary, PixelCalibration  # noqa: E402
from evaluation_gui.experiment_loader import Experiment  # noqa: E402
from evaluation_gui.particle_detection import classify_notes, detect_contours, geometry, prep_gray  # noqa: E402
from evaluation_gui.particle_tracking import OfflineTracker  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    """A recorded simulator experiment in which the particle moves (velocity mode), with a pause."""
    from experiment_gui.coil_controller import GuiSource
    from experiment_gui.experiment_manager import ExperimentManager
    from experiment_gui.hardware import build_plant
    from experiment_gui.recording import Recorder
    from shared.metadata import default_metadata
    from shared.utilities import TimeBase
    root = tmp_path_factory.mktemp('Experiments')
    rt, plant = build_plant('sim', fps=60.0)
    rt.start()
    src = GuiSource(rt)
    mgr = ExperimentManager(str(root))
    meta = default_metadata(); meta.experiment_id = 'track'; meta.particle_shape = 'ellipsoidal'
    d = mgr.create(meta)
    rec = Recorder(rt, plant.camera, rt.supervisor, TimeBase.start(), codec='mjpg', container_fps=60)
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
        src.arm(); src.set_mode('velocity'); src.set_direction(0.0); src.set_speed(40.0)
        time.sleep(1.0)
        rec.pause(); time.sleep(0.15); rec.resume()
        time.sleep(0.6)
        src.stop(); rec.stop()
    finally:
        rt.close()
    return str(root), d


def test_pixel_calibration_math_and_io(tmp_path):
    cal = PixelCalibration.from_points((100.0, 100.0), (300.0, 100.0), 500.0, optical_config='test optics', frame_index=3)
    assert cal.um_per_px == pytest.approx(2.5) and cal.px_per_um == pytest.approx(0.4)
    assert cal.sigma_um_per_px == pytest.approx(2.5 * math.sqrt(2) * 0.5 / 200.0)
    cal2 = PixelCalibration.from_points((0, 0), (0, 100), 250.0, distance_sigma_um=5.0)
    assert cal2.relative_uncertainty == pytest.approx(math.hypot(math.sqrt(2) * 0.5 / 100, 0.02))
    with pytest.raises(ValueError):
        PixelCalibration.from_points((0, 0), (1, 0), 10.0)
    with pytest.raises(ValueError):
        PixelCalibration.from_points((0, 0), (10, 0), 0.0)
    p = tmp_path / 'analysis' / 'calibration.json'
    cal.save(str(p))
    c3 = PixelCalibration.load(str(p))
    assert c3.um_per_px == cal.um_per_px and c3.optical_config == 'test optics' and 'um/px' in c3.describe()
    d = json.load(open(p))
    assert d['units'].startswith('um_per_px') and d['relative_uncertainty'] == pytest.approx(cal.relative_uncertainty)
    lib = CalibrationLibrary(str(tmp_path))
    assert lib.names() == []
    lib.save('4x / usb scope', cal)
    assert lib.names() == ['4x_usb_scope'] and lib.load('4x_usb_scope').um_per_px == pytest.approx(2.5)


def test_geometry_on_synthetic_shapes():
    img = np.full((300, 400), 200, np.uint8)
    cv2.circle(img, (100, 150), 30, 50, -1)                          # dark disc r=30
    cv2.ellipse(img, (280, 150), (50, 20), 30, 0, 360, 50, -1)        # dark ellipse a=50 b=20 at 30 deg (cv2 angle, y down)
    cs = detect_contours(prep_gray(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)), min_area=50)
    assert len(cs) == 2
    gs = sorted((geometry(c, um_per_px=2.0) for c in cs), key=lambda g: g['cx_px'])
    disc, ell = gs
    assert disc['cx_px'] == pytest.approx(100, abs=1) and disc['cy_px'] == pytest.approx(150, abs=1)
    assert disc['equiv_diameter_px'] == pytest.approx(60, rel=0.05) and disc['circularity'] > 0.9 and disc['aspect_ratio'] < 1.1
    assert disc['feret_max_px'] == pytest.approx(60, rel=0.06) and disc['feret_min_px'] == pytest.approx(60, rel=0.06)
    assert disc['equiv_diameter_um'] == pytest.approx(disc['equiv_diameter_px'] * 2) and disc['area_um2'] == pytest.approx(disc['area_px2'] * 4)
    assert ell['major_axis_px'] == pytest.approx(100, rel=0.07) and ell['minor_axis_px'] == pytest.approx(40, rel=0.1)
    assert ell['aspect_ratio'] == pytest.approx(2.5, rel=0.12) and ell['eccentricity'] == pytest.approx(math.sqrt(1 - 0.16), rel=0.05)
    assert ell['orientation_deg'] == pytest.approx(150.0, abs=4)      # cv2 angle 30 deg with y down = 150 deg CCW for a viewer
    assert ell['feret_max_px'] == pytest.approx(100, rel=0.07) and ell['feret_min_px'] == pytest.approx(40, rel=0.1)
    assert ell['solidity'] > 0.95
    n = classify_notes('spherical', disc)
    assert n['sphere_volume_um3_MODEL'] == pytest.approx(math.pi / 6 * disc['equiv_diameter_um'] ** 3) and 'assumes' in n['sphere_volume_note']
    assert 'third_axis_note' in classify_notes('ellipsoidal', ell) and 'contour_note' in classify_notes('irregular', ell)
    # ROI restricts detection; bright-object mode
    assert len(detect_contours(prep_gray(img), roi=(40, 100, 120, 100), min_area=50)) == 1
    assert len(detect_contours(prep_gray(255 - img), dark=False, min_area=50)) == 2


def test_offline_tracker_follows_the_recorded_particle_and_supports_correction(dataset):
    root, d = dataset
    exp = Experiment(d)
    ctl = exp.control
    assert ctl['x_px'].notna().sum() > 20
    tr = OfflineTracker(exp, um_per_px=None, learn_frames=10)
    # seed from the live tracker's position on frame 0
    c0 = exp.control_at_frame(0)
    x, y = float(c0['x_px']), float(c0['y_px'])
    n = tr.reseed(0, (int(x) - 45, int(y) - 45, 90, 90))
    assert n == tr.n
    df = tr.dataframe()
    cov = tr.coverage()
    assert cov['tracked'] >= 0.95 * cov['frames'] and cov['manual_seeds'] == 1
    assert df['status'].iloc[0] == 'manual' and df['manual'].iloc[0] == 1
    assert list(df['frame_index']) == list(range(tr.n)) and df['t_mono'].is_monotonic_increasing
    # positions agree with the live tracker that ran during the recording (same frames)
    err = []
    for i in range(0, tr.n, 3):
        c = exp.control_at_frame(i)
        r = df.iloc[i]
        if c is not None and c['x_px'] == c['x_px'] and r['cx_px'] == r['cx_px']:
            err.append(math.hypot(r['cx_px'] - c['x_px'], r['cy_px'] - c['y_px']))
    assert len(err) > 10 and np.median(err) < 3.0, (len(err), np.median(err))
    # geometry of the synthetic particle: ellipse radius 25 x 21 px
    full = df[df['status'] == 'full']
    assert full['major_axis_px'].median() == pytest.approx(50, rel=0.12) and full['aspect_ratio'].median() == pytest.approx(25 / 21.25, rel=0.1)
    assert full['circularity'].median() > 0.8
    # the particle moved (velocity mode toward +x)
    assert df['cx_px'].iloc[-1] - df['cx_px'].iloc[0] > 20
    # correction: clear from the middle, reseed there, rows after are rewritten, rows before kept
    mid = tr.n // 2
    before = df['cx_px'].iloc[mid - 1]
    tr.clear_from(mid)
    assert tr.coverage()['tracked'] < cov['tracked'] and (mid - 1) in tr.rows and mid not in tr.rows
    cm = exp.control_at_frame(mid)
    tr.reseed(mid, (int(cm['x_px']) - 45, int(cm['y_px']) - 45, 90, 90))
    df2 = tr.dataframe()
    assert df2['cx_px'].iloc[mid - 1] == before and df2['status'].iloc[mid] == 'manual' and tr.coverage()['manual_seeds'] == 2
    # save: analysis/track.csv + meta + contours; raw files untouched
    from shared.data_schema.validate import validate_experiment
    p = tr.save(calibration=None, shape='ellipsoidal')
    assert os.path.isfile(p) and os.path.isfile(os.path.join(d, 'analysis', 'track_meta.json'))
    meta = json.load(open(os.path.join(d, 'analysis', 'track_meta.json')))
    assert meta['coverage']['manual_seeds'] == 2 and meta['particle_shape_initial'] == 'ellipsoidal'
    rep = validate_experiment(d)
    assert rep.ok, rep.text()                                            # analysis/ is a sub-directory: raw manifest still matches
    loaded = OfflineTracker.load_csv(d)
    assert len(loaded) == tr.n and (loaded['cx_um'].isna().all())
    # with a calibration the um columns are filled
    tr.um_per_px = 2.0
    tr.reseed(0, (int(x) - 45, int(y) - 45, 90, 90), end_frame=5)
    r0 = tr.rows[0]
    assert r0['cx_um'] == pytest.approx(r0['cx_px'] * 2.0) and r0['major_axis_um'] == pytest.approx(r0['major_axis_px'] * 2.0)


def test_calibration_and_tracking_tabs_in_the_gui(app, dataset):
    root, d = dataset
    from evaluation_gui.gui import EvalMainWindow
    win = EvalMainWindow([d], root=root)
    win.show()
    try:
        app.processEvents()
        assert win.current is not None and win.video.n > 10
        # calibration via two picked points on the frame
        cal_tab = win.calibration
        cal_tab.pick_btn.setChecked(True)
        assert win.video.view.mode == 'point'
        win.video.view.pointClicked.emit(100.0, 100.0)
        win.video.view.pointClicked.emit(300.0, 100.0)
        assert not cal_tab.pick_btn.isChecked() and win.video.view.mode == 'none'
        cal_tab.dist.setValue(500.0)
        cal = cal_tab.compute()
        assert cal is not None and cal.um_per_px == pytest.approx(2.5)
        cal_tab.save_to_experiment()
        assert os.path.isfile(os.path.join(d, 'analysis', 'calibration.json'))
        cal_tab.lib_name.setText('sim optics'); cal_tab.save_to_library()
        assert 'sim_optics' in cal_tab.library.names()
        assert win.tracking.cal is cal                                   # calibration propagates to the tracking tab
        # tracking: box on frame 0 around the live-tracked position, track forward, save
        c0 = win.current.control_at_frame(0)
        win.video.goto(0)
        win.tracking.select_btn.setChecked(True)
        assert win.video.view.mode == 'box'
        win.video.view.boxSelected.emit(int(c0['x_px']) - 45, int(c0['y_px']) - 45, 90, 90)
        assert win.tracking._roi is not None and not win.tracking.select_btn.isChecked()
        win.tracking.track_forward()
        t0 = time.time()
        while win.tracking.worker.isRunning() and time.time() - t0 < 60:
            app.processEvents(); time.sleep(0.02)
        app.processEvents()
        cov = win.tracking.tracker.coverage()
        assert cov['tracked'] >= 0.95 * cov['frames']
        win.video.goto(5)
        app.processEvents()
        rows = {win.tracking.table.item(i, 0).text(): win.tracking.table.item(i, 1).text() for i in range(win.tracking.table.rowCount())}
        assert 'equiv_diameter_um' in rows and 'third_axis_note' in rows and rows['status'] in ('full', 'partial')
        p = win.tracking.save()
        assert p and os.path.isfile(p)
        meta = json.load(open(os.path.join(d, 'analysis', 'track_meta.json')))
        assert meta['um_per_px'] == pytest.approx(2.5) and meta['calibration']['optical_config'] == ''
        # overlay draws on the displayed frame without error
        img = win.video.frame_bgr.copy()
        win.tracking.overlay(img, 5)
        assert not np.array_equal(img, win.video.frame_bgr)
        # reopening the experiment reloads calibration and track
        win.show_experiment(win.current)
        assert win.calibration.cal is not None and win.tracking.tracker.coverage()['tracked'] > 10
    finally:
        win.close()
