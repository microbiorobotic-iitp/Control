"""Evaluation GUI screenshots on the PDMS_MAG1 datasets (all plots in the report's PDMS chapter come from here).

Writes analysis/ outputs (offline track, calibration) next to the raw data, as the GUI does; raw files are untouched.
"""
import glob, os, sys, time
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
ROOT = '/home/lochan/btp/biobr/Control'
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, 'docs/report/figures')
EXP = os.path.join(ROOT, 'Experiments')
RUN2 = os.path.join(EXP, '20261204_105118_protocol_PDMS_MAG1')     # main characterisation, 1.5 s pulses
RUN4 = os.path.join(EXP, '20261204_110739_protocol_PDMS_MAG1')     # 3 s pulses (restoring well)
RUN6 = os.path.join(EXP, '20261204_112910_protocol_PDMS_MAG1')     # reference repeat 38 min later (drift)

import pandas as pd
from PyQt5.QtWidgets import QApplication
app = QApplication([])
from shared.utilities.qt_theme import apply_theme
apply_theme(app, 'light')
from evaluation_gui.gui import EvalMainWindow
from evaluation_gui.calibration.calibration import PixelCalibration


def pump(s=0.3):
    t = time.time()
    while time.time() - t < s:
        app.processEvents(); time.sleep(0.01)


def dirs_of(run):
    return sorted(d for d in glob.glob(os.path.join(run, '*')) if os.path.isfile(os.path.join(d, 'experiment.json')))


def open_window(run):
    w = EvalMainWindow(dirs_of(run), root=EXP)
    w.resize(1500, 900); w.show(); pump(0.8)
    return w


def select(w, suffix):
    ds = dirs_of_window(w)
    i = [k for k, d in enumerate(ds) if d.endswith(suffix)][0]
    w.exp_list.list.setCurrentRow(i); pump(0.6)
    return ds[i]


def dirs_of_window(w):
    return [e.path for e in w.exps]


def apply_cal(w, cal):
    w.calibration.cal = cal; w.calibration._show(); w.calibration.calibrationChanged.emit(cal); pump(0.2)


def shot(w, name, tab=None, widget=None, settle=0.6):
    if tab is not None:
        w.tabs.setCurrentIndex(TAB(w)[tab])
    pump(settle)
    (widget or w).grab().save(os.path.join(OUT, name))
    print('saved', name)


def TAB(w):
    return {w.tabs.tabText(i): i for i in range(w.tabs.count())}


def track(w, d):
    """Offline-track the selected experiment through the Tracking tab's tracker, seeded on the live tracker's first position."""
    from evaluation_gui.particle_tracking.offline_tracker import OfflineTracker
    c = pd.read_csv(os.path.join(d, 'control.csv')).dropna(subset=['x_px'])
    x0, y0 = c[['x_px', 'y_px']].iloc[0]
    tr = OfflineTracker(w.current, learn_frames=10)
    tr.reseed(0, (int(x0) - 25, int(y0) - 25, 50, 50))
    tr.save(d, shape='spherical')
    w.show_experiment(w.current); pump(0.6)
    print('tracked', os.path.basename(d), tr.coverage())


# ------------------------------------------------------------------------------------------------- run 2
w = open_window(RUN2)
case = select(w, 'step_d000_u0.60_r1')
track(w, case)
# calibration from the operator-stated field width: 14 mm across the full 640 px frame
T = TAB(w)
w.tabs.setCurrentIndex(T['Calibration']); pump()
w.calibration.points = [(0.0, 240.0), (640.0, 240.0)]
w.calibration.pts_label.setText('P1 (0, 240)  P2 (640, 240): full frame width, 640.0 px')
w.calibration.dist.setValue(14000.0)
w.calibration.dist_sigma.setValue(0.0)
w.calibration.optics.setText('USB microscope, full field 14 mm wide (operator-stated)')
cal = w.calibration.compute()
w.calibration.lib_name.setText('usb_microscope_14mm')
w.calibration.save_to_library()
print('calibration', cal.describe())
w.video.slider.setValue(int(w.video.slider.maximum() * 0.45)); pump(0.4)
shot(w, 'pdms_eval_calibration.png', 'Calibration')
shot(w, 'pdms_eval_video.png', 'Video')
w.video.slider.setValue(int(w.video.slider.maximum() * 0.5)); pump(0.4)
shot(w, 'pdms_eval_tracking.png', 'Tracking')
w.tabs.setCurrentIndex(T['Motion']); pump(); apply_cal(w, cal); w.motion.compute()
shot(w, 'pdms_eval_motion.png', 'Motion')
w.tabs.setCurrentIndex(T['Geometry']); pump(); w.geometry.compute()
shot(w, 'pdms_eval_geometry.png', 'Geometry')

# correlation on the ramp case: duty vs speed, frame level, power fit
select(w, 'ramp_d000_u1.00') if any(d.endswith('ramp_d000_u1.00') for d in dirs_of_window(w)) else None
ramps = [d for d in dirs_of_window(w) if '_ramp_' in d]
if ramps:
    select(w, os.path.basename(ramps[0])[-15:])
    apply_cal(w, cal)
    cr = w.correlation
    w.tabs.setCurrentIndex(T['Correlation']); pump()
    cr.analysis.setCurrentText('custom'); cr.level.setCurrentText('frames')
    cr.xvar.setCurrentIndex(cr.xvar.findData('ctl_pwm_mag')); cr.yvar.setCurrentIndex(cr.yvar.findData('speed_um_s') if cr.yvar.findData('speed_um_s') >= 0 else cr.yvar.findData('speed_px_s'))
    cr.model.setCurrentText('power')
    r = cr.run(); print('correlation', r.get('kind'), {k: v for k, v in (r.get('result') or {}).items() if k in ('n', 'r2')})
    shot(w, 'pdms_eval_correlation.png', 'Correlation')

# comparison: every run-2 experiment, mean / peak speed vs duty, one series per direction
w.tabs.setCurrentIndex(T['Comparison']); pump(); apply_cal(w, cal)
cp = w.comparison
cp.build(); pump(0.5)
cp.group.setCurrentText('case_duty'); cp.metric.setCurrentText('mean_speed_um_s'); cp.xaxis.setCurrentText('case_duty'); cp.series.setCurrentText('case_direction_deg')
cp.stats(); cp.plot(); shot(w, 'pdms_eval_comparison_mean.png', 'Comparison')
cp.metric.setCurrentText('peak_speed_um_s'); cp.stats(); cp.plot(); shot(w, 'pdms_eval_comparison_peak.png', 'Comparison')
cp.export(os.path.join(RUN2, 'comparison'))
select(w, 'step_d000_u0.60_r1')
w.export_tab.export_csvs(); w.export_tab.write_report()
shot(w, 'pdms_eval_export.png', 'Export')
shot(w, 'pdms_eval_recording.png', 'Recording')
shot(w, 'pdms_eval_metadata.png', 'Metadata')
shot(w, 'pdms_eval_integrity.png', 'Integrity')
w.close(); pump(0.3)

# ------------------------------------------------------------------------------------------------- run 4: 3 s pushes
w = open_window(RUN4)
case = select(w, 'step_d000_u0.80_r1')
track(w, case)
T = TAB(w)
w.tabs.setCurrentIndex(T['Motion']); pump(); apply_cal(w, cal); w.motion.compute()
shot(w, 'pdms_eval_motion_3s.png', 'Motion')
w.close(); pump(0.3)

# ------------------------------------------------------------------------------------------------- run 6: same settings, 38 min later
w = open_window(RUN6)
T = TAB(w)
w.tabs.setCurrentIndex(T['Comparison']); pump(); apply_cal(w, cal)
cp = w.comparison
cp.build(); pump(0.5)
cp.group.setCurrentText('case_duty'); cp.metric.setCurrentText('mean_speed_um_s'); cp.xaxis.setCurrentText('case_duty'); cp.series.setCurrentText('case_direction_deg')
cp.stats(); cp.plot(); shot(w, 'pdms_eval_comparison_mean_run6.png', 'Comparison')
w.close()
print('done')
