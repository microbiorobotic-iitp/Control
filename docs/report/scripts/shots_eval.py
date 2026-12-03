"""Offscreen screenshots of every Evaluation GUI tab on a copy of the FE1 protocol run."""
import os, sys, glob, time
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
ROOT = '/home/lochan/btp/biobr/Control'
sys.path.insert(0, ROOT)
os.chdir(ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'docs/report/figures')
RUN = os.path.join(HERE, 'FE1')

import pandas as pd
from PyQt5.QtWidgets import QApplication
app = QApplication([])
from shared.utilities.qt_theme import apply_theme
apply_theme(app, 'light')
from evaluation_gui.gui import EvalMainWindow
from evaluation_gui.experiment_loader import Experiment
from evaluation_gui.particle_tracking.offline_tracker import OfflineTracker

dirs = sorted(d for d in glob.glob(os.path.join(RUN, '*')) if os.path.isfile(os.path.join(d, 'experiment.json')))
case = [d for d in dirs if d.endswith('step_d000_u0.10_r1')][0]

# offline track of the showcase case (written into the scratch copy only)
exp = Experiment(case, check_hashes=False)
c = pd.read_csv(os.path.join(case, 'control.csv'))
c = c.dropna(subset=['x_px', 'y_px'])
print('control cols', list(c.columns)[:40])
x0, y0 = 361, 88
for kx, ky in (('x_px', 'y_px'),):
    if kx in c:
        x0, y0 = int(c[kx].iloc[0]), int(c[ky].iloc[0]); break
tr = OfflineTracker(exp)
n = tr.reseed(0, (x0 - 12, y0 - 12, 24, 24))
tr.save(case, shape='irregular')
print('tracked rows', n, tr.coverage())

def pump(s=0.3):
    t = time.time()
    while time.time() - t < s:
        app.processEvents(); time.sleep(0.01)

win = EvalMainWindow(dirs, root=HERE)
win.resize(1500, 900)
win.show(); pump()
row = dirs.index(case)
win.exp_list.list.setCurrentRow(row); pump(0.6)

def shot(name, idx=None, widget=None):
    if idx is not None:
        win.tabs.setCurrentIndex(idx)
    pump(0.5)
    (widget or win).grab().save(os.path.join(OUT, name))
    print('saved', name)

T = {win.tabs.tabText(i): i for i in range(win.tabs.count())}
# video tab at mid-pulse frame
try:
    win.video.slider.setValue(30)
except Exception as e:
    print('slider', e)
shot('eval_video.png', T['Video'])
shot('eval_calibration.png', T['Calibration'])
win.tabs.setCurrentIndex(T['Tracking']); pump()
try:
    win.tracking.set_experiment(win.current)
    win.video.slider.setValue(40)
except Exception as e:
    print('tracking', e)
shot('eval_tracking.png', T['Tracking'])
win.tabs.setCurrentIndex(T['Motion']); pump()
win.motion.compute(); shot('eval_motion.png', T['Motion'])
win.tabs.setCurrentIndex(T['Geometry']); pump()
win.geometry.compute(); shot('eval_geometry.png', T['Geometry'])
win.tabs.setCurrentIndex(T['Correlation']); pump()
ramp = [i for i, d in enumerate(dirs) if 'ramp' in d][0]
win.exp_list.list.setCurrentRow(ramp); pump(0.6)
win.tabs.setCurrentIndex(T['Correlation']); pump()
cr = win.correlation
cr.analysis.setCurrentText('custom'); cr.level.setCurrentText('frames')
cr.xvar.setCurrentIndex(cr.xvar.findData('ctl_pwm_mag')); cr.yvar.setCurrentIndex(cr.yvar.findData('speed_px_s'))
cr.model.setCurrentText('power')
r = cr.run(); print('corr', r.get('kind'), {k: v for k, v in r.get('result', {}).items() if k in ('n', 'r2')})
shot('eval_correlation.png', T['Correlation'])
win.exp_list.list.setCurrentRow(row); pump(0.6)
win.tabs.setCurrentIndex(T['Comparison']); pump()
win.comparison.build()
win.comparison.group.setCurrentText('case_coil'); win.comparison.metric.setCurrentText('mean_speed_px_s')
win.comparison.stats(); win.comparison.plot(); shot('eval_comparison.png', T['Comparison'])
shot('eval_export.png', T['Export'])
shot('eval_recording.png', T['Recording'])
shot('eval_metadata.png', T['Metadata'])
shot('eval_integrity.png', T['Integrity'])
win.close()
