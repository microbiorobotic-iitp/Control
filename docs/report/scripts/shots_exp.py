"""Offscreen screenshots of the Experiment GUI on the simulator (nothing physical is driven)."""
import os, sys, time
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
ROOT = '/home/lochan/btp/biobr/Control'
sys.path.insert(0, ROOT)
os.chdir(ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'docs/report/figures')
from PyQt5.QtWidgets import QApplication, QTabWidget
app = QApplication([])
from shared.utilities.qt_theme import apply_theme
apply_theme(app, 'light')
from experiment_gui.coil_controller import GuiSource
from experiment_gui.experiment_manager import ExperimentManager
from experiment_gui.gui import MainWindow
from experiment_gui.hardware import build_plant


def pump(s):
    t = time.time()
    while time.time() - t < s:
        app.processEvents(); time.sleep(0.01)


rt, plant = build_plant('sim', fps=30.0)
rt.start()
src = GuiSource(rt)
win = MainWindow(rt, plant, src, ExperimentManager(os.path.join(HERE, 'sim_experiments')))
win.resize(1500, 880)
win.show(); pump(1.0)
x, y = plant.sim.pos
win.on_box_selected(int(x) - 45, int(y) - 45, 90, 90)
t0 = time.time()
while plant.feedback.state != 'locked' and time.time() - t0 < 8:
    pump(0.1)
win.grab().save(os.path.join(OUT, 'exp_gui_locked.png'))
src.arm(); src.set_direction(45.0); src.set_duty(0.25)
pump(1.2)
win.grab().save(os.path.join(OUT, 'exp_gui_driving.png'))
tabs = win.findChild(QTabWidget)
for i, name in enumerate(('control', 'coils', 'experiment', 'status')):
    tabs.setCurrentIndex(i); pump(0.4)
    tabs.grab().save(os.path.join(OUT, f'exp_tab_{name}.png'))
win.record_bar.grab().save(os.path.join(OUT, 'exp_record_bar.png'))
src.stop(); pump(0.3)
win.close(); rt.close()
print('ok')
