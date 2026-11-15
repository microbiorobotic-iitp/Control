"""Experiment GUI (phase 1) on the simulator, Qt offscreen: synthetic microscope -> box selection -> tracker lock
-> velocity mode through the panels -> coils mode -> experiment folder -> e-stop -> clean shutdown."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt5')

from PyQt5.QtWidgets import QApplication  # noqa: E402

from experiment_gui.coil_controller import GuiSource  # noqa: E402
from experiment_gui.experiment_manager import ExperimentManager  # noqa: E402
from experiment_gui.gui import MainWindow  # noqa: E402
from experiment_gui.hardware import LiveTrackerFeedback, SimCamera, build_plant  # noqa: E402
from microctl.plant import MeniscusSim  # noqa: E402
from shared.metadata import ExperimentMetadata  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def pump(app, seconds, win=None):
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        if win is not None:
            win.refresh()
        time.sleep(0.02)


def wait_for(app, cond, timeout, win=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        pump(app, 0.05, win)
    return cond()


def test_sim_camera_frames_and_live_tracker_lock_without_gui():
    sim = MeniscusSim()
    cam = SimCamera(sim, fps=120.0)
    fb = LiveTrackerFeedback(cam, learn_frames=10)
    assert not fb.available
    s = fb.read(0.0)
    assert s.pos_img is None and s.available is False
    x, y = sim.pos
    fb.select((int(x) - 45, int(y) - 45, 90, 90))
    for i in range(1, 15):
        s = fb.read(i / 120.0)
    assert fb.state == 'locked' and fb.available and s.pos_img is not None
    assert abs(s.pos_img[0] - sim.pos[0]) < 4 and abs(s.pos_img[1] - sim.pos[1]) < 4
    frame, t_perf, idx, res, state, msg, R = fb.latest()
    assert frame.shape == (480, 640, 3) and idx == 15 and 20 <= R <= 30     # idx = camera frame counter (1-based)
    fb.select((5, 5, 20, 20))                        # box on empty background: velocity mode must go away
    fb.read(1.0)
    assert fb.state in ('learning', 'failed') and not fb.available
    for i in range(2, 20):                           # learning on noise speckles ends without a lock, no crash
        fb.read(1.0 + i / 120.0)
    assert fb.state in ('failed', 'learning', 'locked')
    if fb.state == 'locked':                         # if it did lock on a speckle it must not report the robot position
        pos = fb.read(2.0).pos_img
        assert pos is None or abs(pos[0] - sim.pos[0]) > 50


def test_gui_end_to_end_on_the_simulator(app, tmp_path):
    rt, plant = build_plant('sim', fps=30.0)
    rt.start()
    src = GuiSource(rt)
    manager = ExperimentManager(str(tmp_path / 'Experiments'))
    win = MainWindow(rt, plant, src, manager, refresh_hz=30.0)
    win.show()
    try:
        assert wait_for(app, lambda: plant.feedback.frame_index >= 5, 3.0, win), 'no frames from the simulated camera'
        assert rt.status().active_source == 'gui'
        # velocity mode is refused until a robot is selected
        assert not src.set_mode('velocity').enabled
        x, y = plant.sim.pos
        win.on_box_selected(int(x) - 45, int(y) - 45, 90, 90)
        assert wait_for(app, lambda: plant.feedback.state == 'locked', 6.0, win), plant.feedback.message
        assert rt.feedback_available
        # drive through the GUI source: arm, velocity mode, 180 deg, 30 px/s -> moves image-left
        assert src.arm().enabled and src.set_mode('velocity').enabled
        assert src.set_direction(180.0).enabled and src.set_speed(30.0).enabled
        x0, t0 = plant.sim.pos[0], plant.sim.t
        # the simulator advances one frame per camera frame; under the test's GIL load the loop may run slower
        # than wall time, so wait on simulated time, not wall time
        assert wait_for(app, lambda: plant.sim.t - t0 >= 1.5, 10.0, win), 'simulated time did not advance'
        assert plant.sim.pos[0] < x0 - 10, (x0, plant.sim.pos[0])
        assert rt.status().enabled and win.loop_hz >= 0
        # panels mirror the runtime
        assert win.control.mode_combo.currentData() == 'velocity'
        assert abs(win.control.dial.value() - 180) <= 1
        # coils mode through the coil panel
        assert src.set_mode('coils').enabled
        win.coils.set_coil('yplus', 0.08)
        assert wait_for(app, lambda: abs(rt.status().duties.get('yplus', 0) - 0.08) < 1e-6, 2.0, win)
        assert win.coils.actual['yplus'].text() == '0.080'
        # experiment folder from the form
        win.experiment.experiment_id.setText('gui test')
        win.experiment.shape.setCurrentIndex(1)                      # ellipsoidal
        path = win.experiment.create_experiment()
        assert path and os.path.isfile(os.path.join(path, 'experiment.json'))
        m = ExperimentMetadata.load(os.path.join(path, 'experiment.json'))
        assert m.experiment_id == 'gui test' and m.particle_shape == 'ellipsoidal' and m.control_mode == 'coils'
        assert m.camera.device_name == 'simulated microscope' and m.software['git'] is not None
        assert m.limits.duty_limit == pytest.approx(rt.status().duty_limit)
        # e-stop button disarms and zeroes every coil
        win.control.estop_btn.click()
        pump(app, 0.3, win)
        s = rt.status()
        assert not s.armed and all(v == 0.0 for v in s.duties.values())
        # deselecting the robot takes velocity mode away again
        win.on_clear_robot()
        pump(app, 0.2, win)
        assert not rt.feedback_available
        assert win.log.toPlainText().count('rejected') >= 1          # the early velocity-mode refusal was logged
    finally:
        win.close()
        pump(app, 0.1)
    assert rt._thread is None                                            # runtime closed with the window


def test_gui_dry_run_has_no_camera_and_still_controls(app, tmp_path):
    rt, plant = build_plant('dry-run')
    rt.start()
    win = MainWindow(rt, plant, GuiSource(rt), ExperimentManager(str(tmp_path / 'E')))
    try:
        pump(app, 0.3, win)
        assert not rt.feedback_available
        win.src.arm(); win.src.set_direction(90.0); win.src.set_duty(0.05)
        pump(app, 0.5, win)
        assert rt.status().enabled and rt.status().duties['yplus'] == pytest.approx(0.05, abs=1e-6)
        assert 'no camera' in win.select_hint.text()
    finally:
        win.close()


def test_gui_record_pause_resume_stop_writes_the_dataset(app, tmp_path):
    import csv
    rt, plant = build_plant('sim', fps=30.0)
    rt.start()
    manager = ExperimentManager(str(tmp_path / 'Experiments'))
    win = MainWindow(rt, plant, GuiSource(rt), manager, refresh_hz=30.0, codec='mjpg')
    win.show()
    try:
        pump(app, 0.3, win)
        assert not win.record_bar.record_btn.isEnabled()                 # no experiment yet
        win.on_record()
        assert win.recorder is None
        win.experiment.experiment_id.setText('rec-gui')
        path = win.experiment.create_experiment()
        pump(app, 0.1, win)
        assert win.record_bar.record_btn.isEnabled()
        win.record_bar.record_btn.click()
        pump(app, 0.5, win)
        assert win.recorder is not None and win.recorder.state == 'recording'
        assert win.record_bar.pause_btn.isEnabled() and not win.record_bar.record_btn.isEnabled()
        win.src.arm(); win.src.set_direction(45.0); win.src.set_duty(0.05)
        win.record_bar.note_edit.setText('hello'); win.on_note()
        win.record_bar.supply_v.setValue(11.5); win.record_bar.supply_a.setValue(0.2); win.on_supply_reading()
        pump(app, 0.4, win)
        win.record_bar.pause_btn.click(); pump(app, 0.3, win)
        assert win.recorder.state == 'paused' and win.record_bar.resume_btn.isEnabled()
        win.record_bar.resume_btn.click(); pump(app, 0.4, win)
        win.record_bar.stop_btn.click(); pump(app, 0.2, win)
        assert win.recorder.state == 'stopped' and not win.record_bar.record_btn.isEnabled()
        assert 'one recording per experiment' in win.record_bar.record_btn.toolTip()
        for name in ('video.avi', 'frames.csv', 'control.csv', 'inputs.csv', 'events.csv', 'recording_info.json'):
            assert os.path.isfile(os.path.join(path, name)), name
        ev = list(csv.DictReader(open(os.path.join(path, 'events.csv'))))
        kinds = [r['kind'] for r in ev]
        assert kinds.count('record_pause') == 1 and 'note' in kinds and 'supply_observation' in kinds
        frames = list(csv.DictReader(open(os.path.join(path, 'frames.csv'))))
        assert len(frames) > 10 and {r['segment'] for r in frames} == {'0', '1'}
        assert 'saved' in win.log.toPlainText()
        # a new experiment re-enables recording
        win.experiment.experiment_id.setText('rec-gui-2')
        win.experiment.create_experiment(); pump(app, 0.1, win)
        assert win.recorder is None and win.record_bar.record_btn.isEnabled()
    finally:
        win.close()
        pump(app, 0.1)
