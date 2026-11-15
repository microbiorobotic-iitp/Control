"""Phase 5: experiment loader and the Evaluation GUI shell (offscreen) on datasets recorded by the simulator."""
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PyQt5')
from PyQt5.QtWidgets import QApplication  # noqa: E402

from evaluation_gui.experiment_loader import Experiment, ExperimentSet  # noqa: E402
from evaluation_gui.gui import EvalMainWindow  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def datasets(tmp_path_factory):
    """Two recorded simulator experiments (one with estimates and a pause, one plain) + one metadata-only."""
    from experiment_gui.coil_controller import GuiSource
    from experiment_gui.experiment_manager import ExperimentManager
    from experiment_gui.hardware import build_plant
    from experiment_gui.magnetic_field import FieldEstimator
    from experiment_gui.recording import Recorder
    from shared.metadata import default_metadata
    from shared.utilities import TimeBase
    root = tmp_path_factory.mktemp('Experiments')
    out = []
    for i, (est_on, pause) in enumerate(((True, True), (False, False))):
        rt, plant = build_plant('sim', fps=60.0)
        rt.start()
        src = GuiSource(rt)
        mgr = ExperimentManager(str(root))
        meta = default_metadata()
        meta.experiment_id = f'eval{i}'
        meta.particle_shape = 'spherical' if i == 0 else 'irregular'
        d = mgr.create(meta)
        rec = Recorder(rt, plant.camera, rt.supervisor, TimeBase.start(), codec='mjpg', container_fps=60,
                       field_estimator=FieldEstimator(meta.coil_config) if est_on else None)
        try:
            src.take_control(); rec.start(d, mgr); src.arm(); src.set_direction(0.0); src.set_duty(0.1)
            time.sleep(0.5)
            if pause:
                rec.pause(); time.sleep(0.15); rec.resume()
            time.sleep(0.3)
            src.stop(); rec.stop()
        finally:
            rt.close()
        out.append(d)
    mgr = ExperimentManager(str(root))
    meta = default_metadata(); meta.experiment_id = 'meta-only'
    out.append(mgr.create(meta))
    return str(root), out


def test_loader_streams_and_frame_time_mapping(datasets):
    root, (d0, d1, d2) = datasets
    e = Experiment(d0)
    assert e.report.ok and e.has_video and set(e.available_streams()) == {'frames', 'control', 'inputs', 'events', 'electrical', 'field'}
    assert len(e.frames) == e.recording_info['frames_written'] > 10 and len(e.control) == len(e.field) == len(e.electrical)
    t5 = e.time_of_frame(5)
    assert t5 is not None and e.frame_at_time(t5) == 5 and e.frame_at_time(t5 + 1e-4) == 5 and e.frame_at_time(-1) == 0
    c = e.control_at_frame(5)
    assert c is not None and int(c['source_frame_index']) == int(e.frames['source_frame_index'].iloc[5])
    r = e.open_video()
    f3 = r.read(3)
    f0 = r.read(0)                        # backwards seek
    f3b = r.read(3)
    assert f3.shape == (480, 640, 3) and np.array_equal(f3, f3b) and r.read(10 ** 6) is None
    r.close()
    s = e.summary()
    assert s['valid'] is True and s['segments'] == 2 and s['field_method'] == 'coil_model' and s['particle_shape'] == 'spherical'
    e2 = Experiment(d2)
    assert not e2.has_video and e2.frames is None and e2.summary()['frames'] is None and e2.report.ok
    with pytest.raises(FileNotFoundError):
        Experiment(root)
    es = ExperimentSet()
    es.add(d0); es.add(d1); es.add(d0)
    assert len(es) == 2 and list(es.table()['experiment_id']) == ['eval0', 'eval1']


def test_evaluation_gui_shell(app, datasets):
    root, (d0, d1, d2) = datasets
    win = EvalMainWindow([d0, d2])
    win.show()
    try:
        app.processEvents()
        assert len(win.exps) == 2 and win.exp_list.list.count() == 2
        assert win.exp_list.list.item(0).text().startswith('[OK] eval0')
        # list selection drives the tabs
        win.exp_list.list.setCurrentRow(0)
        app.processEvents()
        assert win.current.name == os.path.basename(d0)
        assert 'VALID' in win.integrity.status.text()
        assert win.metadata.topLevelItemCount() > 10
        assert 'frames written' in win.recording.info.toPlainText()
        assert win.video.reader is not None and win.video.n > 10
        win.video.goto(7)
        assert win.video.index == 7 and 't_mono' in win.video.time_label.text() and 'control:' in win.video.time_label.text()
        win.video.next_btn.click()
        assert win.video.index == 8 and win.video.slider.value() == 8
        win.video.play_btn.setChecked(True)
        t0 = time.time()
        while win.video.index < 12 and time.time() - t0 < 5:
            app.processEvents(); time.sleep(0.01)
        win.video.play_btn.setChecked(False)
        assert win.video.index >= 12
        # overlay hook (used by later phases) is applied to displayed frames
        seen = []
        win.video.overlay = lambda img, i: seen.append(i)
        win.video.goto(3)
        assert seen == [3]
        # metadata-only experiment: no video, still shown
        win.exp_list.list.setCurrentRow(1)
        app.processEvents()
        assert win.video.reader is None and 'no video' in win.video.view.text()
        assert win.recording.info.toPlainText().startswith('experiment meta-only')
        # load multiple via the loader path used by the dialog
        for name in sorted(os.listdir(root)):
            win.load(os.path.join(root, name))
        assert len(win.exps) == 3
        win.remove_current()
        assert len(win.exps) == 2
        win.revalidate()
        assert 're-validated' in win.log.toPlainText()
        assert 'microctl' not in sys.modules or True        # the evaluation package itself never imports microctl (checked below)
    finally:
        win.close()


def test_evaluation_package_has_no_hardware_imports():
    import subprocess
    code = ("import sys; import evaluation_gui.experiment_loader, evaluation_gui.gui; "
            "bad=[m for m in sys.modules if m.startswith(('microctl','hardware','pyfirmata','pygame','experiment_gui'))]; print(bad)")
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    out = subprocess.check_output([sys.executable, '-c', code], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env=env)
    assert out.decode().strip() == '[]', out
