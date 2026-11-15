"""Phase 4: manifest + validator on a recorded simulator dataset, and tamper detection."""
import json
import os
import shutil
import time

from experiment_gui.coil_controller import GuiSource
from experiment_gui.experiment_manager import ExperimentManager
from experiment_gui.hardware import build_plant
from experiment_gui.magnetic_field import FieldEstimator
from experiment_gui.recording import Recorder
from shared.data_schema import FILES
from shared.data_schema.validate import build_manifest, validate_experiment, main as validate_main
from shared.metadata import default_metadata
from shared.utilities import TimeBase


def _dataset(tmp_path, with_estimator=True, pause=True):
    rt, plant = build_plant('sim', fps=60.0)
    rt.start()
    src = GuiSource(rt)
    tb = TimeBase.start()
    mgr = ExperimentManager(str(tmp_path / 'E'))
    meta = default_metadata()
    meta.experiment_id = 'val'
    d = mgr.create(meta)
    est = FieldEstimator(meta.coil_config) if with_estimator else None
    rec = Recorder(rt, plant.camera, rt.supervisor, tb, codec='mjpg', container_fps=60, field_estimator=est)
    try:
        src.take_control(); rec.start(d, mgr); src.arm(); src.set_direction(0.0); src.set_duty(0.1)
        time.sleep(0.5)
        if pause:
            rec.pause(); time.sleep(0.2); rec.resume()
        time.sleep(0.4)
        src.stop(); rec.stop()
    finally:
        rt.close()
    return d


def test_recorded_dataset_validates_and_has_a_manifest(tmp_path, capsys):
    d = _dataset(tmp_path)
    assert os.path.isfile(os.path.join(d, FILES['manifest']))
    man = json.load(open(os.path.join(d, FILES['manifest'])))
    for k in ('experiment', 'frames', 'control', 'inputs', 'events', 'electrical', 'field', 'video_fallback'):
        assert FILES[k] in man['files'], k
    assert all(len(v['sha256']) == 64 and v['bytes'] > 0 for v in man['files'].values())
    rep = validate_experiment(d)
    assert rep.ok, rep.text()
    assert rep.info['frames'] == rep.info['video_frames'] > 10 and rep.info['segments'] == [0, 1]
    assert rep.info['electrical_rows'] == rep.info['control_rows'] == rep.info['field_rows']
    assert not any('stamped before' in e for e in rep.errors)
    assert validate_main([d]) == 0
    out = capsys.readouterr().out
    assert 'result : OK' in out


def test_validator_detects_tampering_and_missing_files(tmp_path):
    d = _dataset(tmp_path, with_estimator=False, pause=False)
    rep = validate_experiment(d)
    assert rep.ok and any('electrical.csv absent' in w for w in rep.warnings)
    # 1. modify a file after recording -> hash mismatch
    with open(os.path.join(d, FILES['control']), 'a') as f:
        f.write('\n')
    rep = validate_experiment(d)
    assert any('SHA-256 mismatch' in e or 'size' in e for e in rep.errors)
    # 2. truncate frames.csv -> video / frames mismatch and manifest error
    p = os.path.join(d, FILES['frames'])
    lines = open(p).read().splitlines()
    open(p, 'w').write('\n'.join(lines[:-3]) + '\n')
    rep = validate_experiment(d)
    assert any('video frame count' in e for e in rep.errors)
    # 3. remove the video -> error
    os.remove(os.path.join(d, FILES['video_fallback']))
    rep = validate_experiment(d)
    assert any('video file missing' in e or 'listed but missing' in e for e in rep.errors)
    # 4. wrong schema / shape
    mp = os.path.join(d, FILES['experiment'])
    m = json.load(open(mp)); m['schema_version'] = '9.9'; m['particle_shape'] = 'cube'; json.dump(m, open(mp, 'w'))
    rep = validate_experiment(d)
    assert any('schema_version' in e for e in rep.errors) and any('particle_shape' in e for e in rep.errors)
    # 5. a copy keeps validating (manifest travels with the data) until the copy is altered
    e2 = str(tmp_path / 'copy')
    shutil.copytree(d, e2)
    assert not validate_experiment(e2).ok                                  # same (now broken) content
    assert validate_main(['/nonexistent/dir']) == 1


def test_metadata_only_directory_is_reported_not_failed(tmp_path):
    mgr = ExperimentManager(str(tmp_path / 'E'))
    meta = default_metadata(); meta.experiment_id = 'meta-only'
    d = mgr.create(meta)
    rep = validate_experiment(d)
    assert rep.ok and any('no recording' in w for w in rep.warnings) and any('manifest' in w for w in rep.warnings)
    man = build_manifest(d)
    assert list(man['files']) == [FILES['experiment']]
