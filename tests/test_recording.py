"""Phase 2: synchronized recording on the simulator (synthetic camera -> runtime -> Recorder -> experiment dir)."""
import csv
import json
import os
import time

import cv2
import numpy as np
import pytest

from experiment_gui.coil_controller import GuiSource
from experiment_gui.experiment_manager import ExperimentManager
from experiment_gui.hardware import build_plant
from experiment_gui.recording import Recorder
from shared.data_schema import FILES
from shared.metadata import ExperimentMetadata, default_metadata
from shared.utilities import TimeBase


def _rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _record(tmp_path, codec='ffv1', seconds=1.0, pause=True, fps=60.0):
    rt, plant = build_plant('sim', fps=fps)
    rt.start()
    src = GuiSource(rt)
    tb = TimeBase.start()
    mgr = ExperimentManager(str(tmp_path / 'Experiments'))
    meta = default_metadata()
    meta.experiment_id = 'rec'
    exp_dir = mgr.create(meta)
    captured = []
    plant.camera.listeners.append(lambda fr, t, i: captured.append((fr.copy(), t, i)) if len(captured) < 3 else None)
    events = []
    rec = Recorder(rt, plant.camera, rt.supervisor, tb, codec=codec, container_fps=fps, on_event=events.append)
    try:
        src.take_control()
        time.sleep(0.2)
        rec.start(exp_dir, mgr)
        src.arm(); src.set_direction(90.0); src.set_duty(0.05)
        assert not src.set_mode('velocity').enabled           # rejected command must still appear in inputs.csv
        time.sleep(seconds / 2)
        if pause:
            rec.pause()
            n_frames_at_pause = rec.frames_written
            src.set_direction(0.0)                              # happens while paused: not in inputs.csv
            time.sleep(0.3)
            assert rec.frames_written <= n_frames_at_pause + 2  # video queue drained, nothing new accepted
            rec.resume()
        rec.note('operator note', dict(k=1))
        rec.supply_observation(12.0, 0.35)
        time.sleep(seconds / 2)
        src.stop()
        st = rec.stop()
    finally:
        rt.close()
    return exp_dir, rec, st, captured, events, tb


def test_recording_files_are_complete_and_aligned(tmp_path):
    exp_dir, rec, st, captured, events, tb = _record(tmp_path)
    for k in ('frames', 'control', 'inputs', 'events', 'video', 'experiment'):
        assert os.path.isfile(os.path.join(exp_dir, FILES[k])), k
    assert st['state'] == 'stopped' and st['error'] is None and st['dropped'] == 0
    # video frame count == frames.csv rows, indices contiguous, timestamps monotonic, two segments
    frames = _rows(os.path.join(exp_dir, FILES['frames']))
    cap = cv2.VideoCapture(os.path.join(exp_dir, FILES['video']))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    cap.release()
    assert len(frames) == n_video == rec.frames_written > 20
    assert [int(r['frame_index']) for r in frames] == list(range(len(frames)))
    t = [float(r['t_mono']) for r in frames]
    assert all(b > a for a, b in zip(t, t[1:]))
    src_idx = [int(r['source_frame_index']) for r in frames]
    assert all(b > a for a, b in zip(src_idx, src_idx[1:]))     # camera counter strictly increasing (no duplicates)
    assert {int(r['segment']) for r in frames} == {0, 1}
    seg0_end = max(float(r['t_mono']) for r in frames if r['segment'] == '0')
    seg1_start = min(float(r['t_mono']) for r in frames if r['segment'] == '1')
    assert seg1_start - seg0_end > 0.25                           # the pause is a real gap in the data
    # lossless: the first recorded frame equals a frame the camera produced (same source index)
    assert ok and first is not None
    by_idx = {i: fr for fr, _, i in captured}
    if src_idx[0] in by_idx:
        assert np.array_equal(first, by_idx[src_idx[0]])
    # control rows: per tick, same segments, reference camera frames, duties as commanded
    control = _rows(os.path.join(exp_dir, FILES['control']))
    assert len(control) > 20 and {r['segment'] for r in control} == {'0', '1'}
    assert all(r['source_frame_index'] != '' for r in control)
    assert any(abs(float(r['duty_yplus']) - 0.05) < 1e-6 for r in control)
    assert all(float(b['t_mono']) >= float(a['t_mono']) for a, b in zip(control, control[1:]))
    # alignment: a control row is stamped with the grab time of the frame it used (+ processing), never before it
    f_t = {int(r['source_frame_index']): float(r['t_mono']) for r in frames}
    lags = [float(r['t_mono']) - f_t[int(r['source_frame_index'])] for r in control if int(r['source_frame_index']) in f_t]
    assert lags and min(lags) >= -1e-6 and max(lags) < 0.05, (min(lags), max(lags))
    # inputs: accepted and rejected commands with reasons; the command sent while paused is absent
    inputs = _rows(os.path.join(exp_dir, FILES['inputs']))
    kinds = [(r['kind'], r['value'], r['accepted']) for r in inputs]
    assert ('arm', '', '1') in kinds and ('set_duty', '0.05', '1') in kinds
    assert any(k == 'set_mode' and a == '0' and 'velocity' in v for k, v, a in kinds)
    assert all(r['reason'] for r in inputs if r['accepted'] == '0')
    assert not any(k == 'set_direction' and v == '0.0' for k, v, a in kinds)
    # events: recorder lifecycle, supervisor events, note and supply observation with structured extra
    ev = _rows(os.path.join(exp_dir, FILES['events']))
    ek = [r['kind'] for r in ev]
    for k in ('record_start', 'record_pause', 'record_resume', 'record_stop', 'note', 'supply_observation', 'supervisor'):
        assert k in ek, k
    obs = next(r for r in ev if r['kind'] == 'supply_observation')
    assert json.loads(obs['extra_json'])['voltage_v'] == 12.0 and 'observation' in json.loads(obs['extra_json'])['source']
    assert any('armed by gui' in r['text'] for r in ev)
    # UTC columns are consistent with the time base
    r0 = frames[0]
    assert r0['t_utc'] == tb.utc_iso(float(r0['t_mono']))
    # experiment.json carries time base + recording info; recording_info.json duplicates it
    m = ExperimentMetadata.load(os.path.join(exp_dir, FILES['experiment']))
    assert m.timebase['t0_utc'] == tb.t0_utc.isoformat(timespec='microseconds')
    assert m.recording['frames_written'] == len(frames) and m.recording['lossless'] is True
    assert len(m.recording['segments']) == 2 and all(s['t_mono_end'] is not None for s in m.recording['segments'])
    assert m.recording['recorded_seconds'] == pytest.approx(sum(s['t_mono_end'] - s['t_mono_start'] for s in m.recording['segments']), abs=1e-6)
    assert os.path.isfile(os.path.join(exp_dir, 'recording_info.json'))
    assert any('record_start' in e for e in events)


def test_mjpg_fallback_and_one_recording_per_experiment(tmp_path):
    exp_dir, rec, st, *_ = _record(tmp_path, codec='mjpg', seconds=0.6, pause=False)
    assert os.path.isfile(os.path.join(exp_dir, FILES['video_fallback'])) and st['frames'] > 10
    with pytest.raises(RuntimeError):
        rec.start(exp_dir)


def test_drops_are_counted_not_blocking(tmp_path):
    """A tiny queue + slow consumer: frames are dropped and counted; the producer never blocks."""
    rt, plant = build_plant('sim', fps=200.0)
    rt.start()
    tb = TimeBase.start()
    d = tmp_path / 'E'
    d.mkdir()
    rec = Recorder(rt, plant.camera, rt.supervisor, tb, codec='mjpg', container_fps=30, frame_queue=2)
    orig = rec._video_worker

    def slow_worker():
        time.sleep(0.5)
        orig()
    rec._video_worker = slow_worker
    try:
        rec.start(str(d))
        t0 = time.perf_counter()
        time.sleep(0.6)
        st = rec.stop()
    finally:
        rt.close()
    assert st['dropped'] > 0 and st['frames'] >= 2
    assert time.perf_counter() - t0 < 5.0
    info = json.load(open(d / 'recording_info.json'))
    assert info['frames_dropped'] == st['dropped']
