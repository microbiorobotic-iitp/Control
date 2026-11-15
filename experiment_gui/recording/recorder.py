"""Synchronized recording of video + control + inputs + events on the session time base.

Streams and where they are stamped (nothing is resampled; every stream keeps its own clock reads):

    video.mkv / frames.csv   every frame the CAMERA delivers, stamped in the camera grab thread
                             (frame_index = position in the video, source_frame_index = camera counter)
    control.csv              every control-loop tick (ControlRuntime.tick_listeners), stamped with the tick's own
                             perf_counter and the camera frame it used (source_frame_index)
    inputs.csv               every command submitted to the runtime (GUI, keyboard, pad, CLI), accepted or rejected
    events.csv               supervisor events (arm, faults, source changes ...), recorder events (start / pause /
                             resume / stop), operator notes and DC-supply observations

All timestamps: ``t_mono`` seconds since the session TimeBase (perf_counter) and ``t_utc`` = t0_utc + t_mono.
Producers only copy + enqueue; two writer threads (video, CSV) do the disk work.  When the video queue is
full the frame is DROPPED and counted (never blocks the camera or the control loop); drops are reported in
the status and in experiment.json.

State machine: idle -> recording <-> paused -> stopped.  Pause stops video / control / input rows (a new
segment index starts on resume); events are always logged.  One recording per experiment directory.
"""
from __future__ import annotations

import csv
import json
import os
import queue
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from shared.data_schema import FILES
from shared.utilities import TimeBase
from ..magnetic_field import ELECTRICAL_COLUMNS, FIELD_COLUMNS

CODECS = {
    'ffv1': dict(fourcc='FFV1', file='video', lossless=True, note='FFV1 in Matroska, lossless (verified bit-exact with this OpenCV build)'),
    'mjpg': dict(fourcc='MJPG', file='video_fallback', lossless=False, note='Motion-JPEG in AVI, intra-frame lossy (smaller, faster)'),
}

CONTROL_COLUMNS = ['t_mono', 't_utc', 'segment', 'source_frame_index', 'dt', 'mode', 'armed', 'enabled', 'reason', 'source',
                   'dir_sp', 'mag_sp', 'units', 'limit', 'dir_shaped', 'mag_shaped', 'x_px', 'y_px', 'vx', 'vy', 'speed_along',
                   'pwm_x', 'pwm_y', 'pwm_mag', 'duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus',
                   'controller', 'estimator', 'controller_status']
FRAME_COLUMNS = ['frame_index', 'source_frame_index', 'segment', 't_mono', 't_utc']
INPUT_COLUMNS = ['t_mono', 't_utc', 'segment', 'source', 'kind', 'value', 'accepted', 'reason']
EVENT_COLUMNS = ['t_mono', 't_utc', 'segment', 'state', 'kind', 'text', 'extra_json']


def _f(v, nd=4):
    return '' if v is None else f'{v:.{nd}f}'


class Recorder:
    def __init__(self, runtime, camera, supervisor, timebase: TimeBase, codec: str = 'ffv1', container_fps: float = 30.0,
                 frame_queue: int = 120, on_event: Optional[Callable[[str], None]] = None, field_estimator=None):
        if codec not in CODECS:
            raise ValueError(f'codec must be one of {list(CODECS)}')
        self.rt, self.cam, self.sup, self.tb = runtime, camera, supervisor, timebase
        self.codec, self.container_fps = codec, float(container_fps)
        self.on_event = on_event or (lambda s: None)
        self.state = 'idle'
        self.segment = -1
        self.segments = []
        self.exp_dir: Optional[str] = None
        self.manager = None
        self.lock = threading.Lock()
        self._vq: queue.Queue = queue.Queue(maxsize=frame_queue)
        self._dq: queue.Queue = queue.Queue()
        self._threads = []
        self._files = {}
        self._writers = {}
        self._video = None
        self._video_path = None
        self._video_size = None
        self.frames_written = 0
        self.frames_dropped = 0
        self.rows = dict(control=0, inputs=0, events=0, electrical=0, field=0)
        self.field_estimator = field_estimator        # experiment_gui.magnetic_field.FieldEstimator or None
        self.t_start_mono: Optional[float] = None
        self._recorded_s = 0.0
        self._seg_start_mono: Optional[float] = None
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ lifecycle (GUI thread)
    def start(self, exp_dir: str, manager=None):
        with self.lock:
            if self.state != 'idle':
                raise RuntimeError(f'recorder is {self.state}; one recording per experiment')
            self.exp_dir, self.manager = exp_dir, manager
            self._video_path = os.path.join(exp_dir, FILES[CODECS[self.codec]['file']])
            streams = [('frames', FRAME_COLUMNS), ('control', CONTROL_COLUMNS), ('inputs', INPUT_COLUMNS), ('events', EVENT_COLUMNS)]
            if self.field_estimator is not None:
                streams += [('electrical', ELECTRICAL_COLUMNS), ('field', FIELD_COLUMNS)]
            for key, cols in streams:
                f = open(os.path.join(exp_dir, FILES[key]), 'w', newline='', encoding='utf-8')
                w = csv.writer(f)
                w.writerow(cols)
                self._files[key], self._writers[key] = f, w
            self.t_start_mono = self.tb.now()
            self.state = 'recording'
            self._new_segment()
            self._threads = [threading.Thread(target=self._video_worker, name='rec-video', daemon=True),
                             threading.Thread(target=self._data_worker, name='rec-data', daemon=True)]
            for t in self._threads:
                t.start()
            # hooks: producers only enqueue
            if self.cam is not None and hasattr(self.cam, 'listeners'):
                self.cam.listeners.append(self._on_frame)
            self.rt.tick_listeners.append(self._on_tick)
            self.rt.command_listeners.append(self._on_command)
            self.sup.listeners.append(self._on_supervisor_event)
        if manager is not None and manager.meta is not None:
            manager.meta.timebase = self.tb.to_dict()
            if self.field_estimator is not None:
                manager.meta.field_model = self.field_estimator.describe()
            manager.update()
        self.event('record_start', f'recording started ({CODECS[self.codec]["note"]})',
                   dict(codec=self.codec, video=os.path.basename(self._video_path)))

    def pause(self):
        with self.lock:
            if self.state != 'recording':
                return
            self.state = 'paused'
            self._close_segment()
        self.event('record_pause', 'recording paused')

    def resume(self):
        with self.lock:
            if self.state != 'paused':
                return
            self.state = 'recording'
            self._new_segment()
        self.event('record_resume', f'recording resumed (segment {self.segment})')

    def stop(self) -> dict:
        with self.lock:
            if self.state in ('idle', 'stopped'):
                return self.status()
            if self.state == 'recording':
                self._close_segment()
            self.state = 'stopped'
        self.event('record_stop', 'recording stopped')
        self._unhook()
        self._vq.put(None)
        self._dq.put(None)
        for t in self._threads:
            t.join(timeout=30.0)
        if self._video is not None:
            self._video.release()
            self._video = None
        for f in self._files.values():
            f.close()
        info = self.recording_info()
        if self.manager is not None and self.manager.meta is not None:
            self.manager.meta.recording = info
            self.manager.meta.timebase = self.tb.to_dict()
            self.manager.update()
        with open(os.path.join(self.exp_dir, 'recording_info.json'), 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2)
        try:
            from shared.data_schema.validate import write_manifest
            write_manifest(self.exp_dir)                 # sizes + SHA-256 of every file: integrity check for the evaluation app
        except Exception as e:
            self.error = self.error or f'manifest: {e!r}'
            self.on_event(f'manifest not written: {e!r}')
        return self.status()

    def close(self):
        if self.state in ('recording', 'paused'):
            self.stop()

    # ------------------------------------------------------------------ operator entries (any time)
    def note(self, text: str, extra: Optional[dict] = None):
        self.event('note', text, extra)

    def supply_observation(self, voltage_v: Optional[float], current_a: Optional[float], text: str = ''):
        """Operator reading of the DC power supply display: an OBSERVATION, not a logged measurement."""
        self.event('supply_observation', text or 'DC supply display reading',
                   dict(voltage_v=voltage_v, current_a=current_a, source='operator observation of the supply display'))

    def event(self, kind: str, text: str, extra: Optional[dict] = None, t_mono: Optional[float] = None):
        t = self.tb.now() if t_mono is None else t_mono
        if self.state == 'idle' or self.state == 'stopped' and not self._threads:
            self.on_event(f'{kind}: {text}')
            return
        self._dq.put(('events', [_f(t), self.tb.utc_iso(t), self.segment, self.state, kind, text, json.dumps(extra or {}, default=str)]))
        self.on_event(f'{kind}: {text}')

    # ------------------------------------------------------------------ producers (other threads: copy + enqueue only)
    def _on_frame(self, frame, t_perf, src_index):
        if self.state != 'recording':
            return
        try:
            self._vq.put_nowait((frame.copy(), self.tb.elapsed(t_perf), int(src_index), self.segment))
        except queue.Full:
            self.frames_dropped += 1

    def _on_tick(self, s):
        if self.state != 'recording':
            return
        t = self.tb.elapsed(s.t)
        d = s.duties
        fi = getattr(self.rt.feedback, 'frame_index', '')
        row = [_f(t), self.tb.utc_iso(t), self.segment, fi, _f(s.dt), s.mode, int(s.armed), int(s.enabled), s.reason, s.active_source,
               _f(s.direction_deg, 2), _f(s.magnitude), s.units, _f(s.limit), _f(s.shaped_direction_deg, 2), _f(s.shaped_magnitude),
               '' if s.pos_img is None else _f(s.pos_img[0], 2), '' if s.pos_img is None else _f(s.pos_img[1], 2),
               '' if s.vel is None else _f(s.vel[0], 2), '' if s.vel is None else _f(s.vel[1], 2), _f(s.speed_along, 2),
               _f(s.pwm_direction[0] * s.pwm_magnitude), _f(s.pwm_direction[1] * s.pwm_magnitude), _f(s.pwm_magnitude),
               _f(d.get('xplus', 0.0)), _f(d.get('xminus', 0.0)), _f(d.get('yplus', 0.0)), _f(d.get('yminus', 0.0)),
               s.controller, s.estimator, s.controller_status]
        self._dq.put(('control', row))
        if self.field_estimator is not None:
            try:
                erow, frow = self.field_estimator.rows(_f(t), self.tb.utc_iso(t), self.segment, d, s.pos_img)
                self._dq.put(('electrical', erow))
                self._dq.put(('field', frow))
            except Exception as e:                    # an estimator bug must not stop the control / video streams
                if self.error is None:
                    self.error = f'field estimator: {e!r}'
                    self.on_event(self.error)

    def _on_command(self, cmd, decision):
        if self.state != 'recording':
            return
        t = self.tb.elapsed(cmd.t)
        self._dq.put(('inputs', [_f(t), self.tb.utc_iso(t), self.segment, cmd.source, cmd.kind,
                                 '' if cmd.value is None else json.dumps(cmd.value, default=str), int(decision.enabled), decision.reason]))

    def _on_supervisor_event(self, t_perf, text):
        self.event('supervisor', text, None, t_mono=self.tb.elapsed(t_perf))

    # ------------------------------------------------------------------ writer threads
    def _video_worker(self):
        try:
            while True:
                item = self._vq.get()
                if item is None:
                    break
                frame, t_mono, src_index, segment = item
                if self._video is None:
                    h, w = frame.shape[:2]
                    self._video_size = (w, h)
                    self._video = cv2.VideoWriter(self._video_path, cv2.VideoWriter_fourcc(*CODECS[self.codec]['fourcc']),
                                                  self.container_fps, (w, h))
                    if not self._video.isOpened():
                        self.error = f'cannot open video writer for {self._video_path}'
                        self.on_event(self.error)
                        return
                self._video.write(frame)
                self._writers['frames'].writerow([self.frames_written, src_index, segment, _f(t_mono), self.tb.utc_iso(t_mono)])
                self.frames_written += 1
                if self.frames_written % 30 == 0:
                    self._files['frames'].flush()
        except Exception as e:                        # never let a disk problem propagate into the camera thread
            self.error = f'video writer: {e!r}'
            self.on_event(self.error)

    def _data_worker(self):
        try:
            n = 0
            while True:
                item = self._dq.get()
                if item is None:
                    break
                key, row = item
                self._writers[key].writerow(row)
                self.rows[key] += 1
                n += 1
                if n % 50 == 0:
                    for k in self._files:
                        if k != 'frames':
                            self._files[k].flush()
        except Exception as e:
            self.error = f'data writer: {e!r}'
            self.on_event(self.error)

    # ------------------------------------------------------------------ bookkeeping
    def _new_segment(self):
        self.segment += 1
        self._seg_start_mono = self.tb.now()
        self.segments.append(dict(index=self.segment, t_mono_start=self._seg_start_mono, t_utc_start=self.tb.utc_iso(self._seg_start_mono),
                                  t_mono_end=None, t_utc_end=None))

    def _close_segment(self):
        t = self.tb.now()
        if self.segments and self.segments[-1]['t_mono_end'] is None:
            self.segments[-1]['t_mono_end'] = t
            self.segments[-1]['t_utc_end'] = self.tb.utc_iso(t)
            self._recorded_s += t - self._seg_start_mono
        self._seg_start_mono = None

    def _unhook(self):
        for lst, fn in ((getattr(self.cam, 'listeners', None), self._on_frame), (self.rt.tick_listeners, self._on_tick),
                        (self.rt.command_listeners, self._on_command), (self.sup.listeners, self._on_supervisor_event)):
            try:
                if lst is not None:
                    lst.remove(fn)
            except ValueError:
                pass

    def recorded_seconds(self) -> float:
        extra = (self.tb.now() - self._seg_start_mono) if self._seg_start_mono is not None else 0.0
        return self._recorded_s + extra

    def status(self) -> dict:
        size = 0
        if self.exp_dir:
            for k in self._files:
                p = os.path.join(self.exp_dir, FILES[k])
                size += os.path.getsize(p) if os.path.exists(p) else 0
            if self._video_path and os.path.exists(self._video_path):
                size += os.path.getsize(self._video_path)
        return dict(state=self.state, recorded_s=self.recorded_seconds(), segment=self.segment, frames=self.frames_written,
                    dropped=self.frames_dropped, queued=self._vq.qsize(), rows=dict(self.rows), size_mb=size / 1e6, error=self.error)

    def recording_info(self) -> dict:
        c = CODECS[self.codec]
        return dict(video_file=os.path.basename(self._video_path) if self._video_path else None, codec=c['fourcc'], lossless=c['lossless'],
                    codec_note=c['note'], container_fps_nominal=self.container_fps,
                    frame_timestamps='frames.csv (t_mono per frame, stamped in the camera grab thread); the container fps is nominal only',
                    frame_size=self._video_size, frames_written=self.frames_written, frames_dropped=self.frames_dropped,
                    rows=dict(self.rows), segments=self.segments, recorded_seconds=self._recorded_s,
                    files={k: FILES[k] for k in self._files}, error=self.error,
                    estimates=(self.field_estimator.describe() if self.field_estimator is not None else None),
                    time_reference=self.tb.to_dict())
