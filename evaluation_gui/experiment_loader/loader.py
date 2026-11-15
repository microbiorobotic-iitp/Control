"""Read-only access to one experiment directory (shared.data_schema layout).

* ``Experiment(dir)`` loads experiment.json, recording_info.json and the validation report eagerly, the CSV
  streams lazily as pandas DataFrames (``frames``, ``control``, ``inputs``, ``events``, ``electrical``,
  ``field``), and exposes ``VideoReader`` for frame-accurate access to the raw video.
* Nothing here writes into the experiment directory.  Analysis results go to ``<dir>/analysis/`` (phase 6+).
* Frame <-> time: ``frames.csv`` maps the video frame index to ``t_mono`` / ``t_utc``; ``time_of_frame`` and
  ``frame_at_time`` use it.  Rows of the other streams can be aligned to frames with ``source_frame_index``.
"""
from __future__ import annotations

import json
import os
from functools import cached_property
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from shared.data_schema import FILES
from shared.data_schema.validate import Report, validate_experiment
from shared.metadata import ExperimentMetadata

STREAMS = ('frames', 'control', 'inputs', 'events', 'electrical', 'field')


class VideoReader:
    """Frame-accurate reader.  Sequential reads are cheap; random access seeks (FFV1 / MJPG are intra-frame coded,
    so seeking is exact).  Frame index = position in the video = ``frames.csv.frame_index``."""

    def __init__(self, path: str):
        import cv2
        self.cv2 = cv2
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f'cannot open video {path}')
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.container_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._next = 0

    def read(self, index: int):
        index = int(index)
        if index < 0 or index >= self.n:
            return None
        if index != self._next:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        self._next = index + 1
        return frame if ok else None

    def close(self):
        self.cap.release()


class Experiment:
    def __init__(self, path: str, validate: bool = True, check_hashes: bool = True):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(self.path.rstrip('/'))
        mp = os.path.join(self.path, FILES['experiment'])
        if not os.path.isfile(mp):
            raise FileNotFoundError(f'{mp} not found: not an experiment directory')
        self.meta = ExperimentMetadata.load(mp)
        self.meta_raw = json.load(open(mp, encoding='utf-8'))
        rip = os.path.join(self.path, 'recording_info.json')
        self.recording_info = json.load(open(rip, encoding='utf-8')) if os.path.isfile(rip) else (self.meta.recording or None)
        vp = os.path.join(self.path, FILES['video'])
        self.video_path = vp if os.path.isfile(vp) else (os.path.join(self.path, FILES['video_fallback'])
                                                        if os.path.isfile(os.path.join(self.path, FILES['video_fallback'])) else None)
        self.report: Optional[Report] = validate_experiment(self.path, check_hashes=check_hashes) if validate else None
        self._cache: Dict[str, Optional[pd.DataFrame]] = {}

    # ---- streams -------------------------------------------------------------------------------
    def stream(self, key: str) -> Optional[pd.DataFrame]:
        if key not in STREAMS:
            raise KeyError(key)
        if key not in self._cache:
            p = os.path.join(self.path, FILES[key])
            self._cache[key] = pd.read_csv(p) if os.path.isfile(p) else None
        return self._cache[key]

    @property
    def frames(self): return self.stream('frames')
    @property
    def control(self): return self.stream('control')
    @property
    def inputs(self): return self.stream('inputs')
    @property
    def events(self): return self.stream('events')
    @property
    def electrical(self): return self.stream('electrical')
    @property
    def field(self): return self.stream('field')

    def available_streams(self) -> List[str]:
        return [k for k in STREAMS if os.path.isfile(os.path.join(self.path, FILES[k]))]

    @property
    def has_video(self) -> bool:
        return self.video_path is not None

    def open_video(self) -> VideoReader:
        if not self.has_video:
            raise IOError('no video in this experiment')
        return VideoReader(self.video_path)

    # ---- time <-> frame -------------------------------------------------------------------------
    @cached_property
    def frame_times(self) -> np.ndarray:
        f = self.frames
        return np.array([]) if f is None else f['t_mono'].to_numpy(float)

    def time_of_frame(self, index: int) -> Optional[float]:
        t = self.frame_times
        return float(t[index]) if 0 <= index < len(t) else None

    def frame_at_time(self, t_mono: float) -> Optional[int]:
        t = self.frame_times
        if len(t) == 0:
            return None
        i = int(np.searchsorted(t, t_mono, side='right') - 1)
        return max(0, min(i, len(t) - 1))

    def control_at_frame(self, index: int) -> Optional[pd.Series]:
        """The control row that used this camera frame (by source_frame_index), or None."""
        f, c = self.frames, self.control
        if f is None or c is None or not (0 <= index < len(f)):
            return None
        src = int(f['source_frame_index'].iloc[index])
        rows = c[c['source_frame_index'] == src]
        return rows.iloc[-1] if len(rows) else None

    # ---- summaries --------------------------------------------------------------------------------
    def summary(self) -> dict:
        m = self.meta
        ri = self.recording_info or {}
        d = dict(name=self.name, experiment_id=m.experiment_id, sample_id=m.sample_id, particle_id=m.particle_id,
                 particle_shape=m.particle_shape, created_utc=m.created_utc, operator=m.operator, mode=m.control_mode,
                 controller=m.velocity_controller, video=os.path.basename(self.video_path) if self.video_path else None,
                 frames=ri.get('frames_written'), dropped=ri.get('frames_dropped'), recorded_s=ri.get('recorded_seconds'),
                 segments=len(ri.get('segments') or []), streams=self.available_streams(),
                 valid=None if self.report is None else self.report.ok,
                 errors=0 if self.report is None else len(self.report.errors),
                 warnings=0 if self.report is None else len(self.report.warnings),
                 field_method=(m.field_model or {}).get('method'), pixel_size_um=m.camera.pixel_size_um)
        return d


class ExperimentSet:
    """Several experiments loaded together (comparison, phase 8)."""

    def __init__(self):
        self.items: List[Experiment] = []

    def add(self, path: str, **kw) -> Experiment:
        for e in self.items:
            if e.path == os.path.abspath(path):
                return e
        e = Experiment(path, **kw)
        self.items.append(e)
        return e

    def remove(self, exp: Experiment):
        self.items = [e for e in self.items if e is not exp]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([e.summary() for e in self.items])

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)
