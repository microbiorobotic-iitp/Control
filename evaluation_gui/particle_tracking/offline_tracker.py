"""Offline particle tracking over a recorded video with manual correction.

Frame-to-frame association reuses the proven live tracker (`tracker.RobotTracker`: learned area / shape /
darkness gates, reachability gate, partial-at-edge fitting, no coasting), run on the recorded frames.  For
every video frame the result row holds the status (full / partial / absent / manual), a confidence, the
centroid and the full geometry of the accepted contour (`particle_detection.geometry`), in px and, when a
calibration is set, in um.  Timestamps come from frames.csv; absent frames keep NaN positions (no
interpolation, phase 7 handles gaps explicitly).

Manual correction: ``reseed(frame, roi)`` restarts the tracker from a box drawn on that frame and tracks
forward from there, replacing the rows from that frame on; the rows written by a reseed carry
``manual = 1`` on the seed frame.  ``clear_from(frame)`` removes rows from that frame on.

Output: ``<experiment>/analysis/track.csv`` (+ ``track_meta.json`` with parameters, calibration and shape class).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Callable, Dict, Optional

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tracker import RobotTracker, init_from_roi, prep  # noqa: E402  (root module: cv2 + numpy only)

from ..particle_detection import GEOMETRY_KEYS, UM_KEYS, geometry  # noqa: E402

TRACK_COLUMNS = ['frame_index', 'source_frame_index', 'segment', 't_mono', 't_utc', 'status', 'confidence', 'manual'] + GEOMETRY_KEYS + UM_KEYS
CONFIDENCE = {'full': 1.0, 'partial': 0.5, 'absent': 0.0, 'manual': 1.0}


def track_path(exp_dir: str) -> str:
    return os.path.join(exp_dir, 'analysis', 'track.csv')


class OfflineTracker:
    def __init__(self, experiment, um_per_px: Optional[float] = None, learn_frames: int = 15, max_speed_px_s: Optional[float] = None,
                 dark_margin: float = 12.0):
        self.exp = experiment
        self.um_per_px = um_per_px
        self.learn_frames = int(learn_frames)
        self.max_speed_px_s = max_speed_px_s
        self.dark_margin = float(dark_margin)
        self.frames = experiment.frames
        self.n = 0 if self.frames is None else len(self.frames)
        self.rows: Dict[int, dict] = {}
        self.contours: Dict[int, np.ndarray] = {}
        self.params = dict(learn_frames=self.learn_frames, max_speed_px_s=max_speed_px_s, dark_margin=dark_margin, tracker='tracker.RobotTracker (offline)')
        self.seeds = []

    # ---- helpers -------------------------------------------------------------------------------------
    def _t(self, i: int) -> float:
        return float(self.frames['t_mono'].iloc[i])

    def _empty_row(self, i: int, status='absent') -> dict:
        f = self.frames.iloc[i]
        r = dict(frame_index=int(i), source_frame_index=int(f['source_frame_index']), segment=int(f['segment']), t_mono=float(f['t_mono']),
                 t_utc=f['t_utc'], status=status, confidence=CONFIDENCE.get(status, 0.0), manual=0)
        for k in GEOMETRY_KEYS + UM_KEYS:
            r[k] = float('nan')
        return r

    # ---- tracking ------------------------------------------------------------------------------------
    def reseed(self, frame_index: int, roi, end_frame: Optional[int] = None, progress: Optional[Callable[[int, int], bool]] = None) -> int:
        """Start (or restart) tracking from a box on ``frame_index`` and track forward.  Returns rows written.
        ``progress(i, n)`` may return False to stop early."""
        reader = self.exp.open_video()
        try:
            end = self.n - 1 if end_frame is None else min(int(end_frame), self.n - 1)
            self.clear_from(frame_index)
            frame = reader.read(frame_index)
            if frame is None:
                raise ValueError(f'cannot read frame {frame_index}')
            g0 = prep(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            c0 = init_from_roi(g0, roi)
            if c0 is None:
                raise ValueError('no dark blob inside the box')
            tr = RobotTracker(g0, c0, self.max_speed_px_s, self.dark_margin, now=self._t(frame_index))
            self.seeds.append(dict(frame_index=int(frame_index), roi=[int(v) for v in roi]))
            written = 0
            learned = 0
            for i in range(frame_index, end + 1):
                if i > frame_index:
                    frame = reader.read(i)
                    if frame is None:
                        self.rows[i] = self._empty_row(i)
                        continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                res = tr.step(gray, now=self._t(i))
                if not tr.locked:
                    learned += 1
                    if learned >= self.learn_frames and len(tr.hist) >= max(5, self.learn_frames // 2):
                        tr.lock()
                row = self._empty_row(i, 'absent' if res is None else res['kind'])
                if res is not None:
                    row.update(geometry(res['contour'], self.um_per_px))
                    self.contours[i] = res['contour']
                if i == frame_index:
                    row['manual'] = 1
                    row['status'] = 'manual' if res is not None else 'absent'
                    row['confidence'] = CONFIDENCE[row['status']]
                self.rows[i] = row
                written += 1
                if progress is not None and not progress(i, end):
                    break
            return written
        finally:
            reader.close()

    def clear_from(self, frame_index: int):
        for i in [k for k in self.rows if k >= frame_index]:
            self.rows.pop(i, None)
            self.contours.pop(i, None)
        self.seeds = [s for s in self.seeds if s['frame_index'] < frame_index]

    # ---- results -------------------------------------------------------------------------------------
    def dataframe(self) -> pd.DataFrame:
        rows = [self.rows.get(i, self._empty_row(i)) for i in range(self.n)] if self.n else []
        return pd.DataFrame(rows, columns=TRACK_COLUMNS)

    def coverage(self) -> dict:
        df = self.dataframe()
        n = len(df)
        st = df['status'].value_counts().to_dict() if n else {}
        return dict(frames=n, tracked=int(st.get('full', 0) + st.get('partial', 0) + st.get('manual', 0)), full=int(st.get('full', 0)),
                    partial=int(st.get('partial', 0)), absent=int(st.get('absent', 0)), manual_seeds=len(self.seeds))

    def save(self, exp_dir: Optional[str] = None, calibration: Optional[dict] = None, shape: str = '') -> str:
        d = exp_dir or self.exp.path
        path = track_path(d)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.dataframe().to_csv(path, index=False, float_format='%.4f')
        meta = dict(columns=TRACK_COLUMNS, params=self.params, seeds=self.seeds, coverage=self.coverage(),
                    um_per_px=self.um_per_px, calibration=calibration, particle_shape_initial=shape,
                    note='positions in image px (y down); um columns only when a calibration was set; absent frames are NaN, never interpolated')
        with open(os.path.join(os.path.dirname(path), 'track_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, default=str)
        np.savez_compressed(os.path.join(os.path.dirname(path), 'track_contours.npz'),
                            **{f'f{i}': c.reshape(-1, 2) for i, c in self.contours.items()})
        return path

    @staticmethod
    def load_csv(exp_dir: str) -> Optional[pd.DataFrame]:
        p = track_path(exp_dir)
        return pd.read_csv(p) if os.path.isfile(p) else None
