"""Camera-paced feedback source for the GUI: frames are always grabbed (live view, recording), the tracker
is optional and is set up from a box drawn on the live view instead of OpenCV's selectROI.

States: 'none' (no robot selected, velocity mode unavailable) -> 'learning' (TRACK_LEARN_FRAMES live frames)
-> 'locked' (positions flow to the controller) or 'failed'.  Same tracker, same learning rule as
tracker.setup_tracker(); only the user interaction moved to Qt.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

import cv2
import numpy as np

import config as C
from microctl.plant import Sample
from tracker import RobotTracker, init_from_roi, prep


def _init_from_roi_threshold(gray_blur, rect, thresh):
    """Largest contour darker than ``thresh`` inside rect (full-image coordinates), or None."""
    x, y, w, h = [int(v) for v in rect]
    crop = gray_blur[y:y + h, x:x + w]
    if crop.size == 0:
        return None
    _, m = cv2.threshold(crop, float(thresh), 255, cv2.THRESH_BINARY_INV)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if cv2.contourArea(c) >= 10]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return c + np.array([[[x, y]]], dtype=c.dtype)


class LiveTrackerFeedback:
    paces_loop = True

    def __init__(self, cam, learn_frames: Optional[int] = None, max_speed=None, dark_margin=None):
        self.cam = cam
        self.learn_frames = int(C.TRACK_LEARN_FRAMES if learn_frames is None else learn_frames)
        self.max_speed = C.TRACK_MAX_SPEED if max_speed is None else max_speed
        self.dark_margin = C.TRACK_DARK_MARGIN if dark_margin is None else dark_margin
        self.lock = threading.Lock()
        self.tracker: Optional[RobotTracker] = None
        self.state = 'none'
        self.message = 'no robot selected: draw a box around it on the live view'
        self._pending = None
        self._learned = 0
        self.last_frame = None
        self.last_t_perf = 0.0
        self.frame_index = -1
        self.last_result = None
        self.frame_listeners: List[Callable] = []     # fn(frame_bgr, t_perf, frame_index): recorder hook (phase 2)

    # ---- GUI side -----------------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.state == 'locked'

    def select(self, rect, thresh=None):
        """rect = (x, y, w, h) in image pixels; applied by the loop thread on its next frame.  ``thresh``: seed the
        tracker with the largest blob darker than this fixed grey level inside the box (for a very dark particle next
        to darker-than-background structures, where Otsu would pick the structure); None = Otsu as before."""
        with self.lock:
            self._pending = (tuple(int(v) for v in rect), None if thresh is None else float(thresh))

    def clear(self):
        with self.lock:
            self.tracker = None
            self.state = 'none'
            self.last_result = None
            self.message = 'robot deselected'

    def latest(self):
        with self.lock:
            R = float(self.tracker.R) if self.tracker is not None else None
            return (self.last_frame, self.last_t_perf, self.frame_index, self.last_result, self.state, self.message, R)

    # ---- loop side ---------------------------------------------------------------------------
    def read(self, now: float) -> Sample:
        if hasattr(self.cam, 'snapshot_ts'):
            frame, t_perf, src_index = self.cam.snapshot_ts()      # stamped in the grab thread, camera counter
        else:
            frame, t_perf, src_index = self.cam.snapshot(), time.perf_counter(), self.frame_index + 1
        now = t_perf                                                 # observation time: tracker clock and Sample.t use it
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = None
        with self.lock:
            self.last_frame = frame
            self.last_t_perf = t_perf
            self.frame_index = int(src_index)
            if self._pending is not None:
                (rect, thresh), self._pending = self._pending, None
                g = prep(gray)
                c0 = init_from_roi(g, rect) if thresh is None else _init_from_roi_threshold(g, rect, thresh)
                if c0 is None:
                    self.tracker, self.state, self.message = None, 'failed', 'no dark blob inside the box, try again'
                else:
                    self.tracker = RobotTracker(g, c0, self.max_speed, self.dark_margin, now=now)
                    self.state, self._learned = 'learning', 0
                    self.message = f'learning the robot shape over {self.learn_frames} frames ...'
            elif self.tracker is not None:
                res = self.tracker.step(gray, now=now)
                if self.state == 'learning':
                    self._learned += 1
                    if self._learned >= self.learn_frames:
                        if len(self.tracker.hist) >= max(5, self.learn_frames // 2):
                            self.tracker.lock()
                            self.tracker.reset_clock(now)
                            self.state = 'locked'
                            self.message = f'tracker locked: R {self.tracker.R:.1f} px, darkness {self.tracker.robot_int:.0f}, bg {self.tracker.bg:.0f}'
                        else:
                            self.tracker, self.state = None, 'failed'
                            self.message = 'could not follow the robot while learning, select it again'
            self.last_result = res
            state = self.state
            idx = self.frame_index
        for fn in list(self.frame_listeners):
            try:
                fn(frame, t_perf, idx)
            except Exception:
                pass
        if state == 'locked' and res is not None:
            return Sample(now, res['center'].copy(), res['kind'], True)
        return Sample(now, None, None, state == 'locked')

    def close(self):
        try:
            self.cam.release()
        except Exception:
            pass
