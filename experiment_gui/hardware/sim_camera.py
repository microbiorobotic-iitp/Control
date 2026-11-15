"""Synthetic microscope for the simulator: renders the MeniscusSim robot as a dark particle on a bright,
slightly noisy background at a fixed frame rate, and advances the simulator one frame per snapshot.
Lets the whole GUI flow (box selection, tracker learning, velocity mode, recording) run without hardware."""
from __future__ import annotations

import time

import cv2
import numpy as np

import config as C


class SimCamera:
    def __init__(self, sim, fps: float = 30.0, radius_px: float = 25.0, size=None, seed: int = 1):
        self.sim = sim
        self.dt = 1.0 / float(fps)
        self.fps = float(fps)
        self.W, self.H = size or C.FRAME_SIZE
        self.radius = float(radius_px)
        self.rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        vignette = 1.0 - 0.15 * (((xx - self.W / 2) / self.W) ** 2 + ((yy - self.H / 2) / self.H) ** 2)
        bg = (190 * vignette).astype(np.float32)
        for _ in range(40):                                   # dust specks
            x, y = self.rng.integers(0, self.W), self.rng.integers(0, self.H)
            cv2.circle(bg, (int(x), int(y)), int(self.rng.integers(1, 3)), float(self.rng.integers(120, 170)), -1)
        self.bg = bg
        self._next = time.perf_counter()
        self.frames = 0
        self.listeners = []         # fn(frame, t_perf, count), same contract as hardware.Camera
        self._last = None

    def warmup(self):
        pass

    def snapshot(self, timeout: float = 5.0):
        now = time.perf_counter()
        wait = self._next - now
        if wait > 0:
            time.sleep(wait)
        self._next = max(self._next + self.dt, time.perf_counter())
        self.sim.step(self.sim.u, self.dt)
        with self.sim.lock:
            x, y = float(self.sim.pos[0]), float(self.sim.pos[1])
        img = self.bg + self.rng.normal(0.0, 2.0, self.bg.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.ellipse(img, (int(round(x)), int(round(y))), (int(self.radius), int(self.radius * 0.85)), 20.0, 0, 360, 88, -1)
        cv2.ellipse(img, (int(round(x)), int(round(y))), (int(self.radius), int(self.radius * 0.85)), 20.0, 0, 360, 60, 2)
        self.frames += 1
        frame = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        t_perf = time.perf_counter()
        self._last = (frame, t_perf, self.frames)
        for fn in list(self.listeners):
            try:
                fn(frame, t_perf, self.frames)
            except Exception:
                pass
        return frame

    def snapshot_ts(self, timeout: float = 5.0):
        frame = self.snapshot(timeout)
        return frame, self._last[1], self._last[2]

    def release(self):
        pass
