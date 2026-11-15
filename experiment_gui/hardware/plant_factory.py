"""Builds driver + feedback + runtime for the three ways the GUI can run: simulator, dry run, hardware.
Thin wrapper over the existing modules; no coil logic lives here."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import config as C
from microctl.plant import ArduinoCoilDriver, MeniscusSim, NoFeedback, NullCoilDriver, SimCoilDriver
from microctl.runtime import ControlRuntime

from .live_feedback import LiveTrackerFeedback
from .sim_camera import SimCamera


@dataclass
class Plant:
    kind: str                       # 'sim' | 'dry-run' | 'camera-only' | 'hardware'
    driver: object
    feedback: object
    camera: Optional[object]
    sim: Optional[MeniscusSim]
    description: str
    camera_info: dict


def build_plant(kind: str = 'sim', port: Optional[str] = None, no_camera: bool = False,
                controller: Optional[str] = None, estimator: Optional[str] = None, fps: float = 30.0,
                camera_index: Optional[int] = None):
    calib = None
    camera_info = {}
    if kind == 'dry-run':
        driver, feedback, cam, sim = NullCoilDriver(), NoFeedback(), None, None
        desc = 'DRY RUN: no plant at all (null driver, no camera)'
    elif kind == 'sim':
        sim = MeniscusSim()
        cam = SimCamera(sim, fps=fps)
        driver, feedback = SimCoilDriver(sim), LiveTrackerFeedback(cam)
        desc = 'SIMULATOR: synthetic microscope + meniscus-floating particle (nothing physical moves)'
        camera_info = dict(device_name='simulated microscope', index=-1, width=cam.W, height=cam.H, nominal_fps=fps, backend='sim')
    elif kind == 'camera-only':
        from hardware import Camera, find_camera
        driver, sim = NullCoilDriver(), None
        cam = Camera(index=C.CAMERA_INDEX if camera_index is None else camera_index)
        cam.warmup()
        feedback = LiveTrackerFeedback(cam)
        desc = 'CAMERA ONLY: real camera + null coil driver (no Arduino; nothing physical moves)'
        try:
            import cv2
            camera_info = dict(device_name=getattr(C, 'CAMERA_NAME', ''), index=int(find_camera(camera_index)),
                               width=int(cam.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cam.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                               nominal_fps=float(cam.cap.get(cv2.CAP_PROP_FPS) or 0.0), backend=cam.cap.getBackendName())
        except Exception:
            camera_info = {}
    elif kind == 'hardware':
        driver = ArduinoCoilDriver(port or C.ARDUINO_PORT, C.PINS)
        sim = None
        if no_camera:
            feedback, cam = NoFeedback(), None
            desc = f'HARDWARE: {driver.info()}, no camera (PWM / coils modes only)'
        else:
            from hardware import Camera, find_camera
            cam = Camera(index=C.CAMERA_INDEX if camera_index is None else camera_index)
            cam.warmup()
            feedback = LiveTrackerFeedback(cam)
            desc = f'HARDWARE: {driver.info()} + camera'
            try:
                import cv2
                camera_info = dict(device_name=getattr(C, 'CAMERA_NAME', ''), index=int(find_camera()),
                                   width=int(cam.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cam.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                   nominal_fps=float(cam.cap.get(cv2.CAP_PROP_FPS) or 0.0), backend=cam.cap.getBackendName())
            except Exception:
                camera_info = dict(device_name=getattr(C, 'CAMERA_NAME', ''))
        from storage import load_calibration
        calib = load_calibration()
    else:
        raise ValueError(f'unknown plant kind {kind!r}')
    rt = ControlRuntime(driver, feedback, calib=calib, controller=controller, estimator=estimator)
    return rt, Plant(kind, driver, feedback, cam, sim, desc, camera_info)
