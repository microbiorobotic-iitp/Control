"""drive.py - teleoperation entry point (CLI + keyboard + Xbox controller) for the coil system.

    python drive.py                      simulator (default, safe): CLI with keyboard / xbox available
    python drive.py --xbox               simulator, start polling the gamepad immediately
    python drive.py --keyboard           simulator, open the keyboard session immediately
    python drive.py --dry-run            no simulator, no hardware: command/validation testing only
    python drive.py --hardware           REAL COILS (Arduino on config.ARDUINO_PORT) + camera tracker
    python drive.py --hardware --no-camera   real coils, open loop only (pwm mode)

Nothing moves until 'arm' (CLI), E (keyboard) or Start (gamepad).  See README.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import numpy as np

import config as C
from hardware import resolve_port
from microctl.cli import CLI
from microctl.inputs.keyboard import KeyQueueReader, TerminalKeyReader, decode_cv2_key, keyboard_session
from microctl.plant import ArduinoCoilDriver, MeniscusSim, NoFeedback, NullCoilDriver, SimCoilDriver, SimFeedback, TrackerFeedback
from microctl.runtime import ControlRuntime

WIN = 'Microrobot teleop'


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--sim', action='store_true', help='use the built-in meniscus simulator (default)')
    g.add_argument('--hardware', action='store_true', help='drive the real coils through the Arduino')
    g.add_argument('--dry-run', action='store_true', help='no plant at all (null driver, no feedback)')
    ap.add_argument('--no-camera', action='store_true', help='hardware without the camera tracker (open loop only)')
    ap.add_argument('--port', default=None, help=f'Arduino port (default config.ARDUINO_PORT = {C.ARDUINO_PORT})')
    ap.add_argument('--controller', choices=['pid', 'pid2', 'adrc', 'adaptive', 'smc'], default=None, help='velocity controller (config.VELOCITY_CONTROLLER)')
    ap.add_argument('--estimator', choices=['ema', 'hgo', 'eso'], default=None, help='velocity estimator (config.VELOCITY_ESTIMATOR)')
    ap.add_argument('--xbox', action='store_true', help='start the gamepad source at launch')
    ap.add_argument('--keyboard', action='store_true', help='open the keyboard session at launch')
    ap.add_argument('--log', default=None, help='CSV file to record one row per control tick')
    ap.add_argument('--loop-hz', type=float, default=C.LOOP_HZ, help='loop rate when the camera does not pace the loop')
    ap.add_argument('--no-preview', action='store_true', help='hardware: do not open the camera preview window')
    ap.add_argument('--yes', action='store_true', help='skip the hardware confirmation prompt')
    return ap.parse_args(argv)


def confirm_hardware(args):
    port = args.port = resolve_port(args.port or C.ARDUINO_PORT)
    print(f'About to connect to the coil driver on {port}.  Duty limit {C.TELEOP_DUTY_LIMIT} (hard max {C.MAX_PWM}).')
    print('Outputs stay OFF until you arm.  Make sure the workspace, coil current limits and cooling are ready.')
    if args.yes:
        return True
    return input("Type 'yes' to continue: ").strip().lower() == 'yes'


class Preview:
    """Camera preview with a HUD; keys pressed in the window are forwarded to the keyboard session.

    Must run on the MAIN thread: OpenCV's Qt/Cocoa GUI backends only render windows from the thread that
    created them (the tracker setup already created the window there).  The CLI prompt therefore runs in
    a background thread while this loop owns the main thread."""

    def __init__(self, feedback, runtime, keys: KeyQueueReader, fps=30):
        self.fb, self.rt, self.keys, self.fps = feedback, runtime, keys, fps
        self.running = True

    def run(self, until=lambda: False):
        import cv2
        delay = max(1, int(1000 / self.fps))
        while self.running and not until():
            frame = self.fb.last_frame
            if frame is not None:
                img = frame.copy()
                s = self.rt.status()
                if s.pos_img is not None:
                    c = (int(s.pos_img[0]), int(s.pos_img[1]))
                    cv2.circle(img, c, 12, (0, 255, 0), 2)
                    r = np.radians(s.shaped_direction_deg)
                    end = (int(c[0] + 40 * np.cos(r)), int(c[1] - 40 * np.sin(r)))
                    cv2.arrowedLine(img, c, end, (0, 255, 255), 2, tipLength=0.3)
                hud = [f"{'RUN' if s.enabled else 'OFF'} {s.reason} | src {s.active_source} | mode {s.mode}",
                       f"dir {s.direction_deg:.0f} deg  mag {s.magnitude:+.3g} {s.units} (lim {s.limit:.3g})  pwm {s.pwm_magnitude:.3f}",
                       f"v_along {s.speed_along:+.1f} px/s" if s.speed_along is not None else 'no velocity estimate',
                       'keys: W/S mag  A/D dir  Space stop  E arm  M mode  Esc leave keyboard']
                from experiment_gui.gui.main_window import draw_hud     # one HUD renderer for both front ends
                draw_hud(img, hud)
                cv2.imshow(WIN, img)
            self.keys.push(decode_cv2_key(cv2.waitKeyEx(delay)))
        cv2.destroyAllWindows()


def build_hardware(args):
    driver = ArduinoCoilDriver(args.port or C.ARDUINO_PORT, C.PINS)
    feedback, preview_fb = NoFeedback(), None
    if not args.no_camera:
        import cv2
        from hardware import Camera
        from tracker import setup_tracker
        cam = Camera()
        cam.warmup()
        cv2.namedWindow(WIN)
        tracker = setup_tracker(cam, WIN, C.TRACK_LEARN_FRAMES, C.TRACK_MAX_SPEED, C.TRACK_DARK_MARGIN)
        if tracker is None:
            cam.release()
            cv2.destroyAllWindows()
            raise SystemExit('tracker setup cancelled')
        tracker.reset_clock()
        feedback = TrackerFeedback(cam, tracker, WIN)
        preview_fb = feedback
    return driver, feedback, preview_fb


def main(argv=None):
    args = parse_args(argv)
    calib = None
    preview = None
    gamepad = None
    if args.hardware:
        if not confirm_hardware(args):
            print('aborted')
            return 1
        driver, feedback, preview_fb = build_hardware(args)
        from storage import load_calibration
        calib = load_calibration()
        if not args.no_camera:
            print('camera tracker ready; velocity mode available')
    elif args.dry_run:
        driver, feedback, preview_fb = NullCoilDriver(), NoFeedback(), None
    else:
        sim = MeniscusSim()
        driver, feedback, preview_fb = SimCoilDriver(sim), SimFeedback(sim, 1.0 / args.loop_hz), None
        print('SIMULATOR: a meniscus-floating robot with camera-like noisy position feedback (nothing physical moves)')

    rt = ControlRuntime(driver, feedback, calib=calib, controller=args.controller, estimator=args.estimator,
                        loop_hz=args.loop_hz, log_path=args.log)
    key_queue = KeyQueueReader()
    if preview_fb is not None and not args.no_preview:
        preview = Preview(preview_fb, rt, key_queue)

    def start_gamepad():
        nonlocal gamepad
        if gamepad is None:
            from microctl.inputs.gamepad import GamepadSource
            try:
                gamepad = GamepadSource(rt, on_message=lambda m: print('\n[gamepad] ' + m))
                gamepad.start()
            except Exception as e:
                gamepad = None
                return f'error: cannot start the gamepad backend: {e!r} (pip install pygame)'
        return 'gamepad polling (Start = arm/disarm, B = stop, Back = e-stop)'

    def stop_gamepad():
        nonlocal gamepad
        if gamepad is not None:
            gamepad.stop()
            gamepad = None

    def run_keyboard():
        readers = [TerminalKeyReader()] + ([key_queue] if preview is not None else [])
        return keyboard_session(rt, readers)

    cli = CLI(rt, keyboard_runner=run_keyboard, gamepad_starter=start_gamepad, gamepad_stopper=stop_gamepad,
              extra_diagnostics=lambda: gamepad.diagnostics() if gamepad else 'gamepad  : not started')
    rt.start()
    cli_thread = None
    try:
        if args.xbox:
            print(cli.execute('control xbox'))
        if args.keyboard:
            print(cli.execute('control keyboard'))
        if preview:
            cli_thread = threading.Thread(target=cli.loop, name='cli', daemon=True)
            cli_thread.start()
            preview.run(until=lambda: not cli_thread.is_alive())   # GUI on the main thread until 'exit'
        else:
            cli.loop()
    finally:
        print('shutting down: outputs off')
        cli.running = False
        stop_gamepad()
        if preview:
            preview.running = False
        rt.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
