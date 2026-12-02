"""
Experiment GUI entry point.

    python experiment_gui/main.py                 simulator (synthetic microscope, nothing physical moves)
    python experiment_gui/main.py --hardware      Arduino coils + USB microscope (asks for confirmation)
    python experiment_gui/main.py --dry-run       no plant at all (GUI / command testing)
    python experiment_gui/main.py --camera-only   real camera, no Arduino (tracker / GUI testing)

Options: --port, --no-camera, --controller {pid,pid2,adrc,adaptive,smc}, --estimator {ema,hgo,eso}, --yes,
         --experiments-dir DIR, --fps (simulator frame rate)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--sim', action='store_true', help='simulator (default)')
    g.add_argument('--hardware', action='store_true', help='drive the real coils through the Arduino')
    g.add_argument('--dry-run', action='store_true', help='no plant at all')
    g.add_argument('--camera-only', action='store_true', help='real camera + null coil driver (tracker / GUI testing without the Arduino)')
    ap.add_argument('--port', default=None, help=f'Arduino port (default config.ARDUINO_PORT = {C.ARDUINO_PORT})')
    ap.add_argument('--no-camera', action='store_true', help='hardware without the camera (pwm / coils modes only)')
    ap.add_argument('--controller', choices=['pid', 'pid2', 'adrc', 'adaptive', 'smc'], default=None)
    ap.add_argument('--estimator', choices=['ema', 'hgo', 'eso'], default=None)
    ap.add_argument('--yes', action='store_true', help='skip the hardware confirmation dialog')
    ap.add_argument('--theme', choices=['light', 'dark', 'system'], default='light', help='GUI colour theme (default light)')
    ap.add_argument('--experiments-dir', default=None, help='where experiment folders are created (default ./Experiments)')
    ap.add_argument('--fps', type=float, default=30.0, help='simulator frame rate')
    ap.add_argument('--video-codec', choices=['ffv1', 'mjpg'], default='ffv1', help='raw video codec: ffv1 = lossless MKV (default), mjpg = smaller lossy AVI')
    ap.add_argument('--camera-index', type=int, default=None, help=f'V4L2 / DirectShow camera index (default: config.CAMERA_NAME lookup, else {C.CAMERA_INDEX})')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
    from PyQt5.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from shared.utilities.qt_theme import apply_theme
    apply_theme(app, args.theme)

    from experiment_gui.coil_controller import GuiSource
    from experiment_gui.experiment_manager import ExperimentManager
    from experiment_gui.gui import MainWindow
    from experiment_gui.hardware import build_plant

    kind = 'hardware' if args.hardware else ('dry-run' if args.dry_run else ('camera-only' if args.camera_only else 'sim'))
    if kind == 'hardware' and not args.yes:
        port = args.port or C.ARDUINO_PORT
        text = (f'About to connect to the coil driver on {port}.\nDuty limit {C.TELEOP_DUTY_LIMIT} (hard max {C.MAX_PWM}).\n'
                'Outputs stay OFF until you arm.  Make sure the workspace, coil current limits and cooling are ready.\n\nContinue?')
        if QMessageBox.question(None, 'Connect to hardware?', text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            print('aborted')
            return 1
    try:
        rt, plant = build_plant(kind, port=args.port, no_camera=args.no_camera, controller=args.controller,
                                estimator=args.estimator, fps=args.fps, camera_index=args.camera_index)
    except Exception as e:
        QMessageBox.critical(None, 'Cannot start', f'{type(e).__name__}: {e}')
        raise
    rt.start()
    src = GuiSource(rt)
    manager = ExperimentManager(args.experiments_dir) if args.experiments_dir else ExperimentManager()
    win = MainWindow(rt, plant, src, manager, codec=args.video_codec)
    win.show()
    rc = app.exec_()
    print('shutting down: outputs off')
    return rc


if __name__ == '__main__':
    sys.exit(main())
