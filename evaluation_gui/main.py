"""
Evaluation GUI entry point (offline; no hardware needed).

    python evaluation_gui/main.py                              start empty, use File > Open
    python evaluation_gui/main.py Experiments/2026*_myexp      open one or more experiment directories
    python evaluation_gui/main.py --all Experiments            load every experiment inside a folder
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*', help='experiment directories')
    ap.add_argument('--all', default=None, metavar='FOLDER', help='load every experiment inside FOLDER')
    ap.add_argument('--theme', choices=['light', 'dark', 'system'], default='light', help='GUI colour theme (default light)')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from shared.utilities.qt_theme import apply_theme
    apply_theme(app, args.theme)
    from evaluation_gui.gui import EvalMainWindow
    paths = list(args.paths)
    if args.all:
        paths += [os.path.join(args.all, n) for n in sorted(os.listdir(args.all))
                  if os.path.isfile(os.path.join(args.all, n, 'experiment.json'))]
    win = EvalMainWindow(paths)
    win.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
