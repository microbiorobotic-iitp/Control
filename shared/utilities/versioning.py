"""Software provenance stored with every experiment: git state, library versions, config snapshot."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git_info(root: str = REPO_ROOT) -> dict:
    def run(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=root, stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        except Exception:
            return None
    commit = run('rev-parse', 'HEAD')
    return dict(commit=commit, branch=run('rev-parse', '--abbrev-ref', 'HEAD'),
                dirty=(bool(run('status', '--porcelain')) if commit else None))


def _version(mod: str):
    try:
        m = __import__(mod)
        return getattr(m, '__version__', None) or getattr(m, 'version', None)
    except Exception:
        return None


def software_info() -> dict:
    info = dict(python=sys.version.split()[0], platform=platform.platform(), git=git_info(),
                packages={m: _version(m) for m in ('numpy', 'cv2', 'pygame', 'pyfirmata2', 'PyQt5.QtCore')})
    try:
        from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
        info['packages']['PyQt5'] = PYQT_VERSION_STR
        info['packages']['Qt'] = QT_VERSION_STR
    except Exception:
        pass
    info['packages'].pop('PyQt5.QtCore', None)
    return info


def config_snapshot() -> dict:
    """Every UPPERCASE attribute of config.py that is JSON-serialisable (the full operating configuration)."""
    import config as C
    out = {}
    for k in dir(C):
        if not k.isupper():
            continue
        v = getattr(C, k)
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = repr(v)
    return out
