"""Keyboard input: non-blocking key readers (terminal or OpenCV window) and the keyboard session.

* ``TerminalKeyReader``  - raw/cbreak terminal reader (POSIX termios or Windows msvcrt), non-blocking.
* ``decode_cv2_key``     - maps cv2.waitKeyEx codes to the same key names (works when the camera
                           preview window has focus, like manual.py).
* ``KeyQueueReader``     - thread-safe queue another thread (e.g. the preview window) pushes keys into.
* ``keyboard_session``   - modal loop: reads keys, maps them, submits commands, heartbeats, prints status.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from typing import List, Optional

import config as C
from ..commands import Command
from .keymap import EXIT, HELP, HELP_KEY, key_to_commands

# cv2.waitKeyEx codes seen on Windows / Linux (GTK/Qt) for the arrows; same sets as manual.py plus left/right
UP_CODES = {2490368, 65362, 0x260000}
DOWN_CODES = {2621440, 65364, 0x280000}
LEFT_CODES = {2424832, 65361, 0x250000}
RIGHT_CODES = {2555904, 65363, 0x270000}


def decode_cv2_key(code: int) -> Optional[str]:
    if code is None or code == -1:
        return None
    if code in UP_CODES:
        return 'up'
    if code in DOWN_CODES:
        return 'down'
    if code in LEFT_CODES:
        return 'left'
    if code in RIGHT_CODES:
        return 'right'
    if code == 27:
        return 'esc'
    if code == 32:
        return 'space'
    if 0 <= code < 256:
        return chr(code).lower()
    return None


class KeyQueueReader:
    """Keys pushed from another thread (e.g. the OpenCV preview loop)."""

    def __init__(self):
        self.q = queue.Queue()

    def push(self, key: Optional[str]):
        if key is not None:
            self.q.put(key)

    def start(self):
        pass

    def stop(self):
        pass

    def read_keys(self) -> List[str]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out


class TerminalKeyReader:
    """Non-blocking single-key reader for the controlling terminal."""

    ESC_SEQ = {'[A': 'up', '[B': 'down', '[C': 'right', '[D': 'left', 'OA': 'up', 'OB': 'down', 'OC': 'right', 'OD': 'left'}

    def __init__(self, stream=None):
        self.stream = stream or sys.stdin
        self.windows = os.name == 'nt'
        self._old = None
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self):
        try:
            if not self.stream.isatty():             # piped stdin (tests / scripted runs): nothing to read
                self._active = False
                return
        except (AttributeError, ValueError):
            self._active = False
            return
        if self.windows:
            self._active = True
            return
        import termios
        import tty
        fd = self.stream.fileno()
        self._old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        self._active = True

    def stop(self):
        if not self._active:
            return
        self._active = False
        if not self.windows and self._old is not None:
            import termios
            termios.tcsetattr(self.stream.fileno(), termios.TCSADRAIN, self._old)

    def _read_windows(self) -> List[str]:
        import msvcrt
        out = []
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ('\x00', '\xe0'):
                code = msvcrt.getwch()
                out.append({'H': 'up', 'P': 'down', 'K': 'left', 'M': 'right'}.get(code))
            elif ch == '\x1b':
                out.append('esc')
            elif ch == ' ':
                out.append('space')
            else:
                out.append(ch.lower())
        return [k for k in out if k]

    def _read_posix(self) -> List[str]:
        import select
        out = []
        fd = self.stream.fileno()
        while select.select([fd], [], [], 0)[0]:
            ch = os.read(fd, 1).decode(errors='ignore')
            if ch == '\x1b':
                seq = ''
                while select.select([fd], [], [], 0.01)[0] and len(seq) < 2:
                    seq += os.read(fd, 1).decode(errors='ignore')
                out.append(self.ESC_SEQ.get(seq, 'esc'))
            elif ch == ' ':
                out.append('space')
            elif ch in ('\r', '\n'):
                continue
            elif ch:
                out.append(ch.lower())
        return out

    def read_keys(self) -> List[str]:
        if not self._active:
            return []
        return self._read_windows() if self.windows else self._read_posix()


def format_status(s) -> str:
    """One-line status for the keyboard interface."""
    meas = ''
    if s.feedback_available:
        if s.robot_visible and s.pos_img is not None:
            meas = f" | pos=({s.pos_img[0]:.0f},{s.pos_img[1]:.0f})"
            if s.speed_along is not None:
                meas += f" v_along={s.speed_along:+.1f}px/s"
        else:
            meas = ' | ROBOT NOT VISIBLE'
    state = 'RUN' if s.enabled else ('ARMED' if s.armed else 'disarmed')
    return (f"[{state}:{s.reason}] {s.mode} dir={s.direction_deg:6.1f}deg mag={s.magnitude:+8.3f} {s.units} "
            f"(lim {s.limit:.3g}) pwm={s.pwm_magnitude:.4f}{meas} src={s.active_source}")


def keyboard_session(runtime, readers=None, out=None, poll_hz: float = 50.0, status_hz: float = None,
                     stop_event: Optional[threading.Event] = None, max_seconds: Optional[float] = None):
    """Run the modal keyboard interface until Esc.  Returns the number of commands submitted."""
    out = out or sys.stdout
    status_hz = C.STATUS_HZ if status_hz is None else status_hz
    readers = readers if readers is not None else [TerminalKeyReader()]
    for r in readers:
        r.start()
    if not any(getattr(r, 'active', True) for r in readers):
        out.write('keyboard interface needs an interactive terminal (stdin is not a TTY) or the camera preview window\n')
        return 0
    out.write(runtime.set_source('keyboard') + '\n')
    out.write('Keyboard control.  H = help, Esc = exit.  ' +
              ('Press E to arm.\n' if not runtime.status().armed else '\n'))
    n = 0
    t0 = time.perf_counter()
    last_status = 0.0
    try:
        while not (stop_event is not None and stop_event.is_set()):
            now = time.perf_counter()
            if max_seconds is not None and now - t0 > max_seconds:
                break
            runtime.heartbeat('keyboard')
            st = runtime.status()
            for r in readers:
                for key in r.read_keys():
                    res = key_to_commands(key, st.mode, st.armed, 'keyboard', now)
                    if res == EXIT:
                        return n
                    if res == HELP_KEY:
                        out.write('\n' + HELP + '\n')
                        continue
                    for cmd in res or []:
                        d = runtime.submit(cmd)
                        n += 1
                        if not d.enabled:
                            out.write(f'\n{d.reason}\n')
                    st = runtime.status()
            if now - last_status >= 1.0 / status_hz:
                last_status = now
                out.write('\r' + format_status(st)[:150].ljust(150))
                out.flush()
            time.sleep(1.0 / poll_hz)
    finally:
        for r in readers:
            r.stop()
        out.write('\n' + runtime.set_source('cli') + '\n')
    return n
