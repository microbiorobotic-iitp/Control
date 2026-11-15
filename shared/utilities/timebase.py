"""Common time reference for one session.

* ``t_mono``: seconds since the session started, from ``time.perf_counter()`` (monotonic, sub-ms).  Every
  recorded sample carries this.  The control loop already stamps its ticks with raw ``perf_counter()``
  values; ``elapsed()`` converts them.
* ``t0_utc``: the UTC wall-clock instant of ``t_mono = 0`` for traceability; ``utc_of()`` maps any
  ``t_mono`` to UTC.  Wall-clock time is never used for intervals.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class TimeBase:
    t0_perf: float          # time.perf_counter() at session start
    t0_utc: datetime        # timezone-aware UTC instant of t0_perf

    @classmethod
    def start(cls) -> 'TimeBase':
        return cls(time.perf_counter(), datetime.now(timezone.utc))

    def now(self) -> float:
        """Current t_mono (seconds since session start)."""
        return time.perf_counter() - self.t0_perf

    def elapsed(self, t_perf: float) -> float:
        """Convert a raw perf_counter stamp (as used inside ControlRuntime) to t_mono."""
        return float(t_perf) - self.t0_perf

    def utc_of(self, t_mono: float) -> datetime:
        return self.t0_utc + timedelta(seconds=float(t_mono))

    def utc_iso(self, t_mono: float) -> str:
        return self.utc_of(t_mono).isoformat(timespec='milliseconds')

    def to_dict(self) -> dict:
        return dict(t0_utc=self.t0_utc.isoformat(timespec='microseconds'), monotonic_clock='time.perf_counter',
                    note='t_mono columns are seconds since t0_utc on the monotonic clock; t_utc = t0_utc + t_mono')

    @classmethod
    def from_dict(cls, d: dict) -> 'TimeBase':
        return cls(0.0, datetime.fromisoformat(d['t0_utc']))
