"""Bench measurements of one coil (Y-): duty cycle -> coil current and field at the pole face, with and
without core, from 'magnetic force analysis/exp.csv' (tab separated, two blocks side by side).

These are the only electrical / field MEASUREMENTS in the repository.  They were taken once, on one coil,
at the pole face (0 mm), with a meter and a probe not described in the file.  Everything derived from
them at run time is an ESTIMATE and is labelled as such.  Unit of the field column: mT (operator
decision 2026-11-14).

Entries that break monotonicity are excluded from interpolation and reported in ``anomalies`` (they are
kept in ``raw``); nothing is corrected silently.
"""
from __future__ import annotations

import csv
import hashlib
import os
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(REPO_ROOT, 'magnetic force analysis', 'exp.csv')
VERSION = 'bench_table_v1 (exp.csv, Y- coil, 2026-10)'


class BenchTable:
    def __init__(self, path: str = DEFAULT_PATH, field_unit: str = 'mT'):
        self.path = path
        self.field_unit = field_unit
        self.raw: Dict[str, np.ndarray] = {}         # 'without_core' / 'with_core' -> (n, 3) duty, B, I
        self.clean: Dict[str, np.ndarray] = {}
        self.anomalies: List[str] = []
        self.sha256 = None
        self._load()

    def _load(self):
        with open(self.path, 'rb') as f:
            data = f.read()
        self.sha256 = hashlib.sha256(data).hexdigest()
        rows = list(csv.reader(data.decode('utf-8', 'replace').splitlines(), delimiter='\t'))
        noc, wc = [], []
        for r in rows[2:]:
            try:
                if len(r) >= 3 and r[0].strip():
                    noc.append([float(r[0]), float(r[1]), float(r[2])])
            except ValueError:
                pass
            try:
                if len(r) >= 8 and r[5].strip():
                    wc.append([float(r[5]), float(r[6]), float(r[7])])
            except ValueError:
                pass
        self.raw = {'without_core': np.array(noc, float), 'with_core': np.array(wc, float)}
        for key, arr in self.raw.items():
            if arr.size == 0:
                continue
            keep = np.ones(len(arr), bool)
            for col, name in ((1, 'field'), (2, 'current')):
                # drop points that are higher than any later point (violate monotonic increase with duty)
                for i in range(len(arr)):
                    if np.any(arr[i + 1:, col] < arr[i, col] - 1e-12):
                        keep[i] = False
                        self.anomalies.append(f'{key}: {name} {arr[i, col]:g} at duty {arr[i, 0]:g} exceeds later values; '
                                              f'excluded from interpolation (presumed transcription error, kept in raw)')
            self.clean[key] = arr[keep]

    # ---- lookups ----------------------------------------------------------------------------------
    def _block(self, core: Optional[bool]) -> str:
        return 'with_core' if core else 'without_core'

    def current_a(self, duty: float, core: Optional[bool] = None) -> float:
        """Estimated coil current (A) for a duty; linear interpolation, 0 at duty 0, clipped at the table ends."""
        arr = self.clean[self._block(core)]
        d = np.concatenate([[0.0], arr[:, 0]])
        i = np.concatenate([[0.0], arr[:, 2]])
        return float(np.interp(abs(float(duty)), d, i))

    def field_pole_mT(self, duty: float, core: Optional[bool] = None) -> float:
        """Measured field at the pole face (0 mm) for a duty, interpolated; mT."""
        arr = self.clean[self._block(core)]
        d = np.concatenate([[0.0], arr[:, 0]])
        b = np.concatenate([[0.0], arr[:, 1]])
        return float(np.interp(abs(float(duty)), d, b))

    def describe(self) -> dict:
        return dict(version=VERSION, file=os.path.relpath(self.path, REPO_ROOT), sha256=self.sha256, field_unit=self.field_unit,
                    measured_on='Y- coil only; applied to every coil (assumption: identical coils)',
                    points={k: int(len(v)) for k, v in self.raw.items()}, anomalies=list(self.anomalies))
