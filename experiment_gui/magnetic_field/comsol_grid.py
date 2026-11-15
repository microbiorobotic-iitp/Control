"""COMSOL-exported field maps: one text/CSV file per coil, columns x y [z] Bx By [Bz] (header lines start
with '%' as COMSOL writes them, or a plain CSV header).  Values are interpolated at a point and scaled
linearly with coil current relative to the current the export was computed for (stated in the file name or
given explicitly).  Gradients: central finite differences on the interpolant.

Units are declared, not guessed: the loader needs ``length_unit`` ('mm' or 'm') and ``field_unit`` ('T' or
'mT') and converts to mm / mT.  Only 2-D (x, y) maps are used; z columns are ignored at z = 0 plane.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

VERSION = 'comsol_grid_v1 (linear interpolation of an exported planar map, scaled linearly with current)'


class ComsolGrid:
    def __init__(self, path: str, export_current_a: float, length_unit: str = 'mm', field_unit: str = 'T', coil_name: str = ''):
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        self.path, self.export_current_a, self.coil_name = path, float(export_current_a), coil_name
        data = np.loadtxt(path, comments='%', delimiter=None if not path.endswith('.csv') else ',', ndmin=2)
        if data.shape[1] < 4:
            raise ValueError('expected at least 4 columns: x y Bx By')
        ncoord = 3 if data.shape[1] >= 6 else 2
        xy = data[:, :2] * (1e3 if length_unit == 'm' else 1.0)
        b = data[:, ncoord:ncoord + 2] * (1e3 if field_unit == 'T' else 1.0)
        self.n = len(data)
        self.bounds = (xy.min(0).tolist(), xy.max(0).tolist())
        self._lin = LinearNDInterpolator(xy, b)
        self._near = NearestNDInterpolator(xy, b)

    def field_mT(self, p_mm, current_a: float) -> np.ndarray:
        v = self._lin(np.asarray(p_mm, float)[None, :])[0]
        if np.any(np.isnan(v)):
            v = self._near(np.asarray(p_mm, float)[None, :])[0]
        return np.asarray(v, float) * (current_a / self.export_current_a)

    def gradient_mT_per_mm(self, p_mm, current_a: float, eps_mm: float = 0.1) -> np.ndarray:
        p = np.asarray(p_mm, float)
        J = np.zeros((2, 2))
        for j in range(2):
            d = np.zeros(2)
            d[j] = eps_mm
            J[:, j] = (self.field_mT(p + d, current_a) - self.field_mT(p - d, current_a)) / (2 * eps_mm)
        return J

    def describe(self) -> dict:
        return dict(version=VERSION, file=os.path.basename(self.path), coil=self.coil_name, points=self.n,
                    bounds_mm=self.bounds, export_current_a=self.export_current_a)
