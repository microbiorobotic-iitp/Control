"""Per-tick electrical and magnetic-field ESTIMATES from the commanded duties.

Nothing here is measured at run time (no current sensor, no field probe on the rig).  Every record
carries ``method``, ``model_version`` and ``is_measured = False``; the assumptions are written once into
experiment.json (``field_model``) and repeated in the per-row ``source`` / ``method`` columns.

Chain:  duty (commanded, per coil)
        -> coil current [A]      bench table interpolation (exp.csv, Y- coil, with/without core)
        -> field at a point      'coil_model'          : analytical 4-coil superposition with those currents
                                 'bench_table_scaled'  : measured pole-face field for that duty, scaled to the point
                                                         by the model's fall-off B_model(s)/B_model(0) (captures the
                                                         core empirically, keeps the geometry from the model)
                                 'comsol'              : exported field maps per coil, scaled with current
        -> gradient              central differences of the same source

Point of evaluation: the particle position when a pixel calibration exists (metadata.camera.pixel_size_um,
image centre taken as the dish centre), otherwise the dish centre.  The record says which.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .bench_table import BenchTable
from .coil_model import QuadrupoleModel, ThickSolenoid
from .comsol_grid import ComsolGrid

METHODS = ('coil_model', 'bench_table_scaled', 'comsol')
COIL_NAMES = ('xplus', 'xminus', 'yplus', 'yminus')

ELECTRICAL_COLUMNS = ['t_mono', 't_utc', 'segment', 'duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus',
                      'i_xplus_a', 'i_xminus_a', 'i_yplus_a', 'i_yminus_a', 'current_source',
                      'v_coil_est_v', 'voltage_source', 'is_measured']
FIELD_COLUMNS = ['t_mono', 't_utc', 'segment', 'point', 'x_mm', 'y_mm', 'bx_mT', 'by_mT', 'b_mag_mT',
                 'dbx_dx', 'dbx_dy', 'dby_dx', 'dby_dy', 'grad_bmag_x', 'grad_bmag_y', 'method', 'model_version', 'is_measured']


class FieldEstimator:
    def __init__(self, coil_config, method: str = 'coil_model', bench: Optional[BenchTable] = None, core_fitted: Optional[bool] = None,
                 pixel_size_um: Optional[float] = None, frame_size=(640, 480), comsol: Optional[Dict[str, ComsolGrid]] = None,
                 supply_voltage_v: Optional[float] = None):
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        self.method = method
        self.bench = bench if bench is not None else BenchTable()
        g = coil_config.geometry
        self.sol = ThickSolenoid(g.inner_radius_mm, g.outer_radius_mm, g.length_mm, int(g.turns))
        coils = [dict(name=c.name, axis=list(c.axis), pole_face_to_centre_mm=float(c.pole_face_to_centre_mm)) for c in coil_config.coils]
        self.model = QuadrupoleModel(self.sol, coils)
        self.coils = {c['name']: c for c in coils}
        self.core = core_fitted if core_fitted is not None else any(c.core_fitted for c in coil_config.coils if c.core_fitted is not None)
        self.core_stated = any(c.core_fitted is not None for c in coil_config.coils)
        self.pixel_size_um = pixel_size_um
        self.frame_size = frame_size
        self.comsol = comsol or {}
        self.supply_voltage_v = supply_voltage_v
        if method == 'comsol' and not self.comsol:
            raise ValueError("method 'comsol' needs one ComsolGrid per coil")

    # ---- electrical ---------------------------------------------------------------------------
    def currents_a(self, duties: Dict[str, float]) -> Dict[str, float]:
        return {n: self.bench.current_a(duties.get(n, 0.0), self.core) for n in COIL_NAMES}

    def electrical_record(self, duties: Dict[str, float]) -> dict:
        i = self.currents_a(duties)
        src = f"estimate: bench table duty->current ({'with' if self.core else 'without'} core{'' if self.core_stated else ', core not stated: without-core table'})"
        v, vsrc = None, 'not available (no sensor, no supply observation)'
        if self.supply_voltage_v:
            v = {n: self.supply_voltage_v * abs(duties.get(n, 0.0)) for n in COIL_NAMES}
            vsrc = 'estimate: operator-observed supply voltage x duty (average of the PWM, resistive load assumed)'
        return dict(duties={n: float(duties.get(n, 0.0)) for n in COIL_NAMES}, currents_a=i, current_source=src,
                    voltages_v=v, voltage_source=vsrc, is_measured=False)

    # ---- field ---------------------------------------------------------------------------------
    def point_mm(self, pos_img=None):
        if pos_img is not None and self.pixel_size_um:
            W, H = self.frame_size
            s = self.pixel_size_um * 1e-3
            return np.array([(pos_img[0] - W / 2) * s, -(pos_img[1] - H / 2) * s]), 'particle (image centre = dish centre)'
        return np.zeros(2), 'dish centre (no pixel calibration)' if pos_img is not None else 'dish centre'

    def _field_and_grad(self, p, duties, currents):
        if self.method == 'coil_model':
            return self.model.field_mT(p, currents), self.model.gradient_mT_per_mm(p, currents)
        if self.method == 'comsol':
            b, J = np.zeros(2), np.zeros((2, 2))
            for n, g in self.comsol.items():
                b += g.field_mT(p, currents.get(n, 0.0))
                J += g.gradient_mT_per_mm(p, currents.get(n, 0.0))
            return b, J
        # bench_table_scaled: per coil, measured pole-face field for this duty times the model fall-off
        def field_at(q):
            b = np.zeros(2)
            for n, c in self.coils.items():
                d = abs(duties.get(n, 0.0))
                if d <= 0:
                    continue
                axis = np.asarray(c['axis'], float)
                face = -axis * c['pole_face_to_centre_mm']
                s = float(np.dot(q - face, axis))
                if s < 0:
                    continue
                b0 = float(self.sol.b_from_pole_mT(0.0, 1.0))
                scale = float(self.sol.b_from_pole_mT(s, 1.0)) / b0 if b0 else 0.0
                b += axis * self.bench.field_pole_mT(d, self.core) * scale
            return b
        b = field_at(p)
        J = np.zeros((2, 2))
        eps = 0.05
        for j in range(2):
            dd = np.zeros(2)
            dd[j] = eps
            J[:, j] = (field_at(p + dd) - field_at(p - dd)) / (2 * eps)
        return b, J

    def field_record(self, duties: Dict[str, float], pos_img=None) -> dict:
        currents = self.currents_a(duties)
        p, where = self.point_mm(pos_img)
        b, J = self._field_and_grad(p, duties, currents)
        bm = float(np.hypot(*b))
        grad_bm = (J.T @ b / bm) if bm > 1e-12 else np.zeros(2)       # d|B|/dx_j = (B . dB/dx_j) / |B|
        return dict(point=where, x_mm=float(p[0]), y_mm=float(p[1]), bx_mT=float(b[0]), by_mT=float(b[1]), b_mag_mT=bm,
                    jacobian_mT_per_mm=J.tolist(), grad_bmag_mT_per_mm=grad_bm.tolist(),
                    method=self.method, model_version=self.model_version(), is_measured=False)

    def model_version(self) -> str:
        if self.method == 'coil_model':
            return self.model.version
        if self.method == 'comsol':
            return next(iter(self.comsol.values())).describe()['version']
        return f'{self.bench.describe()["version"]} scaled by {self.model.version}'

    def rows(self, t_mono: str, t_utc: str, segment, duties: Dict[str, float], pos_img=None):
        """(electrical_row, field_row) for the recorder."""
        e = self.electrical_record(duties)
        f = self.field_record(duties, pos_img)
        d, i = e['duties'], e['currents_a']
        v = '' if e['voltages_v'] is None else f"{max(e['voltages_v'].values()):.3f}"
        erow = [t_mono, t_utc, segment] + [f'{d[n]:.4f}' for n in COIL_NAMES] + [f'{i[n]:.4f}' for n in COIL_NAMES] + \
               [e['current_source'], v, e['voltage_source'], 0]
        J = f['jacobian_mT_per_mm']
        frow = [t_mono, t_utc, segment, f['point'], f"{f['x_mm']:.3f}", f"{f['y_mm']:.3f}", f"{f['bx_mT']:.4f}", f"{f['by_mT']:.4f}",
                f"{f['b_mag_mT']:.4f}", f'{J[0][0]:.5f}', f'{J[0][1]:.5f}', f'{J[1][0]:.5f}', f'{J[1][1]:.5f}',
                f"{f['grad_bmag_mT_per_mm'][0]:.5f}", f"{f['grad_bmag_mT_per_mm'][1]:.5f}", f['method'], f['model_version'], 0]
        return erow, frow

    def describe(self) -> dict:
        d = dict(method=self.method, model_version=self.model_version(), is_measured=False,
                 electrical=dict(current='bench table interpolation (exp.csv)', core_table='with_core' if self.core else 'without_core',
                                 core_stated=self.core_stated, voltage='supply voltage x duty' if self.supply_voltage_v else 'not available'),
                 point='particle position when pixel_size_um is known, else dish centre', pixel_size_um=self.pixel_size_um,
                 bench_table=self.bench.describe(), coil_model=self.model.describe())
        if self.comsol:
            d['comsol'] = {n: g.describe() for n, g in self.comsol.items()}
        return d
