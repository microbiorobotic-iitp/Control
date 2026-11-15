"""Analytical coil model: thick finite solenoid (bobbin R1 -> R2, length L, N turns) on-axis field, the
Fabry closed form used in 'magnetic force analysis/a1_analytical.py', and a four-coil superposition.

Approximation stated once here and recorded with every estimate: each coil's field at a point is taken as
the ON-AXIS field at the point's distance along that coil's axis (off-axis fall-off ignored), the field of a
coil points along its axis into the workspace (direction-pin convention unknown), and the air-core formula
is used even when an iron core is fitted (the core multiplies the field by a factor the model does not
know; the bench table captures it empirically).  Gradients are central finite differences of the same
formula.  Units: mm in, A in, mT out, mT/mm for gradients.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

MU0 = 4e-7 * np.pi
VERSION = 'coil_model_v1 (thick-solenoid on-axis Fabry formula, 4-coil superposition, air core)'


@dataclass
class ThickSolenoid:
    inner_radius_mm: float
    outer_radius_mm: float
    length_mm: float
    turns: int

    def b_axis_mT(self, x_mm, current_a: float) -> np.ndarray:
        """On-axis flux density at distance x from the coil CENTRE (mm), along the axis; mT."""
        R1, R2, L = self.inner_radius_mm * 1e-3, self.outer_radius_mm * 1e-3, self.length_mm * 1e-3
        x = np.asarray(x_mm, float) * 1e-3
        zp, zm = x + L / 2, x - L / 2
        termp = zp * np.log((R2 + np.sqrt(R2 ** 2 + zp ** 2)) / (R1 + np.sqrt(R1 ** 2 + zp ** 2)))
        termm = zm * np.log((R2 + np.sqrt(R2 ** 2 + zm ** 2)) / (R1 + np.sqrt(R1 ** 2 + zm ** 2)))
        return MU0 * self.turns * current_a / (2 * L * (R2 - R1)) * (termp - termm) * 1e3

    def b_from_pole_mT(self, s_mm, current_a: float) -> np.ndarray:
        """Field at distance s beyond the pole face (s = 0 at the face)."""
        return self.b_axis_mT(np.asarray(s_mm, float) + self.length_mm / 2, current_a)


class QuadrupoleModel:
    """Four (or n) identical coils around the workspace.  ``coils``: list of dicts with name, axis (unit vector,
    push direction = from the coil toward the workspace centre, control frame) and pole_face_to_centre_mm."""

    def __init__(self, solenoid: ThickSolenoid, coils: List[dict], eps_mm: float = 0.05):
        self.sol = solenoid
        self.coils = coils
        self.eps = eps_mm
        self.version = VERSION

    def _coil_field(self, coil: dict, p_mm: np.ndarray, current_a: float) -> np.ndarray:
        axis = np.asarray(coil['axis'], float)
        axis = axis / np.linalg.norm(axis)
        # the coil's pole face sits at distance d from the centre, on the side opposite to its push direction
        face = -axis * float(coil['pole_face_to_centre_mm'])
        s = float(np.dot(p_mm - face, axis))          # distance from the pole face along the axis (positive into the workspace)
        if s < 0:                                     # behind / inside the coil: not modelled
            return np.zeros(2)
        return axis * float(self.sol.b_from_pole_mT(s, current_a))

    def field_mT(self, p_mm, currents_a: Dict[str, float]) -> np.ndarray:
        p = np.asarray(p_mm, float)
        b = np.zeros(2)
        for c in self.coils:
            i = float(currents_a.get(c['name'], 0.0))
            if i:
                b += self._coil_field(c, p, i)
        return b

    def gradient_mT_per_mm(self, p_mm, currents_a: Dict[str, float]) -> np.ndarray:
        """Jacobian [[dBx/dx, dBx/dy], [dBy/dx, dBy/dy]] by central differences."""
        p = np.asarray(p_mm, float)
        J = np.zeros((2, 2))
        for j in range(2):
            d = np.zeros(2)
            d[j] = self.eps
            J[:, j] = (self.field_mT(p + d, currents_a) - self.field_mT(p - d, currents_a)) / (2 * self.eps)
        return J

    def describe(self) -> dict:
        return dict(version=self.version, solenoid=self.sol.__dict__, coils=self.coils,
                    assumptions=['on-axis formula applied at the projection on each coil axis (off-axis fall-off ignored)',
                                 'field of each coil points along its axis into the workspace (polarity not measured)',
                                 'air-core formula; iron cores not modelled', 'coils identical; superposition linear in current'])
