"""Manual pixel -> micrometre calibration from two clicked points and a known physical distance.

    um_per_px = distance_um / |p2 - p1|_px

Uncertainty: each click is taken as sigma = CLICK_SIGMA_PX (0.5 px) in x and y, independent, so the
pixel distance has sigma_d = sqrt(2) * CLICK_SIGMA_PX (both end points, one axis each along the line) and
the relative uncertainty of the scale is sigma_d / d_px, combined in quadrature with the relative
uncertainty of the physical distance if one is given.  Stored with the frame it was taken on, so it can be
checked later.  A calibration belongs to an optical configuration (objective, camera, tube); it is saved
with the experiment (``analysis/calibration.json``) and optionally in a library
(``<Experiments>/calibrations/<name>.json``) for reuse on experiments taken with the same, validated optics.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

CLICK_SIGMA_PX = 0.5


@dataclass
class PixelCalibration:
    um_per_px: float
    sigma_um_per_px: float
    p1_px: List[float]
    p2_px: List[float]
    distance_um: float
    distance_sigma_um: float = 0.0
    optical_config: str = ''                 # e.g. "4x objective, USB microscope, 640x480"
    source_experiment: str = ''
    frame_index: Optional[int] = None
    created_utc: str = ''
    notes: str = ''
    method: str = 'two-point manual, click sigma 0.5 px'

    @property
    def px_per_um(self) -> float:
        return 1.0 / self.um_per_px

    @property
    def relative_uncertainty(self) -> float:
        return self.sigma_um_per_px / self.um_per_px if self.um_per_px else float('nan')

    @classmethod
    def from_points(cls, p1, p2, distance_um: float, distance_sigma_um: float = 0.0, optical_config: str = '',
                    source_experiment: str = '', frame_index: Optional[int] = None, notes: str = '',
                    click_sigma_px: float = CLICK_SIGMA_PX) -> 'PixelCalibration':
        d_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if d_px < 2.0:
            raise ValueError('the two points are too close (< 2 px)')
        if distance_um <= 0:
            raise ValueError('the physical distance must be positive')
        scale = distance_um / d_px
        rel = math.hypot(math.sqrt(2.0) * click_sigma_px / d_px, (distance_sigma_um / distance_um) if distance_sigma_um else 0.0)
        return cls(um_per_px=scale, sigma_um_per_px=scale * rel, p1_px=[float(p1[0]), float(p1[1])], p2_px=[float(p2[0]), float(p2[1])],
                   distance_um=float(distance_um), distance_sigma_um=float(distance_sigma_um), optical_config=optical_config,
                   source_experiment=source_experiment, frame_index=frame_index,
                   created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), notes=notes)

    def to_dict(self) -> dict:
        d = asdict(self)
        d['px_per_um'] = self.px_per_um
        d['relative_uncertainty'] = self.relative_uncertainty
        d['units'] = 'um_per_px: micrometre per pixel; sigma: one standard deviation'
        return d

    @classmethod
    def from_dict(cls, d: dict) -> 'PixelCalibration':
        keys = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in keys})

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'PixelCalibration':
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))

    def describe(self) -> str:
        return (f'{self.um_per_px:.4f} +/- {self.sigma_um_per_px:.4f} um/px  ({self.relative_uncertainty * 100:.2f} %), '
                f'{self.distance_um:g} um over {math.hypot(self.p2_px[0] - self.p1_px[0], self.p2_px[1] - self.p1_px[1]):.1f} px'
                + (f', optics: {self.optical_config}' if self.optical_config else ''))


class CalibrationLibrary:
    """Named calibrations shared between experiments of the same optical configuration."""

    def __init__(self, root: str):
        self.root = os.path.join(root, 'calibrations')

    def names(self) -> List[str]:
        if not os.path.isdir(self.root):
            return []
        return sorted(os.path.splitext(n)[0] for n in os.listdir(self.root) if n.endswith('.json'))

    def path(self, name: str) -> str:
        import re
        safe = re.sub(r'_+', '_', ''.join(c if c.isalnum() or c in '-_.' else '_' for c in name)).strip('_') or 'calibration'
        return os.path.join(self.root, safe + '.json')

    def save(self, name: str, cal: PixelCalibration) -> str:
        p = self.path(name)
        cal.save(p)
        return p

    def load(self, name: str) -> PixelCalibration:
        return PixelCalibration.load(self.path(name))
