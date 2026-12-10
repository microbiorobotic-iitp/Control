"""All tunables in one place. Lengths are in micrometres, speeds in um/s, time in s."""
import json
import os
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Cfg:
    max_speed_um_s: float = 500.0   # sets the search window
    boundary_points: int = 12

class Scale:
    """um-per-pixel for the current zoom setting, from magnification.json."""

    def __init__(self, path=None, key=None):
        path = path or os.path.join(HERE, "magnification.json")
        with open(path) as f:
            d = json.load(f)
        self.table = d["magnifications"]
        self.keys = sorted(self.table, key=float)
        self.capture_resolution = d.get("capture_resolution")
        self.key = key if key is not None else d.get("default", self.keys[0])
        if self.key not in self.table:
            raise KeyError(f"magnification {self.key!r} not in {self.keys}")

    @property
    def um_per_px(self):
        return float(self.table[self.key]["um_per_px"])

    @property
    def verified(self):
        return bool(self.table[self.key].get("verified", False))

    def step(self, d):
        i = self.keys.index(self.key) + d
        self.key = self.keys[max(0, min(len(self.keys) - 1, i))]
        return self.key

    def check_resolution(self, w, h):
        r = self.capture_resolution
        if r and (int(r[0]), int(r[1])) != (w, h):
            print(f"[warn] frame is {w}x{h} but magnification.json was calibrated at {r[0]}x{r[1]}: "
                  f"um/px is WRONG unless you rescale it")
