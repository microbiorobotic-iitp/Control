"""OpenCV particle detection and geometric characterization of one contour.

All measures are PROJECTED (2-D image) quantities in pixels, converted to micrometres when a calibration
is given.  Definitions:
  centroid            image moments (m10/m00, m01/m00)
  area                cv2.contourArea (px^2)             perimeter   cv2.arcLength, closed
  equivalent diameter sqrt(4 A / pi)                      circularity 4 pi A / P^2  (1 = circle)
  solidity            A / hull area
  major / minor axis  full lengths of the ellipse fitted to the contour (cv2.fitEllipse, >= 5 points)
  orientation         angle of the major axis, degrees, counter-clockwise from the image x axis, in [0, 180)
  aspect ratio        major / minor                       eccentricity sqrt(1 - (minor/major)^2)
  Feret max / min     max pairwise distance of hull points / min width over hull edge normals (exact for convex hulls)
Shape class from the experiment metadata only selects which derived numbers are reported (sphere volume is
model dependent; an ellipsoid's third axis is unmeasured); it never changes a measurement.
"""
from __future__ import annotations

import math
from typing import List, Optional

import cv2
import numpy as np

GEOMETRY_KEYS = ['cx_px', 'cy_px', 'area_px2', 'perimeter_px', 'equiv_diameter_px', 'circularity', 'solidity',
                 'major_axis_px', 'minor_axis_px', 'orientation_deg', 'aspect_ratio', 'eccentricity', 'feret_max_px', 'feret_min_px']
UM_KEYS = ['cx_um', 'cy_um', 'area_um2', 'perimeter_um', 'equiv_diameter_um', 'major_axis_um', 'minor_axis_um', 'feret_max_um', 'feret_min_um']


def prep_gray(frame) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.GaussianBlur(g, (5, 5), 0)


def detect_contours(gray: np.ndarray, roi=None, threshold='otsu', dark: bool = True, min_area: float = 20.0,
                    max_area: Optional[float] = None, open_kernel: int = 3) -> List[np.ndarray]:
    """Contours of dark (or bright) blobs inside ``roi`` = (x, y, w, h), largest first, in full-image coordinates."""
    if roi is not None:
        x, y, w, h = [int(v) for v in roi]
        x, y = max(0, x), max(0, y)
        crop = gray[y:y + h, x:x + w]
        off = np.array([[[x, y]]], dtype=np.int32)
    else:
        crop, off = gray, np.array([[[0, 0]]], dtype=np.int32)
    if crop.size == 0:
        return []
    flag = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    if threshold == 'otsu':
        _, m = cv2.threshold(crop, 0, 255, flag + cv2.THRESH_OTSU)
    else:
        _, m = cv2.threshold(crop, float(threshold), 255, flag)
    if open_kernel and open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        a = cv2.contourArea(c)
        if a < min_area or (max_area is not None and a > max_area):
            continue
        out.append(c + off)
    out.sort(key=cv2.contourArea, reverse=True)
    return out


def _feret(hull_pts: np.ndarray):
    """(max, min) Feret diameters of a convex polygon (n, 2)."""
    n = len(hull_pts)
    if n < 2:
        return 0.0, 0.0
    d = hull_pts[:, None, :] - hull_pts[None, :, :]
    fmax = float(np.sqrt((d ** 2).sum(-1)).max())
    fmin = math.inf
    for i in range(n):
        e = hull_pts[(i + 1) % n] - hull_pts[i]
        L = math.hypot(*e)
        if L < 1e-9:
            continue
        nrm = np.array([-e[1], e[0]]) / L
        proj = hull_pts @ nrm
        fmin = min(fmin, float(proj.max() - proj.min()))
    return fmax, (0.0 if fmin == math.inf else fmin)


def geometry(contour: np.ndarray, um_per_px: Optional[float] = None) -> dict:
    c = contour.reshape(-1, 2).astype(np.float64)
    a = float(cv2.contourArea(contour))
    p = float(cv2.arcLength(contour, True))
    m = cv2.moments(contour)
    cx, cy = (m['m10'] / m['m00'], m['m01'] / m['m00']) if m['m00'] > 0 else (float(c[:, 0].mean()), float(c[:, 1].mean()))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    g = dict(cx_px=cx, cy_px=cy, area_px2=a, perimeter_px=p,
             equiv_diameter_px=math.sqrt(4 * a / math.pi) if a > 0 else 0.0,
             circularity=(4 * math.pi * a / (p * p)) if p > 0 else 0.0,
             solidity=(a / hull_area) if hull_area > 0 else 0.0)
    if len(contour) >= 5:
        (ex, ey), (w, h), ang = cv2.fitEllipse(contour)
        major, minor = (max(w, h), min(w, h))
        # cv2 returns the angle of the FIRST axis (width); rotate by 90 when the height is the major axis
        orient = ang if w >= h else ang + 90.0
        orient = (-orient) % 180.0                     # image y is down: report CCW from +x as seen by a viewer
    else:
        major = minor = g['equiv_diameter_px']
        orient = float('nan')
    g.update(major_axis_px=float(major), minor_axis_px=float(minor), orientation_deg=float(orient),
             aspect_ratio=(float(major / minor) if minor > 0 else float('nan')),
             eccentricity=(math.sqrt(max(0.0, 1.0 - (minor / major) ** 2)) if major > 0 else float('nan')))
    fmax, fmin = _feret(hull.reshape(-1, 2).astype(np.float64))
    g.update(feret_max_px=fmax, feret_min_px=fmin)
    if um_per_px:
        s = float(um_per_px)
        g.update(cx_um=cx * s, cy_um=cy * s, area_um2=a * s * s, perimeter_um=p * s, equiv_diameter_um=g['equiv_diameter_px'] * s,
                 major_axis_um=major * s, minor_axis_um=minor * s, feret_max_um=fmax * s, feret_min_um=fmin * s)
    return g


def classify_notes(shape: str, g: dict) -> dict:
    """Shape-class dependent derived values, each with the assumption spelled out."""
    out = {}
    if shape == 'spherical':
        d_px = g['equiv_diameter_px']
        out['sphere_equiv_projected_diameter_px'] = d_px
        if 'equiv_diameter_um' in g:
            d = g['equiv_diameter_um']
            out['sphere_equiv_projected_diameter_um'] = d
            out['sphere_volume_um3_MODEL'] = math.pi / 6 * d ** 3
            out['sphere_volume_note'] = 'assumes a sphere of the equivalent projected diameter; model dependent'
        out['shape_check'] = f"circularity {g['circularity']:.2f}, aspect {g['aspect_ratio']:.2f} (sphere: ~1.0 / 1.0)"
    elif shape == 'ellipsoidal':
        out['projected_major_px'], out['projected_minor_px'] = g['major_axis_px'], g['minor_axis_px']
        if 'major_axis_um' in g:
            out['projected_major_um'], out['projected_minor_um'] = g['major_axis_um'], g['minor_axis_um']
        out['third_axis_note'] = 'projected axes only; the axis along the optical path is not measured, no volume reported'
    else:
        out['contour_note'] = 'irregular: contour-based measures (area, perimeter, Feret, solidity); no model-based size'
    return out
