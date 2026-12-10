"""profile_compare.py - what differs between two profiles, and how runs made with each one performed."""
import glob
import json
import os

import cv2
import numpy as np


def _json(file):
    try:
        with open(file, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def history(root, name):
    """Performance of every exported run (results.json) made with profile `name`, oldest first."""
    runs = []
    for file in glob.glob(os.path.join(root, '**', 'results.json'), recursive=True):
        d = os.path.dirname(file)
        used = (_json(os.path.join(d, 'tuner_meta.json')).get('profile_name')
                or _json(os.path.join(d, 'run_info.json')).get('profile'))
        if used != name:
            continue
        a = _json(file).get('achieved', {})
        b = a.get('steady') or a.get('overall')
        try:
            runs.append((os.path.getmtime(file), np.array([
                b['path_error_um']['rms'], b['speed_error_um_s']['mean'], b['speed_error_um_s']['std'],
                b['pct_time_speed_within_20'], a['final_distance_to_goal_um']], float)))
        except (KeyError, TypeError):
            pass
    return [v for _, v in sorted(runs, key=lambda r: r[0])]


def build(root, name, values, baseline, other=None, other_values=None):
    """Text lines for the panel: list of (text, is_heading)."""
    out = [(f'PROFILE: {name}', True), ('Changed this session (start -> now)', True)]
    changed = [f'  {k}: {baseline[k]:.4g} -> {values[k]:.4g}' for k in baseline if values[k] != baseline[k]]
    out += [(s, False) for s in changed or ['  nothing']]
    names = [name]
    if other:
        names.append(other)
        out.append((f'Differences: this | {other}', True))
        diff = [f'  {k}: {values[k]} | {other_values[k]}' for k in baseline
                if k in other_values and values[k] != other_values[k]]
        out += [(s, False) for s in diff or ['  none']]
    out.append(('Runs (path RMS um / speed err mean, std um/s / in 20% / miss um)', True))
    for n in names:
        h = history(root, n)
        out.append((f'  {n}: {len(h)} run(s)', False))
        if h:
            for label, v in (('last', h[-1]), ('median', np.median(h, axis=0))):
                out.append((f'    {label:7s} {v[0]:.1f} / {v[1]:+.1f}, {v[2]:.1f} / {v[3]:.0f}% / {v[4]:.0f}', False))
    return out


def draw(img, lines, x=10, y=40, w=640, h=480):
    cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 36), -1)
    max_rows = (h - 20) // 15
    if len(lines) > max_rows:                       # keep the run results, shorten the middle
        keep = 9
        lines = lines[:max_rows - keep - 1] + [('  ... more', False)] + lines[-keep:]
    for i, (text, head) in enumerate(lines):
        cv2.putText(img, text, (x + 10, y + 20 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 230, 255) if head else (235, 235, 235), 1, cv2.LINE_AA)