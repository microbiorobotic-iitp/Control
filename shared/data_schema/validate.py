"""Dataset validation for one experiment directory (used by both applications, no hardware, no Qt).

    python -m shared.data_schema.validate Experiments/20261114_070000_myexp

Checks, each reported as an error (dataset not usable as recorded) or a warning (usable, something to know):
  * experiment.json present, parses, schema_version known, required ids and particle shape
  * manifest.json present -> every listed file exists with the listed size and SHA-256 (tamper / copy check)
  * video present and decodable, frame count == rows of frames.csv
  * frames.csv: frame_index contiguous from 0, t_mono strictly increasing, camera counter strictly increasing,
    gaps inside a segment larger than 3x the median interval (warning), segments match experiment.json
  * control.csv: t_mono non-decreasing, every source_frame_index exists in frames.csv and the row is not stamped
    before that frame, duties within [0, 1]
  * inputs.csv / events.csv: parse, t_mono non-decreasing, recorder lifecycle events present
  * electrical.csv / field.csv (optional): row count == control rows, same timestamps, is_measured == 0 with a method
  * recording info consistent with the files (frames_written, rows, segments)
The result is a Report with .errors, .warnings, .info (counts) and .ok.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .layout import FILES, SCHEMA_VERSION

KNOWN_SCHEMAS = ('1.0',)
PARTICLE_SHAPES = ('spherical', 'ellipsoidal', 'irregular')


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_manifest(exp_dir: str, exclude=('manifest.json',)) -> dict:
    """List every regular file in the directory (top level) with size and SHA-256."""
    files = {}
    for name in sorted(os.listdir(exp_dir)):
        p = os.path.join(exp_dir, name)
        if os.path.isfile(p) and name not in exclude:
            files[name] = dict(bytes=os.path.getsize(p), sha256=sha256_of(p))
    return dict(schema_version=SCHEMA_VERSION, algorithm='sha256', files=files)


def write_manifest(exp_dir: str) -> str:
    m = build_manifest(exp_dir)
    path = os.path.join(exp_dir, FILES['manifest'])
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(m, f, indent=2)
    return path


@dataclass
class Report:
    path: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: Dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        lines = [f"dataset: {self.path}", f"result : {'OK' if self.ok else 'INVALID'}  ({len(self.errors)} errors, {len(self.warnings)} warnings)"]
        lines += [f'  ERROR   {e}' for e in self.errors]
        lines += [f'  warning {w}' for w in self.warnings]
        lines += [f'  info    {k}: {v}' for k, v in self.info.items()]
        return '\n'.join(lines)


def _read_csv(path: str) -> Optional[List[dict]]:
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _floats(rows, key):
    out = []
    for r in rows:
        try:
            out.append(float(r[key]))
        except (KeyError, ValueError, TypeError):
            out.append(float('nan'))
    return out


def validate_experiment(exp_dir: str, check_hashes: bool = True, decode_video: bool = True) -> Report:
    rep = Report(exp_dir)
    E, W, I = rep.errors.append, rep.warnings.append, rep.info
    if not os.path.isdir(exp_dir):
        E('directory does not exist')
        return rep
    P = {k: os.path.join(exp_dir, v) for k, v in FILES.items()}

    # ---- experiment.json
    meta = None
    if not os.path.isfile(P['experiment']):
        E(f"{FILES['experiment']} missing")
    else:
        try:
            meta = json.load(open(P['experiment'], encoding='utf-8'))
        except Exception as e:
            E(f"{FILES['experiment']} unreadable: {e}")
    if meta is not None:
        sv = meta.get('schema_version')
        if sv not in KNOWN_SCHEMAS:
            E(f'unknown schema_version {sv!r} (known: {KNOWN_SCHEMAS})')
        if not str(meta.get('experiment_id', '')).strip():
            E('experiment_id empty')
        if meta.get('particle_shape') not in PARTICLE_SHAPES:
            E(f"particle_shape {meta.get('particle_shape')!r} not in {PARTICLE_SHAPES}")
        I['experiment_id'] = meta.get('experiment_id')
        I['particle_shape'] = meta.get('particle_shape')
        if not meta.get('software', {}).get('git', {}).get('commit'):
            W('no git commit recorded in software provenance')
        if meta.get('timebase') is None:
            W('no timebase in experiment.json (no recording was made)')

    # ---- manifest
    if os.path.isfile(P['manifest']):
        try:
            man = json.load(open(P['manifest'], encoding='utf-8'))
            listed = man.get('files', {})
            for name, ent in listed.items():
                p = os.path.join(exp_dir, name)
                if not os.path.isfile(p):
                    E(f'manifest: {name} listed but missing')
                    continue
                if os.path.getsize(p) != ent.get('bytes'):
                    E(f'manifest: {name} size {os.path.getsize(p)} != recorded {ent.get("bytes")}')
                elif check_hashes and sha256_of(p) != ent.get('sha256'):
                    E(f'manifest: {name} SHA-256 mismatch (file modified after recording)')
            extra = [n for n in os.listdir(exp_dir) if os.path.isfile(os.path.join(exp_dir, n)) and n not in listed and n != FILES['manifest']]
            if extra:
                W(f'files not in manifest (added after recording): {extra}')
            I['manifest_files'] = len(listed)
        except Exception as e:
            E(f'manifest unreadable: {e}')
    else:
        W('no manifest.json (integrity cannot be checked)')

    # ---- video + frames
    video = P['video'] if os.path.isfile(P['video']) else (P['video_fallback'] if os.path.isfile(P['video_fallback']) else None)
    frames = None
    if os.path.isfile(P['frames']):
        frames = _read_csv(P['frames'])
        I['frames'] = len(frames)
        if frames:
            idx = [int(float(r['frame_index'])) for r in frames]
            if idx != list(range(len(idx))):
                E('frames.csv: frame_index not contiguous from 0')
            t = _floats(frames, 't_mono')
            if any(b <= a for a, b in zip(t, t[1:])):
                E('frames.csv: t_mono not strictly increasing')
            src = [int(float(r['source_frame_index'])) for r in frames]
            if any(b <= a for a, b in zip(src, src[1:])):
                E('frames.csv: source_frame_index not strictly increasing (duplicated or reordered frames)')
            seg = [int(float(r['segment'])) for r in frames]
            dts = [b - a for a, b, sa, sb in zip(t, t[1:], seg, seg[1:]) if sa == sb]
            if dts:
                med = sorted(dts)[len(dts) // 2]
                big = sum(1 for d in dts if d > 3 * med)
                I['frame_interval_median_ms'] = round(med * 1000, 2)
                if big:
                    W(f'frames.csv: {big} gaps inside a segment longer than 3x the median interval ({med * 1000:.1f} ms)')
            I['segments'] = sorted(set(seg))
            if meta and meta.get('recording'):
                rs = meta['recording'].get('segments') or []
                if len(rs) != len(set(seg)):
                    E(f'segments in frames.csv ({len(set(seg))}) != segments in experiment.json ({len(rs)})')
                if meta['recording'].get('frames_written') not in (None, len(frames)):
                    E(f"frames_written {meta['recording'].get('frames_written')} != rows in frames.csv {len(frames)}")
                if meta['recording'].get('frames_dropped'):
                    W(f"{meta['recording']['frames_dropped']} frames were dropped during recording")
    elif video or os.path.isfile(P['control']):
        E('frames.csv missing')
    if video is None:
        if frames:
            E('video file missing')
        else:
            W('no video (no recording was made)')
    elif decode_video:
        try:
            import cv2
            cap = cv2.VideoCapture(video)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, _ = cap.read()
            cap.release()
            I['video_frames'] = n
            if not ok:
                E('video cannot be decoded')
            if frames is not None and n != len(frames):
                E(f'video frame count {n} != frames.csv rows {len(frames)}')
        except Exception as e:
            E(f'video check failed: {e}')

    # ---- control
    control = None
    if os.path.isfile(P['control']):
        control = _read_csv(P['control'])
        I['control_rows'] = len(control)
        t = _floats(control, 't_mono')
        if any(b < a for a, b in zip(t, t[1:])):
            E('control.csv: t_mono decreasing')
        if frames:
            ft = {int(float(r['source_frame_index'])): float(r['t_mono']) for r in frames}
            missing = early = 0
            for r in control:
                try:
                    k = int(float(r['source_frame_index']))
                except (ValueError, TypeError):
                    continue
                if k not in ft:
                    missing += 1
                elif float(r['t_mono']) < ft[k] - 1e-6:
                    early += 1
            if missing:
                W(f'control.csv: {missing} rows reference a camera frame that is not in the video')
            if early:
                E(f'control.csv: {early} rows are stamped before the frame they used')
        for key in ('duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus'):
            vals = _floats(control, key)
            if any(v < -1e-9 or v > 1 + 1e-9 for v in vals if v == v):
                E(f'control.csv: {key} outside [0, 1]')
    elif frames:
        E('control.csv missing')

    # ---- inputs / events
    for key in ('inputs', 'events'):
        if os.path.isfile(P[key]):
            rows = _read_csv(P[key])
            I[f'{key}_rows'] = len(rows)
            t = _floats(rows, 't_mono')
            if any(b < a for a, b in zip(t, t[1:])):
                E(f'{key}.csv: t_mono decreasing')
            if key == 'events':
                kinds = [r.get('kind') for r in rows]
                for k in ('record_start', 'record_stop'):
                    if k not in kinds:
                        E(f'events.csv: {k} missing (recording did not finish cleanly?)')
                if kinds.count('record_pause') != kinds.count('record_resume'):
                    W('events.csv: pause / resume counts differ')
        elif frames:
            E(f'{key}.csv missing')

    # ---- optional estimate streams
    for key in ('electrical', 'field'):
        if os.path.isfile(P[key]):
            rows = _read_csv(P[key])
            I[f'{key}_rows'] = len(rows)
            if control is not None and len(rows) != len(control):
                E(f'{key}.csv rows {len(rows)} != control rows {len(control)}')
            elif control is not None and [r['t_mono'] for r in rows] != [r['t_mono'] for r in control]:
                E(f'{key}.csv timestamps differ from control.csv')
            if rows and any(r.get('is_measured', '0') not in ('0', 'False', 'false') for r in rows):
                W(f'{key}.csv claims measured values; check the source')
            if key == 'field' and rows and any(not r.get('method') for r in rows):
                E('field.csv rows without a method label')
        elif control is not None:
            W(f'{key}.csv absent (no estimator was active)')
    if meta and meta.get('field_model') is None and os.path.isfile(P['field']):
        W('field.csv present but experiment.json has no field_model description')
    return rep


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    rc = 0
    for d in argv:
        rep = validate_experiment(d)
        print(rep.text())
        rc |= 0 if rep.ok else 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
