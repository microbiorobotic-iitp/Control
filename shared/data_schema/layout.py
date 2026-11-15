"""Experiment directory layout shared by both applications.

    Experiments/<YYYYMMDD_HHMMSS>_<experiment_id>/
      experiment.json   metadata (shared.metadata.ExperimentMetadata), schema_version, software, time base
      video.mkv         raw frames, FFV1 lossless (MJPG .avi fallback), no overlay          [phase 2]
      frames.csv        frame_index, t_mono, t_utc, segment                                 [phase 2]
      control.csv       one row per control tick (ControlRuntime.LOG_COLUMNS + t_mono)      [phase 2]
      inputs.csv        every accepted/rejected command: t_mono, source, kind, value, ok     [phase 2]
      events.csv        arm/disarm/estop/record/pause/resume/notes/faults                   [phase 2]
      electrical.csv    per-coil current/voltage with 'source' (estimate | observation | sensor) [phase 3]
      field.csv         B, |B|, grad B with 'method', 'model_version'                       [phase 3]
      manifest.json     file list, sizes, SHA-256                                           [phase 4]

Raw files are never modified after a recording stops; analysis writes next to them under analysis/.
"""
import re
from datetime import datetime

SCHEMA_VERSION = '1.0'

FILES = dict(
    experiment='experiment.json',
    video='video.mkv',
    video_fallback='video.avi',
    frames='frames.csv',
    control='control.csv',
    inputs='inputs.csv',
    events='events.csv',
    electrical='electrical.csv',
    field='field.csv',
    manifest='manifest.json',
)


def slug(text: str, default: str = 'exp') -> str:
    s = re.sub(r'[^A-Za-z0-9._-]+', '_', str(text).strip()).strip('_')
    return s[:60] or default


def experiment_dir_name(created_utc: datetime, experiment_id: str) -> str:
    return f"{created_utc.strftime('%Y%m%d_%H%M%S')}_{slug(experiment_id)}"
