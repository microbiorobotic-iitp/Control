"""Creates experiment directories and writes experiment.json (metadata + software provenance).
Recording files are added by experiment_gui.recording (phase 2)."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

from shared.data_schema import FILES, experiment_dir_name
from shared.metadata import ExperimentMetadata
from shared.utilities import config_snapshot, software_info

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'Experiments')


class ExperimentManager:
    def __init__(self, root: str = DEFAULT_ROOT):
        self.root = root
        self.current_dir: Optional[str] = None
        self.meta: Optional[ExperimentMetadata] = None

    def create(self, meta: ExperimentMetadata) -> str:
        problems = meta.validate()
        if problems:
            raise ValueError('; '.join(problems))
        created = datetime.now(timezone.utc)
        meta.created_utc = created.isoformat(timespec='seconds')
        meta.software = software_info()
        meta.config_snapshot = config_snapshot()
        d = os.path.join(self.root, experiment_dir_name(created, meta.experiment_id))
        n = 1
        base = d
        while os.path.exists(d):            # two experiments in the same second
            n += 1
            d = f'{base}_{n}'
        os.makedirs(d)
        meta.save(os.path.join(d, FILES['experiment']))
        self.current_dir, self.meta = d, meta
        return d

    def update(self, meta: Optional[ExperimentMetadata] = None):
        """Rewrite experiment.json of the current experiment (metadata edits, time base, recording info)."""
        if self.current_dir is None:
            raise RuntimeError('no current experiment')
        if meta is not None:
            self.meta = meta
        self.meta.save(os.path.join(self.current_dir, FILES['experiment']))

    def path(self, key: str) -> str:
        if self.current_dir is None:
            raise RuntimeError('no current experiment')
        return os.path.join(self.current_dir, FILES[key])

    def list_experiments(self):
        if not os.path.isdir(self.root):
            return []
        return sorted(d for d in os.listdir(self.root) if os.path.isfile(os.path.join(self.root, d, FILES['experiment'])))
