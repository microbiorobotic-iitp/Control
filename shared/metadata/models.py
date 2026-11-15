"""Experiment metadata models (the content of experiment.json).  Plain dataclasses, JSON in/out.

Values that are *not measured* carry a note saying where they come from (bench table, operator
observation, datasheet).  Nothing here is filled from a sensor unless a sensor module writes it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from datetime import datetime, timezone
from typing import List, Optional

from shared.data_schema import SCHEMA_VERSION

PARTICLE_SHAPES = ('spherical', 'ellipsoidal', 'irregular')


def _from_dict(cls, d):
    """Recursive dataclass construction that ignores unknown keys (forward compatibility)."""
    if d is None:
        return None
    kw = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        t = f.type
        if isinstance(t, str):
            t = globals().get(t, t)
        if is_dataclass(t) and isinstance(v, dict):
            v = _from_dict(t, v)
        elif f.name == 'coils' and isinstance(v, list):
            v = [_from_dict(Coil, c) if isinstance(c, dict) else c for c in v]
        kw[f.name] = v
    return cls(**kw)


@dataclass
class CoilGeometry:
    """Thick-solenoid bobbin as in 'magnetic force analysis/a1_analytical.py'."""
    inner_radius_mm: float = 5.0
    outer_radius_mm: float = 15.0
    length_mm: float = 38.0
    wire_diameter_mm: float = 0.559
    turns: int = 790
    resistance_ohm: Optional[float] = None          # not measured in the repository; enter from a meter
    rated_current_a: float = 2.0
    source: str = 'a1_analytical.py constants (2026-10); resistance not recorded'


@dataclass
class Coil:
    name: str                                       # xplus | xminus | yplus | yminus
    axis: List[float]                               # unit vector of the push direction in the control frame
    pwm_pin: str = ''
    dir_pin: str = ''
    pole_face_to_centre_mm: float = 10.0            # operator-supplied 2026-11-14
    core_fitted: Optional[bool] = None              # None = not stated


@dataclass
class CoilConfig:
    count: int = 4
    arrangement: str = 'planar quadrupole: two orthogonal opposing pairs around the dish'
    geometry: CoilGeometry = field(default_factory=CoilGeometry)
    coils: List[Coil] = field(default_factory=list)


@dataclass
class PWMConfig:
    frequency_hz: float = 490.0
    frequency_note: str = 'Arduino Uno default on pins 3/9/10/11; fixed by StandardFirmata, not configurable from the PC'
    resolution_bits: int = 8
    firmware: str = 'StandardFirmata 2.5'
    driver: str = 'pyfirmata2'


@dataclass
class Limits:
    duty_limit: float = 0.1                         # operating limit at the start of the experiment
    duty_max: float = 1.0                           # hard ceiling in config (not changeable from the GUI)
    speed_limit_px_s: float = 35.0
    speed_max_px_s: float = 150.0
    current_limit_a: Optional[float] = None         # set on the DC supply by the operator
    voltage_limit_v: Optional[float] = None
    supply_voltage_v_observed: Optional[float] = None   # read off the DC supply display by the operator
    supply_current_a_observed: Optional[float] = None
    electrical_note: str = 'no current/voltage sensor is wired; electrical values are operator observations of the DC supply display'


@dataclass
class CameraConfig:
    device_name: str = ''
    index: int = 0
    width: int = 640
    height: int = 480
    nominal_fps: float = 30.0
    backend: str = ''
    pixel_size_um: Optional[float] = None           # from the Evaluation GUI calibration, if known
    note: str = 'frame timestamps are taken on the PC when the frame arrives (no sensor timestamp)'


@dataclass
class ExperimentMetadata:
    schema_version: str = SCHEMA_VERSION
    experiment_id: str = ''
    sample_id: str = ''
    particle_id: str = ''
    particle_shape: str = 'irregular'               # one of PARTICLE_SHAPES, chosen manually
    operator: str = ''
    notes: str = ''
    created_utc: str = ''
    control_input_source: str = 'gui'
    control_mode: str = 'pwm'
    velocity_controller: str = ''
    velocity_estimator: str = ''
    coil_config: CoilConfig = field(default_factory=CoilConfig)
    pwm: PWMConfig = field(default_factory=PWMConfig)
    limits: Limits = field(default_factory=Limits)
    camera: CameraConfig = field(default_factory=CameraConfig)
    software: dict = field(default_factory=dict)
    config_snapshot: dict = field(default_factory=dict)
    timebase: Optional[dict] = None                 # filled when a recording starts (phase 2)
    recording: Optional[dict] = None                # segments, codec, frame counts (phase 2)
    field_model: Optional[dict] = None              # method, versions, assumptions of the electrical / field ESTIMATES (phase 3)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'ExperimentMetadata':
        return _from_dict(cls, d)

    def save(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> 'ExperimentMetadata':
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))

    def validate(self) -> List[str]:
        problems = []
        if not self.experiment_id.strip():
            problems.append('experiment_id is empty')
        if self.particle_shape not in PARTICLE_SHAPES:
            problems.append(f'particle_shape must be one of {PARTICLE_SHAPES}')
        if self.coil_config.count != len(self.coil_config.coils):
            problems.append('coil_config.count does not match the number of coil entries')
        return problems


def default_metadata() -> ExperimentMetadata:
    """Defaults from config.py and the known rig constants."""
    import config as C
    coils = []
    for name, axis in (('xplus', [1.0, 0.0]), ('xminus', [-1.0, 0.0]), ('yplus', [0.0, 1.0]), ('yminus', [0.0, -1.0])):
        coils.append(Coil(name=name, axis=axis, pwm_pin=C.PINS.get(name, ''), dir_pin=C.PINS.get(name + '_dir', '')))
    m = ExperimentMetadata(
        created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        control_mode=C.TELEOP_MODE,
        velocity_controller=C.VELOCITY_CONTROLLER,
        velocity_estimator=C.VELOCITY_ESTIMATOR,
        coil_config=CoilConfig(coils=coils),
        limits=Limits(duty_limit=float(C.TELEOP_DUTY_LIMIT), duty_max=float(C.TELEOP_DUTY_MAX),
                      speed_limit_px_s=float(C.TELEOP_SPEED_LIMIT), speed_max_px_s=float(C.TELEOP_SPEED_MAX)),
        camera=CameraConfig(device_name=getattr(C, 'CAMERA_NAME', ''), index=int(C.CAMERA_INDEX),
                            width=int(C.FRAME_SIZE[0]), height=int(C.FRAME_SIZE[1])),
    )
    return m
