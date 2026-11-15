"""shared/: time base, metadata round trip, directory naming, provenance."""
import json
import os
from datetime import datetime, timezone

from shared.data_schema import FILES, SCHEMA_VERSION, experiment_dir_name, slug
from shared.metadata import PARTICLE_SHAPES, ExperimentMetadata, default_metadata
from shared.utilities import TimeBase, config_snapshot, git_info, software_info


def test_timebase_elapsed_and_utc_are_consistent():
    tb = TimeBase.start()
    import time
    t_perf = time.perf_counter()
    e = tb.elapsed(t_perf)
    assert 0.0 <= e < 1.0
    assert abs(tb.now() - e) < 0.5
    u = tb.utc_of(10.0)
    assert (u - tb.t0_utc).total_seconds() == 10.0 and u.tzinfo is not None
    d = tb.to_dict()
    tb2 = TimeBase.from_dict(d)
    assert tb2.t0_utc == tb.t0_utc
    assert tb.utc_iso(0.0).startswith(str(tb.t0_utc.year))


def test_metadata_round_trip_and_validation(tmp_path):
    m = default_metadata()
    assert m.schema_version == SCHEMA_VERSION
    assert m.validate() == ['experiment_id is empty']
    m.experiment_id = 'E1'
    m.particle_shape = 'spherical'
    m.coil_config.coils[0].core_fitted = True
    m.limits.supply_voltage_v_observed = 12.0
    p = tmp_path / 'experiment.json'
    m.save(str(p))
    m2 = ExperimentMetadata.load(str(p))
    assert m2.experiment_id == 'E1' and m2.particle_shape == 'spherical'
    assert m2.coil_config.coils[0].core_fitted is True and m2.coil_config.coils[0].name == 'xplus'
    assert m2.coil_config.geometry.turns == 790 and m2.limits.supply_voltage_v_observed == 12.0
    assert m2.pwm.frequency_hz == 490.0 and m2.validate() == []
    m2.particle_shape = 'cube'
    assert any('particle_shape' in s for s in m2.validate())
    # unknown keys are ignored (forward compatibility)
    d = json.load(open(p))
    d['future_field'] = 1
    d['limits']['other'] = 2
    assert ExperimentMetadata.from_dict(d).experiment_id == 'E1'
    assert set(PARTICLE_SHAPES) == {'spherical', 'ellipsoidal', 'irregular'}


def test_experiment_dir_name_is_safe():
    t = datetime(2026, 11, 14, 10, 30, 5, tzinfo=timezone.utc)
    assert experiment_dir_name(t, 'run 3/particle #2') == '20261114_103005_run_3_particle_2'
    assert slug('   ') == 'exp'
    assert FILES['experiment'] == 'experiment.json' and FILES['video'].endswith('.mkv')


def test_provenance_is_json_serialisable():
    snap = config_snapshot()
    assert 'MAX_PWM' in snap and 'PINS' in snap
    json.dumps(snap)
    info = software_info()
    assert 'git' in info and 'packages' in info and info['packages']['numpy']
    json.dumps(info, default=str)
    g = git_info()
    assert set(g) == {'commit', 'branch', 'dirty'}
