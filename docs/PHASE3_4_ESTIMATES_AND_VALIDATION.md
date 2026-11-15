# Phase 3 and 4 report: electrical / magnetic-field estimates, metadata, dataset validation

Date: 2026-11-14.  Both phases were done without the rig (operator was away from the setup); everything
here is software against the simulator and the laptop webcam, and every physical quantity produced at run
time is an **estimate** labelled as such.

## Phase 3: estimates (`experiment_gui/magnetic_field/`)

### Inputs that exist

* Coil geometry from `magnetic force analysis/a1_analytical.py`: bobbin 5 - 15 mm, 38 mm long, 790 turns.
* Bench table `magnetic force analysis/exp.csv`: duty -> coil current (A) and field at the pole face
  (mT, operator decision) for the Y- coil, without and with core, 20 points each.  Loaded by
  `BenchTable`, which keeps the raw data, interpolates linearly, clips at the table ends, and **excludes
  non-monotonic entries from interpolation while reporting them**: the with-core current column has
  0.5 A at duty 0.05 and 0.9 A at duty 0.10, above every following value (presumed transcription errors).
  They are listed in `anomalies`, in the GUI log and in `experiment.json`.
* Operator inputs: pole face to dish centre 10 mm (default for every coil), core fitted (stated per
  experiment), optional supply voltage read from the DC supply display.

### What is computed, per control tick

| quantity | source | label stored with every row |
|---|---|---|
| coil current per coil (A) | bench table interpolation of the commanded duty, with/without-core block by metadata | `current_source = "estimate: bench table duty->current (... core)"` |
| coil voltage | only if a supply voltage observation exists: V_supply x duty (PWM average, resistive load assumed); otherwise "not available" | `voltage_source` |
| B vector and magnitude at a point (mT) | `FIELD_METHOD`: `coil_model` (thick-solenoid Fabry on-axis formula, four-coil superposition, air core), `bench_table_scaled` (measured pole-face field for the duty, scaled to the point by the model's fall-off), or `comsol` (per-coil exported maps, scaled with current) | `method`, `model_version` |
| field Jacobian and grad|B| (mT/mm) | central differences of the same source | same |
| point of evaluation | particle position when a pixel calibration exists (`camera.pixel_size_um`, image centre = dish centre), else the dish centre | `point` column |
| `is_measured` | always 0 | |

Files: `electrical.csv` and `field.csv`, one row per control tick with the same `t_mono` as
`control.csv`.  `experiment.json` gets a `field_model` section (method, versions, assumptions, the bench
table's file hash and anomalies, the coil model's assumptions) when a recording starts.

### Assumptions stated in the data (`QuadrupoleModel.describe()`, `FieldEstimator.describe()`)

* On-axis formula applied at the point's projection on each coil axis (off-axis fall-off ignored).
* Each coil's field points along its axis into the workspace (the direction-pin polarity was never measured).
* Air-core formula; iron cores are not modelled by `coil_model` (the `bench_table_scaled` method
  carries the core empirically through the measured pole-face field).
* Coils identical; the Y- table is applied to all four; superposition linear in current.
* COMSOL maps are planar (z = 0), units declared by the user at import, scaled linearly with current.

The duty cycle is never used as a proxy for field: the chain is duty -> current (measured table) ->
field (model or scaled measurement), and the brief's requirement to distinguish estimates from
measurements is met by the `is_measured`, `source` and `method` columns plus the metadata section.

### GUI

Status tab shows two new lines, `electrical` and `field`, prefixed with `ESTIMATE (...)`.  The
estimator is rebuilt from the Experiment form (core fitted, pole distance, supply voltage, pixel size) each
time an experiment is created.  `FIELD_METHOD`, `COMSOL_GRIDS`, `COMSOL_LENGTH_UNIT`, `COMSOL_FIELD_UNIT`,
`BENCH_TABLE_FIELD_UNIT` are in `config.py`.

### Tests (`tests/test_magnetic_field.py`, 6)

Bench table values and anomaly handling; the solenoid formula equals `a1_analytical.B_axis` to 1e-9 and
scales linearly with current and decays with distance; superposition cancels at the centre for opposite
coils while the gradient does not; COMSOL import recovers an analytic linear field and its gradient
(441-point synthetic export in metres / tesla); estimator records are labelled, voltage appears only with a
supply observation, the evaluation point follows the particle with a pixel size; a recording writes
`electrical.csv` / `field.csv` with one row per control tick and matching timestamps, and
`experiment.json.field_model.is_measured` is false.

## Phase 4: dataset validation (`shared/data_schema/validate.py`)

* At the end of every recording the recorder writes `manifest.json`: size and SHA-256 of every file in
  the experiment directory.
* `validate_experiment(dir)` (also `python -m shared.data_schema.validate <dir>` and the "Validate
  dataset" button) checks: `experiment.json` parses, schema version known, ids and particle shape valid;
  every manifest entry exists with the recorded size and hash; the video decodes and its frame count equals
  `frames.csv`; frame indices contiguous, frame times and camera counters strictly increasing, long gaps
  inside a segment flagged; segments and frame counts agree with `experiment.json`; control rows never
  stamped before the frame they used and duties within [0, 1]; inputs / events parse with a complete
  recorder lifecycle; electrical / field rows align one-to-one with control rows and are labelled as
  estimates.  Errors mean the dataset is not usable as recorded; warnings are informational (no manifest,
  no estimator, dropped frames, files added later).
* Raw files are never modified by the validator or by the evaluation side; analysis output goes next to
  them.

### Tests (`tests/test_validation.py`, 3)

A recorded simulator dataset validates with zero errors and has a complete manifest; appending a byte to
`control.csv`, truncating `frames.csv`, deleting the video and corrupting the metadata are each detected;
a copied directory validates like the original; a metadata-only experiment is reported with warnings, not
errors.

## Real data

The two webcam datasets recorded during phase 2 were run through the validator:

* the first one, recorded **before** the tick-timestamp fix, is reported INVALID: "control.csv: 118 rows
  are stamped before the frame they used" (plus warnings: no manifest, no estimator).  That is exactly the
  flaw fixed in phase 2, caught by the validator on real data;
* the second one, recorded after the fix, is OK with the same three warnings.

The GUI running on the webcam now writes all streams and the manifest.  The microscope and the Arduino
were not available; the first dataset from the rig should be run through the validator and its
`field.csv` compared against a probe measurement before any field-vs-response analysis is trusted.

## Totals

```
QT_QPA_PLATFORM=offscreen python -m pytest  ->  172 passed
```
