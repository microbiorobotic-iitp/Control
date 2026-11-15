# Phase 8 report: field correlation, experiment comparison, export

Date: 2026-11-14.  Three new tabs in the Evaluation GUI (Correlation, Comparison, Export) and three packages.
Verified by tests on simulator recordings and applied to the iron-particle protocol run of the same day.

## Modules

```
evaluation_gui/magnetic_analysis/correlation.py   frame_table, episodes, fit, angular_comparison, run_analysis, ANALYSES, VARIABLES
evaluation_gui/comparison/compare.py              experiment_table, group_stats
evaluation_gui/export/report.py                   save_figure (PNG 300 dpi + SVG), export_experiment_csvs, write_experiment_report, write_comparison_report
evaluation_gui/gui/analysis8_tabs.py              CorrelationTab, ComparisonTab, ExportTab
```

## Correlation (field / excitation vs response)

* Data levels: **episodes** (one row per contiguous coils-on interval: mean and maximum duty, estimated
  current, |B| and |grad B| during the pulse, commanded direction, duration; response = mean speed over the
  second half of the pulse, peak speed, mean acceleration, net displacement, net direction of motion,
  direction error) or **frames** (every detected frame).  Episode-level regressions are the default: they
  relate steady response to excitation; per-frame regressions are dominated by the breakaway transient.
* The brief's analyses as presets: A field strength vs velocity, B vs displacement, C vs acceleration,
  D gradient vs acceleration, E coil current vs velocity, F duty vs response, G field / commanded direction
  vs trajectory direction (circular statistics: mean error, circular std, fraction within 30 deg),
  H response under different excitation sequences (per-pulse table and bar chart); plus a custom x / y choice
  from every variable.
* Models: linear, proportional (through the origin), quadratic, power law (log-log).  Output: coefficients
  with 95 % confidence intervals (t distribution), R^2, RMSE, degrees of freedom, residual plot, confidence
  band of the mean response, n.  Every result carries the sentence *empirical fit to this dataset; the
  coefficients are not physical constants* and the method / version of the field estimate it used.
* Units switch to micrometres automatically when a calibration is active.

## Comparison

* `experiment_table`: one row per loaded experiment (or per pulse): ids, shape, protocol case (type,
  direction, duty, coil, repetition from `protocol.json`), excitation estimates during the pulses, response
  metrics, geometry means when a track exists, validity.
* `group_stats`: mean, std, standard error and 95 % CI half-width per group, for any key (particle, shape,
  case type / direction / duty, estimated current, |B|, |grad B|, experiment).
* Plot: metric vs duty / current / |B| / |grad B| with one series per particle, shape, direction or
  experiment; error bars where repetitions exist.  Export writes `comparison_table.csv`,
  `comparison_stats.csv`, the figure (PNG + SVG) and `comparison_report.md`.

## Export

Per experiment, into `analysis/`: `motion.csv`, `episodes.csv`, `geometry.csv` (with a track),
`correlation_<A..F>.csv` + `correlation_fits.json`, `figures/*.png|svg` (motion, geometry, correlation
A-H) and `report.md` (identity, integrity, recording, protocol case, calibration, motion summary,
per-pulse table, fits with CIs, geometry table with the shape-class note, figures).  Raw recordings are
never written; the validator confirms this in the tests.

## Tests (`tests/test_phase8.py`, 4; suite 187)

Fits recover a known slope / intercept / exponent / quadratic coefficient with CIs that contain the truth;
episodes are found with the right bounds and responses; circular statistics; on three simulator pulses at
duties 0.15 / 0.25 / 0.35: the comparison table orders speed, estimated current and |B| with duty, grouped
statistics, per-episode rows, a cross-experiment fit; GUI: correlation presets and custom fits, exports of
data and figures, the full report, the comparison build / stats / plot / export; raw data still valid.

## Applied to the iron particle (run `Experiments/20261114_114637_protocol_FE1`, 12 step cases)

Mean speed in the second half of each 1 s pulse, grouped by coil (n = 4 each): +X 23.3 +/- 10.1 px/s,
-Y 9.7 +/- 5.9 px/s, -X 3.0 +/- 1.2 px/s (95 % CI half-widths 16, 9.4 and 2.0 px/s).  Estimated |B| at the
dish centre during the pulses was 0.17 - 0.24 mT (coil model, 0.05 - 0.07 A).  Fit of mean speed vs
estimated |B| for +X, proportional model: 110 px/s per mT, 95 % CI [45, 174], R^2 0.25; -Y: 47 [10, 83],
R^2 0.30.  The wide intervals are the honest result of four points per coil with poor repetition-to-
repetition agreement (see the protocol report); the pipeline is in place, the dataset is thin.  The direction
error confirms the picture: +X and -Y move within 15 deg of the command, -X shows no directed motion.
Reports written: `comparison/comparison_report.md` in the run folder and `analysis/report.md` in the
+X duty-0.10 case.

## Limitations

* |B| and grad B are model estimates evaluated at the dish centre (no pixel calibration yet, no probe
  measurement); correlations against them inherit every assumption listed in `experiment.json.field_model`.
* Confidence intervals assume independent, normally distributed residuals; with 3 - 6 points per group they
  are wide and should be read as such.
* The report is Markdown with linked figures; a PDF needs an external converter.
