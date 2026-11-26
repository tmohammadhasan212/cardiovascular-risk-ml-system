# Calibration review artifacts

Read [the research review](../../../docs/calibration_review.md) and
[generated result table](report.md). Protocol commit: `dc31bbb`.

`frozen_protocol.json` pins methods, populations, grids, gates and 163 historical
files. `results.json` retains outer memberships and saved-artifact hashes.
`validation.json` reproduces models, choices, predictions, scans and bins;
`tests.txt` records the full suite. `run.log` and `validation.log` retain execution.
`summary.csv`, `fold_sd.csv`, `outer_metrics.csv`, `predictions.csv`,
`method_predictions.csv`, `threshold_analysis.csv` and `reliability_bins.csv`
are generated from source-only outer predictions. Plots are regenerated from
those CSVs without fitting. Model/inner-path files are under
`models/calibration_review_v1/`.

The overall predeclared gate failed. Fixed Sigmoid is promising retrospectively,
but the selected procedure cannot be promoted as a passed experiment. No active
release, history, source cohort, old report or Word thesis is modified.
