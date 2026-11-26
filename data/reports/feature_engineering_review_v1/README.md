# Feature engineering and ablation evidence

Protocol commit: `c6ca1b6` (2026-11-27). Read [the scientific review](../../../docs/feature_engineering_review.md).

`frozen_protocol.json` pins formulas, six variants, budgets, population roles,
contrasts, gate and historical hashes. `results.json` records fold memberships,
artifact hashes, family/variant choices and unchanged deployment status.
`summary.csv`, `fold_sd.csv`, `outer_metrics.csv`, `predictions.csv`,
`paired_contrasts.csv`, `contrast_summary.csv` and `variant_selection.csv`
retain all planned outcomes, including negative changes. `decision.json`
records the failed overall gate. Plots are generated from the saved tables.
`validation.json`, `validation.log`, `run.log` and `tests.txt` provide checks.
Saved per-fold selections/bundles are under `models/feature_engineering_review_v1/`.

228 tests pass. The validator replays 108 pipelines and 19,084 stage predictions
from the same 734 source cases. Counts are not new patients; fold variability is
not an independent confidence interval. Model promotion, calibration and
clinical validity are not established. All 433 protected historical files remain
unchanged, including active release and original Word thesis.
