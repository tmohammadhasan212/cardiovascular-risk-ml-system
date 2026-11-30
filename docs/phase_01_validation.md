# Phase 1 validation results

Historical snapshot of the data-foundation step. The subsequent seven-family
training work is documented in [the multi-center training protocol](multicenter_training.md)
and [its generated comparison report](../data/reports/model_selection/comparison.md).

Validated locally on Python 3.12.0; exact package versions are in `requirements-phase1.lock.txt`.

## Checks

- Original suite from archived source: 21 passed.
- Full upgraded suite: 41 passed, including 20 new data checks.
- Both runs emitted three SHAP plotting deprecation warnings; no test failures.
- `pip check`: no broken requirements.
- Second complete preparation/reference run produced identical SHA-256 hashes for all five generated outputs.
- Original Cleveland CSV, model binary, and model metadata hashes are unchanged.
- Original serialized-model holdout metrics exactly match the supplied metadata. Accuracy: 0.885246; ROC-AUC: 0.962121.
- This verifies the supplied fitted model; the original seven-model search was not rerun.

## Data audit

920 raw records, 918 eligible records, 4 centers.
173 cells masked as missing; two within-site duplicate rows removed; no conflicting binary-label groups or cross-site exact feature matches were found.

The general duplicate/overlap policy is tested with synthetic conflicts and cross-site matches as well as the actual data. Heavy missingness remains: 100% cholesterol missing in Switzerland after zero-value masking; ca is about 96–99% missing outside Cleveland.

## Fixed reference results

| Experiment | Train | Test | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| A_original_cleveland_reference | 242 | 61 | 0.8689 | 0.9578 |
| B_combined_reference | 734 | 184 | 0.8207 | 0.8947 |
| C_leave_out_cleveland | 615 | 303 | 0.7195 | 0.8490 |
| C_leave_out_hungarian | 625 | 293 | 0.7952 | 0.8931 |
| C_leave_out_switzerland | 795 | 123 | 0.7236 | 0.7457 |
| C_leave_out_va | 719 | 199 | 0.7487 | 0.7254 |

All reference experiments use a predeclared logistic regression with training-only preprocessing and a fixed 0.5 threshold. The original fitted model used different selected hyperparameters, so its score differs from reference experiment A. No tuning or calibration used held-out-site data.

The lower AUC on some held-out centers shows that a strong Cleveland holdout score does not establish transportability. Site prevalence, feature availability, historical collection, and small sample sizes limit interpretation. Pooled accuracy and AUC should not be interpreted as proof of improvement.

## Evidence

- `data/reports/baseline_tests.txt` and `phase1_tests.txt`: complete test logs.
- `data/reports/original_model_reproduction.json`: recorded versus reproduced original metrics.
- `data/reports/data_quality.json` and `data_quality.md`: audit and exclusions.
- `data/reports/multicenter_reference.json`: reference metrics, probabilities, package versions, and pinned data manifest.
- `data/processed/splits.json`: exact train/test memberships.

## Remaining scope

At this historical checkpoint, model selection, calibration, missingness sensitivity, demographic assessment and API/UI migration were later tasks. They have since been investigated; see the [current scientific report](research_report.md) and [ten-study reconciliation](documentation_audit.md). The sample remains small and historical, adoption gates did not justify replacing the current model, and fresh representative validation remains pending. The supplied ZIP originally had no Git repository; a local repository was subsequently initialized (see [migration provenance](application_migration.md)). Original files remain in the recovery archive.
