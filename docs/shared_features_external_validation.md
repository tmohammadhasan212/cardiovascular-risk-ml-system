# Three-feature exploratory external assessment

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

This experiment evaluates a **new research model** using only age, sex and
binary fasting blood glucose. It is not validation of the deployed 13-feature
AdaBoost model and does not change the application, its artifacts, or its training
cohort. External records remain reserved for evaluation and are not pooled into
training. The main eligible cohort remains 918 records.

## Protocol and target review

The protocol was committed as **f5bd4f0** before external performance evaluation,
at `experiments/shared_features_external_v1.json`. This is an in-repository fixed
protocol, not a formal preregistration. External schema, source labels and class
counts had already been inspected in the acquisition audit. Model-family choices,
hyperparameters and thresholds are not revised in response to external results.

Age and sex use the explicit audited mappings. External fasting glucose in mg/dL
is converted with the UCI rule `FBS>120`. BP remains excluded because matching
units do not establish equivalent resting systolic/admission measurements. Nine
other active-model predictors have no accepted mapping and are also excluded.
No missing active-model inputs are fabricated to run the 13-feature pipeline.

The source UCI documentation uses presence >50% and absence <50% narrowing; the
external source uses CAD >=50%. Row-level source labels cannot resolve the
exactly-50% boundary. Labels are kept as released, and this is therefore an
**exploratory cross-cohort transportability assessment**, not confirmatory clinical
validation. Institutional provenance differs, but no shared patient identifiers
exist to certify person-level disjointness. Source documents and citations are
in [the acquisition protocol](external_data_acquisition.md).

## Source training and selection

The exact 734/184 source memberships are reused from the previous combined
experiment, with their cohort/report hashes fixed in the protocol. Source row
duplicates were already audited using all 13 original predictors. Projection to
three features creates many matching age/sex/fbs signatures among distinct source
records; these are retained, not treated as duplicate patients.

All seven model families search the same four configurations as the preceding
seven-family comparison, on identical leave-one-source-site-out folds. Selection
uses **unweighted mean site ROC-AUC**, with alphabetical family-name tie breaks.
Preprocessing inside every fit is restricted to the three approved inputs:
training-only age median imputation/scaling and sex/fbs mode imputation/encoding.
Site, target, source labels, provenance, BP, and continuous FBS are excluded from
the model inputs. A validated whitelist prevents target/site columns from being
passed via the reusable feature-subset option.

The selection procedure is also assessed by nested site validation: four outer
source-center folds, each tuning on three inner source-center folds. The 184
source holdout rows never enter these fits. This holdout was evaluated in previous
research and is not a new pristine validation set.

After source tuning, the selected estimator is refitted only on the 734 training
rows. Its artifact, three-feature contract and source-only selection are persisted
before the production experiment loads the external labels. Only that frozen
selected model, plus a source-trained prior-probability dummy, is evaluated on
the 184 source holdout and 303 external records. The other six external model
scores are not calculated or used to choose an external winner.

Native classifier predictions are used, including SVC's native class decision
rule if selected. No external preprocessing fit, feature selection, tuning,
calibration, threshold search, or model promotion occurs.

## Actual results

Source-only selection chose **AdaBoost, learning_rate=0.01**. Its source-site CV
AUC was 0.6466; nested selection AUC was 0.6331 ± 0.0840 (outer-fold SD, not a
confidence interval). Outer folds chose different families, so the final family
choice is not evidence of a stable universally best algorithm.

| Evaluation | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-feature model, source holdout (184) | 0.6685 | 0.6667 | 0.8039 | 0.5000 | 0.7289 | 0.7000 |
| Three-feature model, external (303) | 0.7294 | 0.7815 | 0.8611 | 0.4023 | 0.8194 | 0.6616 |
| Source-prior baseline, external (303) | 0.7129 | 0.7129 | 1.0000 | 0.0000 | 0.8324 | 0.5000 |

External model confusion counts: **TN=35, FP=52, FN=30, TP=186**. Of 87 external
negative records, 52 are false positives. Discrimination is limited and specificity
is low. The external accuracy is only 1.65 percentage points above the all-positive
source-prior baseline, and the baseline F1 is higher. Accuracy or F1 in isolation
would therefore be misleading. No statistical-superiority claim is made.

The fixed model's external ROC-AUC percentile interval is **0.5904–0.7273**,
using 2,000 class-stratified row-bootstrap replicates and seed 42. These intervals
assume independent rows and condition on the fitted model and observed class
counts. They do not quantify patient clustering, site effects, model-selection
uncertainty, or future prevalence shifts. Baseline intervals can collapse to a
point because class counts are fixed and that classifier predicts every row
positive; this is not certainty about real-world accuracy.

A three-feature source holdout and a 13-feature active-model holdout are different
experiments. Their scores must not be used to claim external performance of the
active application or causal effects of adding/removing individual features.

## Reproduce and inspect

```bash
.venv/bin/python -m pip install -r requirements-external-data.txt
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.external_validation
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_external_validation
.venv/bin/python -m pytest tests/
```

- [Generated report](../data/reports/shared_features_external_v1/report.md): source
  rankings, internal/external/baseline metrics and confidence intervals.
- `data/reports/shared_features_external_v1/results.json`: all memberships,
  source configurations/folds/warnings, probabilities, errors, ROC/PR curves,
  feature summaries and source/data/dependency provenance.
- `source_nested_selection.json`: every nested outer and inner source membership.
- `metrics.csv`, `predictions.csv`, `errors.csv`: both populations and evaluated
  models, with source IDs and native prediction decisions.
- `models/shared_features_external_v1/selected_model.joblib`: frozen three-input
  estimator; `all_source_models.joblib`: all seven source-tuned pipelines.
- `selection.json` in that artifact directory: decision fixed before external
  evaluation. `frozen_protocol.json` in the report directory copies the protocol.
- `run.log`, `tests.txt` and `validation.json`: run, test and integrity evidence.

Verification completed with **91 passing tests** (12 new checks for the reduced
experiment) and three existing SHAP plotting deprecation warnings. The tests cover
feature-order/whitelist constraints, exact reconstructed/frozen learning-input consistency, source-only nested site membership, no
external refitting, model serialization, invariance of model predictions to
external label changes, fixed-seed bootstrap behavior, and frozen-input hash
rejection. Optional external-data tests require the pinned Excel reader.

![Three-feature external ROC and confusion matrix](../data/reports/shared_features_external_v1/external_assessment.png)
