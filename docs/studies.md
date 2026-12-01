# Study details and research history

The [landing page](../README.md) summarizes current conclusions. This page retains
the detailed research narrative and links; the numbered study identifiers used
in frozen protocols are historical traceability labels.

The original application and its Cleveland model artifacts are retained. A separate
research path loads all four official UCI cohorts (920 raw records), records data
provenance, audits missing/invalid values, handles exact duplicate feature vectors,
and builds combined and leave-one-site-out partitions.

```bash
python -m src.data.download
python -m src.data.prepare
python -m src.models.multicenter
python -m src.models.train --dataset multicenter
```

See [the Phase 1 protocol](phase_01_data_upgrade.md) and the generated
[data quality report](../data/reports/data_quality.md), plus
[validation results](phase_01_validation.md). Reference experiments use a
fixed logistic regression and write separate reports; they do not replace the
deployed model or establish clinical validity. `requirements-phase1.lock.txt`
records the tested environment. A recovery archive of the downloaded original
project is stored at `data/reports/original_project.tar.gz`.

The [multi-center training protocol](multicenter_training.md) extends this
with equal-budget tuning of all seven families, training-only nested validation,
and held-out-site validation. See the generated
[seven-model comparison](../data/reports/model_selection/comparison.md). Artifacts
are saved under `models/multicenter/`. The application now serves the packaged
AdaBoost release at `models/deployed/multicenter-app-1/`, with a versioned UCI
input contract and training-only SHAP background. See the
[application migration](application_migration.md) and [API contract](api.md).

An [external-source acquisition audit](external_data_acquisition.md) adds
checksum-pinned candidate sources separately: all 270 Statlog rows overlap the
existing cohort; 303 Z-Alizadeh Sani records have a different predictor schema
and are retained as candidates, not pooled into training. The active cohort
therefore remains 918 records. Reproduce with the optional
`requirements-external-data.txt` and `python -m src.data.external --download`.

The subsequent [three-feature external assessment](shared_features_external_validation.md)
fits only age/sex/fbs on the fixed 734 source training rows and evaluates the
frozen source-selected model on the 303-record external cohort. Run
`python -m src.models.external_validation`; this is a separate research artifact,
not evaluation or replacement of the active 13-feature model.

A [source-only missingness/error study](missingness_error_reduction.md)
compares 13/11 predictors, three imputation strategies, class-weight tuning,
recalibration and threshold choice using nested source-site validation. Run
`python -m src.models.missingness_study`. Its primary balanced-accuracy result
did not improve; the candidate remains a separate research artifact and the
active model is retained.

A [targeted follow-up error study](targeted_error_reduction.md) audits
source-only incumbent errors, includes the exact active AdaBoost configuration,
and jointly selects among 48 model configurations and 21 thresholds inside
source-center validation. Its predefined improvement criterion also failed;
the active model is retained. The 13 reused-holdout false negatives are documented
after freezing the final research choice.

A [native-missingness study and stopping review](native_missingness_and_stopping.md)
adds histogram boosting with direct handling of partially missing measurements,
source-only learning curves and a predeclared holdout gate. The improvement gate
failed, so the reused holdout was not scored. Further unbounded tuning on the
same historical data is paused in favor of compatible, more complete data and
fresh validation; this is not proof of an accuracy ceiling.

The [evaluation review](evaluation_review.md) audits historical
populations and adds 27 nested outer evaluations: three stratified split seeds
and three estimator seeds on fixed held-out-center folds. It includes a fitted
dummy baseline, strict membership checks and per-record decision stability.
The reused 184-row holdout and external cohort are not scored. See the
[current methodology](methodology.md); a fresh representative 13-feature
validation cohort is still needed.

The [model-comparison review](model_comparison_review.md)
reconstructs every family's frozen inner-CV choice on those same 27 partitions,
checks identical preprocessed inputs, and reports all seven families plus dummy
on paired outer records. Budgets, fixed parameters, ordered-grid endpoint hits
and timing limits are explicit. This completes a controlled fixed-grid comparison;
equal CPU effort or equal optimization adequacy is not claimed, and no new
deployment winner is selected from the outer tables.

The [statistical review](statistical_review.md) analyzes saved
OOF predictions without refitting: 2,000 paired record resamples, conditional
metric/effect intervals, approximate overlap-corrected source comparisons and
four-center sign-flip sensitivity with one Holm family. Six adjusted AUC
differences concern the decision-tree procedure in the mixed-source design;
none establish a new-center winner. Conditional intervals are not unconditional
pipeline confidence bounds, and the active model remains unchanged.

The [task-definition update](problem_definition.md) aligns the
project title, research question, dashboard, API and current scientific report.
The interface distinguishes native class from model score / 100; explicit task,
timeframe and calibration fields accompany predictions. Legacy API fields and
stored history remain compatible. This changes interpretation, not model accuracy.

The [calibration review](calibration_review.md) isolates raw,
Sigmoid and Isotonic calibration of the fixed incumbent in nine source-only
nested outer evaluations. Fixed Sigmoid improves Brier/log loss in both observed
designs, but the inner-selected procedure fails the predeclared log-loss safeguard
on excluded centers. Threshold/error tradeoffs and reliability plots are retained;
the active release remains uncalibrated and unchanged.

The [explanation review](explanation_review.md) adds strict
runtime SHAP validation, reproducible RNG-isolated sampling and no impurity
fallback. A balanced 32-case source-only panel yields 320 complete explanations;
full held-out-center permutation importance covers the 734 source cases. Stability,
beeswarm/waterfall plots and interpretation limits accompany the results.
Prediction numbers and deployment artifacts remain unchanged.

The [feature-engineering review](feature_engineering_review.md)
compares raw inputs, all four inherited derived features and four individual
ablations in source-only nested evaluation. It combines seven-family retuning
with a fixed-incumbent control and inner joint feature/model choice. Missing-age
flags are corrected. The joint procedure fails its predefined improvement gate;
the active 13-input model remains unchanged.

The [demographic review](fairness_review.md) adds exhaustive
sex/age/center intersections, explicit denominators/sparse cells and 2,000 shared
conditional case-resampling draws on existing full-input OOF predictions.
Observed disparities remain; fairness or causal discrimination is not certified.
The [diagnostic-input study](diagnostic_feature_review.md)
compares 6/7/11/13-input scenarios on identical nested folds, with retuned and
fixed-incumbent controls. The basic6 research gate fails overall; the active
13-input model and uncalibrated API remain unchanged.

For the reconciled ten-study result index and population-specific numbers, see
[the documentation audit](documentation_audit.md). Test counts in saved reports are historical checkpoints; use the [current CI](ci.md) for executable checks.

