# Source-only missingness and error-reduction study

No external records or external-performance reports are used. Selection is frozen on source training before the reused source holdout is evaluated.

Primary nested macro balanced-accuracy change versus matched control: -4.78 percentage points. Positive point-estimate improvement observed: False.

## Nested source-center evaluation

Macro averages give each of four source centers equal weight. FP/FN are sums over 734 outer-validation records. Fold SD is not a confidence interval.

| Stage | Balanced accuracy | Accuracy | Recall | Specificity | ROC-AUC | Brier | Log loss | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matched_control_native | 0.7355 | 0.7406 | 0.8140 | 0.6571 | 0.7769 | 0.1865 | 0.5545 | 116 | 75 |
| candidate_native | 0.6883 | 0.7145 | 0.7751 | 0.6015 | 0.7842 | 0.1864 | 0.5537 | 118 | 93 |
| candidate_calibrated_0.5 | 0.6883 | 0.7145 | 0.7751 | 0.6015 | 0.7842 | 0.1864 | 0.5537 | 118 | 93 |
| candidate_calibrated_tuned_threshold | 0.6877 | 0.7185 | 0.6518 | 0.7237 | 0.7842 | 0.1864 | 0.5537 | 56 | 143 |

## Final source-only choice

without_ca_thal|scaled_knn5_mode|K-Nearest Neighbors

Calibration mode: sigmoid; threshold: 0.57.

## Reused 184-record source holdout

| Stage | Balanced accuracy | Accuracy | Recall | Specificity | ROC-AUC | Brier | Log loss | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matched_control_native | 0.8057 | 0.8098 | 0.8431 | 0.7683 | 0.9045 | 0.1404 | 0.4515 | 19 | 16 |
| candidate_native | 0.7960 | 0.8043 | 0.8725 | 0.7195 | 0.8779 | 0.1354 | 0.6078 | 23 | 13 |
| candidate_calibrated_0.5 | 0.8069 | 0.8098 | 0.8333 | 0.7805 | 0.8779 | 0.1411 | 0.4832 | 18 | 17 |
| candidate_calibrated_tuned_threshold | 0.8117 | 0.8098 | 0.7941 | 0.8293 | 0.8779 | 0.1411 | 0.4832 | 14 | 21 |
| deployed_reference | 0.8265 | 0.8315 | 0.8725 | 0.7805 | 0.9099 | 0.1629 | 0.5104 | 18 | 13 |

## Best source-CV family per fixed preprocessing variant

| Variant | Family | Mean training-site CV AUC |
| --- | --- | ---: |
| all13 / median_mode | AdaBoost | 0.7978 |
| all13 / median_mode_indicators | AdaBoost | 0.7926 |
| all13 / scaled_knn5_mode | Logistic Regression | 0.8059 |
| without_ca_thal / median_mode | Logistic Regression | 0.8091 |
| without_ca_thal / median_mode_indicators | AdaBoost | 0.8020 |
| without_ca_thal / scaled_knn5_mode | K-Nearest Neighbors | 0.8122 |

## Interpretation boundaries

The matched control uses the same new classifier grids, including balanced class-weight options where supported. It is not the original deployed selection procedure.
These new equal-budget grids omit the deployed AdaBoost learning_rate=0.5. The deployed model is retained as a descriptive holdout reference; results do not prove that every possible missingness strategy or tuning space fails.
Feature/imputation/family/parameter selection, calibration choice and threshold search are repeated entirely inside each outer training partition. Postprocessing uses source cross-fit paths; parameters are conditional on inner selection, while the outer center remains excluded from all choices.
Missingness indicators may encode collection/site practices. KNN uses training-only observed-value scaling before distance-based imputation. Entirely empty training columns are retained with zero fallback.
Thresholds maximize equal-site balanced accuracy, not a clinical utility function. False positives and false negatives can trade off; no simultaneous improvement is guaranteed.
Calibration is selected by source cross-fit log loss; a monotone sigmoid cannot generally improve ranking and need not improve error counts. Numerical clipping/saturation can introduce ties.
Four historical centers and reused source benchmarks cannot establish prospective superiority, calibration transfer, or clinical validity. A larger search can overfit source validation even with nested assessment.
The 303-record external cohort is not read or re-evaluated. No new training patients are created, no source cohorts or old reports are rewritten, and no candidate is promoted to the dashboard.
