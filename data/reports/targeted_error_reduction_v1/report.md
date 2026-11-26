# Targeted source-only error reduction

Protocol frozen before new model fitting. The source-only audit informed the search; holdout slices were generated only after the final choice was frozen.

## Nested training-center results

Macro averages give each of four source centers equal weight. FP/FN sum over 734 outer-validation records. The reference is refitted inside every outer training partition; it is not the already-trained deployed artifact.

| Procedure | Balanced accuracy | Accuracy | Recall | Specificity | ROC-AUC | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 0.7303 | 0.7490 | 0.8162 | 0.6445 | 0.7863 | 107 | 74 |
| candidate | 0.7110 | 0.7260 | 0.8381 | 0.5839 | 0.7897 | 140 | 64 |

Predefined joint success criterion met: **False**.

Success requires higher macro balanced accuracy, recall no lower, specificity loss <=0.02 and accuracy loss <=0.01. Inner safeguards do not guarantee outer improvement.

## Frozen final source choice

median_mode/soft_vote/ada_weight0.75/none

Threshold: 0.50. No probability recalibration; all 13 predictors retained.

## Reused 184-record holdout

| Model | Accuracy | Balanced accuracy | Recall | Specificity | ROC-AUC | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 0.8315 | 0.8265 | 0.8725 | 0.7805 | 0.9099 | 18 | 13 |
| candidate | 0.8207 | 0.8167 | 0.8529 | 0.7805 | 0.9060 | 18 | 15 |

Of the active reference's 13 false negatives, 0 were corrected and 2 previously correct positive cases became false negatives.

## Limits and decision

No candidate is deployed. Active artifacts, source data, previous reports and external cohort are unchanged. Soft voting combines scores with differing scales and does not establish clinical probability calibration.
Subgroup tables include class denominators; small slices, overlaps and site confounding make causal interpretation inappropriate. No subgroup thresholds, demographic exclusion, row deletion or holdout-driven tuning is used.
The incumbent specification and hypotheses were informed by these historical training data and prior experiments. Nested center estimates are exploratory and conditional on that history. Four centers and reused holdout cannot establish prospective superiority; fold variability is not a confidence interval.
See source_audit_slices.csv for training-only diagnostic patterns, holdout_reference_errors.csv for all 31 active errors, holdout_reference_false_negatives.csv for the 13 FN cases, holdout_reference_slices.csv for descriptive holdout rates, and predictions/errors/metrics CSVs for both procedures.
Saved source_oof.csv files and selection.json contain all inner predictions, memberships, feasibility decisions and threshold scores. Training-only constraints are evaluated against the refitted incumbent at its native decision rule.
