# Native missingness and stopping review

32 native-missingness boosting configurations plus the exact incumbent, 21 thresholds each. All choices repeat within source-training centers. Historical adaptive research, not prospective independent validation.

## Nested source-center means

| Procedure | Balanced accuracy | Accuracy | Recall | Specificity | AUC | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 0.7303 | 0.7490 | 0.8162 | 0.6445 | 0.7863 | 107 | 74 |
| candidate | 0.7130 | 0.7525 | 0.8348 | 0.5913 | 0.7815 | 112 | 65 |

All non-count columns are equal-center means; FP/FN sum over 734 outer-validation rows.

Predefined improvement gate passed: **False**.

The gate requires at least +0.01 macro balanced accuracy, no recall loss, specificity loss <=0.02, and accuracy loss <=0.01. These are research criteria, not clinical acceptance limits.

Next action: **pause_same_data_tuning_prioritize_data_and_fresh_validation**.

Reused holdout scored: **False**. A failed gate skips further scoring of the 184 reused records.

## Frozen final research choice

native_hgb/lr0.05/leaves7/min20/l210.0/weightNone @ 0.53

## Source-only learning curves

Fixed incumbent and fixed regularized native HGB; no curve-driven retuning. Sample 35%, 65%, 100% of each remaining training site's target strata. At smaller sizes average three subset seeds within center, then average four centers equally. Full-size fits run once per center.

| Fixed model | Fraction | Mean training rows | Train balanced accuracy | Excluded-center balanced accuracy | Excluded-center AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed_incumbent | 0.35 | 195.0 | 0.7931 | 0.6970 | 0.7747 |
| fixed_incumbent | 0.65 | 360.8 | 0.7543 | 0.7082 | 0.7758 |
| fixed_incumbent | 1.00 | 550.5 | 0.7488 | 0.7303 | 0.7863 |
| fixed_native_hgb | 0.35 | 195.0 | 0.8289 | 0.6920 | 0.7753 |
| fixed_native_hgb | 0.65 | 360.8 | 0.8290 | 0.6937 | 0.7747 |
| fixed_native_hgb | 1.00 | 550.5 | 0.8077 | 0.7023 | 0.7924 |

## Interpretation

A failed gate after the two prior negative studies supports pausing unbounded tuning on this dataset. It does not prove the model has reached an accuracy ceiling or that all algorithms would fail. Learning curves are diagnostic, conditional on four historical centers; they cannot prove how future independent data will perform.
Prioritize compatible new data, improved measurement completeness, a well-defined diagnostic target and a genuinely fresh representative validation set. The separate 303-record external cohort cannot supply the absent 13-feature validation contract.
Native category encoders fit only on training rows; missing and unseen categories remain missing for the classifier except columns wholly empty in training, which receive a constant zero fallback at both fit and prediction to avoid a library binning failure. Partially missing features are not imputed. No row deletion, site input, demographic thresholds, or future-risk claim is introduced. Early stopping is disabled; no outer center is used as an early-stopping set.
No deployment change. Source data, previous reports, active model and external cohort are preserved.
