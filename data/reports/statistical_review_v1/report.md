# Weakness 4: exploratory statistical analysis

Only saved source OOF predictions are analyzed. No model fitting, tuning, new predictions or scoring on the 184 reused holdout/external cohort. Method choices were frozen after the descriptive model results had already been seen.

## Uncertainty scopes

- 2000 paired source-record resamples retain all models and repeats for each record, with observed site/target counts fixed. Percentile 95% intervals are conditional fixed-prediction case-resampling intervals; they omit training/site-sampling uncertainty and are not global pipeline confidence bounds.
- Stratified comparisons use an approximate corrected resampled-t variance, not independent-fold SE. Its 95% difference intervals are pointwise working-model intervals, not simultaneous confidence bounds or independent future-center evidence.
- Site comparisons average three seeds within each of four centers and enumerate 16 sign flips. Exact enumeration still relies on sign-exchangeability assumptions; shared training may violate them. Minimum attainable two-sided p is 0.125, so four centers cannot establish rejection at 0.05 with this test.

## Multiple comparisons

All 84 tests (21 pairs × 2 metrics × 2 designs) share one Holm family at alpha 0.05.

Adjusted rejections: site sensitivity **0**, corrected source-mixture sensitivity **6**.

Holm adjustment does not repair invalid test assumptions; its error-control interpretation is conditional on valid input p-values. Non-rejection does not establish equality. Conditional bootstrap intervals are not used as hypothesis tests or to bypass Holm correction. No global winning algorithm or deployment change is selected.

### All adjusted rejections

| Design | Metric | Family A | Family B | A minus B | Holm p |
| --- | --- | --- | --- | ---: | ---: |
| stratified_split | roc_auc | AdaBoost | Decision Tree | +0.0780 | 0.0009946 |
| stratified_split | roc_auc | Decision Tree | Gradient Boosting | -0.0758 | 0.003834 |
| stratified_split | roc_auc | Decision Tree | K-Nearest Neighbors | -0.0769 | 0.002049 |
| stratified_split | roc_auc | Decision Tree | Logistic Regression | -0.0836 | 0.0009271 |
| stratified_split | roc_auc | Decision Tree | Random Forest | -0.0758 | 0.01228 |
| stratified_split | roc_auc | Decision Tree | Support Vector Machine | -0.0792 | 0.009373 |

## Illustrative fixed-family contrast: AdaBoost minus Logistic Regression

This contrast is displayed for readability; all 21 pairs are retained. Both rows are fixed-grid family procedures, not the active deployed pipeline.

| Design | Metric | Mean difference | Raw p | Holm p | Approximate corrected 95% interval |
| --- | --- | ---: | ---: | ---: | --- |
| held_out_site | balanced_accuracy | +0.0048 | 0.875 | 1 | not informative from four-center sign flips |
| stratified_split | balanced_accuracy | -0.0048 | 0.5946 | 1 | [-0.0239, 0.0142] |
| held_out_site | roc_auc | -0.0148 | 0.5 | 1 | not informative from four-center sign flips |
| stratified_split | roc_auc | -0.0056 | 0.3361 | 1 | [-0.0177, 0.0065] |

## Limits and completion

The technical statistical layer is delivered: effect sizes, paired conditional metric/difference intervals, overlap-corrected source sensitivity, low-resolution center sensitivity, multiplicity control and reproducible numeric artifacts. Reliable unconditional learning-procedure or new-center uncertainty remains unresolved by these previously inspected records.
Only three split/estimator seeds and four historical centers are available. Site/target stratification fixes prevalence and can produce zero-width dummy intervals by design; that is not certainty about future populations. Inter-case training dependence and adaptive research history remain. Parametric/sign-flip assumptions are working assumptions, not verified facts.
See conditional_metric_intervals.csv, conditional_pair_intervals.csv, paired_tests.csv, center_differences.csv, sign_flip_null.csv, outer_metrics.csv, bootstrap_weights.npz and bootstrap_statistics.npz. Raw/adjusted p-values, intervals and effects have different scopes and must not be combined into an unsupported clinical/superiority claim.
