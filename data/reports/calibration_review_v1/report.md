# Weakness 6: calibration and threshold review

Fixed incumbent AdaBoost specification; source-only nested calibration selection. No new holdout or external scoring, and no release promotion.

| Design | Stage | Brier | Log loss | AUC | Balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| held_out_site | isotonic_0.5 | 0.1879 | 0.7531 | 0.7817 | 0.7037 |
| held_out_site | raw_0.5 | 0.2013 | 0.5923 | 0.7863 | 0.7303 |
| held_out_site | raw_native | 0.2013 | 0.5923 | 0.7863 | 0.7303 |
| held_out_site | selected_0.5 | 0.1908 | 0.7219 | 0.7864 | 0.7268 |
| held_out_site | selected_tuned | 0.1908 | 0.7219 | 0.7864 | 0.7224 |
| held_out_site | sigmoid_0.5 | 0.1907 | 0.5650 | 0.7863 | 0.7040 |
| stratified_split | isotonic_0.5 | 0.1439 | 0.5377 | 0.8726 | 0.7902 |
| stratified_split | raw_0.5 | 0.1743 | 0.5343 | 0.8742 | 0.7995 |
| stratified_split | raw_native | 0.1743 | 0.5343 | 0.8742 | 0.7995 |
| stratified_split | selected_0.5 | 0.1411 | 0.4454 | 0.8742 | 0.8030 |
| stratified_split | selected_tuned | 0.1411 | 0.4454 | 0.8742 | 0.8024 |
| stratified_split | sigmoid_0.5 | 0.1411 | 0.4454 | 0.8742 | 0.8030 |

Predeclared historical improvement gate: **failed**.

Both designs must reduce Brier by at least 0.005, increase log loss by no more than 0.01 and lose no more than 0.01 AUC for the inner-selected calibration procedure versus raw scores. Threshold tuning cannot change these score-quality criteria.

## Frozen outer choices

| Design | Fold | Method | Threshold |
| --- | ---: | --- | ---: |
| stratified_split | 1 | sigmoid | 0.50 |
| stratified_split | 2 | sigmoid | 0.60 |
| stratified_split | 3 | sigmoid | 0.60 |
| stratified_split | 4 | sigmoid | 0.50 |
| stratified_split | 5 | sigmoid | 0.65 |
| held_out_site | 1 | raw | 0.60 |
| held_out_site | 2 | raw | 0.50 |
| held_out_site | 3 | sigmoid | 0.50 |
| held_out_site | 4 | isotonic | 0.50 |

## Limits

Only 734 source cases, each evaluated once per design. The 1,468 design-specific observations and multiple method/stage rows are not new patients. Nine dependent folds do not supply independent confidence intervals. Source-mixture and excluded-center estimands differ.
Base configuration and prior findings were informed by these historical records. This is conditional fixed-specification assessment, not unbiased validation of original model selection. Isotonic calibration is exploratory with fewer than 1000 calibration cases and can overfit, create ties or exact 0/1 scores with high log loss.
Brier/log loss measure overall probabilistic quality, not calibration alone. Reliability diagrams pool distinct fitted score scales; per-fold bins and counts are retained. Empty bins are missing, not zero event rates. No future-center or personal-probability guarantee follows.
Thresholds 0.35/0.65 and the full fixed grid are descriptive research comparisons. Only inner OOF scores select selected_tuned thresholds, before outer scoring. Equal-class balanced accuracy is not clinical utility or validated action guidance.
The active release, uncalibrated application semantics, history and old reports remain unchanged. A passed historical gate would still require compatible fresh validation before release adoption.
