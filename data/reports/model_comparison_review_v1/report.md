# Weakness 3: controlled model-comparison review

Reconstruct all seven families from their frozen inner-CV choices on the same 27 source-only outer partitions. No new tuning, grid expansion, threshold search, best-seed choice or deployment change.

## Budget and exposure audit

Every family: four unique ordered configurations, three shared inner folds (12 visible CV fits), one recorded search refit, and one reconstruction refit. All eight fitted pipelines, including dummy, have identical transformed training matrices and feature names within each outer partition.
This equal visible budget does not establish equal CPU time, internal solver work, optimization adequacy or best achievable family performance. Timing logs describe reconstruction only; SVC probability fitting has internal CV. Many important parameters remain fixed.

## held_out_site: descriptive mean outer metrics

| Family | AUC | Balanced accuracy | Accuracy | Recall | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdaBoost | 0.7727 | 0.7288 | 0.7513 | 0.7868 | 0.6709 |
| Decision Tree | 0.7345 | 0.6798 | 0.6752 | 0.8293 | 0.5302 |
| Gradient Boosting | 0.7860 | 0.6987 | 0.6972 | 0.8190 | 0.5784 |
| K-Nearest Neighbors | 0.7832 | 0.7353 | 0.7371 | 0.8260 | 0.6447 |
| Logistic Regression | 0.7875 | 0.7240 | 0.7345 | 0.8332 | 0.6149 |
| Random Forest | 0.8011 | 0.7143 | 0.7230 | 0.8216 | 0.6071 |
| Support Vector Machine | 0.7669 | 0.7135 | 0.7338 | 0.8661 | 0.5609 |
| Dummy prior | 0.5000 | 0.5000 | 0.2886 | 0.5000 | 0.5000 |

## stratified_split: descriptive mean outer metrics

| Family | AUC | Balanced accuracy | Accuracy | Recall | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdaBoost | 0.8715 | 0.7961 | 0.7997 | 0.8300 | 0.7623 |
| Decision Tree | 0.7935 | 0.7382 | 0.7443 | 0.7965 | 0.6798 |
| Gradient Boosting | 0.8693 | 0.7938 | 0.7993 | 0.8456 | 0.7419 |
| K-Nearest Neighbors | 0.8704 | 0.7989 | 0.8048 | 0.8538 | 0.7440 |
| Logistic Regression | 0.8771 | 0.8010 | 0.8047 | 0.8366 | 0.7653 |
| Random Forest | 0.8693 | 0.7903 | 0.7957 | 0.8416 | 0.7389 |
| Support Vector Machine | 0.8727 | 0.7996 | 0.8084 | 0.8818 | 0.7174 |
| Dummy prior | 0.5000 | 0.5000 | 0.5531 | 1.0000 | 0.0000 |

## Ordered-grid endpoint diagnostics

Counts below use the inherited inner-CV selections, not outer-score ranking. An endpoint hit is not proof that performance would improve outside the grid; None denotes unlimited depth, not a numeric upper bound.

| Family | Partitions | First/last listed value selected |
| --- | ---: | ---: |
| AdaBoost | 27 | 6 |
| Decision Tree | 27 | 17 |
| Gradient Boosting | 27 | 12 |
| K-Nearest Neighbors | 27 | 21 |
| Logistic Regression | 27 | 3 |
| Random Forest | 27 | 20 |
| Support Vector Machine | 27 | 0 |

## Completion and limits

The procedural gap is addressed for this explicitly limited fixed-grid benchmark: every family is tuned, compared on paired outer data, fully specified, and reported with the same measured inputs and baseline. Equal optimization difficulty and global algorithm superiority are not claimed.
Reported family rows are alphabetical. Paired deltas to the training-selected family are descriptive, not significance tests. Do not choose a new deployment winner from these previously exposed outer scores. The active release and earlier artifacts are preserved.
The 184 reused holdout and source-distinct external cohort are not scored. All 734 source records and their outer partitions were previously inspected in the parent evaluation review, so these are reconstructed historical research comparisons, not fresh validation.
Repeats and folds are dependent; SD/range are not confidence intervals. Site and stratified schemes represent different populations/training sizes and stay separate. Raw probability losses do not establish clinical calibration. Native SVC class decisions may differ from probability >=0.5.
See search_audit.csv, grid_endpoints.csv, refit_costs.csv, outer/repeat/family metrics, paired deltas, all prediction/error records, and validation.json. Reconstruction timing does not reconstruct historical GridSearchCV fit times. Prediction timing is one warm second pass of predict_proba plus predict including preprocessing; it is not a controlled latency benchmark.
