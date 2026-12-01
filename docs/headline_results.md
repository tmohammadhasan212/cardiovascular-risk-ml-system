# Headline results from saved artifacts

**Data:** 920 raw / 918 eligible records, 4 centers; 734 training / 184 reused holdout. [Release metadata](../models/deployed/multicenter-app-1/metadata.json).

| Population / procedure | Metric | Saved estimate | Uncertainty / source |
| --- | --- | ---: | --- |
| Reused holdout / deployed AdaBoost | Accuracy | 0.8315 | No interval claimed; [metadata](../models/deployed/multicenter-app-1/metadata.json) |
| Reused holdout / deployed AdaBoost | ROC-AUC | 0.9099 | No interval claimed; [metadata](../models/deployed/multicenter-app-1/metadata.json) |
| Source mixture / nested logistic family | ROC-AUC | 0.8771 | 95% conditional [0.8534, 0.8997]; [intervals](../data/reports/statistical_review_v1/conditional_metric_intervals.csv) |
| Excluded center / nested logistic family | ROC-AUC | 0.7875 | 95% conditional [0.7259, 0.8440]; [intervals](../data/reports/statistical_review_v1/conditional_metric_intervals.csv) |
| Both nested designs / fitted dummy prior | ROC-AUC | 0.5000 | [repeat metrics](../data/reports/evaluation_review_v1/repeat_metrics.csv) |

Intervals above use 2,000 paired, center/target-stratified case resamples of
fixed outer predictions, averaging folds then three repeats. They do not
include model refitting or uncertainty about future centers. The logistic
family is an illustrative reference, not a promoted deployment winner.
