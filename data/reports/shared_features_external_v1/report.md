# Three-feature exploratory external assessment

Source-only selected model: **AdaBoost**. Inputs: age, sex, fbs. Fitted on 734 source training records.
This is a new reduced-feature research model; it is not the deployed 13-feature AdaBoost model.

## Source-only family comparison

Ranking uses unweighted mean held-out-source-site AUC, before external performance is computed.

| Family | Source CV AUC | Fold SD | Selected parameters |
| --- | ---: | ---: | --- |
| AdaBoost | 0.6466 | 0.0728 | {"classifier__learning_rate": 0.01} |
| K-Nearest Neighbors | 0.6395 | 0.0616 | {"classifier__n_neighbors": 21} |
| Support Vector Machine | 0.6314 | 0.0797 | {"classifier__C": 0.01} |
| Logistic Regression | 0.6249 | 0.0796 | {"classifier__C": 0.1} |
| Decision Tree | 0.6200 | 0.0740 | {"classifier__max_depth": 2} |
| Random Forest | 0.6100 | 0.0517 | {"classifier__max_depth": 6} |
| Gradient Boosting | 0.6053 | 0.0603 | {"classifier__learning_rate": 0.01} |

Nested source-site selection AUC: 0.6331 ± 0.0840 (four outer source centers, fold SD).

## Frozen-model evaluation

| Population | Model | N | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| source_holdout | AdaBoost | 184 | 0.6685 | 0.6667 | 0.8039 | 0.5000 | 0.7289 | 0.7000 |
| source_holdout | Source prior baseline | 184 | 0.5543 | 0.5543 | 1.0000 | 0.0000 | 0.7133 | 0.5000 |
| external | AdaBoost | 303 | 0.7294 | 0.7815 | 0.8611 | 0.4023 | 0.8194 | 0.6616 |
| external | Source prior baseline | 303 | 0.7129 | 0.7129 | 1.0000 | 0.0000 | 0.8324 | 0.5000 |

## External uncertainty and errors

Class-stratified bootstrap percentile intervals, fixed fitted model, 2,000 replicates and seed 42. Conditional on these class counts; not site-level or model-selection uncertainty.

| Model | Metric | Lower 95% | Upper 95% |
| --- | --- | ---: | ---: |
| AdaBoost | accuracy | 0.6832 | 0.7756 |
| AdaBoost | precision | 0.7500 | 0.8153 |
| AdaBoost | recall | 0.8148 | 0.9074 |
| AdaBoost | specificity | 0.2989 | 0.5060 |
| AdaBoost | f1 | 0.7877 | 0.8496 |
| AdaBoost | roc_auc | 0.5904 | 0.7273 |
| Source prior baseline | accuracy | 0.7129 | 0.7129 |
| Source prior baseline | precision | 0.7129 | 0.7129 |
| Source prior baseline | recall | 1.0000 | 1.0000 |
| Source prior baseline | specificity | 0.0000 | 0.0000 |
| Source prior baseline | f1 | 0.8324 | 0.8324 |
| Source prior baseline | roc_auc | 0.5000 | 0.5000 |

Selected-model external confusion counts: TN=35, FP=52, FN=30, TP=186.
Every prediction and error is in predictions.csv and errors.csv, with its population, source ID and evaluated model.

## Limits

Only age, sex, and binary fasting glucose are harmonized. BP and nine unavailable predictors are excluded, not fabricated or imputed into the active model.
Source targets and external CAD labels differ in the documented >=50% versus >50% boundary. Exact-boundary compatibility is unresolved; interpret this as exploratory cross-cohort transportability.
Source provenance differs, but patient-level independence cannot be proven without common identifiers. Matching short feature signatures are retained and are not evidence of duplicate patients.
External schema and class counts were audited previously. External performance, labels, and thresholds did not participate in source tuning, calibration, or family selection.
The source holdout was reused in prior research. External metrics do not validate the deployed 13-feature model or establish clinical utility. Accuracy must be considered alongside the source-trained prevalence baseline and class imbalance.
No external records are pooled into training, no probability calibration or threshold optimization is performed, and no new model is promoted to the API.
Protocol and source selection were persisted before external evaluation. Source/data/dependency hashes, memberships, all grids and warnings are retained in the JSON artifacts.
