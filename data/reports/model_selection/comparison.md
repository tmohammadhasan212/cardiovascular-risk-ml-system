# Multi-center seven-model comparison

Selection uses training validation ROC-AUC. Test scores below are descriptive, never selection inputs.

## Selected models

| Partition | Selected model | Training CV AUC | Test Accuracy | Test ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| combined | AdaBoost | 0.8773 | 0.8315 | 0.9099 |
| leave_out_cleveland | Random Forest | 0.7854 | 0.7063 | 0.8541 |
| leave_out_hungarian | Random Forest | 0.7761 | 0.7235 | 0.8792 |
| leave_out_switzerland | Logistic Regression | 0.8332 | 0.7236 | 0.7457 |
| leave_out_va | Logistic Regression | 0.8365 | 0.7688 | 0.7329 |

Combined training-only nested 5x3 selection ROC-AUC: 0.8711 ± 0.0547 (fold SD, not a confidence interval).

## combined

Train: 734; test: 184.

| Model (ranked by training CV) | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| AdaBoost | 0.8773 | 0.8315 | 0.8318 | 0.8725 | 0.7805 | 0.8517 | 0.9099 | 64/18/13/89 |
| Logistic Regression | 0.8769 | 0.8152 | 0.8148 | 0.8627 | 0.7561 | 0.8381 | 0.8955 | 62/20/14/88 |
| Support Vector Machine | 0.8745 | 0.8315 | 0.8198 | 0.8922 | 0.7561 | 0.8545 | 0.9020 | 62/20/11/91 |
| K-Nearest Neighbors | 0.8744 | 0.8152 | 0.8036 | 0.8824 | 0.7317 | 0.8411 | 0.8883 | 60/22/12/90 |
| Random Forest | 0.8741 | 0.8207 | 0.8165 | 0.8725 | 0.7561 | 0.8436 | 0.9063 | 62/20/13/89 |
| Gradient Boosting | 0.8709 | 0.8043 | 0.8113 | 0.8431 | 0.7561 | 0.8269 | 0.9044 | 62/20/16/86 |
| Decision Tree | 0.7994 | 0.7935 | 0.8077 | 0.8235 | 0.7561 | 0.8155 | 0.8498 | 62/20/18/84 |

## leave_out_cleveland

Train: 615; test: 303.

| Model (ranked by training CV) | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random Forest | 0.7854 | 0.7063 | 0.6302 | 0.8705 | 0.5671 | 0.7311 | 0.8541 | 93/71/18/121 |
| Logistic Regression | 0.7836 | 0.7459 | 0.6722 | 0.8705 | 0.6402 | 0.7586 | 0.8690 | 105/59/18/121 |
| AdaBoost | 0.7681 | 0.7624 | 0.6936 | 0.8633 | 0.6768 | 0.7692 | 0.8667 | 111/53/19/120 |
| Support Vector Machine | 0.7664 | 0.7360 | 0.6648 | 0.8561 | 0.6341 | 0.7484 | 0.8210 | 104/60/20/119 |
| K-Nearest Neighbors | 0.7603 | 0.7261 | 0.6505 | 0.8705 | 0.6037 | 0.7446 | 0.8670 | 99/65/18/121 |
| Gradient Boosting | 0.7484 | 0.6898 | 0.6087 | 0.9065 | 0.5061 | 0.7283 | 0.8428 | 83/81/13/126 |
| Decision Tree | 0.7270 | 0.7591 | 0.7292 | 0.7554 | 0.7622 | 0.7420 | 0.8015 | 125/39/34/105 |

## leave_out_hungarian

Train: 625; test: 293.

| Model (ranked by training CV) | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random Forest | 0.7761 | 0.7235 | 0.5740 | 0.9151 | 0.6150 | 0.7055 | 0.8792 | 115/72/9/97 |
| AdaBoost | 0.7671 | 0.7543 | 0.6104 | 0.8868 | 0.6791 | 0.7231 | 0.8712 | 127/60/12/94 |
| Logistic Regression | 0.7541 | 0.7201 | 0.5723 | 0.8962 | 0.6203 | 0.6985 | 0.8794 | 116/71/11/95 |
| K-Nearest Neighbors | 0.7418 | 0.7474 | 0.6026 | 0.8868 | 0.6684 | 0.7176 | 0.8707 | 125/62/12/94 |
| Gradient Boosting | 0.7413 | 0.6792 | 0.5330 | 0.9151 | 0.5455 | 0.6736 | 0.8521 | 102/85/9/97 |
| Support Vector Machine | 0.7075 | 0.7509 | 0.6078 | 0.8774 | 0.6791 | 0.7181 | 0.8633 | 127/60/13/93 |
| Decision Tree | 0.7071 | 0.5461 | 0.4400 | 0.9340 | 0.3262 | 0.5982 | 0.7963 | 61/126/7/99 |

## leave_out_switzerland

Train: 795; test: 123.

| Model (ranked by training CV) | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.8332 | 0.7236 | 0.9765 | 0.7217 | 0.7500 | 0.8300 | 0.7457 | 6/2/32/83 |
| AdaBoost | 0.8283 | 0.6911 | 0.9639 | 0.6957 | 0.6250 | 0.8081 | 0.7603 | 5/3/35/80 |
| Support Vector Machine | 0.8203 | 0.7561 | 0.9775 | 0.7565 | 0.7500 | 0.8529 | 0.7815 | 6/2/28/87 |
| K-Nearest Neighbors | 0.8198 | 0.7073 | 0.9759 | 0.7043 | 0.7500 | 0.8182 | 0.7603 | 6/2/34/81 |
| Random Forest | 0.8195 | 0.6911 | 0.9753 | 0.6870 | 0.7500 | 0.8061 | 0.7989 | 6/2/36/79 |
| Gradient Boosting | 0.8104 | 0.6992 | 0.9756 | 0.6957 | 0.7500 | 0.8122 | 0.7668 | 6/2/35/80 |
| Decision Tree | 0.7794 | 0.4878 | 0.9643 | 0.4696 | 0.7500 | 0.6316 | 0.7549 | 6/2/61/54 |

## leave_out_va

Train: 719; test: 199.

| Model (ranked by training CV) | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.8365 | 0.7688 | 0.8400 | 0.8514 | 0.5294 | 0.8456 | 0.7329 | 27/24/22/126 |
| Random Forest | 0.8352 | 0.7538 | 0.8367 | 0.8311 | 0.5294 | 0.8339 | 0.7223 | 27/24/25/123 |
| K-Nearest Neighbors | 0.8328 | 0.7387 | 0.8529 | 0.7838 | 0.6078 | 0.8169 | 0.7269 | 31/20/32/116 |
| AdaBoost | 0.8310 | 0.7286 | 0.8507 | 0.7703 | 0.6078 | 0.8085 | 0.7363 | 31/20/34/114 |
| Gradient Boosting | 0.8188 | 0.7035 | 0.8346 | 0.7500 | 0.5686 | 0.7900 | 0.7104 | 29/22/37/111 |
| Support Vector Machine | 0.8136 | 0.7588 | 0.8425 | 0.8311 | 0.5490 | 0.8367 | 0.7266 | 28/23/25/123 |
| Decision Tree | 0.7620 | 0.6834 | 0.8244 | 0.7297 | 0.5490 | 0.7742 | 0.6816 | 28/23/40/108 |

## Interpretation and limits

Each family searches four prespecified parameter combinations on identical inner folds. Equal configuration counts do not guarantee equal optimization difficulty or exhaustive tuning.
Combined tuning mixes sites within stratified folds. Held-out-site tuning instead leaves out each remaining training site in turn; the outer site is absent from both fitting and tuning.
All seven tuned models are evaluated only after freezing training-CV selection. Do not choose a replacement winner by comparing the displayed outer-test scores.
Nested estimates include model-family selection. Inner winning CV scores are optimistic and are not final generalization estimates.
Outer holdouts were previously evaluated by the fixed reference experiments; they are reused research benchmarks, not a new prospective validation dataset.
SVC uses its native class decision rule; its internal probability estimation is not a separately validated calibration procedure. Other classifiers also use their native prediction rules. No threshold search is performed.
Data remain small, historical, imbalanced, and heavily missing outside Cleveland. No clinical validity or statistical superiority is established.
The combined selected artifact is fitted on the 734 training rows; it is not refitted on the test rows. Site artifacts use only their own training sites.
The existing API/dashboard still serves the original model. New artifacts require UCI input codes and an explicit input-schema migration before deployment.
See metrics.csv, predictions.csv, errors.csv, partition JSONs (all configurations, folds, warnings, ROC/PR curves), and run_manifest.json for reproducibility.
