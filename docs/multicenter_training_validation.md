# Multi-center training validation

The test counts and results below describe that historical training run.
The current [evaluation review](evaluation_review.md) adds 27 outer assessments,
three-seed sensitivity, a dummy baseline and a refreshed full test log; it does
not recalculate the historical holdout metrics shown here.

The run completed successfully and all **49 automated tests passed**, including
eight new tests for tuning budget, site isolation, nested membership,
training-only imputation, native prediction error labels, serialization, and
single-class metric handling. The full log is `data/reports/model_selection_tests.txt`.

The combined experiment selected **AdaBoost** by training-validation ROC-AUC
(0.8773). On the 184-record combined holdout: Accuracy 0.8315, Precision 0.8318,
Recall 0.8725, Specificity 0.7805, F1 0.8517, ROC-AUC 0.9099.
Confusion counts: TN=64, FP=18, FN=13, TP=89.
These results do not establish AdaBoost as a universally best model.

Combined training-only nested selection ROC-AUC was **0.8711 ± 0.0547** (five
outer folds, fold SD). The outer folds selected Logistic Regression three times,
SVM once, and KNN once, showing selection variability. The final AdaBoost/LR
inner-CV difference was small; no significance claim is made.

Training-site validation selected Random Forest for held-out Cleveland and
Hungarian sites, with outer AUCs 0.8541 and 0.8792. It selected Logistic Regression
for Switzerland and VA, with outer AUCs 0.7457 and 0.7329. See the
[generated comparison](../data/reports/model_selection/comparison.md) for all
seven families' metrics in each partition.

Integrity checks reloaded all **35 saved tuned pipelines** and reproduced every
saved test probability exactly. Each selected artifact matched its seven-model
bundle. All CSV/JSON confusion and error counts matched. The 734 nested outer
validation memberships covered the combined training partition exactly once and
excluded all 184 test records. Recorded source hashes matched. The original
Cleveland CSV, model binary, and metadata retained their hashes. Machine-readable
evidence is in `data/reports/model_selection/validation.json`.

Warnings were recorded for SVC probability deprecation and undefined precision
when some inner fits predicted no positives (precision scored as zero). Joblib
printed a nonfatal physical-core detection diagnostic in this restricted local
environment. Three SHAP plotting deprecation warnings appeared in the test suite.
There were no failed fits or failed tests.

See [the training protocol](multicenter_training.md) for limitations. Calibration,
statistical comparisons, missingness sensitivity and demographic assessment were
subsequently investigated in separate [studies](research_report.md); they are
not results of this historical training run. This historical training run did not update the deployed model; the
subsequent [application migration](application_migration.md) now serves its
separately packaged combined winner.

## Generated figures

Regenerate from saved reports without refitting: `python -m src.models.plot_selection`.

![ROC comparison](../data/reports/model_selection/roc_comparison.png)

![Combined selected-model confusion matrix](../data/reports/model_selection/confusion_matrix.png)
