# Multi-center training and model selection

This page records the original upgraded training protocol. The subsequent
[weakness-2 evaluation review](evaluation_review.md) adds repeated split/estimator
sensitivity and strict membership auditing without rewriting this historical run.
Use the [current methodology](methodology.md) for the consolidated evaluation
policy and the limitations of previously exposed source benchmarks.
The [weakness-3 paired comparison](model_comparison_review.md) adds explicit
all-family reconstruction and budget/coverage diagnostics. Equal numbers of
listed configurations do not imply equal optimization adequacy.

This extends the Phase 1 fixed-model reference experiments to all seven original
model families on the 918-record eligible cohort. The deployed Cleveland model
and its reports remain a separately identified historical baseline.

See [validation findings](multicenter_training_validation.md) for actual results
and artifact integrity checks.

## Run

From the project root, after installing `requirements-phase1.lock.txt` and fetching
the pinned data with `python -m src.data.download`:

```bash
python -m src.models.train --dataset multicenter
python -m src.models.plot_selection
python -m pytest tests/
```

`python -m src.models.selection` is equivalent. The original
`python -m src.models.train --dataset cleveland` (also the default with no flag)
retains the original seven-model procedure for baseline reproduction; its old
selection method must not be confused with the upgraded multi-center protocol.

## Predeclared protocol

Use the same 13 UCI-coded features, the fixed Phase 1 harmonization/duplicate
rules, and seed 42. Site, source row, original disease stage, and record ID are
excluded from the predictors. No engineered features, data-driven feature
selection, or missingness-based feature deletion are introduced in this comparison.

Every fit contains a newly fitted ColumnTransformer inside a Pipeline: numerical
median imputation and standardization, categorical mode imputation and one-hot
encoding. Entirely empty training columns are retained with the imputer's zero
fallback; unknown validation categories are ignored. No statistics are learned
from outer validation/test records.

All seven families search exactly four configurations on identical inner folds:

| Family | Varied parameter | Values |
| --- | --- | --- |
| Logistic Regression | C | 0.01, 0.1, 1, 10 |
| K-Nearest Neighbors | n_neighbors | 3, 5, 11, 21 |
| Decision Tree | max_depth | 2, 4, 6, None |
| Random Forest | max_depth | 3, 6, 10, None |
| SVM (RBF) | C | 0.01, 0.1, 1, 10 |
| AdaBoost | learning_rate | 0.01, 0.1, 0.5, 1 |
| Gradient Boosting | learning_rate | 0.01, 0.05, 0.1, 0.2 |

Other settings use `get_candidate_models(42)`; logistic regression has
`max_iter=2000`. The manifest pins the source hashes and package versions.
Equal configuration counts are a controlled search budget, not a guarantee of
equally optimal hyperparameters for each algorithm. Failed fits raise errors;
warnings are recorded in the partition reports.

Choose each family's parameters by mean inner ROC-AUC, then select the family by
the same metric (alphabetical family-name tie break). The inner winning score is
a selection statistic and may be optimistic. Precision, recall, F1, and accuracy
are also recorded on the selected configuration's inner folds.

### Combined experiment

Split the deduplicated cohort into 734 training and 184 test records. Within the
734 records, use nested validation: five stratified outer folds, each with three
stratified inner folds tuning all seven families. Each outer fold assesses the
entire family/parameter selection procedure, fitting preprocessing afresh.
Report the outer metrics' mean and population standard deviation; this is not a
confidence interval. The 184 combined test records never enter these nested fits.

Then repeat three-fold tuning on all 734 training records, freeze the selected
family and parameters, and fit its final pipeline on those training records.
Only then evaluate the test set. Keep the fitted pipeline at this training size
so its saved artifact corresponds to the reported held-out predictions.

### Leave-one-site-out experiments

Hold out each of Cleveland, Hungarian, Switzerland, and VA in turn. For tuning,
use three inner folds, each holding out one of the three remaining training
sites. Both outer-site separation and inner-site separation are enforced by
explicit membership lists. The outer site contributes no fitting, parameter
selection, threshold selection, or calibration data.

Persist the training-only selection and the selected fitted artifact before
outer-test evaluation. For transparency, evaluate all seven tuned models after
freezing this decision, and display them in training-CV order. Do not select a
new winner from the outer-test table. Use native classifier decisions for class
metrics; SVC's class prediction can differ from thresholding its probability at
0.5. SVC's internal training-only probability estimation does not amount to an
independent assessment of calibration.

## Outputs and evidence

- [Generated comparison report](../data/reports/model_selection/comparison.md):
  selected models, full seven-family test tables and nested results.
- `data/reports/model_selection/metrics.csv`: 35 rows (7 families × 5 partitions),
  training-CV means/SDs, training scores, test metrics, and confusion counts.
- `predictions.csv` and `errors.csv` in the same directory: all test predictions
  and every false positive/negative, with source record ID, site, and probability.
- Partition JSONs: exact training/test and inner/outer membership, all tested
  configurations' fold AUCs, warnings, native class predictions, ROC/PR curves,
  and nested selection records for the combined experiment.
- `run_manifest.json`: exact dependency versions, source/data hashes, seed, and
  protocol settings.
- `models/multicenter/<partition>/best_model.joblib`: selected fitted pipeline.
  `all_models.joblib` contains all seven tuned pipelines for that partition;
  `selection.json` records the decision made before inspecting outer-test results.
- `models/multicenter/model_metadata.json`: combined selected-model metadata.
- `data/reports/model_selection_tests.txt`: automated test results.
- `data/reports/multicenter_training.log`: actual training log.

## Interpretation boundaries

The earlier fixed reference runs already exposed these test populations; they
are reused research benchmarks, not new prospective or pristine validation data.
Do not compare the new scores to the original Cleveland model as evidence of
improvement: the populations, training sizes, tuning protocols, and missingness
differ. Particularly few negative Swiss records make its specificity and AUC
unstable. Later statistical, calibration, missingness and demographic
investigations are linked in the [current report](research_report.md). They do
not establish universal superiority, validated personal probabilities, certified
fairness or clinical utility.

This training command does not promote artifacts or refit on the whole cohort.
The subsequent [application migration](application_migration.md) packages the
combined selected model with UCI input codes and training-only explanation data.
The API now serves that separate release; the original model remains preserved.
