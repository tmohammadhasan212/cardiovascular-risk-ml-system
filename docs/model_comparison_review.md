# Weakness 3 — controlled comparison of all seven algorithms

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

**The procedural comparison gap is addressed for the declared fixed-grid
benchmark. Equal optimization adequacy, equal CPU effort or globally best
algorithm performance is not established.** The active model is preserved.

The later [weakness-4 statistical review](statistical_review.md) adds conditional
intervals and assumption-dependent paired tests to these saved results. The
point estimates and descriptive limits of this parent comparison are preserved;
new statistics do not create fresh independent validation.

The original problem was comparing untuned model defaults and then tuning only
the winning family. The multicenter pipeline already replaced this with tuning
all seven families on shared folds. This review audits those controls and adds
the missing paired, repeated outer-evaluation results for every family, rather
than only the selected family and dummy recorded in the weakness-2 review.

The comparison plan was frozen in **5284bdc** before reconstructing/scoring all
families. It is an in-repository research protocol, not formal preregistration.
It pins the parent review's results and every training-only selection file.

## Design and information boundaries

Use the parent's exact 27 outer partitions, estimator seeds and 734 source
training records: 15 stratified-split outer folds and 12 fixed-center outer
folds. These are the same historical source observations previously examined;
the new all-family table is not fresh independent validation.

For each family in each outer partition, read the parameters already selected
by that family's inner-CV search. Refit that specification only on the frozen
outer training rows. The reconstruction function accepts no outer frame or
outer scores. No new grid search, feature engineering, calibration, threshold
optimization, best-seed selection or global deployment winner is introduced.
The prior stop on unbounded same-data tuning remains in effect.

The audit rejects missing families, repeated/unequal grid configurations,
incorrect recorded CV means, parameter choices inconsistent with training CV,
changed training memberships and changed classifier defaults. The stored
classifier settings include all fixed parameters and actual estimator seeds.
Every family uses the same three recorded inner memberships and the same
outer training/evaluation population within a partition.

All models have the same 13 approved inputs and independently fitted identical
preprocessing: median/mode imputation, numeric scaling and categorical one-hot
encoding. The review checks equality of the transformed training matrices,
feature names and dimensions across all seven models and the prior dummy in
each outer partition. No site/row/target input or sample reweighting is added.

Before any outer scoring, persist all seven parameter choices, actual classifier
settings, fold/preprocessing fingerprints and all eight fitted pipelines. Verify
the saved hashes remain unchanged after scoring. The reconstructed train-selected
family and dummy must reproduce the parent's probabilities, native predictions,
errors and metrics; these controls prevent accidental protocol drift.

## What the budget does and does not equalize

| Item, per family per outer partition | Recorded budget |
| --- | ---: |
| Unique hyperparameter configurations | 4 |
| Shared inner validation folds | 3 |
| Visible external CV fits | 12 |
| Recorded search refit on outer training | 1 |
| New reconstruction refit for this audit | 1 |

Across 27 partitions, every family has 324 recorded visible CV fits, 27 recorded
search refits and 27 reconstruction refits. The dummy is fitted separately and
does not compete as an eighth family in the training-CV selection.

The grid remains explicitly narrow:

| Family | Varied parameter | Fixed listed values |
| --- | --- | --- |
| AdaBoost | learning_rate | 0.01, 0.1, 0.5, 1 |
| Decision tree | max_depth | 2, 4, 6, unlimited |
| Gradient boosting | learning_rate | 0.01, 0.05, 0.1, 0.2 |
| KNN | n_neighbors | 3, 5, 11, 21 |
| Logistic regression | C | 0.01, 0.1, 1, 10 |
| Random forest | max_depth | 3, 6, 10, unlimited |
| SVM | C | 0.01, 0.1, 1, 10 |

This is equal **visible configuration/fold opportunity**, not proof that each
family is equally optimized. SVM gamma/kernel, KNN distance/voting choices,
logistic class weights and many tree/boosting settings remain fixed. The full
defaults are in the protocol and per-partition manifests.

[GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
searches only its supplied grid. Algorithm internals also have different costs;
for example, [SVC probability fitting](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
uses extra internal CV. Thus equal listed configurations are not equal solver
work or wall-clock budget. All reconstructions use a one-thread environment,
but that does not equalize algorithms' operations. `refit_costs.csv` records
reconstruction times, not unavailable historical search timings or a
controlled runtime benchmark. It also logs one warm second pass of
`predict_proba` plus `predict`, including preprocessing; these measurements do
not establish deployment latency. No runtime winner is selected.

## Paired results

Values below are means of outer-fold metrics within repeat, then means of the
three repeats. Source-center folds receive equal center weight. Rows are
alphabetical; there is no post-hoc selected replacement from the outer table.

| Family | Stratified AUC | Stratified balanced accuracy | Excluded-center AUC | Excluded-center balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| AdaBoost | 0.8715 | 0.7961 | 0.7727 | 0.7288 |
| Decision tree | 0.7935 | 0.7382 | 0.7345 | 0.6798 |
| Gradient boosting | 0.8693 | 0.7938 | 0.7860 | 0.6987 |
| KNN | 0.8704 | 0.7989 | 0.7832 | 0.7353 |
| Logistic regression | 0.8771 | 0.8010 | 0.7875 | 0.7240 |
| Random forest | 0.8693 | 0.7903 | 0.8011 | 0.7143 |
| SVM | 0.8727 | 0.7996 | 0.7669 | 0.7135 |
| Dummy prior | 0.5000 | 0.5000 | 0.5000 | 0.5000 |

Different metrics/designs favor different rows. This is a descriptive comparison
of these fixed search procedures, not evidence of universal superiority.
The mixed-source and excluded-center designs differ in training size, composition
and prevalence; their gap cannot be attributed to site shift alone.

Dummy's excluded-center accuracy can be below 0.5 because the training-majority
class need not be the excluded center's majority. Its constant score gives
per-fold AUC and balanced accuracy 0.5 when both classes are present. Raw score
losses and SVC's native decision conventions remain separately reported;
neither standardized calibration nor a clinical error cost is established.

`paired_deltas.csv` records each family's difference from the inner-selected
family on exactly the same outer records. Positive values are not always better:
lower log loss/Brier are preferred. The deltas are descriptive; dependent folds
are not treated as independent observations for p-values or confidence intervals.
No formal significance claim is made.

## Search-space diagnostics

| Family | First/last listed value chosen, out of 27 partitions |
| --- | ---: |
| AdaBoost | 6 |
| Decision tree | 17 |
| Gradient boosting | 12 |
| KNN | 21 |
| Logistic regression | 3 |
| Random forest | 20 |
| SVM | 0 |

These counts use inherited **inner-CV** selections. They identify a narrow grid
as a limitation and a possible future research question, not proof that a wider
grid will improve performance. The last depth entry is `None` (unlimited), not a
numeric maximum. Near-best ties are logged separately; first-grid tie behavior
can itself produce an endpoint choice. This review does not expand any grid
after observing these diagnostics or the new all-family outer results.

## Status and limits

The specific procedural unfairness is removed from the current benchmark:
all seven families are tuned, controls are shared and verified, every family has
paired outer results, and full settings/budget limits are disclosed. The original
Cleveland-only training path remains a labelled historical reproduction and is
not used as the current controlled comparison.

The narrower conclusion is **controlled fixed-grid comparison completed**.
Equal optimal tuning opportunity, globally optimal hyperparameters, clinical
utility and independent superiority remain unproven. Fresh representative
13-input validation is still pending compatible data. The reused 184-row holdout
and external cohort are not scored. Neither active release nor old source/
evaluation artifacts is changed.

## Reproduce and verify

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.comparison_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.validate_comparison_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_comparison_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m pytest tests/
```

- [Generated report](../data/reports/model_comparison_review_v1/report.md) and
  `results.json`: all 27 paired outer partitions, per-family metrics and provenance.
- `outer_metrics.csv`, `repeat_metrics.csv`, `family_summary.csv`,
  `paired_deltas.csv`: 216 outer rows, repeat means/ranges and 189 descriptive pairs.
- `search_audit.csv`, `grid_endpoints.csv`, `refit_costs.csv`: unique budgets,
  common-fold fingerprints, grid positions/ties and diagnostic refit timing.
- `predictions.csv`, `errors.csv`: **35,232** native prediction records across
  seven families plus dummy, with source ID, design, seed and outer fold. Repeated
  appearances of the same 734 rows do not count as new patients.
- `models/model_comparison_review_v1/<scheme>/seed_<seed>/fold_<fold>/`:
  `comparison.json` and `all_families.joblib`, frozen before outer evaluation,
  plus a post-scoring `prediction_costs.json` timing sidecar.
- `validation.json`: **216 saved pipelines** reproduce every reported evaluation;
  all **54 selected-family/dummy parent controls** agree; transformed training
  matrices/feature exposure, frozen grids, shared memberships, parameter choices,
  CSV/JSON metrics, deltas and source exclusion are verified.
- `tests.txt`: **148 passing tests**, including 12 new checks/parameter cases for
  unfair budgets, duplicate configurations, tampered selection/means, changed
  preprocessing, source isolation, external-read guards, no new grid search,
  artifact freezing and serialization. Six warnings are the previous three
  SHAP deprecations and three intentional synthetic scaler warnings.

![Paired family comparison and grid diagnostics](../data/reports/model_comparison_review_v1/comparison.png)
