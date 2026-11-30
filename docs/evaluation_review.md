# Weakness 2 — evaluation audit and stability

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

**The technical evaluation workflow is now addressed. Fresh representative
validation of the active 13-feature model remains pending compatible data.**
This step improves how performance is measured and documented; it does not
reopen broad accuracy tuning, expand the model search, or change deployment.

The later [weakness-3 comparison review](model_comparison_review.md) reconstructs
all seven inner-tuned families on these same memberships. This parent review
continues to report the selected procedure and dummy; its original 54-model
reproduction counts and results are preserved.

## Audit findings

The historical audit and evaluation protocol were frozen in commit **5e39d88**
before fitting the new evaluation runs. This is an in-repository research plan,
not formal preregistration. The audit checks five original upgraded partitions,
their training-only decisions, inner memberships and the combined experiment's
five nested outer folds.

No record or exact-feature overlap was found across their recorded fit/evaluation
boundaries. All seven families had four configurations and the recorded winner
agreed with the frozen training decision. This checks recorded memberships,
not patient identity: original patient identifiers are unavailable.

The audit also identified evaluation-history limits that must remain visible:

- The combined 184-row holdout had already been examined in earlier research.
- Historical full-cohort held-out-site experiments used different training
  populations. They included 129/120/157/146 of those combined-holdout rows in
  training when Cleveland/Hungarian/Switzerland/VA, respectively, was excluded.
  This is not leakage into each experiment's own excluded site; it means the
  combined holdout was not globally pristine across the entire research history.
- The original upgraded combined nested estimate used one split seed. Whole-site
  folds are deterministic, so changing estimator seeds does not produce random
  new site splits.
- At audit time README and the older methodology still claimed a single-use,
  untouched test. Those current-document claims are corrected here. The old
  methodology narrative is retained in a clearly labelled historical archive.
- The separate source-distinct 303-record external experiment uses only three
  compatible predictors. It is not external validation of the active 13-input
  contract. Its files and previous performance reports are not read by this step.

See [the population registry](../data/reports/evaluation_review_v1/population_registry.json)
and `historical_partitions.csv`. Population counts overlap and must not be summed
as independent patients.

## New source-only evaluation design

Use exactly the original **734 source-training rows**, the original seven model
families, all 13 approved predictors and four configurations per family. No new
feature engineering, calibration, threshold optimization, synthetic patients or
best-seed selection is introduced. The previous stop on unbounded same-data
tuning remains in effect. Only the existing search procedure is reassessed.

Within every fit, numerical median imputation/scaling and categorical mode
imputation/one-hot encoding are fitted inside the pipeline on training only.
Whole-search evaluation follows the [nested-CV design described by scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html):
the inner loop chooses parameters and family, the excluded outer fold assesses
that chosen pipeline. An inner winning score is not the final performance result.

| Experiment | Varied factor | Fixed factor | Nested structure | Outer evaluations |
| --- | --- | --- | --- | ---: |
| Stratified split sensitivity | Split seeds 17/42/73 | Estimator seed 42 | 5 outer, 3 inner target-stratified folds | 15 |
| Held-out-center sensitivity | Supported estimator seeds 17/42/73 | Same center memberships | 4 outer centers, 3 remaining inner centers | 12 |

For stratified inner folds, the fixed seed rule is `10000 + 10*split_seed +
outer_fold_number`. In the site scheme a whole center is absent from every
inner fitting/tuning step. In each repeat, every source row is outer validation
exactly once. Both schemes use the same validated inner folds for all seven
families within a search. No 184-row holdout record enters current fitting,
selection or scoring. External records/performance reports are excluded too.

The new evaluation entry point rejects invalid positions, negative/out-of-range
positions, duplicate IDs or fold positions, missing or repeated validation
coverage, non-integer positions, single-class partitions, record/exact-feature
overlap and grouped-site overlap. It validates the whole nested membership
before tuning rather than assuming caller-provided folds are safe.

Before outer scoring, save a training-only selection JSON and a bundle containing
the selected pipeline and a separately fitted `DummyClassifier(strategy=prior)`.
Hash the saved files and verify they remain unchanged through evaluation. Dummy
is an uninformative baseline, not an eighth selected family. Class metrics use
native classifier predictions; SVC's decision may differ from probability >=0.5.

The original `selection.py` and old experiment outputs are preserved for
reproducibility. The new checked evaluation workflow wraps the original tuner;
the historical training command is not silently replaced or rerun for deployment.

## Results

| Selected search procedure | Mean outer AUC | Range of three repeat mean AUCs | Mean outer balanced accuracy |
| --- | ---: | --- | ---: |
| Stratified source mixture | 0.8722 | 0.8690–0.8767 | 0.8004 |
| Held-out source center | 0.7888 | 0.7852–0.7920 | 0.7233 |
| Dummy in either design | 0.5000 | 0.5000–0.5000 | 0.5000 |

The roughly 0.0834 AUC difference between designs is descriptive. Source mixture
and excluded-center experiments differ in training size, site composition and
target distribution; this is not a paired superiority test or proof that site
shift alone causes the gap. It makes explicit why one favorable mixed-source
split does not summarize transfer to an excluded center.

Across the 15 stratified outer folds, the selected families were logistic
regression (8), SVM (6), random forest (1). Across the 12 site outer folds,
random forest was selected 9 times and logistic regression 3 times. This is
variability of the search procedure; it does not identify a new deployment winner.

Of 734 source rows, **76** received different selected class decisions across
the three stratified repeats; **54** differed across site estimator-seed repeats.
They are the same patients being reassessed, not extra independent observations.
Per-record score ranges also depend on calibration/scale differences of the
separately selected models and are not confidence intervals.

## Reporting and interpretation rules

Outer means and population SD are reported within each repeat. Repeat mean,
SD and range across three seeds describe sensitivity. Folds and repeats share
records and training data; they must not be treated as independent observations
for a confidence interval, p-value or standard error from `SD/sqrt(folds)`.
The [cross-validation guidance](https://scikit-learn.org/stable/modules/cross_validation.html)
also distinguishes stratified and group-based validation assumptions.

Pooled OOF confusion counts summarize all 734 rows per repeat, while site outer
means weight centers equally. Pooled OOF AUC/log loss/Brier combine scores from
different fitted models and are secondary; pooled AUC need not equal the mean of
fold AUCs. Dummy's per-fold probability is constant, so per-fold AUC is 0.5;
its pooled OOF score can vary between folds and need not have pooled AUC 0.5.

No best seed, best outer fold or post-hoc family is promoted. These estimates
are conditional on previously inspected historical data, fixed harmonization,
the chosen grid and earlier research hypotheses. Repeated nested splitting
cannot reverse that adaptive history or create fresh independent validation.
Only four centers and three seeds per sensitivity experiment are available.
Calibration transfer, statistical superiority, fairness and clinical utility
remain separate questions.

## Completion status

| Requirement | Status |
| --- | --- |
| Historical isolation and exposure audit | Delivered |
| Full-search nested assessment | Delivered |
| Repeated split sensitivity | Delivered |
| Separate estimator-seed/site sensitivity | Delivered |
| Fitted dummy baseline | Delivered |
| Strict membership checks and frozen selections | Delivered |
| Saved models, all predictions/errors and reproduction checks | Delivered |
| Corrected current methodology and README | Delivered |
| Fresh representative active-contract validation | Pending compatible data |

Thus the **procedural component of weakness 2 is addressed**, with an explicit
remaining data-dependent validation limitation. The active model, historic source
data and old experiment reports are unchanged. The current review does not
calculate a new 184-row holdout score or any external score.

## Reproduce and inspect

```bash
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.evaluation_integrity
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.evaluation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.validate_evaluation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_evaluation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m pytest tests/
```

- [Generated report](../data/reports/evaluation_review_v1/report.md) and
  `results.json`: all outer decisions/evaluations, repeat summaries and provenance.
- `historical_audit.json`, `historical_partitions.csv`, `population_registry.json`:
  exposure history, membership checks and non-additive population roles.
- `outer_metrics.csv`, `repeat_metrics.csv`, `stability_summary.csv`,
  `selection_frequency.csv`, `prediction_stability.csv`: detailed sensitivity.
- `predictions.csv`, `errors.csv`: **8,808** predictions, with source IDs,
  scheme, seed, outer fold, stage, target, native decision and probability.
- `models/evaluation_review_v1/<scheme>/seed_<seed>/fold_<fold>/`: frozen
  selection JSONs with all inner configurations/memberships and 27 bundles.
- `validation.json`: all **54 saved pipelines** reproduce their reported
  evaluations; 81 inner memberships are checked; all stored configuration AUC
  means/winner rules and outer-training numeric imputation statistics agree.
  Two full-search seed-42/first-fold refits (one per scheme) reproduce the saved
  decisions and evaluations. This is representative refitting, not a claim that
  all 27 searches were refitted twice.
- `tests.txt`: **136 passing tests**, including 15 new parameter/test cases for
  malformed folds, coverage, group/record/feature isolation, estimator/split-seed
  behavior, external-read guards, frozen artifacts, dummy behavior, serialization
  and invariance of selection to altered outer labels. Six warnings are the
  existing three SHAP deprecations and three intentional synthetic scaler warnings.

The original methodology archive is accompanied by `documentation_history.json`;
its old tables are historical statements, not updated scientific results.

![Evaluation sensitivity and selection frequency](../data/reports/evaluation_review_v1/stability.png)
