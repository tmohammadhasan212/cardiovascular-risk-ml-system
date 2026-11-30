# Weakness 6 — calibration and threshold analysis

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

The **assessment workflow is complete**, with a mixed result. Fixed Sigmoid
improves Brier score and log loss in both historical designs. The predeclared
inner-selected calibration procedure **fails the overall acceptance gate** due
to worse excluded-center log loss. The active AdaBoost release remains unchanged
and explicitly uncalibrated. No clinical probability or action threshold is
validated by this study.

The protocol was committed as **dc31bbb**, before this experiment was run. It is
an exploratory in-repository freeze, not confirmatory preregistration. The model
configuration and previous findings were informed by these historical sources.

## Earlier work and distinct question

The [missingness study](missingness_error_reduction.md) jointly changed features,
imputation, classifier selection, recalibration and thresholds. Its custom
positive-slope sigmoid acted on probability logits; its grids did not contain
the exact deployed AdaBoost learning rate. The [targeted study](targeted_error_reduction.md)
included the incumbent and threshold choice but did not fit new calibration.
Neither isolated raw/Sigmoid/Isotonic calibration of the exact incumbent.

This review clones the deployed preprocessing/AdaBoost specification: learning
rate 0.5, 100 estimators, default depth-one weak learner, random state 42 and all
13 inputs. Every base model is refitted inside its local training population.
Its evaluation is conditional on that fixed configuration; it does not reevaluate
the original seven-family selection procedure without research-history bias.

## Nested design and isolation

Use only the pinned 734 source-training cases. The 184 historical holdout rows
are excluded from every fit, choice and score; no external files or previous
external-performance reports enter the experiment. All active release files,
original thesis and previous reports remain checksum-pinned and unchanged.

Two designs use estimator seed 42: five target-stratified outer folds (split seed
42) for the source mixture, and four deterministic excluded-source-center folds.
Each outer training population has three inner selection folds, stratified for
the mixture or grouped by source center for transfer.

Within **each inner fit population**, generate another complete calibration CV
partition. `CalibratedClassifierCV(ensemble=False, n_jobs=1)` fits calibration
on its local out-of-fold responses and refits the base pipeline on all that
local training population. All preprocessing is fitted inside those pipeline
fits. Sigmoid uses the estimator's decision function when available; Isotonic
is a nonparametric comparison. The separate raw pipeline uses the same complete
local training membership. No inner-validation or outer-evaluation labels enter
calibrator fitting.

Choose raw/Sigmoid/Isotonic by smallest mean inner-fold Brier score, with ties
preferring raw, then Sigmoid, then Isotonic. Choose the research threshold for
that method by mean inner-fold balanced accuracy on 0.10–0.90 in steps of 0.05;
ties prefer closest to 0.5, then smaller threshold. Freeze decisions, memberships,
inner predictions, scans and serialized models before predicting the outer fold.

The acceptance gate compares **the inner-selected calibration procedure** with
raw scores in each design: Brier reduction at least 0.005, log-loss increase at
most 0.01 and AUC loss at most 0.01. Both designs must pass. These are research
criteria, not clinical utility tolerances; threshold choice cannot change the
probability-quality gate. A gate pass would still require fresh compatible
validation before adoption in the served release.

## Probabilistic results

Values below are unweighted outer-fold means. Brier/log loss are lower-is-better
proper scoring rules for overall probabilistic quality; neither isolates
calibration alone. AUC assesses discrimination.

| Design | Method/procedure | Brier | Log loss | AUC |
| --- | --- | ---: | ---: | ---: |
| Source mixture | Raw incumbent | 0.1743 | 0.5343 | 0.8742 |
| Source mixture | Fixed Sigmoid | 0.1411 | 0.4454 | 0.8742 |
| Source mixture | Fixed Isotonic | 0.1439 | 0.5377 | 0.8726 |
| Source mixture | Inner-selected procedure | 0.1411 | 0.4454 | 0.8742 |
| Excluded source center | Raw incumbent | 0.2013 | 0.5923 | 0.7863 |
| Excluded source center | Fixed Sigmoid | 0.1907 | 0.5650 | 0.7863 |
| Excluded source center | Fixed Isotonic | 0.1879 | 0.7531 | 0.7817 |
| Excluded source center | Inner-selected procedure | 0.1908 | 0.7219 | 0.7864 |

Sigmoid improves score quality in the two observed designs and preserves fold
AUC here. It is promising retrospective evidence, not a guarantee of personal
probabilities or new-center calibration. Isotonic creates ties and can produce
exact 0/1 outputs. Its calibration populations are all below 1000 cases; it was
included as a predeclared exploratory comparator despite overfitting concerns.
See the [official calibration guidance](https://scikit-learn.org/stable/modules/calibration.html)
and [CalibratedClassifierCV reference](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).

All five mixture folds choose Sigmoid. The excluded-center folds choose raw,
raw, Sigmoid and Isotonic, respectively. The final Isotonic choice has outer
log loss 1.2443. Thus selected-procedure excluded-center mean log loss rises
from 0.5923 to 0.7219 (+0.1296), exceeding the allowed +0.01. Brier improves in
both designs, but the overall gate fails. We do not retrospectively remove
Isotonic, change the selection metric, or promote the visually best method.
No single full-source calibrated candidate is fitted for deployment.

![Reliability plots and bin counts](../data/reports/calibration_review_v1/reliability.png)

Reliability diagrams use ten fixed uniform bins and show counts. Empty bins are
missing rather than zero event fractions. Per-fold bins are retained alongside
the pooled OOF diagram; pooling combines distinct fitted score scales. No bin
confidence intervals or validated calibration guarantee is claimed.

## Thresholds and errors

At threshold 0.5 the tradeoff depends on design:

| Design | Stage | Mean balanced accuracy | Total FP | Total FN |
| --- | --- | ---: | ---: | ---: |
| Source mixture | Raw native | 0.7995 | 79 | 65 |
| Source mixture | Fixed Sigmoid at 0.5 | 0.8030 | 80 | 61 |
| Source mixture | Selected method at 0.5 | 0.8030 | 80 | 61 |
| Source mixture | Selected + inner threshold | 0.8024 | 69 | 75 |
| Excluded source center | Raw native | 0.7303 | 107 | 74 |
| Excluded source center | Fixed Sigmoid at 0.5 | 0.7040 | 144 | 63 |
| Excluded source center | Selected method at 0.5 | 0.7268 | 107 | 68 |
| Excluded source center | Selected + inner threshold | 0.7224 | 77 | 97 |

Each design's counts cover the same 734 cases once; never add them as independent
people across designs. Means give folds/centers equal weight, whereas total
counts weight cases. In excluded-center evaluation, Sigmoid at 0.5 reduces FN
from 74 to 63 but raises FP from 107 to 144. Inner-tuned thresholds reduce FP
to 77 for the selected procedure while raising FN to 97; balanced accuracy falls
from raw 0.7303 to 0.7224. There is no universal error reduction.

The fixed-grid outer scan includes 0.35, 0.5 and 0.65. Those curves describe
sensitivity/specificity tradeoffs and are not used to choose an outer-optimal
threshold. The application's legacy 0.35/0.65 display bands remain conventions,
not validated clinical thresholds. Equal-class balanced accuracy is not a
specified clinical cost function or treatment rule.

![Descriptive threshold tradeoffs](../data/reports/calibration_review_v1/thresholds.png)

## Verification, artifacts and limits

The validator checks nine outer evaluations, 27 inner selection folds and 96
internal/final calibration folds. It reloads 27 saved models, reproduces 4,404
method-specific predictions and 8,808 stage predictions, recomputes scans,
reliability bins, summaries and the acceptance gate. Prespecified first-fold
full refits reproduce choices/scores in both designs. All 163 protected
historical files retain their hashes.

Tests check every fitted population excludes outer rows, calibration fold
isolation, fitting before scoring only after freeze, training-only imputation,
serialized predictions, deterministic ties, empty-bin handling, invalid scores,
external-read guards and invariance to changed outer labels. See
[validation evidence](../data/reports/calibration_review_v1/validation.json) and
[full test output](../data/reports/calibration_review_v1/tests.txt).

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.calibration_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.validate_calibration_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_calibration_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m pytest tests/
```

Artifacts are separate under `models/calibration_review_v1/` and
`data/reports/calibration_review_v1/`. `summary.csv`/`fold_sd.csv` distinguish
means and descriptive variation; `outer_metrics.csv`, `predictions.csv`,
`method_predictions.csv`, `threshold_analysis.csv` and `reliability_bins.csv`
retain metrics, case-level pairing, errors, grids and bin counts. Frozen
selection files retain nested memberships and training-only decisions.

Only four historical source centers and one split/estimator seed are used here;
prior repeat-sensitivity work remains separate. Fold SD is not a confidence
interval; 4,404/8,808 predictions are not additional patients. Selection and
calibration are conditional on prior research history. Source-mixture and
excluded-center designs have different case mix and training sizes; their gap
cannot isolate a causal center effect. No subgroup calibration, new-center
probability reliability, prospective benefit or clinical threshold is established.

The reproducible calibration/threshold investigation is delivered. The deployment
calibration gap remains open because the selected procedure failed its gate and
fresh compatible validation is unavailable. Do not mark served scores calibrated
or replace the live release based on these exploratory tables. Further narrowing
to fixed Sigmoid would need a new declared study and fresh confirmation rather
than reuse of the failed gate as a success claim.
