# Targeted error analysis and source-only model selection

> Evidence checkpoint: test counts on this page refer to this study’s saved run.
> See the [current documentation audit](documentation_audit.md) for current status.

This experiment implements the next step after the unsuccessful broad
missingness study: inspect incumbent errors, form a limited source-only
hypothesis, include the exact incumbent configuration, and evaluate a targeted
model/threshold selection procedure. It did **not** meet its predefined success
criterion. The active AdaBoost release remains unchanged.

## Audit before fitting new candidates

The source-only audit and fixed protocol were committed as **65643f3** before
fitting the new candidates. It is an in-repository frozen research protocol,
not formal preregistration. The audit predicts the 734 source training rows by
leaving each training center out, refitting the frozen incumbent specification
on the remaining centers. Its parameters were originally selected using these
734 rows, so these are conditional diagnostics, not an independent assessment
of the original model-selection procedure.

| Source diagnostic group | Positive cases | False negatives | FN / positive cases |
| --- | ---: | ---: | ---: |
| No missing predictors | 114 | 15 | 13.16% |
| 1–3 missing predictors | 212 | 26 | 12.26% |
| At least 4 missing predictors | 80 | 33 | 41.25% |
| exang=0 | 151 | 52 | 34.44% |
| exang=1 | 225 | 5 | 2.22% |
| exang missing | 30 | 17 | 56.67% |

The missingness and exang patterns motivated testing missingness indicators,
moderate positive-class weights and a mixture of linear and boosted scores.
These overlapping groups are confounded by source-site composition and class
prevalence; the rates do not identify causes. No demographic exclusion, row
deletion, feature removal or subgroup-specific threshold is introduced.

The detailed audit includes site, sex, age bands, chest-pain code, exang,
ca/thal availability, overall missing count and every predictor's missingness.
Every slice has separate positive/negative denominators. A rate with no relevant
class denominator is missing, not zero. Small subgroups are descriptive only.

## Frozen targeted search

Use the same SHA-256-pinned source cohort and **734/184** membership. External
records and prior external-performance reports are not read. Keep all 13 raw
predictors and the same input contract.

Two preprocessing choices use train-only numeric median imputation followed by
scaling, categorical mode imputation and unknown-safe one-hot encoding. One
choice adds training-learned missingness indicators; the other is the incumbent
preprocessing. Entirely empty training features retain the existing zero fallback.

For each preprocessing choice, search:

- 12 AdaBoost configurations: learning rate 0.25/0.5/1, 50/100 estimators,
  depth 1/2 base trees. This explicitly includes the incumbent's learning
  rate 0.5, 100 estimators and depth 1.
- 6 logistic configurations: C=0.1/1 and class weights none/balanced/positive 1.5.
- 6 soft-vote configurations: incumbent AdaBoost plus C=0.1 logistic regression,
  AdaBoost score weight 0.25/0.5/0.75, logistic class weights none/balanced.

This gives **48 configurations**, each evaluated at **21 thresholds** from
0.40 to 0.60 by 0.01: **1,008 model/threshold pairs** per selection. Soft voting
averages potentially differently scaled scores; it is not clinical probability
calibration. No new sigmoid fitting is performed in this experiment.

Model and threshold are chosen jointly from inner held-out-source-site scores.
Relative to the refitted incumbent's equal-site mean OOF scores, a feasible pair
must preserve recall, lose at most 0.02 specificity, and lose at most 0.01
accuracy. These tolerances are research choices, not clinical acceptance limits.
Among feasible pairs, maximize macro balanced accuracy, then recall, then AUC.
Ties within 1e-12 prefer thresholds closest to 0.5, then the incumbent key, then
lexical candidate key, then lower threshold. The native incumbent at 0.5 is
always available as a feasible fallback, including its native exact-tie behavior.

Repeat the entire joint selection within each of four outer training-center
folds. Refit the chosen pipeline and the frozen reference specification on that
outer training set, save the decision/bundle, then evaluate the excluded center.
Finally repeat selection on all 734 source training rows, freeze the bundle,
and only then score and describe the reused 184-row holdout. The audit of the
holdout's 13 reference false negatives is performed after this final freeze.

## Results

| Nested source centers, equal-site means | Reference | Targeted procedure |
| --- | ---: | ---: |
| Balanced accuracy | 0.7303 | 0.7110 |
| Accuracy | 0.7490 | 0.7260 |
| Recall | 0.8162 | 0.8381 |
| Specificity | 0.6445 | 0.5839 |
| ROC-AUC | 0.7863 | 0.7897 |
| FP summed over 734 outer rows | 107 | 140 |
| FN summed over 734 outer rows | 74 | 64 |

The primary criterion required higher macro balanced accuracy, no recall loss,
specificity loss at most 0.02, and accuracy loss at most 0.01. It failed:
balanced accuracy fell **1.93 percentage points**, specificity fell **6.06
points**, and accuracy fell **2.30 points**. Recall rose **2.20 points**;
10 fewer false negatives came with 33 additional false positives. Feasibility
on inner OOF predictions did not guarantee the same safeguards on excluded sites.

The final source-only choice was a soft vote of **75% incumbent AdaBoost score
and 25% unweighted C=0.1 logistic score**, incumbent median/mode preprocessing,
and threshold **0.50**. Different outer folds selected different models and
thresholds. This final choice was not based on holdout scores.

| Reused holdout, 184 records | Active reference | Final research candidate |
| --- | ---: | ---: |
| Accuracy | 0.8315 | 0.8207 |
| Balanced accuracy | 0.8265 | 0.8167 |
| Recall | 0.8725 | 0.8529 |
| Specificity | 0.7805 | 0.7805 |
| ROC-AUC | 0.9099 | 0.9060 |
| FP | 18 | 18 |
| FN | 13 | 15 |

The refitted final reference exactly reproduces active-model predictions and
scores within numerical tolerance. The candidate corrects **none** of the
reference's 13 holdout false negatives and introduces two additional false
negatives. It corrects one reference false positive while introducing one new
false positive. The active model is retained.

### Descriptive review of the 13 active-model false negatives

The cases come from Hungarian (5), Switzerland (4), Cleveland (2), and VA (2).
Twelve have exang=0 and one has missing exang. The corresponding false-negative
rates are **12/41** positive cases with exang=0 and **1/5** with missing exang;
the holdout has **0/56** false negatives with exang=1. These are small historical
subgroups, not causal or generalizable clinical conclusions.

Six of the 13 FN cases have at least four missing predictors: **6/24** positive
cases in that missingness group, compared with **2/25** among complete cases
and **5/53** with 1–3 missing values. Scores of the 13 FN cases range from about
0.365 to 0.490. Changing a threshold to repair those particular cases would tune
to a reused holdout and was not done.

These holdout slices are reporting outputs only and did not shape the frozen
search. The 184-row benchmark was examined in prior experiments, and the same
historical training data informed the incumbent and later hypotheses. Nested
results are exploratory and conditional on that history. Four centers do not
establish prospective superiority, subgroup reliability or clinical validity.

## Artifacts and verification

- [Generated report](../data/reports/targeted_error_reduction_v1/report.md) and
  `results.json`: decisions, nested evaluations, holdout scores and transitions.
- `source_audit*.csv/json`: training-only predictions, errors, subgroup rates
  and fold memberships used for hypothesis generation.
- `holdout_reference_false_negatives.csv`: all 13 FN cases with source IDs,
  all raw predictors, missingness and scores. `holdout_reference_errors.csv`
  includes all 31 reference errors; `holdout_reference_slices.csv` has denominators.
- `metrics.csv`, `predictions.csv`, `errors.csv`: both procedures and populations.
- `models/targeted_error_reduction_v1/outer_1..4/` and `final/`: portable
  bundles, full scan decisions and source OOF probability matrices.
- `validation.json`, logs and `tests.txt`: artifact checks, repeated-run evidence
  and **111 passing tests**. Six warnings are the previously documented three
  SHAP plotting deprecations and three synthetic empty-column scaler warnings.

Seven new tests cover incumbent inclusion/equivalence, macro weighting, explicit
class denominators, selection constraints/ties, native fallback ties, source-site
isolation, external-read guards, evaluation without refitting and saved bundles.
The independent artifact checker recalculates all **5,040** scan rows, checks
every inner membership and reproduces all five saved bundles' evaluation outputs.

```bash
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.error_audit
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.targeted_study
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.validate_targeted_study
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_targeted_study
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m pytest tests/
```

![Source diagnostic and error tradeoffs](../data/reports/targeted_error_reduction_v1/comparison.png)
