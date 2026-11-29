# Weakness 10 — diagnostic information-availability comparison

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

The missing basic-versus-full comparison is delivered with intermediate input
tiers, paired nested evaluation, fixed-model controls and source missingness.
The basic-six candidate **fails the overall predeclared research gate**, so no
reduced-input model replaces the active release. This study establishes neither
clinical screening validity nor a safe prediagnostic workflow.

Both review protocols were committed as **b024914**, on 2026-11-29, before the
experiments. The earlier 11-input missingness study varied imputation, grids and
calibration jointly; it did not isolate the six-/seven-input scenarios with the
exact matched full-input search and fixed-incumbent control used here.

## Precisely defined input tiers

| Tier | Included measurements | Meaning |
| --- | --- | --- |
| `basic_6` | age, sex, cp, trestbps, chol, fbs | Demographics, symptom code and routine blood/BP measurements; no ECG/exercise/imaging findings |
| `resting_ecg_7` | basic6 + restecg | Add recorded resting ECG finding |
| `exercise_11` | preceding7 + thalach, exang, oldpeak, slope | Add exercise-test findings; omit ca/thal |
| `full_13` | preceding11 + ca, thal | Add vessel fluoroscopy count and thallium stress-test finding |

These are information-availability research scenarios. Routine blood tests
remain in basic6. UCI does not establish measurement collection chronology for
this analysis; removing advanced findings does not establish that the remaining
measurements were prospectively available before diagnosis. The target remains
recorded `num>0` disease presence, not future cardiovascular events. Official
attribute definitions: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Paired nested evaluation

All tiers use the same 734 source-training cases and exact nine outer partitions
from weakness8: five stratified source-mixture folds and four excluded centers.
Three inner folds use identical memberships across tiers. The selected track
tunes all seven families with four frozen configurations each by inner AUC;
family ties follow the prior alphabetical rule. The fixed track clones incumbent
AdaBoost parameters (100 estimators, learning_rate=0.5, seed42) for each tier.
Selected contrasts include reoptimization; fixed contrasts hold classifier
settings constant. Equal grid size is not equal optimization adequacy.

Full13 selections/models are reused from the pinned parent. They are checked by
hash, membership and replay rather than retrained to manufacture a new baseline.
The three reduced tiers are independently fitted/selected on each outer training
population. Every transform and imputer sees only allowed measurements and local
fitting rows. The model's recorded input names match its tier exactly; excluded
columns cannot affect prediction. No engineered features are added.

Save all decisions/models before reduced-tier outer prediction/scoring. All 734
cases remain in every scenario, with no complete-case deletion. Missingness is
handled by training-only median/mode imputation and the existing empty-column
fallback; unknown categories are ignored. No calibration or threshold tuning
occurs and native classifier decisions define errors. The same 184 historical
holdout and external outcomes remain excluded. No final full-source model is fit.

## Results

Values below are unweighted outer-fold means for the seven-family-selected
procedure. They are not current live-model metrics or fresh external validation.

| Design | Tier | Accuracy | Balanced accuracy | Recall | Specificity | AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Source mixture | basic_6 | 0.7807 | 0.7729 | 0.8474 | 0.6983 | 0.8358 |
| Source mixture | resting_ecg_7 | 0.7766 | 0.7686 | 0.8449 | 0.6923 | 0.8358 |
| Source mixture | exercise_11 | 0.7998 | 0.7950 | 0.8398 | 0.7502 | 0.8701 |
| Source mixture | full_13 | 0.8134 | 0.8069 | 0.8670 | 0.7469 | 0.8701 |
| Excluded center | basic_6 | 0.7207 | 0.7102 | 0.8183 | 0.6022 | 0.7737 |
| Excluded center | resting_ecg_7 | 0.7364 | 0.7009 | 0.8627 | 0.5391 | 0.7737 |
| Excluded center | exercise_11 | 0.7357 | 0.7008 | 0.8299 | 0.5717 | 0.7959 |
| Excluded center | full_13 | 0.7237 | 0.7201 | 0.8165 | 0.6237 | 0.7852 |

The basic6 candidacy gate allows at most 0.02 loss in balanced accuracy, AUC and
recall against selected full13 in **both** designs. This is a descriptive
historical tolerance, not a statistical noninferiority test or clinical standard.
Basic6 loses **0.0341 balanced accuracy** and **0.0343 AUC** in the mixture design,
so the overall gate fails. Excluded-center losses are smaller (0.0099 balanced
accuracy, 0.0115 AUC), and that design alone meets the tolerance. It cannot
substitute for passing both planned settings.

More measured inputs do not yield a universal monotone performance ordering.
For example, selected exercise11 has excluded-center AUC 0.7959 versus full13
0.7852, but lower balanced accuracy (0.7008 versus 0.7201). Those endpoints and
procedures reflect different error tradeoffs. We do not promote an outer-table
winner, drop ca/thal based on this table or interpret the differences as causal
diagnostic value. All fixed-track results and full-minus-tier paired contrasts
are retained, including unfavorable differences.

![Paired information-availability comparison](../data/reports/diagnostic_feature_review_v1/comparison.png)

## Input availability and limitations

Full13 has extensive source-dependent missingness. In the source-training subset,
complete full13 records are about 98.4% in Cleveland, 0.4% in Hungarian, 0% in
Switzerland and 0.6% in VA. Even basic6 is incomplete for some centers (including
0% complete cases in Switzerland). These are observed source-data fractions,
not a statement that such measurements are inherently impossible to collect.
All cases still enter assessment using training-fitted imputation. Scores
therefore depend on source missingness and imputation assumptions; this is not
a trial of fully observed advanced testing versus a prospectively deployed screen.

![Observed complete-input fractions](../data/reports/diagnostic_feature_review_v1/input_availability.png)

Only four historical centers, one split/estimator seed and a bounded grid are
used. Labels, prior data reuse and incumbent/search choices constrain claims.
Fold SD and paired effects are descriptive, not independent confidence bounds.
Tier differences include representation, data completeness and, for the selected
track, family/parameter changes. No causal test benefit, clinical utility,
measurement timing or future-center performance is established.

## Verification and completion

The validator replays **72** saved selected/fixed pipelines: **54** newly fitted
reduced-input pipelines and **18** reused full-input pipelines. It checks 1,008
grid records (including reused full13 decisions), 108 tier-specific inner-fold
memberships, input names, training-only numeric/categorical imputer statistics,
paired tables and 11,744 prediction rows. Each stage/design covers the same 734
cases once, not additional people. Four first-fold reduced-input refits reproduce
scores/decisions; full13 reproduces parent predictions exactly within numerical
tolerance. Availability counts and the gate are recomputed.

The combined suite has **243 passing tests**. Restricted-input tests alter every
excluded column and confirm unchanged model probabilities; score calculations
are performed only after selection/model artifacts are saved. All 469 protected
historical files, the active 13-input release, previous reports, database history
and original Word thesis remain unchanged.

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.diagnostic_feature_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.validate_fairness_diagnostic_reviews
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_fairness_diagnostic_reviews
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m pytest tests/
```

Research bundles and decisions are separate under `models/diagnostic_feature_review_v1/`.
[Validation](../data/reports/diagnostic_feature_review_v1/validation.json),
[paired contrasts](../data/reports/diagnostic_feature_review_v1/paired_contrasts.csv)
and [case predictions](../data/reports/diagnostic_feature_review_v1/predictions.csv)
retain the evidence. The missing diagnostic-input experiment is addressed;
a reduced-input clinical service still requires a separate input contract,
calibration/explanation review and fresh representative validation.
