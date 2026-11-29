# Source-only missingness and error-reduction study

> Evidence checkpoint: test counts on this page refer to this study’s saved run.
> See the [current documentation audit](documentation_audit.md) for current status.

The pre-evaluation protocol was committed as **925da74**, in
`experiments/missingness_error_reduction_v1.json`. This is a fixed in-repository
research protocol, not a formal preregistration. It addresses preprocessing,
feature availability, model/class-weight tuning, probability recalibration and
threshold choice without reading the 303-record external cohort or its previous
performance reports. No additional training records are created.

## Design and isolation

Use the same frozen **734 source training / 184 reused source holdout** membership.
The cleaned cohort CSV and membership report are pinned by SHA-256. Only source
training rows participate in fitting or selection. The 184-record holdout was
evaluated in prior experiments; it is not a pristine prospective validation set.

Cross six preprocessing variants with seven families and four configurations per
family per variant: **168 parameter configurations**, on identical source-site
validation folds. The variants are:

| Predictors | Numeric handling | Categorical handling |
| --- | --- | --- |
| All 13 | Median imputation, then scaling | Mode imputation, one-hot encoding |
| All 13 | Median imputation plus missingness indicators, then scaling | Mode plus indicators, one-hot encoding |
| All 13 | Observed-value scaling, then distance-weighted 5-neighbor imputation | Mode imputation, one-hot encoding |
| Without ca/thal (11) | Median imputation, then scaling | Mode imputation, one-hot encoding |
| Without ca/thal (11) | Median plus indicators, then scaling | Mode plus indicators, one-hot encoding |
| Without ca/thal (11) | Observed-value scaling, then distance-weighted 5-neighbor imputation | Mode imputation, one-hot encoding |

All statistics, indicator availability, neighbor data and encoder categories are
learned inside each training fit. Entirely empty training columns are retained
with zero fallback. For KNN imputation, scaling precedes neighbor distances and
is learned from observed training values only. The scaler can emit warnings for
an entirely empty numerical column; tests confirm finite, stable-width imputer
output. Unknown held-out categories are ignored by the encoder.

The fixed classifier grids include balanced/unweighted class weights for logistic
regression, SVM, decision tree and random forest. KNN varies neighbors and vote
weights; boosting varies learning rates and estimator count/depth. Exact grids
are in the protocol, and every family has four configurations for each variant.
The matched research control is the all-13 median/mode variant with these same
new grids. It is not the original deployed-model selection procedure. In
particular, these grids do not contain the deployed AdaBoost learning_rate=0.5;
the active model is a separate descriptive holdout reference.

Inner selection maximizes unweighted mean held-out-source-site ROC-AUC. The
whole selection procedure is evaluated with four outer source-center folds;
each outer training set has three source centers for inner validation. The
control and expanded candidate pool use the same inner memberships. Variant,
family and parameter choices are repeated for each outer training partition.
The final choice is then fitted using all 734 training rows and frozen before
the 184-record holdout is evaluated.

## Probability correction and threshold selection

After inner model selection, source cross-fit paths compare raw probability and
a monotone sigmoid of probability logits. For each source validation center:

1. Fit the base model without that center and predict its raw probabilities.
2. Generate base out-of-fold scores strictly inside the remaining source centers.
3. Fit the sigmoid on those local OOF scores and labels, then correct scores for
   the source validation center.

Thus neither a calibration-fit path nor its estimator fits use that path's
validation-center rows. Model parameters remain conditional on prior inner
selection on the outer training set; the outer evaluation center is excluded
from **all** these choices. Calibration choice uses mean site log loss, with raw
scores preferred on a tie. A selected final sigmoid is fitted on full source
OOF scores. Its slope is constrained positive; it does not deliberately invert
ranking. Clipping and numerical saturation can introduce score ties.

The score threshold maximizes equal-site **balanced accuracy** on the chosen
source cross-fit score, over the fixed grid 0.10–0.90 by 0.01. Ties prefer the
value closest to 0.5, then the smaller numeric threshold. This gives both classes
equal weight; it is not a specified clinical cost or a validated treatment rule.
No external or 184-record holdout outcomes enter the threshold search.

Raw native decisions, the chosen probability at threshold 0.5, and the tuned
threshold are evaluated separately. SVC's native class decision may differ from
probability >=0.5. A selected calibration procedure is not a guarantee of reliable
clinical probabilities, and a source-selected threshold need not transfer to a
different center.

## Results and decision

**This experiment did not improve the predefined primary criterion.** Mean
nested-center balanced accuracy decreased from **0.7355** for the matched control
to **0.6877** for the complete candidate procedure (a descriptive change of
**−4.78 percentage points**). These are averages over only four historical
centers, not a significance test or a confidence interval. Aggregate outer-fold
false positives fell from 116 to 56 while false negatives rose from 75 to 143.

The final source-only choice was **KNN with 11 effective predictors** (21
classification neighbors, distance-weighted voting), scaled numeric KNN
imputation (5 imputation neighbors), no ca/thal, sigmoid recalibration and
threshold **0.57**.
This is a research bundle with 13 raw input columns and two columns dropped
inside preprocessing; it is not a new application input contract. Other outer
folds selected different combinations, showing instability across source centers.
The final selection's effective predictors and parameters are in selection.json.

| Reused holdout (184 records) | Accuracy | Balanced accuracy | AUC | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active AdaBoost reference | 0.8315 | 0.8265 | 0.9099 | 18 | 13 |
| Matched research control | 0.8098 | 0.8057 | 0.9045 | 19 | 16 |
| Candidate native prediction | 0.8043 | 0.7960 | 0.8779 | 23 | 13 |
| Candidate selected score >=0.5 | 0.8098 | 0.8069 | 0.8779 | 18 | 17 |
| Complete candidate, threshold 0.57 | 0.8098 | 0.8117 | 0.8779 | 14 | 21 |

Probability correction reduced the candidate's holdout log loss from 0.6078 to
0.4832, but its Brier score increased from 0.1354 to 0.1411. Corrected loss is not
evidence that classification accuracy, discrimination and calibration quality
all improved. AUC remained 0.8779. Fewer false positives came with more false
negatives and a lower holdout accuracy than the active reference. The candidate
**was not promoted**, and the active release remains unchanged.

The observations do not establish that removing ca/thal or KNN imputation is
universally harmful: family/parameter choices also vary, and the fixed new
search budget excludes some incumbent parameters. The source CV ranking of a
variant is not its independent performance estimate. No thresholds or grids
were revised after examining these results to manufacture a positive finding.

## Reproduce and inspect

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.missingness_study
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_missingness_study
.venv/bin/python -m pytest tests/
```

The application dependency lock is sufficient; this study does not need the
optional external-workbook reader. Source/external tests that use that optional
reader retain their existing dependency requirements.

- [Generated study report](../data/reports/missingness_error_reduction_v1/report.md).
- `results.json`: nested decisions, all grids, warnings, source OOF paths,
  per-stage predictions/metrics, postprocessing losses and threshold scans.
- `metrics.csv`, `predictions.csv`, `errors.csv`: per-site nested and reused
  holdout evidence, with source IDs, stage, score, prediction and error type.
- `models/missingness_error_reduction_v1/outer_1..4/`: saved outer-training
  control/candidate/calibrator/threshold bundles, and their frozen decisions.
- `models/missingness_error_reduction_v1/final/`: final 734-row research bundle
  and decision frozen before holdout evaluation. Saved bundles have no temporary
  cache dependency. The active application's bundle is not overwritten.
- `frozen_protocol.json`, `run.log`, `tests.txt`, `validation.json`: protocol,
  execution, tests and artifact-integrity evidence.

Validation includes **104 passing tests**, including 13 new checks for the six
preprocessing variants, entirely empty columns, training-only statistics,
invariance to dropped inputs, monotone recalibration, fixed threshold selection,
site-isolated calibration paths, external-read guards, and serialized bundles.
Six warnings are reported: three existing SHAP plotting deprecations and three
expected all-empty-column scaler warnings in the synthetic edge-case test.

![Source-only comparison and error tradeoffs](../data/reports/missingness_error_reduction_v1/comparison.png)
