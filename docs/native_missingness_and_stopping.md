# Native missingness experiment and stopping decision

> Evidence checkpoint: test counts on this page refer to this study’s saved run.
> See the [current documentation audit](documentation_audit.md) for current status.

**Decision: pause further unbounded model/threshold tuning on the same historical
data. Preserve the active model and prioritize more complete, compatible data
and fresh representative validation. This does not prove an accuracy ceiling.**

The broad missingness study, targeted incumbent-error study and this native
missingness study have not produced a replacement that meets their predefined
source-center criteria. The next useful work should address the evidence and
data rather than keep reopening the reused benchmark for small score gains.

## What changed in this experiment

The fixed protocol, including a stopping rule and a gate controlling reuse of
the 184-record holdout, was committed as **0d13b83** before fitting candidates.
Implementation and a pre-fit synthetic edge-case amendment were committed as
**545c446**. This is a frozen in-repository research plan, not formal preregistration.

Test 32 HistGradientBoostingClassifier configurations and the exact incumbent
AdaBoost specification. Histogram boosting supports learned routing of missing
values and native categorical splits; this differs from the median/KNN
imputation used in earlier experiments. See the [official estimator
documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).

Native models use all 13 approved raw inputs. Numerical columns pass through
without scaling or imputation. A training-fit ordinal encoder maps categorical
levels to nonnegative integers; unseen/missing levels become NaN. An explicit
categorical mask tells the classifier which columns represent categories.
Neither center IDs nor row IDs enter the model.

A synthetic test exposed a scikit-learn 1.9.1 binning failure for entirely NaN
columns. The pre-fit amendment adds a train-only zero constant for columns
wholly unobserved in training, ignoring any held-out values in those columns.
Partially missing columns retain NaN. The fallback is stored in an importable
module so saved models also load from a fresh Python process. This changes no
search grid, target, threshold, criterion or selected population.

The fixed native grid varies learning rate 0.05/0.1, maximum leaves 7/15,
minimum samples per leaf 10/20, L2 regularization 1/10, and class weights
none/balanced. All models use 200 iterations, seed 42 and **early stopping
disabled**; no excluded source center can become an early-stopping set.

Select jointly among **33 models × 21 thresholds = 693 pairs**, with the
incumbent at its native 0.5 decision always available. The same internal
safeguards as the targeted study require no macro recall loss, specificity
loss at most 0.02 and accuracy loss at most 0.01 against the refitted incumbent.
Among feasible pairs, maximize equal-center balanced accuracy, then recall,
then AUC; deterministic ties follow the frozen protocol.

The whole procedure repeats inside each of four outer source-training-center
folds. Fit and save before evaluating the excluded center. The final research
bundle is fitted only on the original **734 training rows**. Active deployment,
the 918-row source cohort, prior experiments and the separate external cohort
remain unchanged.

## Results and holdout gate

| Equal-center nested means | Refitted incumbent | Selected procedure |
| --- | ---: | ---: |
| Balanced accuracy | 0.7303 | 0.7130 |
| Accuracy | 0.7490 | 0.7525 |
| Recall | 0.8162 | 0.8348 |
| Specificity | 0.6445 | 0.5913 |
| ROC-AUC | 0.7863 | 0.7815 |
| FP summed over 734 outer rows | 107 | 112 |
| FN summed over 734 outer rows | 74 | 65 |

The predefined gate required at least **+1 percentage point in macro balanced
accuracy**, no recall loss, specificity loss at most 2 points and accuracy loss
at most 1 point. It failed: balanced accuracy fell about **1.73 points**, while
specificity fell about **5.32 points**. Recall rose about **1.86 points**, and
the number of false negatives fell by 9, with 5 additional false positives.
Different class prevalence and center sizes mean pooled error counts and
equal-center averages can move differently; they are separate summaries.

The final source-only research choice was native HGB, learning rate 0.05,
7 maximum leaves, minimum leaf size 20, L2=10, no class weighting and threshold
0.53. It is not deployed. A favorable inner score does not override the failed
outer-center gate.

**The reused 184-record holdout was not scored in this experiment.** The gate
failed before that step, so no new holdout accuracy, FP/FN count or comparison
is claimed. Previous active-model holdout scores remain historical results.
Membership validation loads the pinned combined cohort and split report;
holdout labels and scores do not participate in fitting, selection or stopping.

## Learning curves

Two fixed specifications, the incumbent and a regularized native HGB, are
trained on 35%, 65% and 100% of each outer training population. Smaller subsets
are sampled within center/target strata with three fixed seeds. Repeat means
are averaged within center, then four centers receive equal weight. The full
fraction runs once per center, giving **56 diagnostic fits** in total. These
curves are not used to retune models or the success gate.

| Fixed model | Training fraction | Mean training rows | Train balanced accuracy | Excluded-center balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 35% | 195.0 | 0.7931 | 0.6970 |
| Incumbent | 65% | 360.8 | 0.7543 | 0.7082 |
| Incumbent | 100% | 550.5 | 0.7488 | 0.7303 |
| Native HGB | 35% | 195.0 | 0.8289 | 0.6920 |
| Native HGB | 65% | 360.8 | 0.8290 | 0.6937 |
| Native HGB | 100% | 550.5 | 0.8077 | 0.7023 |

The incumbent's excluded-center performance rises with the sampled training
size; this does **not** show a flat learning curve or a proven data/model
ceiling. The native model has a persistent training-to-center gap. These
observations support prioritizing better evidence and data, but do not prove
that collecting a particular number of patients will improve performance.

## What should happen next

Pause additional broad parameter sweeps and ad hoc threshold changes on these
same historical records. The three studies do not prove that all algorithms
fail or that the current accuracy is the best possible; they indicate limited
return from the approaches tested and increasing risk of adapting to reused
evaluation data.

The next data work should seek an independent cohort with compatible definitions
for the 13 inputs and the diagnostic target, document missing measurements and
collection procedures, and keep a fresh representative evaluation set locked
before fitting. The separate 303-record cohort's limited compatible features
do not provide that 13-feature validation. Model changes can resume when new
data, improved measurement completeness or a clearly different justified
hypothesis makes another experiment informative.

The source-center estimates remain exploratory: earlier source diagnostics,
model choices and experiments already informed this research. Only four
historical centers are available. No prospective superiority, causal
missingness effect, clinical probability calibration or future-event prediction
is established by these results.

## Reproduction and evidence

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.native_missingness
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.validate_native_missingness
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_native_missingness
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m pytest tests/
```

- [Generated study report](../data/reports/native_missingness_v1/report.md).
- `results.json`, `metrics.csv`, `predictions.csv`, `errors.csv`: nested-center
  decisions and evidence; no failed-gate holdout predictions.
- `learning_curve.csv`, `learning_curve_summary.csv`,
  `learning_curve_memberships.json`: all 56 fits and the exact source memberships.
- `models/native_missingness_v1/outer_1..4/` and `final/`: saved pipelines,
  decisions and complete OOF score matrices.
- `validation.json` and logs: every **3,465** selection scan row is recomputed;
  four outer bundles reproduce evaluation outputs; the final bundle loads in a
  fresh process and its reference reproduces the active pipeline on training
  rows; all 56 learning-curve fits are reproduced separately.
- `tests.txt`: **121 passing tests**, including 10 new checks/parameter cases.
  Six warnings remain the previous three SHAP plotting deprecations and three
  intentional empty-column scaler warnings from the earlier synthetic test.
- `repeat_run.log`: the portable-transformer correction preserved every choice,
  nested evaluation, curve and holdout-gate outcome.

![Learning curves and error tradeoffs](../data/reports/native_missingness_v1/comparison.png)
