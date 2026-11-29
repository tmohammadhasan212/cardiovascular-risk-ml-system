# Weakness 4 — exploratory uncertainty and paired statistical comparisons

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

**The technical statistical layer is delivered, with explicit limits.** It adds
conditional metric/effect intervals, overlap-corrected source-mixture sensitivity,
four-center sign-flip sensitivity and a single multiple-comparison correction.
Reliable unconditional training-procedure or fresh-center uncertainty is not
established by this analysis. The active model is unchanged.

The analysis plan was frozen in **17a7ac3** before these statistical calculations.
The earlier descriptive model tables were already known, so this is not a
confirmatory preregistration or analysis of a fresh independent dataset.

## Inputs and units

Read only the pinned source OOF prediction table and parent metadata from the
[controlled model-comparison review](model_comparison_review.md). The table has
35,232 prediction records but only **734 source cases**: eight model stages,
three repeats and two validation designs repeatedly describe the same cases.
They must not be treated as 35,232 independent patients.

Validate model/repeat/fold membership, estimator seeds, labels, centers, finite
probabilities and native error labels before analysis. Every source record must
appear exactly once per family/design/repeat. No model binary is loaded; no
models are fitted, tuned or used to generate new predictions. The reused
184-row holdout and external cohort are not scored. Historical reports and
model artifacts are preserved.

## Conditional fixed-prediction intervals

Generate **2,000** multinomial record-weight resamples using seed 20261126,
stratified by observed center and target. Preserve each stratum's observed count.
Use the **same record weight** for every model, design and repeated prediction
of that record. This retains within-case pairing rather than independently
resampling repeated rows.

Recalculate every outer-fold metric using those weights; average folds within
repeat, then repeats. This reproduces the earlier point-estimate definition.
Weighted AUC uses tied-score groups with half credit for ties and is checked
against explicitly duplicated cases in scikit-learn. Abort if any draw loses a
required outer-fold class; none are silently discarded.

The 2.5/97.5 percentiles provide **nominal pointwise 95% conditional
case-resampling intervals**, as opposed to unconditional pipeline confidence
intervals. All eight stages and nine metrics have intervals: accuracy, balanced
accuracy, precision, recall, specificity, F1, AUC, Brier score and log loss.
All 21 real-family pairs also have paired difference intervals for each metric
and design. The reference [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
describes paired resampling and percentile intervals; the implementation here
uses shared multinomial weights for the repeated-case structure.

These intervals condition on existing fitted models, case mix, prevalence,
harmonization, selections and repeat assignments. They do **not** refit the
learning pipeline, sample new centers or recover training-overlap uncertainty.
Inter-case dependence from overlapping training and adaptive research history
remain. Fixed stratum counts can produce zero-width dummy intervals by design;
that is not certainty about future prevalence or performance.

Illustrative logistic-family intervals, with all families retained in the CSVs:

| Design | Metric | Estimate | Conditional case-resampling interval |
| --- | --- | ---: | --- |
| Stratified mixture | AUC | 0.8771 | [0.8534, 0.8997] |
| Stratified mixture | Balanced accuracy | 0.8010 | [0.7746, 0.8267] |
| Excluded center | AUC | 0.7875 | [0.7259, 0.8440] |
| Excluded center | Balanced accuracy | 0.7240 | [0.6751, 0.7695] |

The excluded-center row still conditions on the **four observed centers**. It
is not a confidence bound for a future center. These are fixed-grid family
procedures, not fresh performance intervals for the deployed AdaBoost pipeline.

## Paired comparisons and overlap correction

Compare all 21 non-dummy pairs on primary balanced accuracy and secondary AUC.
Pairs are ordered alphabetically, with effect **family A minus family B**.
Do not select only the visually best family or favorable endpoint after seeing
results. Positive effects favor A for classification/AUC; negative effects favor
A for Brier/log loss. Bootstrap differences are descriptive and have no p-values.

### Stratified source-mixture sensitivity

For each pair/endpoint, use the **15 aligned nested outer-fold differences**.
Apply the approximate Nadeau–Bengio corrected resampled-t working variance:

```text
n = 15, df = 14
rho = mean(n_validation / n_training), using actual recorded fold sizes
SE_corrected = sqrt((1/n + rho) * sample_variance(differences, ddof=1))
t = mean(differences) / SE_corrected
p = 2 * StudentT(df=14).sf(abs(t))
95% interval = mean(differences) +/- t_0.975,14 * SE_corrected
```

This follows the overlap-correction approach illustrated in
[scikit-learn's model-comparison example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html),
using a two-sided test. It avoids the naive independent-fold standard error.
It remains an **approximation** under working distribution/exchangeability and
overlap assumptions, with only three repeats. It does not guarantee coverage
or eliminate every dependency/selection bias. It concerns the historical mixed
source population, not independent center transfer.

Corrected-t intervals are pointwise working-model intervals, not simultaneous
Holm-adjusted confidence intervals. Degenerate variance returns p=1 with missing
interval/statistic and an explicit status; it never produces fabricated certainty.

### Four-center sensitivity

Average the three estimator-seed results **within each center first**. This gives
four paired center differences, not 12 independent observations. Enumerate all
16 sign patterns and compare absolute mean differences for a two-sided test.
The [SciPy paired-permutation documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
describes this sign-flip construction.

Enumeration is exact for its finite null distribution, but validity still needs
joint sign-exchangeability under the null. Nonrandom historical centers and
overlapping training can violate independence/sign assumptions. The result is
labelled assumption-dependent sensitivity, not distribution-free proof.

With four nonzero centers, the smallest possible two-sided p is **2/16=0.125**.
This method cannot reject at 0.05 even if all four observed differences have the
same sign. Inverting this particular four-center test therefore cannot provide
an informative 95% shift interval; no narrow center-level 95% interval is invented.
This is a limitation of the chosen design/test, not a claim that every possible
interval method is impossible. Non-rejection does not establish equivalence.

## Multiple comparisons and results

The **84** p-values (21 pairs × two endpoints × two designs/methods) form one
Holm step-down family at alpha 0.05. Report raw p, adjusted p and effect size.
Holm does not repair invalid underlying test assumptions; familywise error-control
interpretation remains conditional on valid input p-values. Unadjusted interval
exclusion of zero is not used to bypass the adjusted tests.

Results:

- **No adjusted center-level differences**. The four-center resolution and
  assumptions do not support a global transfer winner or equivalence conclusion.
- **No adjusted balanced-accuracy difference** in either design.
- **Six adjusted AUC differences** in stratified source-mixture sensitivity:
  the decision-tree fixed-grid procedure has lower AUC than each other family,
  under the corrected-t assumptions. This does not prove that decision trees
  are universally inferior or that any alternative is best on a new center.

| Source-mixture contrast | AUC difference | Approximate pointwise corrected interval | Holm p |
| --- | ---: | --- | ---: |
| AdaBoost minus decision tree | +0.0780 | [0.0526, 0.1033] | 0.000995 |
| Decision tree minus gradient boosting | −0.0758 | [−0.1038, −0.0477] | 0.003834 |
| Decision tree minus KNN | −0.0769 | [−0.1037, −0.0501] | 0.002049 |
| Decision tree minus logistic | −0.0836 | [−0.1105, −0.0566] | 0.000927 |
| Decision tree minus random forest | −0.0758 | [−0.1075, −0.0441] | 0.012280 |
| Decision tree minus SVM | −0.0792 | [−0.1114, −0.0470] | 0.009373 |

For example, AdaBoost minus logistic source-mixture AUC is about **−0.0056**,
with corrected interval **[−0.0177, 0.0065]** and Holm p=1. Its balanced-accuracy
difference is about **−0.0048**, interval **[−0.0239, 0.0142]**, Holm p=1.
Small descriptive advantages do not establish a reliable winner.

No model is promoted, no threshold/grid is changed, and no clinical or causal
claim follows. The six source-mixture findings are exploratory results on
previously inspected data and narrow fixed grids.

## Completion and remaining limits

The requested technical analysis is delivered with effect sizes, conditional
intervals, corrected source sensitivity, low-resolution center sensitivity,
multiplicity control and reproducible numerical evidence. The limitations are
not removed by adding statistics: four historical centers, three repeats,
observed-case conditioning, adaptive research history, unverified working-test
assumptions and absent fresh representative validation.

Reliable unconditional training-procedure/new-center uncertainty remains pending
compatible independent data or a justified full refitting/resampling design.
The analysis does not label conditional percentiles as clinical reliability or
turn a non-significant result into proof of equal performance.

## Reproduce and inspect

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.statistical_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.validate_statistical_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_statistical_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m pytest tests/
```

- [Generated report](../data/reports/statistical_review_v1/report.md),
  `results.json`, frozen protocol and logs preserve the analysis and assumptions.
- `conditional_metric_intervals.csv`: **144** nominal conditional intervals.
- `conditional_pair_intervals.csv`: **378** paired conditional effect intervals.
- `paired_tests.csv`: all **84** tests, effects, raw/Holm p-values, units and
  corrected-t variance/interval fields. Missing center CI fields are intentional.
- `center_differences.csv`, `sign_flip_null.csv`: **168** center contrasts and
  **672** null statistics (42 tests × 16 sign patterns).
- `bootstrap_weights.npz`, `bootstrap_statistics.npz`: exact case IDs,
  2,000×734 shared counts and the 2×8×9×2,001 metric cube (point + resamples).
- `validation.json`: all resamples/cube values and intervals reproduce; all
  84 tests agree with independent SciPy/reference calculations; Holm is checked
  separately; representative real-data weighted AUCs match explicitly duplicated
  scikit-learn cases; no parent/model/source artifact changed.
- `repeat_run.log`: the full rerun reproduces weights, draws, effects and tests
  exactly. Compressed archive timestamps are not treated as numerical differences.
- `tests.txt`: **166 passing tests**, including 18 new numerical/guard cases.
  Six warnings are the existing three SHAP plotting deprecations and three
  intentional synthetic empty-column scaler warnings from earlier tests.

![Different uncertainty scopes and four-center contrasts](../data/reports/statistical_review_v1/uncertainty.png)
