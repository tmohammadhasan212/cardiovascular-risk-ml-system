# Weakness 9 — demographic performance and disparity assessment

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

The missing demographic-analysis workflow is delivered: sex, age, intersections,
center-conditioned slices, denominators, sparse-cell flags, uncertainty and
predeclared contrasts. **Measured disparities remain; fairness is not certified
and no demographic decision rule is changed.** Performance differences are not
by themselves evidence of causal discrimination or a sufficient fairness definition.
See [Fairlearn's assessment guidance](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html).

The protocol was frozen in **b024914**, on 2026-11-29, before this analysis.
Earlier error audits provided point-only sex/age slices. This review reuses
already saved full-13-input OOF predictions from the feature-engineering study,
adding systematic uncertainty and intersections without fitting new models.

## Populations and meaning

The same 734 historical source-training cases appear once in each of two designs
and two model stages: 2,936 rows describe 734 cases, not 2,936 patients.
`fixed/raw` assesses refitted incumbent AdaBoost parameters; `selected/raw`
assesses seven-family selection. Neither is fresh external performance of the
single deployed model fitted on all source-training rows.

Source-mixture OOF predictions come from five target-stratified folds. The other
design excludes one of four source centers from training. Group metrics pool
case-level OOF predictions within each design/stage. Pooled AUC combines distinct
fitted score scales and is secondary; source/center tables and class denominators
must accompany it. Outcomes and classifications refer to recorded disease labels,
not future events or clinical diagnoses.

UCI sex codes are retained: 0 female, 1 male, with missing separate. They do not
represent gender identity or establish coverage of unrecorded categories. Age
bands are <50, 50–59 and >=60, plus missing; these are audit bins, not clinical
risk thresholds. The full-source audit contains 158 code-0 and 576 code-1 cases.

Each model/design includes overall, sex, age, all sex×age cells, center×sex and
center×age groups. Empty and missing groups are explicitly retained. Report n,
positive/negative labels, predicted positives, TN/FP/FN/TP, accuracy, balanced
accuracy, precision, recall, specificity, F1, AUC, Brier, selection rate, FPR and
FNR. Undefined denominators are missing, never zero. AUC and balanced accuracy
require both classes; precision requires predicted positives. A group is flagged
if n<30, positives<10 or negatives<10. These are disclosure thresholds, not
clinical acceptance or fairness standards; flagged groups are not removed.

## Conditional uncertainty

Use 2,000 multinomial case-weight resamples with seed 20261129. The same weight
for a case is reused across model stages, designs and overlapping group summaries.
Observed **center×target×sex×age-band** cell counts are fixed, including prevalence
and composition. Intervals are 2.5/97.5 percentiles conditional on existing fitted
predictions, selections, observed strata and source research history.

These nominal pointwise conditional intervals omit model refitting, center
sampling, label/measurement bias and shared-training dependence. They are not
unconditional pipeline confidence bounds or prospective coverage guarantees.
Singleton/constant strata may produce zero-width intervals by design, not
certainty about a future population. Metrics undefined in resamples retain
explicit defined/undefined draw counts; quantiles use the defined draws only.
No undefined draws are silently counted as correct or as zero error.

Predeclare sex1−sex0, age50–59−under50 and age60+−under50 contrasts for recall,
specificity, FPR, FNR, selection rate, F1 and AUC. The 84 contrast summaries and
2,112 group-metric rows are exploratory. Intervals are not simultaneous or
multiplicity-adjusted; no p-values, significance declaration or best-group
selection is made. No group-specific threshold or exclusion is introduced.

## Observed results

Illustrative excluded-center fixed-incumbent results below; complete results
for both designs/stages and every intersection are in the CSVs.

| Recorded group | n | Positive labels | Negative labels | Recall | Specificity | Pooled OOF AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sex code 0 | 158 | 42 | 116 | 0.7381 | 0.8103 | 0.7736 |
| Sex code 1 | 576 | 364 | 212 | 0.8269 | 0.5991 | 0.7808 |
| Age <50 | 232 | 86 | 146 | 0.7093 | 0.7877 | 0.8139 |
| Age 50–59 | 302 | 176 | 126 | 0.8352 | 0.6190 | 0.7990 |
| Age >=60 | 200 | 144 | 56 | 0.8611 | 0.5000 | 0.7256 |

For sex1−sex0 in this stage/design, recall differs by **+0.0888** with conditional
percentiles **[−0.0174, 0.1951]**; specificity differs by **−0.2113** with
**[−0.2999, −0.1109]**. Those are conditional descriptive case-resampling results,
not reliable new-center bounds or proof of a causal sex effect. Different
prevalence, age, center composition, measurement missingness and historical
labels can affect the contrasts. The center/intersection tables expose sparse
cells instead of masking that limitation with an overall score.

![Group metrics with conditional case-resampling bands](../data/reports/fairness_review_v1/group_performance.png)

Selection rate and equalized-error components describe different aspects of
performance and do not define a universally appropriate fairness target. The
choice of deployment context, clinically relevant harms, representative labels
and acceptable tradeoffs remains unestablished. This audit does not alter the
predictor set, demographics, thresholds, history or model release.

## Checks and completion limits

The validator reproduces all group metrics, 84 contrasts, the exact 2,000 shared
weight draws and stratum totals. Parent prediction IDs/labels/sites/folds must
match the pinned 734-case population. Empty and single-class groups retain
undefined values. No model fitting, historical 184-row holdout scoring or
external-outcome analysis occurs. Opaque historical file hashes are checked for
preservation only. All 469 protected files remain unchanged.

The combined suite has **243 passing tests**. Tests include boundary/missing
categories, exhaustive intersections, sparse denominator behavior, weighted AUC
and F1 versus explicit case duplication, score validation, resample reproducibility,
population tampering and diagnostic-input isolation. The audit and its limits
are now part of the current report and methodology.

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.fairness_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.validate_fairness_diagnostic_reviews
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_fairness_diagnostic_reviews
```

See [validation](../data/reports/fairness_review_v1/validation.json),
[group metrics](../data/reports/fairness_review_v1/group_metrics.csv) and
[disparities](../data/reports/fairness_review_v1/disparities.csv). The fairness-
assessment engineering gap is addressed. Removing source-population biases,
certifying fairness or validating patient-level equitable outcomes is not
established by these historical data or this descriptive analysis.
