# Weakness 7 — validated explanations and source-only stability audit

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

The active explanation path now rejects invalid outputs, uses deterministic
sampling without leaving NumPy's RNG changed, and never presents impurity
importance as SHAP. The audit adds held-out-center explanations, stability
measurements, permutation comparisons and complete scientific plots. These are
technical improvements in explanation correctness and auditability, not an
increase in predictive accuracy or proof of causal/clinical explanation validity.

The protocol was committed as **f9a4e4f** before the audit. The active release,
source data and previous experiments remain unchanged. Results are exploratory
and conditional on the incumbent configuration and historical research history.

## What was already fixed

The [application migration](application_migration.md) already supplied
positive-class model-output-scale Kernel SHAP, training-only reference samples,
encoded-to-measurement aggregation and an explicit unavailable response. The
[task-definition update](problem_definition.md) separated uncalibrated model
score from native class and removed causal/protective interpretations.

A correct-looking list still needed stronger runtime guarantees. Previously,
shape mismatches could be truncated through `zip`, nonfinite values or invalid
reconstruction were not explicitly screened, and the legacy global method could
silently substitute impurity feature importance after SHAP failed. Kernel mask
sampling also used ambient random state.

## Runtime changes

`ModelExplainer` now validates positive-class output shapes, finite values and
reference, and reconstruction of the unrounded positive-class score to 1e-6
in its explicit model-output path. The prediction engine independently checks
all 13 measurement groups and the complete rounded contribution sum before
returning an available explanation. A failed check preserves classification but
returns unavailable status, empty attributions and null explanation metadata.
It never substitutes zero values or impurity importance as an explanation.

Sampling defaults are explicit: 30 training reference rows, reference seed 42,
mask seed 42, 256 kernel samples, identity link and no L1 feature selection.
Kernel calls serialize access to NumPy's shared RNG, set the requested seed and
restore the prior state even after exceptions. Identical inputs/configuration
repeat exactly in the audited environment. Unrelated code using the same global
RNG without the lock remains outside that serialization boundary.

The global-summary API in the Python class accepts explicit `evaluation_data`,
separating explained cases from the training reference. Release construction
uses its documented 32 training cases through that argument rather than mutating
an internal transformed matrix. No release was rebuilt and its historical
32-case training summary is preserved. REST response fields and old score/tier
aliases remain compatible; stored history is untouched.

Legacy Cleveland training retains native model-specific SHAP modes; those units
must not be compared as probabilities across families. The current serving,
release and audit paths explicitly request model-output units. A failed legacy
SHAP calculation now returns no explanation rather than impurity fallback.

## Data, fixed models and isolation

Reuse the four saved **raw** AdaBoost pipelines from the [calibration review](calibration_review.md),
each trained without its excluded source center. There is no new estimator
fitting, parameter selection, threshold change or model promotion in this audit.
Memberships cover the same 734 source cases once in held-out-center evaluation.
The original model configuration was informed by these historical sources;
this is not fresh independent validation of its original selection.

Each center contributes a deterministic balanced explanation panel of eight
excluded cases: four from each class. Thus 32 cases support SHAP diagnostics;
they do not represent natural prevalence or cohort-wide importance. Background
rows always come only from that model's fitting cases. The 184 historical
holdout cases never enter reference, panel or permutation evaluation.

No external outcomes or external-performance reports are parsed or used for
analysis. Preservation checks hash opaque bytes of historical artifacts,
including historical reports; those checksum reads are bookkeeping, not use of
external results. This clarifies the protocol's shorthand no-external-read policy.

## Attribution meaning and limits

Kernel SHAP operates on transformed columns. Contributions of one-hot columns
are then **summed by original measurement**. This preserves additive
reconstruction, but it is not exact group-Shapley estimation with raw variables
as the coalition players. Masked encoded coalitions can violate one-hot
constraints; independently combined features can violate joint dependencies.
Neither aggregation nor reconstruction establishes causal or physiological
validity. See the [KernelExplainer definition](https://shap.readthedocs.io/en/stable/generated/shap.KernelExplainer.html).

Repeated-case source differences, small panels, correlated measurements and
missingness constrain interpretation. Missing measurements are imputed by the
fitted pipeline; their plotted contributions are not an observed physiological
effect. The 32-case balanced panel's importance is not the served release's
historical training importance and must not silently replace it.

## Validity and stability findings

For each panel case, compare all nine combinations of reference seeds 17/42/73
and mask seeds 17/42/73 at budget 256. Add a 512-budget comparison at seed/reference
42. All 320 explanations have complete feature coverage and reconstruct to a
maximum absolute residual of **1.11e-16** before wire-format rounding. Runtime
checks use the more conservative 1e-6 tolerance, including rounded aggregation.
Four repeated baseline batches reproduce exactly and restore NumPy RNG state.

For each case, summarize all 36 pairs of its nine baseline-budget runs. The
median of the 32 case-median top-three Jaccard overlaps is **0.75**, with case
medians ranging **0.50–1.00**. Jaccard is intersection over union of the three
highest-magnitude feature sets; it is not a percent correctness score.

Direction agreement counts only reference contributions with absolute magnitude
at least 0.005 and reports its denominator; magnitude below 0.0001 is neutral.
Median case agreement is **1.00**, with a minimum **0.9368**. Across baseline runs,
the largest single-contribution difference is **0.01883 model-output units**.
No case crosses the predeclared descriptive flags (median top-three overlap
below 0.5 or aggregate direction agreement below 0.9). This does not mean every
pair agrees or explanations are universally stable.

Reference changes matter more than mask seeds here: mean pairwise top-three
overlap is **0.6851** for reference-only changes versus **0.9757** for mask-only
changes. At the fixed reference/seed, increasing the budget to 512 gives median
top-three overlap **1.00**, but minimum **0.50** and maximum contribution change
**0.000818**. These are conditional sensitivity descriptions, not confidence
intervals or a search for a favorable seed/reference.

![Grouped SHAP beeswarm on the balanced audit panel](../data/reports/explanation_review_v1/beeswarm.png)

![All 13 grouped contributions and training reference](../data/reports/explanation_review_v1/waterfall.png)

The waterfall uses the first sorted case of the first center, chosen without
inspecting its explanation. Display labels are rounded; the underlying CSVs
retain full precision and exact-sum checks. Beeswarm values combine four fitted
models/references and deliberate class balancing; color denotes input value or
category code, not a medical risk scale.

## Held-out permutation comparison

Permutation importance uses **every excluded-center case**, totaling 734 source
cases once, with the matching saved pipeline. Permute each full raw column
before preprocessing, including missing entries, for 20 fixed-seed repeats.
This retains a categorical feature's individual code but breaks cross-feature
dependencies. Scores are decrease in AUC and decrease in negative Brier score
(equivalently increase in Brier loss); negative importance is retained.

Compare baseline SHAP mean absolute grouped contributions on eight balanced
cases with same-model permutation importance on the full excluded center.
Their sample populations and estimands differ. Ranking disagreement is not
proof that either explanation is false, and agreement is not causal validation.
Correlated predictors may substitute. See [official permutation guidance](https://scikit-learn.org/stable/modules/permutation_importance).

| Excluded center | SHAP versus AUC-drop rank correlation | SHAP versus Brier-loss-change rank correlation |
| --- | ---: | ---: |
| cleveland | 0.6853 | 0.7410 |
| hungarian | 0.6354 | 0.7845 |
| switzerland | 0.2338 | 0.3219 |
| va | 0.5746 | 0.5635 |

Correlations are descriptive ranks over only 13 features, with ties; no p-values
or independence assumptions are attached. The weakest agreement occurs in
Switzerland here. Repeat SD describes permutation randomness, not uncertainty
from new samples, model refitting or new centers. No feature is removed based
on these results.

![Stability and distinct importance measures](../data/reports/explanation_review_v1/stability_importance.png)

## Verification and reproducibility

**211 tests pass**, including checks for supported class/output shapes, malformed
arrays, nonfinite values, failed reconstruction, final grouped coverage, explicit
failure without changing scores, no impurity substitution, deterministic RNG
restoration after success/failure, balanced sampling, tie/zero handling and
independent global-summary evaluation membership.

The standalone validator checks all 320 reconstruction records and 4,160 grouped
contributions, replays baseline SHAP for all 32 cases, recomputes all 2,080
permutation score drops, the 1,152 stability pairs, summaries and ranking tables.
It verifies all reference/panel memberships exclude the scored center and the
184 forbidden holdout IDs. All **414** protected model/data/report/thesis files
retain their hashes. The three synthetic numerical baselines also remain
covered by the existing prediction/API tests.

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.explanation_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.validate_explanation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_explanation_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m pytest tests/
```

The runtime safeguards, reproducible audit, stability measurements, held-out
importance comparison and plots address the active explanation-engineering
weakness. Absolute stability, clinically reliable explanations, dependence-aware
group Shapley values and causal claims remain unestablished. Model accuracy,
calibration status and the open acceptance issue from weakness 6 are unchanged.
