# Current research methodology

Project: **Explainable Heart Disease Classification**. The
[task contract](problem_definition.md) defines the research question, target mapping,
uncalibrated score interpretation and versioned API semantics. The
[current scientific report](research_report.md) integrates the completed studies.

The current task is binary classification of disease presence in historical UCI
records (`num > 0`), using 13 UCI-coded predictors. These data do not define a
five-/ten-year cardiovascular-event prediction horizon. The application serves
its separately versioned AdaBoost release; evaluation below assesses model
selection procedures and does not automatically replace that release.

The earlier Cleveland-only narrative is retained in the [historical archive](archive/methodology_original.md).
Its old manually authored tables and single-use-test statements must not be
presented as current results. The original model, metadata and experiment reports
remain preserved. See [the weakness-2 review](evaluation_review.md) for current
findings, membership checks, population roles and reproducibility evidence.

## Data and populations

Four official UCI cohorts contain 920 raw records; the pinned harmonization and
duplicate policy produces 918 eligible records. The fixed combined partition is
734 source-training rows and 184 previously evaluated holdout rows. Exact feature
matches are rejected across fit/evaluation partitions; patient identifiers are
unavailable, so exact-feature separation is not proof of patient independence.

The original Cleveland 303-row cohort overlaps the expanded source population.
Historical full-cohort held-out-center runs and the combined holdout are reused
benchmarks with overlapping research histories, not independent new cohorts.
The source-distinct 303-record external experiment supports only a three-feature
contract and does not validate the active 13-input model. Dataset roles are
recorded in `data/reports/evaluation_review_v1/population_registry.json`.

## Evaluation design

The current [frozen evaluation protocol](../experiments/evaluation_review_v1.json)
assesses the original upgraded seven-family search, four configurations per
family. It does not expand the search space or tune a threshold. In each inner
fold, a fresh pipeline fits median/mode imputation, numeric scaling and categorical
one-hot encoding only on that fold's training records. Entirely empty training
features use the documented imputer fallback; unknown categories are ignored.
Only the 13 approved inputs reach the model; source, ID and target columns do not.

Choose parameters by mean inner ROC-AUC, then family by the same score with a
stable alphabetical family tie break. The inner winning score is a selection
statistic, not an independent final performance estimate.

Two source-only nested designs evaluate the complete selection procedure:

1. **Stratified split sensitivity:** seeds 17/42/73 create different five-fold
   outer target-stratified splits. Each outer training population has its own
   three-fold inner split. Estimator seed stays fixed at 42. This assesses the
   historical source mixture, allowing training/validation centers to overlap.
2. **Held-out-source-center sensitivity:** each of four training centers is
   excluded completely; inner selection leaves out each remaining center in
   turn. The site memberships stay fixed while supported estimator random states
   vary over 17/42/73. This assesses a different transfer setting and algorithm
   sensitivity, not different randomized site splits.

Before scoring each outer partition, save its training-only decision, selected
pipeline and an independently fitted prior DummyClassifier. Dummy is a baseline,
not a competitor selected as the eighth family. Outer class decisions use native
`predict`, including SVC's potentially different probability/decision behavior.
The selected outer model is not refitted on its excluded rows. Each source row
is outer validation exactly once in each repeat of each scheme.

Strict checks reject malformed/duplicate/out-of-range positions, incomplete
partitions, single-class folds, record or exact-feature overlap, forbidden holdout
IDs, repeated validation coverage and cross-center overlap in grouped designs.
All seven families use identical validated inner memberships within each search.

## Metrics and uncertainty

Record accuracy, balanced accuracy, precision, recall, specificity, F1, ROC-AUC,
Brier score, log loss and TN/FP/FN/TP. Balanced accuracy gives positive and negative
classes equal weight. No error-cost interpretation or clinical threshold validity
is established by this metric choice.

Report outer-fold means and population SD within each repeat, then descriptive
mean/SD/range across the three repeat means. In the site scheme, centers receive
equal weight. Pooled OOF confusion counts describe all 734 source rows per repeat;
pooled OOF AUC/probability losses combine separately fitted score scales and are
secondary. The mean of per-fold AUCs need not equal pooled OOF AUC.

Folds and repeats share records and training observations. SD/range are sensitivity
descriptions, not confidence intervals or significance tests. No best seed is
chosen, no repeated row is counted as a new patient, and no standard-error claim
is made by dividing fold SD by the square root of the fold count.

The [weakness-4 statistical layer](statistical_review.md) now adds 2,000 shared
record-weight resamples, nominal conditional case-resampling intervals and all
paired effects. It also reports approximate Nadeau–Bengio corrected source-fold
tests/intervals and four-center sign-flip sensitivity, with a single Holm family
covering 84 comparisons. These methods have different uncertainty scopes:
fixed-prediction percentiles omit refitting/site-sampling variance; corrected-t
intervals need working assumptions; four centers cannot reach two-sided p<0.05
with the 16-pattern sign-flip test. Shared training can violate sign assumptions.
Holm does not repair invalid input p-values, and pointwise intervals are not
simultaneous confidence bounds. Unconditional pipeline/new-center coverage and
fresh representative validation remain unestablished.

Stratified and site designs have different training sizes, prevalence/composition
and generalization targets; their gap cannot be attributed solely to site shift
or treated as a paired superiority test. These historical data and earlier
findings informed the research, so nested splitting does not remove all adaptive
research-history bias. Methodological background: [scikit-learn nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
and [cross-validation guidance](https://scikit-learn.org/stable/modules/cross_validation.html).

## Results and deployment distinction

The subsequent [controlled family-comparison review](model_comparison_review.md)
reconstructs each of the seven families from its already frozen inner-CV choices
on these same 27 outer partitions. It checks identical transformed training
inputs, records complete settings and compares all seven families plus dummy on
paired outer records. The [all-family results](../data/reports/model_comparison_review_v1/report.md)
remain descriptive: four unique configurations and shared folds do not establish
equal solver effort, equal optimization adequacy or universal superiority.
Ordered-grid endpoint diagnostics disclose limited coverage; no grid is expanded
or new deployment winner selected after inspecting those outer results.

The weakness-2 review's selected-procedure mean outer AUC is **0.8722** in stratified
source-mixture validation and **0.7888** in held-out-source-center validation.
Mean balanced accuracy is **0.8004** and **0.7233**, respectively. See the
[generated results](../data/reports/evaluation_review_v1/report.md) for ranges,
dummy comparisons and selection frequencies. These are evaluation-procedure
estimates, not the deployed pipeline's fresh external performance.

The active release's previously reported 184-row holdout accuracy **0.8315** and
AUC **0.9099** remain historical descriptive metrics. No new score on those 184
rows or the external cohort is calculated in the weakness-2 review. No active
model is selected or replaced using the new outer-fold tables.

## Fixed-incumbent calibration and threshold review

The [weakness-6 study](calibration_review.md) assesses calibration of the exact
incumbent specification separately from the seven-family selection procedure.
Five source-mixture folds and four excluded-center folds contain inner
raw/Sigmoid/Isotonic selection by Brier score, with a further local CV layer to
fit calibrators. Preprocessing is refitted throughout. Research thresholds are
chosen from inner OOF balanced accuracy before outer scoring. No new holdout or
external scores are calculated.

Fixed Sigmoid improves Brier/log loss in both designs, but the predeclared
inner-selected procedure fails the excluded-center log-loss safeguard. This
conditional historical result does not establish calibrated individual or
new-center probabilities. The deployed model and its uncalibrated API status
remain unchanged. Full memberships, frozen choices, scores, reliability bins,
threshold scans and reproducibility checks accompany the report.

## Explanation validity and sensitivity

The [weakness-7 audit](explanation_review.md) reuses the four saved fixed-incumbent
excluded-center pipelines without fitting new models. It measures explanation
stability on eight balanced excluded cases per center over nine reference/mask
seed combinations and one higher-budget comparison. Complete contributions
must reconstruct the model score. Full raw-column permutation on every excluded
source case supplies a distinct performance-based importance comparison.
No reused 184-row holdout or external outcomes enter the analysis.

The balanced 32-case panel is not a population importance estimate. Encoded-column
SHAP contributions summed by measurement are not exact raw-group Shapley values;
one-hot coalitions and feature dependence remain interpretation limits. Stability
pairs and permutation-repeat SD are descriptive, not independent uncertainty
bounds. The release's original training summary remains a separate frozen artifact.

## Feature representation and ablation study

The [weakness-8 review](feature_engineering_review.md) uses six feature variants
on identical nested memberships: raw inputs, all four inherited derived
variables and four leave-one-derived-variable-out representations. Each variant
has the same seven-family/four-configuration inner AUC search; a parallel fixed
AdaBoost control holds classifier settings constant. Joint feature/model choice
is made only from inner AUC before outer scoring. Derived values are computed
before fold-fitted imputation; unknown parents remain unknown at that step.

The complete joint procedure fails the predefined gate, with a small mixture
balanced-accuracy gain and an excluded-center loss. Ablation effects are paired
conditional procedure/representation contrasts, not causal feature effects.
No post-hoc outer-table winner is deployed, and no reused 184-row holdout or
external outcomes are scored. The active pipeline keeps its 13 original inputs.

## Demographic assessment and diagnostic-input scenarios

The [weakness-9 review](fairness_review.md) disaggregates existing fixed/raw and
selected/raw OOF predictions by sex, age, intersections and source center. It
retains empty/one-class cells and valid denominators. Shared case-weight draws
condition on observed center/target/sex/age counts; percentile bands do not
include refitting, new-center or adaptive-history uncertainty. No fairness
certification, causal conclusion or demographic threshold adjustment is made.

The [weakness-10 study](diagnostic_feature_review.md) compares six basic recorded
inputs, seven including rest ECG, eleven including exercise findings and all
thirteen. Full-input decisions/models are reused from weakness8; reduced tiers
have matching inner seven-family grids and fixed-incumbent controls. All tiers
use the same cases, train-only transforms and native decisions. The basic6
candidacy tolerance fails overall. Neither measurement chronology nor clinical
screening benefit is established. No reused holdout or external outcomes enter
these analyses and the active release remains unchanged.

## Status and reproducibility

The procedural part of weakness 2 is addressed: repeated nested selection,
site-specific assessment, separated split/estimator sensitivity, baseline,
strict membership checks, frozen artifacts and repeatable evidence. A genuinely
fresh representative cohort with compatible 13-input definitions remains
unavailable; scientific/clinical external confirmation is still pending.

```bash
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.evaluation_integrity
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.evaluation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.validate_evaluation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_evaluation_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m pytest tests/
```

Use the pinned dependency lock and source hashes. The review writes separate
artifacts without changing source data, prior reports or deployment. Regenerate
plots from saved results; they require no model fitting. The original upgraded
training/release reproduction remains documented in [multi-center training](multicenter_training.md).
