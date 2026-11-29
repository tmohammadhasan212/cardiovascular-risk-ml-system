# Explainable Heart Disease Classification

Current scientific report — retrospective UCI benchmark and research web system.
This report supersedes the original Cleveland-only thesis narrative for current
results. Detailed immutable experiment outputs remain linked below.
The [cross-study numerical reconciliation](documentation_audit.md) distinguishes
three-repeat summaries, matched single-seed studies and historical release metrics.

## Research problem

The project compares seven machine-learning family selection procedures for
binary classification of disease presence recorded in historical UCI cohorts.
The [official target](https://archive.ics.uci.edu/dataset/45/heart+disease) is mapped
from `num = 0` to absence (0), and `num` in 1–4 to presence (1). No future-event
horizon is defined. The model class estimates the recorded label; it is neither
a clinical diagnosis nor an incident cardiovascular-risk estimate.

The primary question is how family selection performs under nested validation
of the source mixture and transfer to an excluded source center, including
uncertainty and feature associations. Secondary questions address paired family
comparisons, split/estimator sensitivity and local/global SHAP explanations.
The [task contract](problem_definition.md) and [domain glossary](../CONTEXT.md)
define the terminology shared by the application and report.

## Data and preprocessing

Four UCI centers provide 920 raw rows and 918 eligible records after the pinned
quality/duplicate policy. The fixed combined split contains 734 training rows
and 184 previously evaluated holdout rows. Cleveland's original 303 records are
part of the expanded source population, not a new independent cohort. Exact
feature separation is checked, but unavailable patient identifiers prevent proof
of patient independence. Site-dependent missingness remains substantial.

The 13 UCI-coded predictors include diagnostic-test findings. This limits use as
a pre-test screen. Median/mode imputation, numeric scaling and categorical
encoding are fitted within each training fold. Source/record identifiers and
target columns are excluded. The live API requires all 13 measurements and does
not permit unknown measurements to be supplied as zero. See the current
[data dictionary](../data/README.md) and [methodology](methodology.md).

Candidate external sources are separate: Statlog overlaps the existing cohort;
the source-distinct 303-record Z-Alizadeh Sani cohort has a different schema.
Only an age/sex/fbs research model was assessed there. That experiment does not
validate the deployed 13-feature model. See [the acquisition audit](external_data_acquisition.md)
and [shared-feature experiment](shared_features_external_validation.md).

## Comparison and evaluation design

Logistic regression, KNN, decision tree, random forest, SVM, AdaBoost and gradient
boosting each receive four frozen configurations. Inner validation chooses by
mean AUC, with fixed tie handling. Fresh pipelines are fitted inside each fold.
A fitted prior dummy provides a baseline. Native classifier decisions define
errors; class is not inferred from the rounded positive score.

The [evaluation review](evaluation_review.md) contains 27 nested outer evaluations:
15 target-stratified folds over three split seeds and 12 excluded-center folds
over three estimator seeds. These are overlapping evaluations of the same 734
source cases, not additional patients. The [controlled comparison](model_comparison_review.md)
reconstructs every family's frozen inner choice on identical outer partitions
and transformed inputs. Equal grid size is not equal optimization adequacy or
CPU effort. No deployment winner is selected after viewing outer results.

Report accuracy, balanced accuracy, precision, recall, specificity, F1, AUC,
Brier score, log loss and confusion counts. Fold/repeat SD describes sensitivity;
it is not an independent-observation confidence interval. Pooled scores from
separately fitted models are secondary to the documented fold-mean estimand.

## Results and interpretation

| Population/procedure | AUC | Balanced accuracy / accuracy |
| --- | ---: | --- |
| Nested selected procedure, stratified source mixture | 0.8722 | Balanced accuracy 0.8004 |
| Nested selected procedure, excluded source center | 0.7888 | Balanced accuracy 0.7233 |
| Active AdaBoost, historical reused 184-row holdout | 0.9099 | Accuracy 0.8315 |

The first two rows describe model-selection procedures. The third is a previously
reported active-release benchmark, not fresh external validation. They differ in
population, training size and estimand and do not form a paired superiority test.
The historical active-release holdout has 18 false positives and 13 false
negatives. These counts were not recomputed for the task-definition change.

Missingness/error, targeted-threshold and native-missingness studies did not
pass their predefined improvement criteria. The active release remains AdaBoost
`multicenter-app-1`. Further open-ended tuning on these historical sources is
paused. This is evidence against continuing those specific experiments, not
proof that predictive performance has reached an absolute ceiling. See
[missingness study](missingness_error_reduction.md), [targeted study](targeted_error_reduction.md)
and [stopping review](native_missingness_and_stopping.md).

## Feature-engineering evidence

The [weakness-8 study](feature_engineering_review.md) integrates the four existing
mathematical candidates into separate research pipelines and adds controlled
ablations. Six representations share seven-family/four-configuration nested
selection; a fixed AdaBoost track separates representation changes from family
reoptimization. Missing-age flags now remain missing before fold-fitted imputation.
The names do not establish validated clinical indexes or a guideline age cutpoint.

Joint inner feature/model selection changes mixture balanced accuracy from
0.8069 to 0.8097 but excluded-center balanced accuracy from 0.7201 to 0.6962.
It fails the predefined improvement gate. Fixed AdaBoost also has mixed effects
across designs. All contrasts are conditional/descriptive; no new release,
full-source refit, historical-holdout score or external evaluation is produced.
The active model remains the original 13-measurement pipeline.

## Statistical evidence

The [statistical review](statistical_review.md) analyzes saved paired predictions
without refitting: 2,000 shared case-weight resamples, approximate overlap-corrected
source comparisons, four-center sign-flip sensitivity and one Holm family of 84
comparisons. Case resamples condition on fitted predictions, observed strata,
selections and centers. They omit refitting/new-center uncertainty.

For illustration, the logistic family has source-mixture AUC 0.8771 with a nominal
conditional interval [0.8534, 0.8997]; excluded-center AUC is 0.7875 with
[0.7259, 0.8440]. These are fixed-grid family-procedure summaries, not fresh
performance bounds for deployed AdaBoost. Six Holm-adjusted AUC differences
involve the decision-tree procedure in the source-mixture design. They do not
establish a new-center winner. Four centers cannot yield two-sided p < 0.05 in
the 16-pattern sign-flip test; shared training further limits its assumptions.
The frozen plan followed earlier descriptive findings and is exploratory.

## Calibration and threshold assessment

The [weakness-6 review](calibration_review.md) isolates calibration of the fixed
AdaBoost specification in nine source-only nested outer evaluations, with
additional internal CV for calibrator fitting. Fixed Sigmoid lowers mixture
Brier from 0.1743 to 0.1411 and excluded-center Brier from 0.2013 to 0.1907;
log loss also improves in both observed designs. Isotonic is an exploratory
small-sample comparator and introduces tied/extreme scores.

The predeclared procedure selects calibration by inner Brier. Its excluded-center
log loss rises from 0.5923 to 0.7219 after one outer training population chooses
Isotonic. It therefore fails the overall acceptance safeguard despite improved
Brier. Inner-selected thresholds trade false positives against false negatives
and do not produce universal error reduction. The active model, task calibration
status and old reports remain unchanged; no new holdout or external evaluation
is performed. Clinical/fresh-center probability calibration remains unestablished.

## Explainability and application

FastAPI serves the packaged 13-input pipeline with training-only SHAP background.
Local Kernel SHAP contributions reconstruct the unrounded model output relative
to the training reference; the global summary uses training records. Contributions
are model associations, not causal determinants or protective effects.

Application 2.2.0 does not save submissions by default. History reads/exports
and explicit saves require configured operator authorization; see the
[privacy contract](security_privacy.md). This access change does not change
the model or scientific evidence.

The interface presents the native class and an uncalibrated **model score / 100**
separately. Display bands use historical 0.35/0.65 cutoffs without clinical
validation. `task_id`, target timeframe, null prediction horizon and calibration
status are explicit API fields. Legacy score/tier fields and original history
values remain compatible; old unverified rows are labelled. See [API](api.md),
[architecture](architecture.md) and [task migration](problem_definition.md).

The [weakness-7 explanation audit](explanation_review.md) now rejects malformed,
nonfinite or nonreconstructing explanations at runtime and removes silent
impurity fallback. Kernel sampling is reproducible with RNG restoration. A
source-only balanced 32-case held-out-center panel yields 320 validated
explanations, maximum reconstruction residual 1.11e-16 and median case-median
top-three overlap 0.75 across reference/mask changes. Reference sensitivity
exceeds mask-seed sensitivity here. Held-out raw-column permutation covers all
734 source cases; its AUC-drop ranking correlations with panel SHAP range
0.2338–0.6853 across centers. The estimands and populations differ; there is no
causal or clinical explanation guarantee. Encoded-column aggregation preserves
additivity but does not implement exact dependence-aware group Shapley values.

## Demographic disparities and information availability

The [weakness-9 assessment](fairness_review.md) adds sex/age/intersection and
center-specific metrics to saved full-input OOF predictions. Explicit sparse
cells and conditional case-resampling intervals expose limited support.
Excluded-center fixed-incumbent recall is 0.7381 for recorded sex0 versus 0.8269
for sex1; specificity is 0.8103 versus 0.5991. These describe source-case
performance differences, not causal discrimination or certified fairness.
Shared fitting, fixed stratum counts, historical labels and center composition
limit the interval interpretation.

The [weakness-10 comparison](diagnostic_feature_review.md) tests 6/7/11/13-input
information scenarios on the same nested folds. Basic6 selected-procedure
mixture balanced accuracy is 0.7729 versus full13 0.8069, with AUC 0.8358 versus
0.8701. Excluded-center losses are smaller, but the basic6 candidacy gate fails
overall. Advanced-input value is not monotone across every metric or center;
paired fixed/retuned controls and missingness are reported. No measurement-timing,
clinical screening or prospective validity claim follows. The active 13-input
release and uncalibrated score interpretation remain unchanged.

## Limitations and next scientific requirement

Historical small cohorts, missing measurements, limited center diversity,
unavailable patient identifiers and adaptive reuse of benchmarks constrain
claims. Nested evaluation and conditional statistics improve auditability but
cannot remove all research-history bias. Uncalibrated scores do not establish
personal disease probabilities. Diagnostic findings among predictors restrict
screening claims. Clinical usefulness, prospective validity and unconditional
new-center performance remain unestablished.

A fresh representative cohort with compatible definitions for all 13 predictors
is the next data requirement. Any new endpoint, calibration or treatment-use
claim requires its own specified task and validation. This report introduces no
new fitting, holdout scoring or predictive improvement claim.

## Reproducibility and artifact status

Use `requirements-phase1.lock.txt` and the commands in [methodology](methodology.md).
Frozen plans, memberships, predictions, hashes, statistical tables and validators
are retained under `experiments/` and `data/reports/`. Task-definition regression
evidence is under `data/reports/problem_definition_v1/`.

The original Word thesis and its generator remain historical Cleveland-era
artifacts. They have not been regenerated with current results; the current
scientific account is this report and the [updated thesis outline](../thesis/thesis_structure_and_draft.md).
