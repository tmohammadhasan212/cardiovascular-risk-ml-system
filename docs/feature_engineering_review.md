# Weakness 8 — nested feature engineering and ablation study

> Evidence checkpoint: test counts and preserved-file counts on this page refer
> to this study’s saved run, not the latest project suite. See the
> [current documentation audit](documentation_audit.md) for cross-study status.

The feature-engineering investigation is implemented and complete. It evaluates
the original 13 measurements, all four existing derived candidates and four
leave-one-derived-feature-out variants. The predeclared complete selection
procedure **fails its improvement gate** in both designs. No derived features
are added to the active application; its model, prediction numbers and
uncalibrated status remain unchanged.

The protocol was committed as **c6ca1b6** before execution on 2026-11-27. It is
an exploratory in-repository freeze, not confirmatory preregistration. Prior
source results, model settings and formulas were already known.

## Existing code and corrected meaning

`ClinicalFeatureEngineer` already defined four mathematical representations but
was absent from the active training/release pipeline. It also turned missing
age into a zero age flag through a comparison with NaN. The transformer now
preserves missing parents as missing derived values, supports explicit subsets,
validates names/input shape, preserves input data and reports feature names.
Constructor defaults and historical feature names remain compatible.

| Candidate | Fixed inherited formula | Scientific interpretation |
| --- | --- | --- |
| `hr_max_ratio` | `thalach / clip(220-age, 40, 220)` | Approximate age-normalized achieved test heart rate |
| `bp_chol_product` | `trestbps * chol / 1000` | Exploratory multiplicative representation, not a validated stress index |
| `exang_oldpeak_interaction` | `exang * oldpeak` | Exploratory interaction of two recorded exercise findings, not a validated severity index |
| `age_risk_flag` | `1(age >= 60)`; missing if age missing | Inherited arbitrary cutpoint representation, not an AHA guideline or medical action threshold |

The 220-age approximation has population/individual limitations; it does not
measure a person's true maximum heart rate. The inherited clipping is a numerical
guard, not a physiological validation. We do not search alternative formulas or
cutpoints after inspecting these results. Background: [Tanaka et al.](https://pubmed.ncbi.nlm.nih.gov/11153730/)
and the [HERITAGE measured-heart-rate study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3935487/).

These deterministic candidates add no new measurements, people or outcome
information. They alter a learner's representation of existing inputs. Missing
parents leave missing derived values even when another multiplier is zero.
Engineering precedes imputation; numeric median and categorical mode are learned
only inside each training fit. The age flag is categorical; the other three
candidates are numeric. Empty training columns retain the existing imputer
fallback policy. Raw categorical codes and all 13 original inputs remain in
every variant. See [pipeline leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

## Design and controls

Use the pinned 734 source-training cases from the 918 eligible historical UCI
records. Five target-stratified outer folds (split seed 42) assess the historical
source mixture; four excluded-center folds assess transfer to each source center.
All supported estimator random states remain 42. Within each outer training
population, all six variants share identical three-fold inner memberships:
stratified folds for the mixture, excluded training centers for the site design.

**Selected track:** for each variant, compare seven model families with four
frozen configurations each, choosing parameters and family by mean inner AUC.
Thus each outer search assesses 6 × 7 × 4 = 168 combinations, with no grid
expansion. Equal configuration count does not imply equal CPU effort or equal
optimization adequacy. Native `predict` defines errors, including SVC's
potential difference from a probability threshold of 0.5.

**Fixed track:** clone the incumbent AdaBoost specification across all six
variants: 100 estimators, learning rate 0.5, default weak learner, random state
42. This separates fixed-classifier representation contrasts from family/
parameter reoptimization. It still conditions on that model, formulas and seed;
it does not identify causal or universal feature effects.

**Joint procedure:** select among the six training-only variant winners by
inner AUC. Near ties within 1e-12 prefer raw features, then protocol order. This
complete feature/family/parameter procedure is the primary gate comparator to
selected/raw; no new winner is chosen from outer tables.

All variants are fitted and their choices, memberships and 12 selected/fixed
pipelines saved before accessing the outer population for predictions/metrics.
Temporary preprocessing caches are removed from saved pipelines. The 184
historical holdout cases never enter fits, choices or scores. External outcomes
and external-performance reports are not parsed or used; historical preservation
checks only hash opaque bytes. No model calibration or threshold search occurs.

## Results and predefined decision

The research gate requires joint selection to gain at least 0.005 balanced
accuracy in **both** designs, lose at most 0.01 AUC and increase log loss by at
most 0.02. Those are exploratory research tolerances, not clinical utility
criteria. Even passing would not establish fresh-center validity or authorize
automatic release adoption.

| Design | Procedure/representation | Balanced accuracy | Accuracy | AUC | Log loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Source mixture | Retuned raw | 0.8069 | 0.8134 | 0.8701 | 0.4459 |
| Source mixture | Retuned all four | 0.7998 | 0.8052 | 0.8692 | 0.4723 |
| Source mixture | Inner joint selection | 0.8097 | 0.8161 | 0.8679 | 0.4700 |
| Source mixture | Fixed AdaBoost raw | 0.7995 | 0.8038 | 0.8742 | 0.5343 |
| Source mixture | Fixed AdaBoost all four | 0.8023 | 0.8065 | 0.8751 | 0.5350 |
| Excluded center | Retuned raw | 0.7201 | 0.7237 | 0.7852 | 0.5597 |
| Excluded center | Retuned all four | 0.6950 | 0.7007 | 0.7778 | 0.5836 |
| Excluded center | Inner joint selection | 0.6962 | 0.7061 | 0.7812 | 0.5684 |
| Excluded center | Fixed AdaBoost raw | 0.7303 | 0.7490 | 0.7863 | 0.5923 |
| Excluded center | Fixed AdaBoost all four | 0.7274 | 0.7523 | 0.7820 | 0.5882 |

Joint selection changes mixture balanced accuracy from **0.8069 to 0.8097**
(+0.28 percentage points), below the required +0.50 points. Mixture log loss
also rises by **0.0241**, above the allowed +0.02. Excluded-center balanced
accuracy falls from **0.7201 to 0.6962** (−2.39 points). Both design gates fail.
A small gain in one mixture metric is not accepted as general improvement.

Fixed AdaBoost's all-four variant changes mixture balanced accuracy from
0.7995 to 0.8023, but excluded-center balanced accuracy from 0.7303 to 0.7274.
It slightly increases ordinary accuracy in both designs while producing mixed
balanced-accuracy/AUC effects. That is not a consistent feature-set advantage.

Inner joint selection chooses raw in five of nine outer populations; the other
choices are all four once, no age flag once, no product once and no exercise
interaction once. These frequencies describe sensitivity, not votes from
independent studies. Each design repeatedly describes the same 734 cases.

![Source-only nested representation comparison](../data/reports/feature_engineering_review_v1/comparison.png)

## Paired ablations

The first contrast adds all four to raw inputs. The remaining contrasts compare
the full representation against removal of one derived variable. The table
shows mean paired **full minus comparison balanced accuracy**, in percentage
points. Positive values favor full; negative values favor the comparison.
Retuned contrasts include family/parameter changes; fixed contrasts hold the
classifier configuration fixed. There is no causal physiological interpretation.

| Contrast | Mixture, retuned | Excluded center, retuned | Mixture, fixed AdaBoost | Excluded center, fixed AdaBoost |
| --- | ---: | ---: | ---: | ---: |
| Full minus raw | -0.711 | -2.509 | +0.273 | -0.294 |
| Full minus no HR ratio | +0.111 | -2.193 | +0.148 | +0.005 |
| Full minus no BP×chol | +0.576 | -0.274 | +0.279 | -1.641 |
| Full minus no exercise interaction | -0.094 | -1.937 | +0.000 | +0.164 |
| Full minus no age flag | -0.067 | -1.685 | +0.000 | +0.000 |

Effects depend on the model and design. For example, the BP×chol representation
has a favorable mixture ablation contrast in the retuned track but an unfavorable
excluded-center contrast in fixed AdaBoost. The age flag has no measured fixed-
AdaBoost contrast here; that does not prove irrelevance for every learner or
future population. Do not select a new ablated deployment winner after seeing
these tables. All per-fold effects and error labels remain available.

![Dependent outer-fold ablation differences](../data/reports/feature_engineering_review_v1/ablations.png)

## Verification and artifact status

**228 tests pass**. New checks cover missing-parent propagation, negative ST
values, subset and feature-name behavior, unchanged inputs, invalid/duplicate
names and shapes, seven-family budgets, train-only fitting, shared inner
memberships, immutable decisions before outer scoring, serialization without
cache dependencies, training-only imputer statistics, and invariance to changed
outer labels. Tests use isolated databases and temporary model directories.

The standalone validator reloads/replays **108** saved pipelines, verifies
**1,512** grid configuration records and **162** variant-specific inner-fold
memberships, and reproduces **19,084** prediction rows. Six prespecified
first-fold model refits reproduce scores and native decisions. The fixed/raw
track reproduces the same-split incumbent predictions from the earlier
calibration review. The 19,084 rows are repeated stage/design descriptions of
734 source cases, not 19,084 patients.

All **433** protected historical model, data, report and thesis files retain
their hashes. No release was rebuilt. The original Word thesis remains
historical; the current scientific report and methodology link this study.

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.feature_engineering_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.models.validate_feature_engineering_review
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.models.plot_feature_engineering_review
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m pytest tests/
```

Artifacts are separate under `models/feature_engineering_review_v1/` and
`data/reports/feature_engineering_review_v1/`. Full inner grids, memberships and
selected families are in per-fold `selection.json`; bundles contain selected
and fixed models for every variant. CSVs retain outer scores, case-level errors,
fold SD, contrasts and joint-variant choices. The [generated report](../data/reports/feature_engineering_review_v1/report.md)
and [validation evidence](../data/reports/feature_engineering_review_v1/validation.json)
are reproducible from the frozen inputs.

## Limits and completion

This closes the missing controlled feature-engineering/ablation investigation;
it does not establish that these candidates should improve the live model.
Only one split/estimator seed, four historical centers, fixed formulas and a
bounded grid are tested. Existing data informed formulas, grids and research
history. Fold SD and paired differences are descriptive, not independent
confidence intervals or significance tests. Mixture and excluded-center designs
have different populations/training sizes and cannot isolate a causal site effect.

No new full-source model is fitted after examining the outer results. Future
adoption would need fresh compatible validation and explicit review of input,
calibration and explanation contracts for derived variables. The active release
keeps its original 13-input pipeline, historical metrics and uncalibrated score
meaning. These results justify retaining it rather than adding these four
candidates on the basis of the current experiment.
