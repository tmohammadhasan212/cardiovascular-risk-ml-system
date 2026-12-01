# Explainable Heart Disease Classification

[![CI](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A retrospective study of seven machine-learning families on historical UCI heart-disease
cohorts, with a web demonstrator that explains model outputs using SHAP.
**Task:** classify recorded disease presence (`num > 0`) from 13 measurements;
no future-event horizon is defined. Author: [Mohammad Hasan Talebi](https://github.com/tmohammadhasan212).
The repository/package identifier `cardiovascular-risk-ml-system` is retained for
compatibility; the project, API and dashboard use the classification title above.

## Key results

<!-- headline:start -->
**Data:** 920 raw / 918 eligible records, 4 centers; 734 training / 184 reused holdout. [Release metadata](models/deployed/multicenter-app-1/metadata.json).

| Population / procedure | Metric | Saved estimate | Uncertainty / source |
| --- | --- | ---: | --- |
| Reused holdout / deployed AdaBoost | Accuracy | 0.8315 | No interval claimed; [metadata](models/deployed/multicenter-app-1/metadata.json) |
| Reused holdout / deployed AdaBoost | ROC-AUC | 0.9099 | No interval claimed; [metadata](models/deployed/multicenter-app-1/metadata.json) |
| Source mixture / nested logistic family | ROC-AUC | 0.8771 | 95% conditional [0.8534, 0.8997]; [intervals](data/reports/statistical_review_v1/conditional_metric_intervals.csv) |
| Excluded center / nested logistic family | ROC-AUC | 0.7875 | 95% conditional [0.7259, 0.8440]; [intervals](data/reports/statistical_review_v1/conditional_metric_intervals.csv) |
| Both nested designs / fitted dummy prior | ROC-AUC | 0.5000 | [repeat metrics](data/reports/evaluation_review_v1/repeat_metrics.csv) |

Intervals above use 2,000 paired, center/target-stratified case resamples of
fixed outer predictions, averaging folds then three repeats. They do not
include model refitting or uncertainty about future centers. The logistic
family is an illustrative reference, not a promoted deployment winner.
<!-- headline:end -->

The deployed model is AdaBoost (`multicenter-app-1`), with uncalibrated scores.
The table separates its reused holdout benchmark from nested family-selection
procedures; their populations and estimands differ. The figure shows family
procedures rather than a ranking of deployed models.

> **What this project does not claim:** clinical validation, pre-test screening,
> future cardiovascular-risk forecasting, or validation on a fresh representative
> cohort. These small historical diagnostic cohorts include diagnostic-test findings.
> The application is an academic research demonstration.

## Research investigations

“Delivered” below means an analysis or software check exists. Adoption gates
apply only to candidate changes; there is no meaningful single pass count across
these different questions. Frozen plans were in-repository exploratory freezes,
not confirmatory preregistrations. [Detailed study history](docs/studies.md).

| Study | Question | Criterion / scope | Outcome | Evidence |
| --- | --- | --- | --- | --- |
| Data and generalization | Can broader data and bounded error studies improve transfer? | Candidate-specific source-center adoption gates | Not met; 918 eligible records, fresh validation still needed | [Data](docs/phase_01_validation.md), [stopping review](docs/native_missingness_and_stopping.md) |
| Evaluation stability | How sensitive is selection to splits and seeds? | Training-only nested membership and stability checks | Delivered; generalization remains limited | [Evaluation](docs/evaluation_review.md) |
| Controlled model comparison | How do seven families compare on matched folds? | Same folds, preprocessing and four configurations per family | Delivered; no universal winner established | [Comparison](docs/model_comparison_review.md) |
| Statistical uncertainty | Which paired differences survive correction? | Conditional intervals; one Holm family for exploratory tests | No adjusted center-level differences; six mixture AUC findings | [Statistics](docs/statistical_review.md) |
| Task definition | What does the target and score mean? | Consistent recorded-presence target and uncalibrated-score semantics | Delivered; no prospective claim | [Definition](docs/problem_definition.md) |
| Calibration and thresholds | Should calibrated scores replace raw scores? | Brier improvement and log-loss safeguards across designs | Adoption gate not met; raw model retained | [Calibration](docs/calibration_review.md) |
| Explanation robustness | Are model attributions reproducible and reconstructive? | Seed isolation, reconstruction and strict runtime checks | Checks delivered; SHAP remains associational | [Explanations](docs/explanation_review.md) |
| Feature engineering | Do derived inputs improve the complete selection procedure? | Predeclared balanced-accuracy improvement and safeguards | Adoption gate not met | [Features](docs/feature_engineering_review.md) |
| Demographic assessment | How do errors vary across recorded groups? | Exhaustive group denominators and conditional intervals; no fairness-certification gate | Delivered; disparities remain | [Demographics](docs/fairness_review.md) |
| Diagnostic information | Can six basic inputs replace all thirteen? | At most 0.02 loss in balanced accuracy, AUC and recall in both designs | Overall research gate not met | [Input tiers](docs/diagnostic_feature_review.md) |

![Nested family-procedure AUC with conditional intervals](docs/assets/family_auc.png)

*Three repeats of nested source-mixture and excluded-source-center validation on
734 source-training records. Points average outer folds then repeats; bars are
nominal pointwise 95% percentile intervals from 2,000 shared, center/target-stratified
case resamples of fixed predictions. They exclude refitting, new-center and adaptive
research-history uncertainty. Generated from [saved intervals](data/reports/statistical_review_v1/conditional_metric_intervals.csv);
[method and limits](docs/statistical_review.md).*

## Reproduce the headline

Python 3.12 and the locked environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-phase1.lock.txt
make reproduce-headline
make check-headline
```

This rebuilds the table and figure from saved artifacts, without training or new
holdout scoring. Expected runtime: seconds after dependencies are installed;
see [measured verification and scope](docs/repository_review.md).
CI checks for drift on a clean checkout and publishes the actual test count in
its run summary and downloadable `quality-reports/tests.xml`.
[CI workflow](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/actions/workflows/ci.yml),
[full setup and study commands](docs/getting_started.md), [scientific report](docs/research_report.md).

## Application demo and engineering

```bash
uvicorn app.main:app --reload --port 8000
```

Open [the dashboard](http://localhost:8000). The checked-in model supports prediction
and SHAP without retraining. History is disabled by default; saving requires
explicit operator setup, authorization and opt-in per request. Use synthetic inputs.
Docker: `docker compose up --build`.
[Architecture](docs/architecture.md), [API](docs/api.md), [privacy](docs/security_privacy.md),
[operations and handover](docs/final_handover.md), [all documentation](docs/README.md).

## Limitations and lessons from the evidence

Four historical centers, substantial missingness and overlapping development
history limit inference. The 184-record benchmark was reused; the separate
three-feature external study does not validate the live 13-input model. More
same-data tuning has not established a useful replacement or an accuracy ceiling.

The documented studies suggest planning compatible external data earlier,
separating tuning from evaluation, stating adoption gates before each experiment,
and retaining negative results. Better probability losses alone did not justify
promoting the selected calibration procedure. These are evidence-based project
lessons; the author's personal reflections and oral mastery remain to be confirmed.
[Interview preparation notes](docs/defense_notes.md).

## Authorship and tools

Repository metadata identifies Mohammad Hasan Talebi as the author. AI assistants
(ChatGPT/Codex) assisted with code changes, documentation, review and automated
verification during the improvement work. Passing automated checks does not
establish personal understanding or independent human verification. A detailed
account of the author's own design decisions, checks and reflections is pending
author confirmation. [Authorship status](docs/authorship.md).

## Release, licence and citation

Stable software: [v2.3.0](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/releases/tag/v2.3.0),
commit [`7bc502d14ba5a9675c733e8b472cd5a51e362d72`](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/commit/7bc502d14ba5a9675c733e8b472cd5a51e362d72).
This documentation revision follows that release; it does not change frozen
results or model weights. [Changelog](CHANGELOG.md), [software citation](CITATION.cff).

Code is [MIT licensed](LICENSE). Data retain their own terms: UCI currently lists
[Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); MIT does not relicense it.
Dataset citation: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
*Heart Disease* [Dataset]. UCI Machine Learning Repository.
[DOI: 10.24432/C52P4X](https://doi.org/10.24432/C52P4X).
[Data dictionary and provenance](data/README.md), [historical artifact index](archive/README.md).
