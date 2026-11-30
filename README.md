# Explainable Heart Disease Classification

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Project Type:** Bachelor's Final Graduation Project — Scientific Machine Learning & Web/Data-Intensive Software Engineering  
> **Author:** Mohammad Hasan Talebi ([@tmohammadhasan212](https://github.com/tmohammadhasan212))

---

## Stable delivery

Final software release: **2.3.0**. Start with the [handover report](docs/final_handover.md)
for verified results, operating instructions, known limits and completion scope.
The research demonstrator stabilization phase is closed; feature additions are
separate future work. Clinical/independent validation remains unestablished.

## Automated checks

Automated checks are defined in [CI and local quality gates](docs/ci.md): tests,
research-document consistency, tracked-file secret checks, Docker smoke tests and
real Chromium desktop/mobile user flows.
Origin is connected and hosted checks are active on main and review branches. The main
branch requires `CI required`; see that guide and
[pull request 1](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/pull/1).

Saved-request replay and recovery are documented in [idempotency and backups](docs/idempotency_backup.md).

Runtime resilience is documented in [runtime reliability](docs/runtime_reliability.md).

## Private history and demo defaults

Application 2.3.0 does not save submissions by default. Use synthetic examples.
Private history requires explicit server configuration and operator authorization;
each save additionally requires `persist=true` or the unlocked dashboard's save
checkbox. Existing history is preserved and inaccessible while disabled.
See [security/privacy setup and limits](docs/security_privacy.md). The interface
and scientific model outputs keep the same 13-input research contract.

## Multi-center research extension (Phase 1)

The original application and its Cleveland model artifacts are retained. A separate
research path loads all four official UCI cohorts (920 raw records), records data
provenance, audits missing/invalid values, handles exact duplicate feature vectors,
and builds combined and leave-one-site-out partitions.

```bash
python -m src.data.download
python -m src.data.prepare
python -m src.models.multicenter
python -m src.models.train --dataset multicenter
```

See [the Phase 1 protocol](docs/phase_01_data_upgrade.md) and the generated
[data quality report](data/reports/data_quality.md), plus
[validation results](docs/phase_01_validation.md). Reference experiments use a
fixed logistic regression and write separate reports; they do not replace the
deployed model or establish clinical validity. `requirements-phase1.lock.txt`
records the tested environment. A recovery archive of the downloaded original
project is stored at `data/reports/original_project.tar.gz`.

The [multi-center training protocol](docs/multicenter_training.md) extends this
with equal-budget tuning of all seven families, training-only nested validation,
and held-out-site validation. See the generated
[seven-model comparison](data/reports/model_selection/comparison.md). Artifacts
are saved under `models/multicenter/`. The application now serves the packaged
AdaBoost release at `models/deployed/multicenter-app-1/`, with a versioned UCI
input contract and training-only SHAP background. See the
[application migration](docs/application_migration.md) and [API contract](docs/api.md).

An [external-source acquisition audit](docs/external_data_acquisition.md) adds
checksum-pinned candidate sources separately: all 270 Statlog rows overlap the
existing cohort; 303 Z-Alizadeh Sani records have a different predictor schema
and are retained as candidates, not pooled into training. The active cohort
therefore remains 918 records. Reproduce with the optional
`requirements-external-data.txt` and `python -m src.data.external --download`.

The subsequent [three-feature external assessment](docs/shared_features_external_validation.md)
fits only age/sex/fbs on the fixed 734 source training rows and evaluates the
frozen source-selected model on the 303-record external cohort. Run
`python -m src.models.external_validation`; this is a separate research artifact,
not evaluation or replacement of the active 13-feature model.

A [source-only missingness/error study](docs/missingness_error_reduction.md)
compares 13/11 predictors, three imputation strategies, class-weight tuning,
recalibration and threshold choice using nested source-site validation. Run
`python -m src.models.missingness_study`. Its primary balanced-accuracy result
did not improve; the candidate remains a separate research artifact and the
active model is retained.

A [targeted follow-up error study](docs/targeted_error_reduction.md) audits
source-only incumbent errors, includes the exact active AdaBoost configuration,
and jointly selects among 48 model configurations and 21 thresholds inside
source-center validation. Its predefined improvement criterion also failed;
the active model is retained. The 13 reused-holdout false negatives are documented
after freezing the final research choice.

A [native-missingness study and stopping review](docs/native_missingness_and_stopping.md)
adds histogram boosting with direct handling of partially missing measurements,
source-only learning curves and a predeclared holdout gate. The improvement gate
failed, so the reused holdout was not scored. Further unbounded tuning on the
same historical data is paused in favor of compatible, more complete data and
fresh validation; this is not proof of an accuracy ceiling.

The [weakness-2 evaluation review](docs/evaluation_review.md) audits historical
populations and adds 27 nested outer evaluations: three stratified split seeds
and three estimator seeds on fixed held-out-center folds. It includes a fitted
dummy baseline, strict membership checks and per-record decision stability.
The reused 184-row holdout and external cohort are not scored. See the
[current methodology](docs/methodology.md); a fresh representative 13-feature
validation cohort is still needed.

The [weakness-3 model-comparison review](docs/model_comparison_review.md)
reconstructs every family's frozen inner-CV choice on those same 27 partitions,
checks identical preprocessed inputs, and reports all seven families plus dummy
on paired outer records. Budgets, fixed parameters, ordered-grid endpoint hits
and timing limits are explicit. This completes a controlled fixed-grid comparison;
equal CPU effort or equal optimization adequacy is not claimed, and no new
deployment winner is selected from the outer tables.

The [weakness-4 statistical review](docs/statistical_review.md) analyzes saved
OOF predictions without refitting: 2,000 paired record resamples, conditional
metric/effect intervals, approximate overlap-corrected source comparisons and
four-center sign-flip sensitivity with one Holm family. Six adjusted AUC
differences concern the decision-tree procedure in the mixed-source design;
none establish a new-center winner. Conditional intervals are not unconditional
pipeline confidence bounds, and the active model remains unchanged.

The [weakness-5 task-definition update](docs/problem_definition.md) aligns the
project title, research question, dashboard, API and current scientific report.
The interface distinguishes native class from model score / 100; explicit task,
timeframe and calibration fields accompany predictions. Legacy API fields and
stored history remain compatible. This changes interpretation, not model accuracy.

The [weakness-6 calibration review](docs/calibration_review.md) isolates raw,
Sigmoid and Isotonic calibration of the fixed incumbent in nine source-only
nested outer evaluations. Fixed Sigmoid improves Brier/log loss in both observed
designs, but the inner-selected procedure fails the predeclared log-loss safeguard
on excluded centers. Threshold/error tradeoffs and reliability plots are retained;
the active release remains uncalibrated and unchanged.

The [weakness-7 explanation review](docs/explanation_review.md) adds strict
runtime SHAP validation, reproducible RNG-isolated sampling and no impurity
fallback. A balanced 32-case source-only panel yields 320 complete explanations;
full held-out-center permutation importance covers the 734 source cases. Stability,
beeswarm/waterfall plots and interpretation limits accompany the results.
Prediction numbers and deployment artifacts remain unchanged.

The [weakness-8 feature-engineering review](docs/feature_engineering_review.md)
compares raw inputs, all four inherited derived features and four individual
ablations in source-only nested evaluation. It combines seven-family retuning
with a fixed-incumbent control and inner joint feature/model choice. Missing-age
flags are corrected. The joint procedure fails its predefined improvement gate;
the active 13-input model remains unchanged.

The [weakness-9 demographic review](docs/fairness_review.md) adds exhaustive
sex/age/center intersections, explicit denominators/sparse cells and 2,000 shared
conditional case-resampling draws on existing full-input OOF predictions.
Observed disparities remain; fairness or causal discrimination is not certified.
The [weakness-10 diagnostic-input study](docs/diagnostic_feature_review.md)
compares 6/7/11/13-input scenarios on identical nested folds, with retuned and
fixed-incumbent controls. The basic6 research gate fails overall; the active
13-input model and uncalibrated API remain unchanged.

For the reconciled ten-study result index and population-specific numbers, see
[the documentation audit](docs/documentation_audit.md). Study test counts are
historical snapshots; the latest full suite recorded **272 passing tests**.

## 1. Project Overview & Research Motivation

This project studies binary classification of disease-presence labels recorded in
historical UCI cohorts and delivers a research web demonstrator. UCI `num = 0`
maps to absence; `num` in 1–4 maps to presence. No future-event horizon is defined.
The 13 predictors include diagnostic-test findings; the application is not a
validated pre-test screening system. Scores are uncalibrated model outputs.

**Primary research question:** How do seven machine-learning family selection
procedures classify recorded disease labels under nested source-mixture and
held-out-source-center validation, and what uncertainty and feature associations
accompany those outputs?

Secondary questions concern controlled family comparisons, split/estimator
sensitivity, transfer to excluded source centers and SHAP model associations.
See the [current scientific report](docs/research_report.md),
[task definition and compatibility](docs/problem_definition.md),
[domain glossary](CONTEXT.md) and [current thesis outline](thesis/thesis_structure_and_draft.md).
The original Word thesis/builder remain [explicitly historical](thesis/README.md).

> **⚠️ Medical Disclaimer:** This system is an academic machine-learning research prototype. It does not provide medical diagnoses, treatment decisions, or clinical recommendations.

---

## 2. Key Features

- **Leakage-Free Preprocessing**: Scikit-learn `ColumnTransformer` with median imputation for continuous features, mode imputation for categorical attributes, and standard scaling learned strictly from training data.
- **7-Model Systematic Comparison**:
  1. *Logistic Regression* (Linear Baseline)
  2. *K-Nearest Neighbors (KNN)* (Instance/Distance-based)
  3. *Decision Tree* (Non-linear rule-based)
  4. *Random Forest* (Bagging Ensemble)
  5. *Support Vector Machine (SVM)* (Kernel-based)
  6. *AdaBoost* (Sequential Adaptive Boosting)
  7. *Gradient Boosting* (Gradient Boosting Decision Trees)
- **Evaluation**: Repeated nested selection, held-out-source-center assessment, dummy baseline and split/estimator sensitivity, with recorded memberships and explicit reused-benchmark limits. Metrics include accuracy, balanced accuracy, precision, recall, specificity, F1, ROC-AUC and probability losses; see the current methodology.
- **Explainable AI (SHAP)**:
  - *Global Feature Importance*: Summary of model associations across training records.
  - *Local Patient Attribution*: Grouped model-output contributions showing how recorded inputs raise or lower the score relative to a training-only reference.
- **Data-Intensive Web Backend**:
  - FastAPI REST API with Pydantic v2 validation.
  - SQLAlchemy ORM with optional private history. Local and bundled Docker deployments use **SQLite**; other database backends require their own driver, configuration and verification.
  - Opt-in operator-protected history, filtering, deletion and authenticated CSV export.
- **Interactive Web Interface**: Clean single-page application with clinical form presets, separate native class and model-score gauge, SHAP attribution visualizations, prediction history, and scientific analytics dashboard.

---

## 3. System Architecture

```text
                    ┌───────────────────────────────────────────┐
                    │          Web Client / Dashboard           │
                    │  (Recorded Inputs, Model Score, XAI, History) │
                    └─────────────────────┬─────────────────────┘
                                          │ HTTP / REST JSON
                                          ▼
                    ┌───────────────────────────────────────────┐
                    │               FastAPI API                 │
                    │    Validation (Pydantic v2) & Routers     │
                    │   /predict  •  /history  •  /model-info   │
                    └──────────┬──────────────────┬─────────────┘
                               │                  │
                ┌──────────────┴──────────┐       │
                ▼                         ▼       ▼
       ┌──────────────────┐    ┌─────────────────────┐
       │   ML Pipeline    │    │  Database (SQL)     │
       │  Preprocessor +  │    │  PredictionRecord   │
       │  Trained Model   │    │  ModelVersion       │
       └────────┬─────────┘    │  (SQLite/Postgres)  │
                │              └─────────────────────┘
                ▼
       ┌──────────────────┐
       │  Explainable AI  │
       │  (SHAP Engine)   │
       └──────────────────┘
```

---

## 4. Repository Structure

```text
cardiovascular-risk-ml-system/
├── data/
│   ├── raw/
│   │   └── heart_disease.csv       # Benchmark UCI Cleveland dataset (303 records)
│   ├── processed/                  # Processed cache
│   └── README.md                   # Current UCI data dictionary and population roles
├── src/
│   ├── config.py                   # Central settings, schema & hyperparameter config
│   ├── data/
│   │   ├── loading.py              # Ingestion, validation, stratified train/test split
│   │   └── preprocessing.py        # ColumnTransformer pipeline
│   ├── features/
│   │   └── engineering.py          # Clinical derived feature engineering transformer
│   └── models/
│       ├── train.py                # Automated 7-model training & grid tuning CLI
│       ├── evaluate.py             # Multi-metric evaluation and curve calculation
│       ├── predict.py              # Inference service
│       └── interpret.py            # Global and local SHAP explainability service
├── app/
│   ├── main.py                     # FastAPI application factory & lifespan
│   ├── api/
│   │   ├── routes_prediction.py    # Prediction & batch endpoints
│   │   ├── routes_history.py       # Persistence, filtering, and CSV export
│   │   └── routes_analytics.py     # Evaluation metrics and model metadata
│   ├── schemas/
│   │   └── prediction.py           # Pydantic v2 request/response schemas
│   ├── database/
│   │   ├── connection.py           # SQLAlchemy engine & session factory
│   │   ├── models.py               # ORM tables: PredictionRecord, ModelVersion
│   │   └── repository.py           # Database CRUD abstraction
│   ├── services/
│   │   ├── prediction_service.py   # High-level prediction orchestrator
│   │   └── explanation_service.py  # Local SHAP breakdown wrapper
│   ├── templates/
│   │   └── index.html              # Multi-tab modern web dashboard
│   └── static/
│       ├── css/styles.css          # Health-tech clean UI styling
│       └── js/app.js               # Reactive asynchronous client logic
├── models/
│   ├── best_model.joblib           # Preserved historical Cleveland pipeline
│   ├── model_metadata.json         # Historical Cleveland evaluation metadata
│   └── deployed/multicenter-app-1/ # Active versioned application release
├── tests/
│   ├── test_preprocessing.py       # Pipeline & leakage prevention tests
│   ├── test_models.py              # Training, inference, and SHAP tests
│   ├── test_api.py                 # FastAPI endpoint tests
│   ├── test_database.py            # Database CRUD and persistence tests
│   └── test_integration.py         # Full end-to-end user journey test
├── thesis/
│   ├── Cardiovascular_Risk_ML_System_Technical_Thesis.docx  # Historical Cleveland-era Word artifact
│   ├── build_thesis_docx.py                                 # Historical Word generator; not current report
│   └── thesis_structure_and_draft.md                        # Current thesis outline and report links
├── docs/
│   ├── architecture.md             # System design, data flow, ER diagram
│   ├── methodology.md              # Research question, experiment design, metrics
│   └── api.md                      # OpenAPI specification and sample payloads
├── notebooks/                      # Exploratory data analysis & experiments
├── Bachelor_Final_Project_Specification.md  # Original specification with historical-status notice
├── Dockerfile                      # Research application container image
├── docker-compose.yml              # Local API container + private SQLite volume
├── pyproject.toml                  # Build metadata & dependency definitions
├── requirements.txt                # Dependency ranges; tested pins in requirements-phase1.lock.txt
└── README.md                       # Main documentation
```

---

## 5. Quick Start & Installation

### Prerequisites
- Python 3.11 or 3.12
- Git
- (Optional) Docker & Docker Compose

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system.git
cd cardiovascular-risk-ml-system

# Create and activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements-phase1.lock.txt
```

### 2. Train the Machine Learning Pipeline

To audit evaluation and assess stability without changing the release or scoring
the reused holdout, run the [evaluation review](docs/evaluation_review.md):

```bash
python -m src.models.evaluation_review
python -m src.models.validate_evaluation_review
```

The checked-in application release can be served directly. To rebuild it, compare
all seven families with nested and held-out-site validation, then package the
combined winner with training-only SHAP data:

```bash
python -m src.models.train --dataset multicenter
python -m src.models.release
```

Stop the application before rebuilding release files. The historical Cleveland
procedure remains available with `python -m src.models.train --dataset cleveland`
and writes to `models/cleveland-retrained/` to protect the active release and original artifacts.
API clients must include `input_schema_version: "uci-heart-v1"`; see the
[input contract](docs/api.md) for UCI category codes.

### 3. Run the Automated Test Suite

```bash
pytest -v --cov=src --cov=app tests/
```

### 4. Launch the Web Application

```bash
uvicorn app.main:app --reload --port 8000
```

Open your browser at:
- **Web Dashboard**: [http://localhost:8000](http://localhost:8000)
- **Interactive API Documentation (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative API Docs (ReDoc)**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 6. Running with Docker Compose

To run the local research demo with SQLite and an optional private-history volume:

```bash
docker compose up --build
```

Access the service at [http://localhost:8000](http://localhost:8000). Compose binds the host port to loopback and disables storage by default; see the [private-history guide](docs/security_privacy.md).

---

## 7. License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
