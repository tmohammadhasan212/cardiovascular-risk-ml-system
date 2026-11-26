# Web-Based Machine Learning System for Cardiovascular Risk Prediction and Analysis

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Project Type:** Bachelor's Final Graduation Project — Scientific Machine Learning & Web/Data-Intensive Software Engineering  
> **Author:** Mohammad Hasan Talebi ([@tmohammadhasan212](https://github.com/tmohammadhasan212))

---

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

## 1. Project Overview & Research Motivation

Cardiovascular diseases (CVDs) remain the leading cause of mortality worldwide. Early detection of clinical risk factors provides opportunities for preventive care. However, deploying machine learning in healthcare domains presents twin challenges: **predictive reliability** and **model explainability**.

This project establishes a reproducible, scientifically rigorous data-intensive web system that investigates:
1. **Primary Research Question:** *How do different machine-learning approaches perform for cardiovascular risk prediction, and which patient features contribute most to the resulting predictions?*
2. **Secondary Research Questions:**
   - How do linear baseline, distance-based, decision tree, and ensemble architectures compare across clinical evaluation metrics (Recall, Precision, F1, ROC-AUC)?
   - Can feature engineering based on physiological cardiovascular ratios improve discriminative power without data leakage?
   - How can local and global Explainable AI (XAI) using SHAP (SHapley Additive exPlanations) be integrated into a responsive web application to make individual risk predictions transparent to users?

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
  - *Global Feature Importance*: Summary of clinical determinants across the cohort.
  - *Local Patient Attribution*: Real-time waterfall contribution showing how specific clinical biomarkers push individual risk higher or lower relative to the baseline.
- **Data-Intensive Web Backend**:
  - FastAPI REST API with Pydantic v2 validation.
  - SQLAlchemy ORM with dual-database support: zero-configuration **SQLite** for instant local development and **PostgreSQL** for containerized deployments.
  - Prediction history tracking, filtering, deletion, and CSV export.
- **Interactive Web Interface**: Clean single-page application with clinical form presets, dynamic risk gauge, SHAP attribution visualizations, prediction history, and scientific analytics dashboard.

---

## 3. System Architecture

```text
                    ┌───────────────────────────────────────────┐
                    │          Web Client / Dashboard           │
                    │  (Patient Form, Risk Gauge, XAI, History) │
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
│   └── README.md                   # Data dictionary, clinical ranges, and license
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
│   ├── Cardiovascular_Risk_ML_System_Technical_Thesis.docx  # Complete academic thesis deliverable (.docx)
│   ├── build_thesis_docx.py                                 # Word document generator script (OMML math)
│   └── thesis_structure_and_draft.md                        # Academic thesis blueprint & chapter drafts
├── docs/
│   ├── architecture.md             # System design, data flow, ER diagram
│   ├── methodology.md              # Research question, experiment design, metrics
│   └── api.md                      # OpenAPI specification and sample payloads
├── notebooks/                      # Exploratory data analysis & experiments
├── Bachelor_Final_Project_Specification.md  # Complete project requirements & architecture specification
├── Dockerfile                      # Production container image
├── docker-compose.yml              # Container orchestration (API + PostgreSQL)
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

To run the application with PostgreSQL:

```bash
docker compose up --build
```

Access the service at [http://localhost:8000](http://localhost:8000).

---

## 7. License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
