# Architecture — Explainable Heart Disease Classification

The system is a retrospective research demonstrator for recorded UCI disease
labels, not a future-event risk calculator. [Task definition](problem_definition.md)
and `src/problem_definition.py` supply the canonical title, target, timeframe,
calibration status and display conventions; `CONTEXT.md` defines domain terms.

## Request and data flow

```mermaid
flowchart TD
    UI[Recorded measurements form] --> API[FastAPI validation: uci-heart-v1]
    API --> Service[Prediction service]
    Service --> Model[Packaged preprocessing and AdaBoost]
    Model --> Score[Native class and uncalibrated model score]
    Service --> SHAP[Training-reference Kernel SHAP]
    Score --> Response[Explicit task semantics and compatible legacy aliases]
    SHAP --> Response
    Response --> UI
    Service --> Save{Explicit save + authorized operator?}
    Save -->|History enabled| DB[(Private prediction history)]
    DB --> History[Versioned history, filters and CSV]
```

`app/main.py` loads the release during startup and initializes database tables
only when private history is enabled.
`src/models/predict.py` validates registered model semantics, expected predictors,
input contract, artifact hashes and training-only explanation background. The
active path is `models/deployed/multicenter-app-1/`, containing `model.joblib`,
`metadata.json` and `background.csv`. Original root model files are historical.

The 13 measured inputs include cp 1–4, slope 1–3 and thal 3/6/7 under
`uci-heart-v1`. All measurements are required; unknown values are not zero.
Training imputation does not imply null support in the API. See [API](api.md).

## Output and interface

The native classifier emits 0/1. `model_score` is an uncalibrated 0–1 model output;
UI formatting multiplies it by 100 and labels it **Model score / 100**. The class
is shown separately. Display bands retain 0.35/0.65 boundaries without clinical
validation. `prediction_horizon` is null and `target_timeframe` is
`recorded_assessment`. Local/global SHAP describes model associations on the
model-output scale, not causal or protective effects.

The existing single-page HTML/CSS/JavaScript application has classification,
history and research analytics tabs. Analytics distinguishes historical holdout
metrics, training-CV selection statistics and separately selected excluded-center
models. It does not present those sources as a fresh clinical validation.

## Persistence and compatibility

SQLite is the configured local and bundled Docker backend. Operator-mode
container persistence and volume permissions remain untested. SQLAlchemy can target
other backends through `DATABASE_URL`, but a compatible driver and separate
backend validation are required; PostgreSQL is not provided by Compose.
`PredictionRecord` retains its 13 measurement columns, `prediction`, `probability`,
`risk_tier`, `model_version`, ID and timestamp. No column migration or historical
row rewrite accompanies the semantic update. Existing database filenames remain
unchanged. Semantic response fields are derived at serialization time.

Only registered `multicenter-app-1` rows receive verified task labels. Older rows
retain original scores, tiers and encoding values and are labelled unverified.
New `score_band` filters map to stored legacy tier values; old filters still work.
CSV appends semantic columns to the original ordered columns. Cross-version score
averages are descriptive stored summaries. See [compatibility details](problem_definition.md).

## Research and release boundary

Research modules write separately versioned plans, memberships, predictions,
reports and model artifacts. Nested evaluation assesses selection procedures;
its outer tables do not automatically replace the served release. Deployment
packaging is explicit. The source-distinct external cohort supports only a
separate three-feature experiment, not the active model's full input contract.
See [methodology](methodology.md) and [release migration](application_migration.md).

Tests use isolated databases. The task-definition validator checks three
synthetic examples and preserved artifact hashes without scoring research
holdouts or changing the user's history. Prior reports remain frozen evidence.

## Privacy boundary (application 2.3.0)

Inference is public and non-persistent by default. Router-level authorization
protects every history operation and explicit persistence. Private-mode startup
requires a server key; history is one operator workspace. Batch saves use one
transaction. The browser keeps access in page memory and clears private history
on lock/reload. Default demo mode never initializes or queries history tables.
See [security/privacy architecture and operational limits](security_privacy.md).
