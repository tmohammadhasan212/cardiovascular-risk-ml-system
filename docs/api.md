# REST API: Explainable Heart Disease Classification (application 2.3.0)

The application serves the packaged AdaBoost model `multicenter-app-1`. It was
selected using the 734-record combined training partition and evaluated on 184
combined test records. Scores estimate disease presence in a historical diagnostic
benchmark; they are uncalibrated and do not estimate future cardiovascular events.

Run `uvicorn app.main:app --reload --port 8000`, then open
[Swagger](http://localhost:8000/docs) or [ReDoc](http://localhost:8000/redoc).

## Input contract (breaking encoding migration)

Every prediction input must explicitly include
`"input_schema_version": "uci-heart-v1"`. Requests missing this field, using another
version, or using old UI codes return HTTP 422. No automatic guessing or recoding
is performed: several old and new values overlap but have different meanings.

| Feature | Accepted category codes |
| --- | --- |
| cp | 1 typical angina; 2 atypical; 3 non-anginal; 4 asymptomatic |
| slope | 1 upsloping; 2 flat; 3 downsloping |
| thal | 3 normal; 6 fixed defect; 7 reversible defect (thallium stress test) |
| sex, fbs, exang | 0 or 1 |
| restecg | 0 normal; 1 ST-T abnormality; 2 ventricular hypertrophy |
| ca | 0 through 3 |

All 13 measurements are required. Numeric values must be finite. Cholesterol must
be positive; zero is not a substitute for an unknown measurement. Negative
`oldpeak` is supported (-10 through 10). Other form/OpenAPI bounds are enforced.
Unknown tests cannot currently be submitted as null; training-set imputation does
not imply support for missing values in the application's persistence schema.

```json
{
  "input_schema_version": "uci-heart-v1",
  "age": 60,
  "sex": 1,
  "cp": 4,
  "trestbps": 140,
  "chol": 240,
  "fbs": 0,
  "restecg": 1,
  "thalach": 145,
  "exang": 1,
  "oldpeak": -1.0,
  "slope": 3,
  "ca": 1,
  "thal": 7
}
```

## Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Model readiness and application version |
| POST | `/api/v1/predict` | Public non-persisting prediction; explicit authorized save available |
| POST | `/api/v1/predict/batch?persist=false` | Sequential array prediction; optional authorized history writes (default false) |
| GET | `/api/v1/history` | Paginated history (`skip`, `limit`, optional `score_band`; deprecated `risk_tier`) |
| GET | `/api/v1/history/stats` | Aggregate stored-score statistics across versions |
| GET | `/api/v1/history/{id}` | Original input values and model/encoding version |
| DELETE | `/api/v1/history/{id}` | Delete a stored assessment |
| GET | `/api/v1/history/export/csv` | CSV including model and input encoding versions |
| GET | `/api/v1/analytics/problem-definition` | Canonical target mapping, task, timeframe, calibration status and research scope |
| GET | `/api/v1/analytics/model-info` | Active model identity, actual combined test metrics, cohort sizes and limitations |
| GET | `/api/v1/analytics/model-comparison` | Seven families' training-CV selection metrics |
| GET | `/api/v1/analytics/global-importance` | Model-output-scale Kernel SHAP summary on 32 training records |
| GET | `/api/v1/analytics/curves` | Active model's combined test ROC and PR curves |
| GET | `/api/v1/analytics/validation-summary` | Packaged release's historical nested summary and held-out-site experiments on reused source data |

## Predictions and explanations

Responses include `task_id=uci-heart-presence-v1`, `prediction` (0 disease absent, 1 disease present), `prediction_label`, `model_score`, `score_band`, `score_band_label`,
`score_calibrated=false`, `target_timeframe=recorded_assessment` and
`prediction_horizon=null`. `model_score` is an uncalibrated model output, not a
personal disease probability. Native class is not derived from rounded score.
The UI displays model score / 100. Responses retain deprecated `probability`
(rounded uncalibrated model score), `risk_tier`, `model_name`, `model_version`,
`input_schema_version`, explanation fields, and `id`/`created_at` (null unless explicitly saved).

The legacy field name `risk_tier` retains strings `Low Risk`, `Moderate Risk`,
`High Risk` for history/filter compatibility. They represent display score bands
at 0.35/0.65, not validated clinical risk categories. The UI labels them as score
bands; native classifier output is shown separately.

`explanation_status=available` means a sampled Kernel SHAP explanation in
**model-output units (0–1)**, referenced to 30 rows sampled only from the 734 training
records. `explanation_base_value` plus all 13 grouped feature contributions
reconstructs the unrounded model score to numerical tolerance. Contributions are
associations with the fitted model, not causal or protective effects. Identical input and release/configuration now give deterministic local
contributions using reference/mask seed 42 and 256 kernel samples. Changing the
reference or sampling configuration can still change explanations.

Use `explanation_score_units=model_output_0_to_1` and attribution
`score_direction` (`increases_score`, `decreases_score`, `neutral`). Legacy
`explanation_units=probability` and attribution `direction` names are deprecated
compatibility fields. Neither implies calibrated probability or causal effects.

If explanation calculation fails, the score is still returned with
`explanation_status=unavailable`, null method/units/base value, and an empty
attribution array. No placeholder attribution is presented as an explanation.

## History compatibility and research scope

Existing database rows are not rewritten. Newly packaged model versions identify
`uci-heart-v1`; previous rows are marked `legacy-unverified` and retain their
original numbers and model version. Cross-version aggregate scores are not a
performance comparison. No database schema alteration is required.

The held-out-site rows assess **separately selected models** and must not be read
as per-site performance of active AdaBoost. The seven-family comparison uses
training CV; the holdout has been reused in research and is not prospective
validation. See [application migration](application_migration.md) for release
provenance, checks, local Git history and rollback instructions.

## Additive compatibility details

`probability` equals `model_score` exactly; legacy tiers retain their original
strings. Bands are chosen on unrounded scores; history maps stored tier strings
to avoid changing bands at rounding boundaries. `score_band=low|middle|high`
filters history using the same stored bands as the legacy filter. Conflicting
new/old filters return 422. `model-info` embeds `problem_definition`.

Only explicitly registered `multicenter-app-1` history rows receive verified task
semantics. Other versions have null task/timeframe/calibration fields and
`Unverified legacy class`, retaining original inputs and outputs. History stats
add `low_score_count`, `middle_score_count`, `high_score_count` and
`mean_model_score` aliases without removing old keys.

CSV keeps the first 20 columns in their existing order, then appends `task_id`,
`prediction_label`, `model_score`, `score_band`, `score_band_label`,
`score_calibrated`, `target_timeframe`, `prediction_horizon`. The download filename
is `heart_disease_classifications.csv`. Clients that require an exact column
count/filename must adapt; existing column meanings/values remain available.
See [full task contract and limitations](problem_definition.md).

## Explanation integrity update

Runtime checks require finite contributions/reference, complete 13-feature
coverage and reconstruction of the unrounded model output within 1e-6, including
rounded wire contributions. Invalid output produces the existing unavailable
response with empty attributions and null explanation metadata; classification
and its score remain available. No impurity importance is substituted as SHAP.

The reference remains training-only. Contributions sum encoded-column SHAP by
original measurement; this preserves additivity but is not exact raw-group or
causal Shapley estimation. The existing global-importance endpoint retains the
release's frozen 32-training-case summary. The new held-out-center research
panel/permutation results are separate [audit artifacts](explanation_review.md).

## Privacy migration (2.2.0)

Both prediction endpoints now default to `persist=false`. To store a result,
private history must be explicitly enabled on the server and the caller must
send `Authorization: Bearer <operator-key>` plus `persist=true`. Merely supplying
a key never enables storage. Non-stored predictions return null ID/timestamp.
Every `/api/v1/history` endpoint, including stats, CSV and deletion, requires
operator authorization; disabled history returns 403 and missing/wrong credentials
return 401 when enabled. This is one operator workspace, not per-patient accounts.

Batch size defaults to 1–20. Authorized batch saves are atomic. Validation details
omit raw inputs; server failures omit private diagnostics. CORS defaults off,
and private responses are not cached. `/health` reports a real database check in
private mode, null when storage is disabled, and 503 for failed readiness.
See [configuration, compatibility and limits](security_privacy.md).

## Runtime failures and admission

Responses carry a server-generated `X-Request-ID`. Missing model and saturated
inference capacity return generic 503 responses with `Retry-After`. Unexpected
failures return sanitized 500 responses. See [runtime reliability](runtime_reliability.md)
for per-process capacity, SQLite lock waiting and dashboard timeout semantics.
A client timeout does not prove that an explicit save was cancelled.

## Idempotent explicit saves

Authorized saved single/batch requests accept `Idempotency-Key`; identical keyed
retries return the original response. Conflicts return 409; a deleted original
result returns 410. Keys never authorize access. Older unkeyed clients retain
their previous behavior. See [request replay and recovery](idempotency_backup.md).
