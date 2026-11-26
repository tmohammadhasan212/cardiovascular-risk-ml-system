# REST API: active multi-center application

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
| POST | `/api/v1/predict` | Prediction, SHAP explanation, and history write |
| POST | `/api/v1/predict/batch?persist=false` | Sequential array prediction; optional history writes (default true) |
| GET | `/api/v1/history` | Paginated history (`skip`, `limit`, optional `risk_tier`) |
| GET | `/api/v1/history/stats` | Aggregate stored-score statistics across versions |
| GET | `/api/v1/history/{id}` | Original input values and model/encoding version |
| DELETE | `/api/v1/history/{id}` | Delete a stored assessment |
| GET | `/api/v1/history/export/csv` | CSV including model and input encoding versions |
| GET | `/api/v1/analytics/model-info` | Active model identity, actual combined test metrics, cohort sizes and limitations |
| GET | `/api/v1/analytics/model-comparison` | Seven families' training-CV selection metrics |
| GET | `/api/v1/analytics/global-importance` | Probability-space Kernel SHAP summary on 32 training records |
| GET | `/api/v1/analytics/curves` | Active model's combined test ROC and PR curves |
| GET | `/api/v1/analytics/validation-summary` | Packaged release's historical nested summary and held-out-site experiments on reused source data |

## Predictions and explanations

Responses include `prediction` (0 disease absent, 1 disease present), `probability`
(rounded uncalibrated model score), `risk_tier`, `model_name`, `model_version`,
`input_schema_version`, explanation fields, and stored `id`/`created_at`.

The legacy field name `risk_tier` retains strings `Low Risk`, `Moderate Risk`,
`High Risk` for history/filter compatibility. They represent display score bands
at 0.35/0.65, not validated clinical risk categories. The UI labels them as score
bands; native classifier output is shown separately.

`explanation_status=available` means a sampled Kernel SHAP explanation in
**probability units**, referenced to 30 rows sampled only from the 734 training
records. `explanation_base_value` plus all 13 grouped feature contributions
reconstructs the unrounded model score to numerical tolerance. Contributions are
associations with the fitted model, not causal or protective effects. Local SHAP
sampling may cause small attribution differences between calls.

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
