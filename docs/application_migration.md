# Application migration to the multi-center model

The default API/dashboard now uses **AdaBoost**, version `multicenter-app-1`,
from `models/deployed/multicenter-app-1/`. This is a packaged copy of the exact
combined winner fitted on **734 training records**, evaluated on **184 test
records**. No whole-cohort refit or new model selection was performed here.
Combined Accuracy remains 0.8315 and ROC-AUC 0.9099. Original Cleveland artifacts
and the multi-center research artifacts remain in their original locations.

## Release provenance and serving

`python -m src.models.release` verifies the processed cohort hash against the
training manifest and reproduces the saved model's test probabilities before
packaging. It writes:

- `model.joblib`: the selected combined pipeline copied byte-for-byte.
- `background.csv`: exactly the combined training membership, including source IDs.
- `metadata.json`: model identity, file hashes, UCI contract, training/test counts,
  comparison statistics, curves, nested/site summaries, limitations, and SHAP data.

The inference engine verifies both model/background file hashes, feature order,
classes, background size, and recorded background membership. Incompatible or
corrupt releases fail loading; the application never silently falls back to the
old model. Analytics uses the same in-memory verified metadata as prediction,
so it cannot independently read stale Cleveland metrics from another file.

Use `requirements-phase1.lock.txt` for the tested Python 3.12 environment. Default
settings, `.env.example`, and Docker Compose point to the new bundle. Docker uses
the same dependency lock. Stop serving before rebuilding this fixed release
directory; package new versions under distinct version names for future upgrades.

## Input migration and history

The API requires `input_schema_version=uci-heart-v1`. UCI codes are cp=1..4,
slope=1..3, thal=3/6/7. The discriminator is required because some old UI category
values overlap the UCI codes with different meanings. Missing/old discriminators
and invalid codes are rejected with 422 rather than guessed. Form options,
presets, request examples, and tests now use the same source definitions. Negative
oldpeak is accepted. All 13 measurements remain required and finite; zero
cholesterol is rejected rather than treated as a known measurement.

Existing database rows are preserved byte-for-byte at their original category
values; no schema migration is needed. History and CSV expose model version and
input encoding. Rows written by the packaged app are `uci-heart-v1`; older rows
are `legacy-unverified`. Do not combine scores across model versions as a model
performance estimate. Existing `risk_tier` strings remain for filter compatibility,
but the UI calls them score bands and explains that 0.35/0.65 cutoffs are prototype
display conventions, not clinical thresholds.

## Explanations and research UI

Local explanations use sampled Kernel SHAP of the positive-class probability.
The reference is a fixed 30-row sample drawn only from the 734 training records.
The explainer uses 256 kernel samples, aggregates encoded-column contributions
back to all 13 source features, and returns the reference score and units.
Reference score plus all contributions reconstructs the model probability within
numerical tolerance. A lock protects the shared mutable explainer during requests.
The later weakness-7 runtime fixes the reference/mask seeds and restores RNG
state; repeated identical requests are reproducible. Deliberately changing
reference rows or sampling settings can change contributions.

Global importance is mean absolute grouped SHAP across a fixed sample of 32
training records, with the same training-only reference. It is precomputed during
packaging. The app labels the method, units, and summary sample size. Explanation
failure produces an explicit unavailable status and empty contributions, never a
fabricated fallback explanation. The score may still be displayed; persistence
requires explicit authorized opt-in, introduced in application 2.2.0 and
retained in 2.3.0.

The analytics tab shows active combined-test metrics, the seven-family training
comparison, nested selection estimates, and four separately selected held-out-site
experiments. The site table explicitly identifies its scope; it does not attribute
Random Forest/Logistic Regression site results to active AdaBoost. Historical
benchmark limitations and uncalibrated scores are visible in the UI.

## Verification at the migration checkpoint

The counts and browser behavior below record the migration version, not the
current suite or access policy. The final application suite has 272 passing tests, plus 4 CI-tool and 5 browser
cases; application 2.3.0 requires operator authorization for history access and explicit
opt-in for saves. Docker
was subsequently built and checked; see [the documentation audit](documentation_audit.md).

- Full suite: **66 passed**, with three pre-existing SHAP plotting deprecation warnings.
- New tests: version discrimination, invalid categories, negative oldpeak,
  exact active-model predictions, probability-space SHAP reconstruction,
  training-only explanation memberships, corrupt-background rejection, model/curve
  metadata consistency, explicit SHAP failure, mixed-version history/CSV, and
  protection against legacy training overwriting the active model.
- Browser: Sample B prediction and SHAP, stored model/encoding version in history,
  active combined metrics, seven-family table, nested/site results and limitations.
- Mobile: 390×844 viewport, negative oldpeak prediction, readable result/SHAP,
  responsive charts and horizontally contained tables; no page-wide overflow.
- Browser console: no page errors observed. Temporary viewport override reset.
- Browser checks used a separate temporary SQLite database containing synthetic
  sample profiles; the user's normal database was not modified.
- `node --check`, `git diff --check`, and `docker-compose config --quiet` pass. The Docker image itself was not built at this historical migration checkpoint.

Evidence: `data/reports/application_migration_tests.txt` and screenshots under
`data/reports/application_migration/`. The research data/model hash checks confirm
the original Cleveland artifacts and selected research pipeline were retained.

## Local version control and recovery

Legacy Cleveland retraining now writes only to `models/cleveland-retrained/`; it
cannot overwrite the active bundle or original Cleveland artifacts.

The supplied ZIP had no `.git`. A local repository was initialized and the full
pre-migration multi-center research snapshot committed as **9489e21**. It contains
the state after the earlier data/training steps, not upstream Git history. No
remote was configured or pushed. The original downloaded files also remain in
`data/reports/original_project.tar.gz` with their original SHA-256 inventory.

To inspect or run the pre-migration application without overwriting current work,
create a separate checkout: `git worktree add /tmp/cardio-pre-migration 9489e21`.
Its original dependency/runtime instructions and UI contract apply. Do not point
the current UCI API at the old model by changing only one artifact path.

At the time of this migration, calibration, statistical comparisons,
missingness sensitivity and demographic assessment were later research tasks.
Those investigations are now documented in the [current scientific report](research_report.md),
including failed adoption gates and remaining disparities. Fresh representative
validation remains pending. The migration establishes no clinical validity.

## Later explanation integrity review

The [weakness-7 review](explanation_review.md) adds strict runtime shape, finite,
coverage and reconstruction checks, deterministic RNG-isolated Kernel sampling,
and no silent impurity fallback. The release builder now takes explicit global
summary evaluation cases separately from its background. Existing release
artifacts and the historical checks/results above remain preserved; no model
repackaging or new holdout scoring occurred in that review.
