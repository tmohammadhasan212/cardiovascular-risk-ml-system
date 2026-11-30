# Final project handover — software 2.3.0

Delivery date: 2026-11-30. Project: **Explainable Heart Disease Classification**.
This closes the planned retrospective research-demonstrator implementation and
software stabilization phase. It does not certify clinical deployment, erase
observed disparities, or turn failed research adoption gates into improvements.

## Accepted scope

| Area | Delivered | Boundary |
| --- | --- | --- |
| Research weaknesses 1–10 | Multicenter data audit, nested/paired evaluation, uncertainty, task definition, calibration review, SHAP audit, feature ablations, demographic and diagnostic-input studies | Workflow delivery is not complete scientific validation; fresh compatible data remain needed |
| Serving | Versioned full-input AdaBoost and validated deterministic SHAP; explicit class versus uncalibrated score | All 13 measurements required; no clinical or future-event interpretation |
| Private history | Off by default; operator authorization, explicit saves, atomic batches, CSV and deletion | One operator workspace; no patient accounts or full multi-tenant authorization |
| Runtime | Sanitized correlated errors, degraded model readiness, admission limits, bounded SQLite lock waiting and browser wait | Synchronous ML is not forcibly cancelled; infrastructure logging/deployment still need configuration |
| Request replay | Durable keyed single/batch results, conflict rejection, deletion tombstones and concurrent-writer protection | Unkeyed clients and lost keys cannot obtain deduplication guarantees; browser keys are page-memory only |
| Recovery | Read-only-source online SQLite backup, checksum/integrity/count verification, 0600 copies, no overwrites | No encryption, automatic/off-device retention, or automatic live-database replacement |
| Quality gates | Protected main requires CI required: application/research, Docker and real Chromium desktop/mobile jobs | Chromium and two viewport sizes; no complete cross-browser/accessibility/pixel-golden guarantee |

Detailed evidence and limits: [scientific report](research_report.md),
[ten-study reconciliation](documentation_audit.md), [API](api.md),
[privacy](security_privacy.md), [runtime](runtime_reliability.md),
[replay/recovery](idempotency_backup.md), [CI](ci.md).

## Numerical reference

| Quantity | Value | Interpretation |
| --- | ---: | --- |
| Raw / eligible records | 920 / 918 | Four historical UCI centers; harmonization/duplicate policy |
| Training / reused holdout | 734 / 184 | Holdout is previously examined, not fresh validation |
| Active model | AdaBoost multicenter-app-1 | Software 2.3.0 does not rename/refit the research release |
| Historical holdout accuracy / ROC-AUC | 0.8315 / 0.9099 | Different population from the original Cleveland 61-row test |
| TN / FP / FN / TP | 64 / 18 / 13 / 89 | 153 correct of 184 |
| Repeated selected-procedure AUC, mixture / excluded center | 0.8722 / 0.7888 | Different estimand from the deployed model's historical holdout |
| Application / CI-tool / browser cases | 272 / 4 / 5 | Test cases, never additional patients |
| Existing application warnings | 6 | Recorded SHAP deprecation and synthetic empty-column warnings |

The eleven generated scientific reports and 42 associated tables can be replayed
from saved results. The existing audit checks 216 numeric cells across 58 current
table rows. All 469 protocol-protected historical files retain their hashes.
This is a saved-evidence/document consistency check, not refitting every research
model, recomputing every statistical experiment, or rescoring the reused holdout.

## Report and artifact reconciliation

Current documentation uses the same software version as package metadata and
API settings (2.3.0); the model identifier remains multicenter-app-1. Old 66/136/
166/211/228/243/260/264-test counts describe their own historical checkpoints.
The version 1.0.0 test fixtures model legacy stored rows and are intentional.
Earlier environment and Docker statements are checkpoint descriptions, with
current operational evidence linked separately. The browser gate is now merged.

Original thesis Word/builder, original specification, archived narratives and
frozen research CSV/JSON/figures are historical evidence. They retain their bytes
and must not be presented as the current multicenter submission. The current
scientific narrative is research_report.md; [thesis status](../thesis/README.md)
identifies that boundary. No regenerated Word thesis or figure-layout audit is
claimed. The release evidence inventories all documentation/report files and
checks local links without modifying them.

## Run and operate

Use the tested Python 3.12 environment:

```bash
python -m pip install -r requirements-phase1.lock.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Default operation requires no history database or key.
For private history, follow security_privacy.md and .env.example; generate a
server operator key and store it outside Git. Existing private history is not
automatically backed up, migrated by row rewriting, or replaced by this delivery.
Before enabling it, use the explicit backup/recovery procedure on trusted paths.
Docker Compose exposes loopback and stores optional private history in its own
volume. No public deployment or external-user service is delivered here.

Reproduce the acceptance gates using docs/ci.md. Fresh diagnostics go under the
ignored .ci-output directory; release-candidate evidence is indexed in
data/reports/final_release_v2_3_0/. The publication gate requires successful CI
on the candidate PR and merged main before creating the final v2.3.0 tag/release.

## Completion and remaining work

**End of the planned correction/stabilization phase.** Further product features
are optional new scope. Two scientific requirements remain: fresh representative
data with compatible definitions for all 13 inputs, and task-specific independent/
prospective validation. No amount of additional UI or same-data tuning resolves
those requirements. Scores remain uncalibrated, and observed group disparities
remain; future-event, screening, diagnosis and treatment claims are unsupported.

Rollback means checking out a previous verified software tag (v2.2.0 is retained),
not overwriting a live private database. Stop serving and preserve a separate
verified backup before changing software/database paths. Rolling software back
does not undo explicit writes or delete newly created private history tables.
