# Weakness 5 — explicit disease-presence classification task

The current project title is **Explainable Heart Disease Classification**. The
canonical task identifier is `uci-heart-presence-v1`. Application 2.1.0 introduced
explicit output semantics while retaining the `uci-heart-v1` input contract.
Current application 2.3.0 preserves those semantics and adds optional private
history; see [privacy configuration](security_privacy.md).
Repository/package names and existing database identifiers remain stable.

## Target, question and intended use

The [official UCI Heart Disease definition](https://archive.ics.uci.edu/dataset/45/heart+disease)
records `num` as the disease-presence target. The research mapping is `num = 0`
to class 0 and `num` in 1–4 to class 1. The task estimates the label recorded at
the assessment. There is no follow-up/event-time target or future-event horizon.
It does not estimate five-/ten-year cardiovascular risk or incident disease.

**Primary research question:** How do seven machine-learning family selection
procedures classify recorded disease-presence labels in historical UCI cohorts
under nested source-mixture and held-out-source-center validation, and what
uncertainty and model associations accompany their outputs?

Secondary questions concern paired fixed-grid family comparisons, transfer to
excluded source centers, sensitivity to splits/estimator seeds, and local/global
SHAP associations. SHAP explains the fitted score; it does not establish causal,
protective or treatment effects. The 13 inputs include diagnostic-test findings,
so this is not a validated pre-test screening workflow. Intended use is
retrospective academic research and demonstration; clinical validity is absent.

## Public output contract

`src/problem_definition.py` defines the task, labels and display conventions;
`CONTEXT.md` records the domain vocabulary. The dashboard and API use this contract.

| Field | Current meaning |
| --- | --- |
| `task_id` | `uci-heart-presence-v1` |
| `prediction` | Native classifier output, 0 or 1 |
| `prediction_label` | Disease absent/present **(model class)**; not a diagnosis |
| `model_score` | Rounded, uncalibrated positive-class model output, 0–1 |
| `score_calibrated` | `false` for the active release |
| `target_timeframe` | `recorded_assessment` |
| `prediction_horizon` | `null` — no future horizon |
| `score_band` | `low`, `middle`, `high`; display conventions only |
| `score_band_label` | Low/Middle/High model score |
| `explanation_score_units` | `model_output_0_to_1`, or null if unavailable |
| attribution `score_direction` | `increases_score`, `decreases_score`, `neutral` |

The dashboard renders `model_score × 100` as **Model score / 100**, not a personal
probability percentage. Native class is displayed separately; it must not be
reconstructed from rounded scores or display bands. The historical 0.35/0.65
band cutoffs are preserved without claiming clinical threshold validation.
Bands are computed before score rounding. Stored history bands are mapped from
the original stored tier rather than recalculated from rounded numbers.

## Compatibility and history

No model is refitted, recalibrated or replaced in this change. The release model,
metadata, SHAP background and original Word thesis retain their recorded hashes.
Three synthetic examples check unchanged native classes, raw scores, rounded
scores and legacy tiers; no holdout/external cohort is scored.

- `probability` remains an exact alias of `model_score`; its old name is deprecated.
- `risk_tier` retains `Low Risk`/`Moderate Risk`/`High Risk` for existing clients
  and stored rows. These are deprecated display names, not clinical categories.
- Attribution `direction` and `explanation_units` remain deprecated aliases;
  use `score_direction` and `explanation_score_units` in new clients.
- `GET /api/v1/analytics/problem-definition` returns the machine-readable task.
  `model-info` also embeds it. `GET /api/v1/history?score_band=low` is preferred;
  the old `risk_tier` filter remains supported. Conflicting filters return 422.
- History statistics add `low_score_count`, `middle_score_count`,
  `high_score_count`, `mean_model_score`, retaining previous keys unchanged.
  Cross-version means summarize stored scores, not comparable model performance.
- CSV preserves the first 20 column names/order and appends eight explicit
  semantic columns. Its filename is `heart_disease_classifications.csv`.

Database columns and existing rows are unchanged. Only the explicitly registered
`multicenter-app-1` release receives verified task semantics. Older/unregistered
rows retain original data and model version; their task/timeframe/calibration
status are null and class label is `Unverified legacy class`. Recognized old tier
strings may still map to display bands. Future deployed versions require an
explicit task-semantic review/registration; loading an unregistered live model
fails instead of silently assigning this contract.

## Current reports and verification

The [current scientific report](research_report.md), [methodology](methodology.md),
[API guide](api.md), [architecture](architecture.md), [data dictionary](../data/README.md)
and [thesis outline](../thesis/thesis_structure_and_draft.md) describe the same
problem. The original Word thesis/builder remain historical artifacts, explicitly
labelled in [the thesis directory](../thesis/README.md). Earlier generated
experiment reports remain frozen evidence; their historical names do not change
the current task definition.

Evidence is stored under `data/reports/problem_definition_v1/`. Reproduce with:

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.validate_problem_definition
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m pytest tests/
node --check app/static/js/app.js
```

This resolves ambiguity in the defined task and public interpretation. It does
not increase predictive accuracy, establish calibrated probabilities or supply
fresh representative clinical validation.
