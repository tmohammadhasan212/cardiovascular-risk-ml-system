# Task-definition validation evidence

- `numerical_baseline.json`: values captured before task changes for three
  synthetic examples; hashes of the active model, metadata, background and
  original Word thesis.
- `validation.json`: preserved hashes, unchanged classes/raw and rounded scores,
  matching bands, explicit task/calibration/timeframe semantics and source hashes.
- `problem_definition.json`: public canonical task endpoint payload.
- `openapi.json`: generated 2.1.0 API schema with additive canonical fields and
  deprecated compatibility aliases.
- `tests.txt`: full suite, **183 passed, 6 warnings**. Warnings concern SHAP
  fitting and intentionally empty training columns in existing numerical tests.
- `visual_qa.json`: observed desktop/mobile behavior on an isolated temporary
  demo database. The temporary server was stopped after inspection.

No model fitting, research holdout/external scoring, deployment artifact rewrite
or historical-row migration is part of this change. Tests use isolated databases.
The original Word thesis remains historical; the current report is
[docs/research_report.md](../../../docs/research_report.md).

Reproduce the numerical/contract checks with
`MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.validate_problem_definition`.
Run the full suite with the same environment and `-m pytest tests/`.
