# diagnostic_inputs review evidence

Protocol commit: `b024914` (2026-11-29). Scientific documentation:
[demographic review](../../../docs/fairness_review.md),
[diagnostic-input comparison](../../../docs/diagnostic_feature_review.md).

Frozen protocols, complete CSVs, results, replay validation, logs and inspected
figures accompany the analysis. 243 tests pass in the combined suite. Existing
734 source cases are reused across stages/designs; prediction rows are not new
patients. All 469 protected historical files remain unchanged. No184-row holdout
scoring, external-outcome use, active-model replacement or history migration.
Conditional demographic intervals are not unconditional pipeline confidence
bounds. Diagnostic-input gate results are not clinical screening validation.
