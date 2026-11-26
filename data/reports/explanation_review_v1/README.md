# Explanation audit artifacts

Protocol commit: `f9a4e4f`. Read [the scientific review](../../../docs/explanation_review.md).

- `frozen_protocol.json`: pre-experiment design and protected historical hashes.
- `results.json`: fold/model/reference/panel memberships and reproducibility.
- `attributions.csv`, `diagnostics.csv`: complete grouped values and reconstruction.
- `stability_pairs.csv`, `stability_cases.csv`: paired sensitivity and case flags.
- `permutation_repeats.csv`, `permutation_summary.csv`: held-out raw-column changes.
- `shap_panel_importance.csv`, `ranking_comparison.csv`: distinct importance summaries.
- `summary.json`, `validation.json`, logs and `tests.txt`: numerical/integrity evidence.
- `beeswarm.png`, `waterfall.png`, `stability_importance.png`: inspected scientific figures.

SHAP panel: 32 deliberately balanced cases, four excluded-center fixed models.
Permutation: all 734 source cases once. No new patients, fitting, active-model
promotion, historical-holdout scoring or external-outcome analysis. Model weights,
old reports and original Word thesis are unchanged. The current API keeps
uncalibrated score semantics. Pair/shuffle variation is not a confidence interval.
